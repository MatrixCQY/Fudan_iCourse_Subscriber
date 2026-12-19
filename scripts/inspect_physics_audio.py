"""Inspect the available audio streams for one iCourse recording."""
import json
import math
import re
import subprocess
from pathlib import Path
from urllib.parse import urlsplit

from main import Database, ICourseClient, Summarizer, Transcriber, login_with_retry
from scripts.retry_physics_lecture import COURSE_ID, DB_PATH, RESULT_PATH, status, target
from src.pipeline import bucketer
from src.runtime import config

MEDIA_SUFFIXES = {".mp4", ".m4a", ".aac", ".m3u8", ".mp3", ".flv", ".webm"}


def media_urls(value, label):
    if isinstance(value, dict):
        for key, item in value.items():
            yield from media_urls(item, f"{label}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from media_urls(item, f"{label}[{index}]")
    elif isinstance(value, str) and value.startswith(("https://", "http://")):
        if Path(urlsplit(value).path).suffix.lower() in MEDIA_SUFFIXES:
            yield label, value


def sources(client, sub_id):
    default = client.get_video_url(COURSE_ID, sub_id)
    if not default:
        raise RuntimeError("The normal iCourse video lookup returned no playback URL.")
    seen = {urlsplit(default).path}
    yield "subscriber-default", default
    host = urlsplit(default).hostname
    for name, getter in (
        ("info", client.get_sub_info), ("detail", client.get_sub_detail)
    ):
        try:
            metadata = getter(COURSE_ID, sub_id)
        except Exception as error:
            print(f"[Audio] {name} unavailable: {type(error).__name__}")
            continue
        print(f"[Audio] {name} fields: {', '.join(sorted(metadata))}")
        for label, raw in media_urls(metadata, name):
            parts = urlsplit(raw)
            if parts.hostname != host:
                print(f"[Audio] {label}: media on a different host; not probed")
                continue
            if parts.path in seen:
                print(f"[Audio] {label}: same media path as an earlier source")
                continue
            seen.add(parts.path)
            signed = raw if "clientUUID=" in parts.query else client.sign_video_url(raw)
            yield label, signed


def run_media(cmd, limit):
    try:
        result = subprocess.run(cmd, capture_output=True, text=True,
                                errors="replace", timeout=limit)
    except subprocess.TimeoutExpired:
        return None
    return result if result.returncode == 0 else None


def measure(client, label, signed):
    url, headers = client.get_stream_params(signed)
    probe = run_media([
        "ffprobe", "-v", "error", "-headers", headers, "-select_streams", "a",
        "-show_entries", "format=duration:stream=index,codec_name,channels,channel_layout,sample_rate,duration",
        "-of", "json", url,
    ], 45)
    if probe is None:
        print(f"[Audio] {label}: unable to probe")
        return
    info = json.loads(probe.stdout)
    tracks = info.get("streams", [])
    print(f"[Audio] {label}: {len(tracks)} audio track(s); duration={info.get('format', {}).get('duration')}")
    ffmpeg = ["ffmpeg", "-nostdin", "-hide_banner", "-nostats", "-headers", headers, "-i", url]
    default = run_media(ffmpeg + ["-vn", "-t", "1", "-f", "null", "-"], 40)
    auto = re.search(r"Stream #0:(\d+) ->", default.stderr) if default else None
    default_index = int(auto[1]) if auto else None
    print(f"[Audio] {label}: FFmpeg auto-selected stream {default_index}")
    for track in tracks:
        index = track["index"]
        result = run_media(ffmpeg + [
            "-map", f"0:{index}", "-vn", "-af", "astats", "-f", "null", "-",
        ], 420)
        if result is None:
            print(f"[Audio] {label} stream {index}: full-track scan failed")
            continue
        peaks = [float(item) for item in re.findall(r"Peak level dB: ([-+\w.]+)", result.stderr)]
        rms = [float(item) for item in re.findall(r"RMS level dB: ([-+\w.]+)", result.stderr)]
        count = track.get("channels", 0)
        if not count or len(peaks) < count or len(rms) < count:
            print(f"[Audio] {label} stream {index}: channel statistics unavailable")
            continue
        seconds = re.search(r"time=(\d+):(\d+):(\d+\.\d+)", result.stderr)
        coverage = (3600 * int(seconds[1]) + 60 * int(seconds[2]) + float(seconds[3])
                    if seconds else None)
        print(f"[Audio] {label} stream {index}: codec={track['codec_name']}, "
              f"channels={count}, scanned_seconds={coverage}, "
              f"peak_dBFS={peaks[:count]}, RMS_dBFS={rms[:count]}")
        for channel in range(count):
            if peaks[channel] > -85 and math.isfinite(rms[channel]):
                yield (rms[channel], peaks[channel], label, signed, index, channel, count)


class SensitiveTranscriber(Transcriber):
    def _reset_vad(self):
        self._vad_config.silero_vad.threshold = 0.28
        super()._reset_vad()


def transcribe(client, options):
    for rms, peak, label, signed, index, channel, channels in sorted(options, reverse=True)[:4]:
        gain = max(0, min(35, -3 - peak, -22 - rms))
        for sensitive in (False, True):
            url, headers = client.get_stream_params(signed)
            # Working URL and request headers remain in the runner, outside its logs.
            decoder = SensitiveTranscriber() if sensitive else Transcriber()
            filters = []
            if channels > 1:
                filters.append(f"pan=mono|c0=c{channel}")
            if gain:
                filters.append(f"volume={gain:.2f}dB")
            cmd = [
                "ffmpeg", "-nostdin", "-hide_banner", "-headers", headers,
                "-reconnect", "1", "-reconnect_streamed", "1",
                "-i", url, "-map", f"0:{index}", "-vn", "-ac", "1", "-ar", "16000",
            ]
            if filters:
                cmd += ["-af", ",".join(filters)]
            cmd += ["-f", "f32le", "-"]
            print(f"[Audio] ASR source={label}, stream={index}, channel={channel}, "
                  f"gain_dB={gain:.2f}, sensitive_vad={sensitive}")
            try:
                text, segments = decoder._transcribe_with_inline_ffmpeg(cmd, timeout=1800)
            except Exception as error:
                print(f"[Audio] ASR failed: {type(error).__name__}")
                continue
            chinese_chars = len(re.findall(r"[\u3400-\u9fff]", text))
            print(f"[Audio] ASR chars={len(text.strip())}, Chinese chars={chinese_chars}, "
                  f"segments={len(segments)}")
            if chinese_chars >= 60 and len(segments) >= 4:
                return text, segments
    return "", []


def main():
    if not DB_PATH.is_file():
        raise RuntimeError("Existing database is required.")
    db = Database(str(DB_PATH))
    vpn = None
    try:
        lecture = target(db.conn)
        sub_id = lecture["sub_id"]
        if str(sub_id) != "731072":
            raise RuntimeError("Unexpected lecture ID.")
        vpn = login_with_retry()
        client = ICourseClient(vpn)
        lecture_info = client.get_lecture_detail(COURSE_ID, sub_id)
        print(f"[Audio] iCourse has_playback={lecture_info.get('has_playback')}")
        if not lecture_info.get("has_playback"):
            print("[Audio] Published iCourse playback is unavailable.")
            return
        options = []
        for label, signed in sources(client, sub_id):
            options.extend(measure(client, label, signed))
        print(f"[Audio] Channels with measurable signal: {len(options)}")
        official = client.get_transcript_segments(sub_id) or []
        print(f"[Audio] Official subtitle segments: {len(official)}")
        if not options or lecture["summary"]:
            return
        text, segments = transcribe(client, options)
        if not text:
            print("[Audio] No reliably transcribed speech from the measured audio channels.")
            return
        print(f"[Audio] Selected transcript span: {segments[0]['start_ms']}..{segments[-1]['end_ms']} ms")
        config.MODEL_PROVIDERS = [
            provider for provider in config.MODEL_PROVIDERS if provider["name"] == "deepseek"
        ]
        prompt, mode = bucketer.assemble(text, segments, db.get_done_ppt_pages(sub_id))
        print(f"[Audio] Creating DeepSeek summary from {len(text)} chars; mode={mode}")
        summary, model = Summarizer().summarize("大学物理B(下)", prompt)
        if not summary.strip() or not model.startswith("deepseek/"):
            raise RuntimeError("DeepSeek did not produce a nonempty summary.")
        db.update_transcript(sub_id, text)
        db.update_summary(sub_id, summary, model)
        db.mark_processed(sub_id)
        db.clear_error(sub_id)
        result = status(target(db.conn))
        print(f"[Target] Result: {json.dumps(result)}")
        RESULT_PATH.write_text(json.dumps(result), encoding="utf-8")
    finally:
        db.conn.close()
        if vpn is not None:
            vpn.session.close()


if __name__ == "__main__":
    main()
