"""Check short, normalized speech samples against the official subtitles."""
import json
import re
import subprocess
import sys
from difflib import SequenceMatcher
from urllib.parse import urlsplit

import numpy as np

from main import Database, ICourseClient, Summarizer, login_with_retry
from scripts.inspect_physics_audio import SensitiveTranscriber, sources
from scripts.retry_physics_lecture import COURSE_ID, DB_PATH, RESULT_PATH, status, target
from src.ai import bucketer
from src.runtime import config

SUB_ID = "731072"
ALTERNATE = "--alternate" in sys.argv
FILTER = "pan=mono|c0=c1,highpass=f=90,lowpass=f=4200," + ("volume=24dB," if ALTERNATE else "") + "dynaudnorm=f=250:g=15:p=0.9:m=100:r=0.15"
CHINESE = re.compile(r"[\u3400-\u9fff]")


def zh(text):
    return "".join(CHINESE.findall(text))


def command(client, signed):
    url, headers = client.get_stream_params(signed)
    return ["ffmpeg", "-nostdin", "-hide_banner", "-headers", headers], url


def sample(client, signed, start, decoder):
    cmd, url = command(client, signed)
    cmd += [
        "-ss", str(start), "-i", url, "-map", "0:1", "-vn", "-t", "18",
        "-af", FILTER, "-ac", "1", "-ar", "16000", "-f", "f32le", "-",
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, timeout=40)
    except subprocess.TimeoutExpired:
        return "", None
    if result.returncode or len(result.stdout) < 16000 * 4 * 5:
        return "", None
    pcm = np.frombuffer(result.stdout, dtype="<f4")
    stream = decoder._recognizer.create_stream()
    stream.accept_waveform(16000, pcm)
    decoder._recognizer.decode_stream(stream)
    rms_db = 20 * np.log10(max(float(np.sqrt(np.mean(np.square(pcm)))), 1e-12))
    return zh(stream.result.text), round(float(rms_db), 1)


def playback_url(client):
    if ALTERNATE:
        return next((url for label, url in sources(client, SUB_ID)
                     if label == "info.video_list.1.preview_url"), None)
    return client.get_video_url(COURSE_ID, SUB_ID)


def main():
    if not DB_PATH.is_file():
        raise RuntimeError("Existing database is required.")
    db = Database(str(DB_PATH))
    vpn = None
    try:
        lecture = target(db.conn)
        if str(lecture["sub_id"]) != SUB_ID:
            raise RuntimeError("Unexpected lecture ID.")
        vpn = login_with_retry()
        client = ICourseClient(vpn)
        official = client.get_transcript_segments(SUB_ID) or []
        print("[Speech check] Official segments, times in seconds and Chinese character counts:", [
            (line["start_ms"] // 1000, line["end_ms"] // 1000, len(zh(line["text"])))
            for line in official
        ], flush=True)
        signed = playback_url(client)
        if not signed:
            raise RuntimeError("No published playback source.")
        playback = urlsplit(signed)
        normalized = SensitiveTranscriber()
        normalized._init()
        areas = [
            (max(0, line["start_ms"] // 1000 - 3), zh(line["text"]))
            for line in official
        ] + [(sec, "") for sec in (120, 1100, 2100, 3100, 4100, 5100, 6000)]
        distinct = {}
        for start, reference in areas:
            if not any(abs(start - previous) < 12 for previous in distinct):
                distinct[start] = reference
        matches = 0
        substantial = 0
        for start, reference in list(distinct.items())[::2] if ALTERNATE else distinct.items():
            text, rms = sample(client, signed, start, normalized)
            overlap = SequenceMatcher(None, reference, text, autojunk=False).find_longest_match().size
            print(f"[Speech check] t={start}s; normalized_rms_dBFS={rms}; "
                  f"Chinese_chars={len(text)}; longest_match_with_official={overlap}", flush=True)
            matches += overlap >= 5
            substantial += len(text) >= 20 and len(set(text)) >= 12
        if not (matches >= 1 or substantial >= 2) or lecture["summary"]:
            print("[Speech check] No sufficient evidence of recoverable speech in the samples.", flush=True)
            return

        refreshed = playback_url(client)
        if not refreshed or urlsplit(refreshed).path != playback.path:
            raise RuntimeError("The default playback source changed during the check.")
        cmd, url = command(client, refreshed)
        cmd += ["-i", url, "-map", "0:1", "-vn", "-af", FILTER, "-ac", "1",
                "-ar", "16000", "-f", "f32le", "-"]
        try:
            text, segments = normalized._transcribe_with_inline_ffmpeg(cmd, timeout=1500)
        except Exception as error:
            print(f"[Speech check] Normalized ASR failed: {type(error).__name__}", flush=True)
            return
        real = [s for s in segments if zh(s["text"]) and not s["text"].lstrip().startswith("[注意")]
        speech_chars = sum(len(zh(s["text"])) for s in real)
        print(f"[Speech check] Full normalized ASR: {speech_chars} Chinese characters in {len(real)} speech segments.", flush=True)
        if speech_chars < 200 or len(real) < 8:
            return
        config.MODEL_PROVIDERS = [
            provider for provider in config.MODEL_PROVIDERS if provider["name"] == "deepseek"
        ]
        prompt, _ = bucketer.assemble(text, segments, db.get_done_ppt_pages(SUB_ID))
        summary, model = Summarizer().summarize("大学物理B(下)", prompt)
        if not summary.strip() or not model.startswith("deepseek/"):
            raise RuntimeError("DeepSeek did not produce a nonempty summary.")
        db.update_transcript(SUB_ID, text)
        db.update_summary(SUB_ID, summary, model)
        db.mark_processed(SUB_ID)
        db.clear_error(SUB_ID)
        result = status(target(db.conn))
        print(f"[Target] Result: {json.dumps(result)}")
        RESULT_PATH.write_text(json.dumps(result), encoding="utf-8")
    finally:
        db.conn.close()
        if vpn is not None:
            vpn.session.close()


if __name__ == "__main__":
    main()
