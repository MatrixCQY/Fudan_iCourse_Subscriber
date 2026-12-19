"""Retry the December 16 Physics B recording using the normal lecture pipeline."""
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

COURSE_ID = "37162"
TITLE = "2026-12-16第1-2节"
DB_PATH = Path("data/icourse.db")
RESULT_PATH = Path("data/physics-retry-result.json")


def target(conn):
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT * FROM lectures WHERE course_id = ? AND sub_title = ?",
        (COURSE_ID, TITLE),
    ).fetchall()
    if len(rows) != 1:
        raise RuntimeError(f"Expected one matching lecture, found {len(rows)}.")
    return dict(rows[0])


def status(lecture):
    return {
        "sub_id": lecture["sub_id"],
        "transcript_chars": len((lecture["transcript"] or "").strip()),
        "summary_chars": len((lecture["summary"] or "").strip()),
        "summary_model": lecture["summary_model"],
        "processed_at": lecture["processed_at"],
        "error_stage": lecture["error_stage"],
    }


def retry():
    from main import (
        Database, ICourseClient, Reporter, Scheduler, Summarizer,
        Transcriber, _drive_lectures, login_with_retry,
    )
    from src.runtime import config

    if not DB_PATH.is_file():
        raise RuntimeError("Existing database is required.")
    with closing(Database(str(DB_PATH)).conn) as conn:
        lecture = target(conn)
    if lecture["summary"]:
        raise RuntimeError("The target already has a summary.")
    config.USE_OFFICIAL_TRANSCRIPT = False
    config.MODEL_PROVIDERS = [
        provider for provider in config.MODEL_PROVIDERS
        if provider["name"] == "deepseek"
    ]
    summarizer = Summarizer()
    reporter = Reporter()
    vpn = login_with_retry()
    client = ICourseClient(vpn)

    db = Database(str(DB_PATH))
    try:
        with db.conn:
            db.conn.execute(
                "UPDATE lectures SET processed_at = NULL, transcript = NULL,"
                " emailed_at = NULL, error_msg = NULL, error_stage = NULL,"
                " error_count = 0 WHERE sub_id = ? AND course_id = ?",
                (lecture["sub_id"], COURSE_ID),
            )
        print(f"[Target] Reset to pending: {COURSE_ID}/{lecture['sub_id']}", flush=True)
        scheduler = Scheduler(reporter=reporter)
        try:
            _drive_lectures(
                client, db, scheduler, Transcriber(), summarizer, reporter,
                [(COURSE_ID, "大学物理B(下)", lecture)], [],
            )
        finally:
            scheduler.shutdown()
        result = status(target(db.conn))
        if result["summary_chars"] and (
            not result["transcript_chars"]
            or not (result["summary_model"] or "").startswith("deepseek/")
        ):
            raise RuntimeError("Unexpected transcript or summary model.")
        print(f"[Target] Result: {json.dumps(result)}", flush=True)
        RESULT_PATH.write_text(json.dumps(result), encoding="utf-8")
    finally:
        db.conn.close()
        vpn.session.close()


def verify(path):
    with closing(sqlite3.connect(path)) as conn:
        actual = status(target(conn))
    expected = json.loads(RESULT_PATH.read_text(encoding="utf-8"))
    if actual != expected:
        raise RuntimeError("Reassembled database has a different result.")
    print(f"[Target] Verified encrypted output: {json.dumps(actual)}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        retry()
    else:
        verify(sys.argv[1])
