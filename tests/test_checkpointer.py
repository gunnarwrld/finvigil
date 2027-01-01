"""Tests for SQLite checkpoint serde safety and WAL mode."""

from __future__ import annotations

import inspect
import pickle
import sqlite3
from pathlib import Path

import pytest

from finvigil.agents.checkpointer import (
    CheckpointSerdeError,
    SqliteLangGraphSaver,
    dumps_checkpoint_blob,
    loads_checkpoint_blob,
)


def _connect(db_path: Path) -> sqlite3.Connection:
    return sqlite3.connect(str(db_path), timeout=5.0)


def _insert_thread_row(
    db_path: Path,
    thread_id: str,
    storage_bytes: bytes,
    writes_bytes: bytes,
    blobs_bytes: bytes,
) -> None:
    conn = _connect(db_path)
    try:
        conn.execute(
            """
            INSERT INTO langgraph_thread_state (thread_id, storage_bytes, writes_bytes, blobs_bytes)
            VALUES (?, ?, ?, ?)
            """,
            (thread_id, storage_bytes, writes_bytes, blobs_bytes),
        )
        conn.commit()
    finally:
        conn.close()


def _write_marker_file(path_text: str) -> None:
    Path(path_text).write_text("pwned", encoding="utf-8")


class _WriteMarkerFile:
    """Pickle payload whose load would create a file."""

    def __init__(self, target: Path) -> None:
        self.target = target

    def __reduce__(self) -> tuple[object, tuple[str]]:
        return (_write_marker_file, (str(self.target),))


def test_checkpointer_source_does_not_use_pickle() -> None:
    """Checkpoint read and write must not call pickle."""
    source = inspect.getsource(SqliteLangGraphSaver)
    module_source = Path(inspect.getfile(SqliteLangGraphSaver)).read_text(encoding="utf-8")
    assert "import pickle" not in module_source
    assert "pickle.loads" not in source
    assert "pickle.dumps" not in source
    assert "pickle.loads" not in module_source
    assert "pickle.dumps" not in module_source


def test_sqlite_wal_is_enabled_on_a_new_connection(tmp_path: Path) -> None:
    """A real checkpoint file must stay in WAL mode for a later connection."""
    db_path = tmp_path / "wal_checkpoints.sqlite"
    SqliteLangGraphSaver(db_path)

    conn = _connect(db_path)
    try:
        mode = conn.execute("PRAGMA journal_mode").fetchone()
    finally:
        conn.close()

    assert mode is not None
    assert str(mode[0]).lower() == "wal"


def test_checkpoint_connections_are_closed(tmp_path: Path) -> None:
    """SQLite connections must be closed so the file is not left locked."""
    db_path = tmp_path / "closed_checkpoints.sqlite"
    saver = SqliteLangGraphSaver(db_path)
    saver.delete_thread("missing-thread")
    db_path.unlink()
    assert not db_path.exists()


def test_hostile_pickle_payload_does_not_create_a_file(tmp_path: Path) -> None:
    """A pickle row whose load would write a file must fail without creating it."""
    db_path = tmp_path / "hostile_checkpoints.sqlite"
    marker = tmp_path / "hostile_marker.txt"
    SqliteLangGraphSaver(db_path)

    payload = pickle.dumps(_WriteMarkerFile(marker), protocol=pickle.HIGHEST_PROTOCOL)
    empty = pickle.dumps({}, protocol=pickle.HIGHEST_PROTOCOL)
    _insert_thread_row(db_path, "hostile-thread", payload, empty, empty)

    SqliteLangGraphSaver(db_path)

    assert not marker.exists()


def test_truncated_checkpoint_payload_fails_safely(tmp_path: Path) -> None:
    """A truncated row must not crash start-up or hide other threads."""
    db_path = tmp_path / "truncated_checkpoints.sqlite"
    saver = SqliteLangGraphSaver(db_path)
    saver.storage["good-thread"] = {"ns": {"cp": (("json", b"{}"), ("json", b"{}"), None)}}
    saver._flush_thread_to_disk("good-thread")

    _insert_thread_row(db_path, "truncated-thread", b'{"t":"dict"', b"\x00\x01", b"nope")

    reloaded = SqliteLangGraphSaver(db_path)
    assert "good-thread" in reloaded.storage
    assert "truncated-thread" not in reloaded.storage


def test_old_pickle_row_is_skipped_and_other_threads_still_load(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Legacy pickle rows must never be unpickled; other threads still load."""
    db_path = tmp_path / "legacy_checkpoints.sqlite"
    saver = SqliteLangGraphSaver(db_path)
    saver.storage["good-thread"] = {"ns": {"cp": (("json", b"{}"), ("json", b"{}"), None)}}
    saver._flush_thread_to_disk("good-thread")

    legacy = pickle.dumps({"legacy": True}, protocol=pickle.HIGHEST_PROTOCOL)
    empty = pickle.dumps({}, protocol=pickle.HIGHEST_PROTOCOL)
    _insert_thread_row(db_path, "legacy-thread", legacy, empty, empty)

    with caplog.at_level("WARNING"):
        reloaded = SqliteLangGraphSaver(db_path)

    assert "good-thread" in reloaded.storage
    assert "legacy-thread" not in reloaded.storage
    assert any("legacy-thread" in record.getMessage() for record in caplog.records)


def _nested_list_blob(depth: int) -> bytes:
    payload = '{"$t":"list","v":[]}'
    for _ in range(depth):
        payload = '{"$t":"list","v":[' + payload + "]}"
    return b"FVCK1\n" + payload.encode("utf-8")


def test_loads_checkpoint_blob_rejects_dict_with_list_key() -> None:
    """A dict key that is a list must become CheckpointSerdeError, not TypeError."""
    blob = b'FVCK1\n{"$t":"dict","v":[[{"$t":"list","v":[1]},2]]}'
    with pytest.raises(CheckpointSerdeError):
        loads_checkpoint_blob(blob)


def test_loads_checkpoint_blob_rejects_very_deep_nesting() -> None:
    """Very deep nesting must become CheckpointSerdeError, not RecursionError."""
    with pytest.raises(CheckpointSerdeError):
        loads_checkpoint_blob(_nested_list_blob(1000))


def test_loads_checkpoint_blob_rejects_text_instead_of_bytes() -> None:
    """A text payload must become CheckpointSerdeError, not TypeError."""
    with pytest.raises(CheckpointSerdeError):
        loads_checkpoint_blob("FVCK1\n{}")  # type: ignore[arg-type]


def test_bad_checkpoint_payloads_do_not_stop_startup(tmp_path: Path) -> None:
    """List-key, deep-nesting and text payloads must skip only that thread."""
    db_path = tmp_path / "bad_payload_checkpoints.sqlite"
    saver = SqliteLangGraphSaver(db_path)
    saver.storage["good-thread"] = {"ns": {"cp": (("json", b"{}"), ("json", b"{}"), None)}}
    saver._flush_thread_to_disk("good-thread")

    empty = dumps_checkpoint_blob({})
    _insert_thread_row(
        db_path,
        "list-key-thread",
        b'FVCK1\n{"$t":"dict","v":[[{"$t":"list","v":[1]},2]]}',
        empty,
        empty,
    )
    _insert_thread_row(
        db_path,
        "deep-thread",
        _nested_list_blob(1000),
        empty,
        empty,
    )

    conn = _connect(db_path)
    try:
        conn.execute(
            """
            INSERT INTO langgraph_thread_state (thread_id, storage_bytes, writes_bytes, blobs_bytes)
            VALUES (?, ?, ?, ?)
            """,
            ("text-thread", "FVCK1\n{}", empty, empty),
        )
        conn.commit()
    finally:
        conn.close()

    reloaded = SqliteLangGraphSaver(db_path)
    assert "good-thread" in reloaded.storage
    assert "list-key-thread" not in reloaded.storage
    assert "deep-thread" not in reloaded.storage
    assert "text-thread" not in reloaded.storage
