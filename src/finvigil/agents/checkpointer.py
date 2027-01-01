"""SQLite-backed LangGraph BaseCheckpointSaver surviving OS process restarts."""

from __future__ import annotations

import base64
import json
import logging
import sqlite3
import threading
from collections import defaultdict
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
)
from langgraph.checkpoint.memory import InMemorySaver

from finvigil.config import settings

logger = logging.getLogger(__name__)

# Outer envelope for checkpoint rows. Inner channel values stay as LangGraph
# serde tuples of (type, bytes). This format can only rebuild plain data.
_CHECKPOINT_MAGIC = b"FVCK1\n"


class CheckpointSerdeError(ValueError):
    """Raised when a checkpoint payload is not the plain-data envelope."""


def _encode_plain(value: Any) -> Any:
    """Convert checkpoint structures to JSON-safe tagged plain data."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, bytes):
        return {"$t": "bytes", "v": base64.b64encode(value).decode("ascii")}
    if isinstance(value, tuple):
        return {"$t": "tuple", "v": [_encode_plain(item) for item in value]}
    if isinstance(value, list):
        return {"$t": "list", "v": [_encode_plain(item) for item in value]}
    if isinstance(value, dict):
        return {
            "$t": "dict",
            "v": [[_encode_plain(key), _encode_plain(item)] for key, item in value.items()],
        }
    raise CheckpointSerdeError(f"Unsupported checkpoint value type: {type(value).__name__}")


def _decode_plain(value: Any) -> Any:
    """Rebuild plain checkpoint data. Never import or call payload-named classes."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, list):
        raise CheckpointSerdeError("Bare JSON arrays are not a valid checkpoint payload.")
    if not isinstance(value, dict):
        raise CheckpointSerdeError(f"Unsupported JSON value type: {type(value).__name__}")

    tag = value.get("$t")
    payload = value.get("v")
    if tag == "bytes":
        if not isinstance(payload, str):
            raise CheckpointSerdeError("Checkpoint bytes payload must be a base64 string.")
        try:
            return base64.b64decode(payload.encode("ascii"), validate=True)
        except Exception as exc:
            raise CheckpointSerdeError("Checkpoint bytes payload is not valid base64.") from exc
    if tag == "tuple":
        if not isinstance(payload, list):
            raise CheckpointSerdeError("Checkpoint tuple payload must be a list.")
        return tuple(_decode_plain(item) for item in payload)
    if tag == "list":
        if not isinstance(payload, list):
            raise CheckpointSerdeError("Checkpoint list payload must be a list.")
        return [_decode_plain(item) for item in payload]
    if tag == "dict":
        if not isinstance(payload, list):
            raise CheckpointSerdeError("Checkpoint dict payload must be a list of pairs.")
        decoded: dict[Any, Any] = {}
        for pair in payload:
            if not isinstance(pair, list) or len(pair) != 2:
                raise CheckpointSerdeError("Checkpoint dict entries must be key/value pairs.")
            key = _decode_plain(pair[0])
            try:
                decoded[key] = _decode_plain(pair[1])
            except TypeError as exc:
                raise CheckpointSerdeError(
                    "Checkpoint dict keys must be hashable plain data."
                ) from exc
        return decoded
    raise CheckpointSerdeError("Checkpoint payload is missing a known plain-data tag.")


def dumps_checkpoint_blob(value: Any) -> bytes:
    """Serialize a checkpoint structure as a tagged JSON envelope."""
    encoded = json.dumps(_encode_plain(value), separators=(",", ":"), ensure_ascii=True)
    return _CHECKPOINT_MAGIC + encoded.encode("utf-8")


def loads_checkpoint_blob(blob: bytes) -> Any:
    """Deserialize a tagged JSON envelope. Reject pickle and truncated payloads."""
    try:
        if not isinstance(blob, (bytes, bytearray)):
            raise CheckpointSerdeError(
                "Checkpoint payload must be bytes; refusing to load a text column."
            )
        if not blob.startswith(_CHECKPOINT_MAGIC):
            raise CheckpointSerdeError(
                "Checkpoint payload is not the FinVigil plain-data envelope; refusing to load it."
            )
        raw = blob[len(_CHECKPOINT_MAGIC) :]
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
            raise CheckpointSerdeError(
                "Checkpoint payload is truncated or not valid JSON."
            ) from exc
        return _decode_plain(parsed)
    except CheckpointSerdeError:
        raise
    except (TypeError, RecursionError, ValueError, AttributeError) as exc:
        raise CheckpointSerdeError("Checkpoint payload is not valid plain data.") from exc


class SqliteLangGraphSaver(InMemorySaver):
    """Persistent LangGraph checkpointer backed by SQLite across OS processes."""

    def __init__(self, db_path: Path | None = None) -> None:
        super().__init__()
        self._lock = threading.RLock()
        self._transaction: sqlite3.Connection | None = None
        self.db_path = Path(db_path or settings.checkpoint_db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_table()
        self._sync_from_disk()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0, check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        """Open a SQLite connection, commit or roll back, and always close it."""
        if self._transaction is not None:
            yield self._transaction
            return
        conn = self._connect()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    @contextmanager
    def locked_thread(self, thread_id: str) -> Iterator[None]:
        """Reload after acquiring the write lock and commit all graph writes together.

        Use a dedicated saver per decision. LangGraph can flush from worker threads,
        so the saver lock serializes their access to this transaction.
        """
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            self._transaction = conn
            try:
                self._sync_from_disk(thread_id)
                yield
            finally:
                self._transaction = None

    def _init_table(self) -> None:
        with self._connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS langgraph_thread_state (
                    thread_id TEXT PRIMARY KEY,
                    storage_bytes BLOB NOT NULL,
                    writes_bytes BLOB NOT NULL,
                    blobs_bytes BLOB NOT NULL
                )
                """
            )

    def reserve_thread(self, thread_id: str) -> bool:
        """Claim a new ID across processes before the first graph write."""
        empty = dumps_checkpoint_blob({})
        with self._connection() as conn:
            return (
                conn.execute(
                    "INSERT INTO langgraph_thread_state VALUES (?, ?, ?, ?) "
                    "ON CONFLICT(thread_id) DO NOTHING",
                    (thread_id, empty, empty, empty),
                ).rowcount
                == 1
            )

    def _load_thread_blobs(
        self,
        thread_id: str,
        storage_blob: bytes,
        writes_blob: bytes,
        blobs_blob: bytes,
    ) -> tuple[Any, Any, Any] | None:
        """Decode one thread. Skip the thread if any blob is unsafe or truncated."""
        try:
            ns_dict = loads_checkpoint_blob(storage_blob)
            thread_writes = loads_checkpoint_blob(writes_blob)
            thread_blobs = loads_checkpoint_blob(blobs_blob)
        except CheckpointSerdeError as exc:
            logger.warning(
                "Skipping checkpoint thread %s: %s",
                thread_id,
                exc,
            )
            return None
        if not isinstance(ns_dict, dict) or not isinstance(thread_writes, dict):
            logger.warning(
                "Skipping checkpoint thread %s: decoded payload is not a mapping.",
                thread_id,
            )
            return None
        if not isinstance(thread_blobs, dict):
            logger.warning(
                "Skipping checkpoint thread %s: decoded blobs payload is not a mapping.",
                thread_id,
            )
            return None
        return ns_dict, thread_writes, thread_blobs

    def _sync_from_disk(self, thread_id: str | None = None) -> None:
        """Hydrate in-memory structures from SQLite on checkpointer initialization."""
        with self._lock:
            with self._connection() as conn:
                if thread_id is not None:
                    rows = conn.execute(
                        "SELECT thread_id, storage_bytes, writes_bytes, blobs_bytes "
                        "FROM langgraph_thread_state WHERE thread_id = ?",
                        (thread_id,),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT thread_id, storage_bytes, writes_bytes, blobs_bytes "
                        "FROM langgraph_thread_state"
                    ).fetchall()

            for tid, s_blob, w_blob, b_blob in rows:
                loaded = self._load_thread_blobs(tid, s_blob, w_blob, b_blob)
                if loaded is None:
                    continue
                ns_dict, thread_writes, thread_blobs = loaded
                self.storage[tid] = defaultdict(dict, ns_dict)
                for k, v in thread_writes.items():
                    self.writes[k] = v
                for k, v in thread_blobs.items():
                    self.blobs[k] = v

    def _flush_thread_to_disk(self, thread_id: str) -> None:
        """Persist a thread's checkpoints, pending writes, and channel blobs to SQLite."""
        with self._lock:
            ns_dict = {ns: dict(cp_map) for ns, cp_map in self.storage.get(thread_id, {}).items()}
            thread_writes = {k: dict(v) for k, v in self.writes.items() if k[0] == thread_id}
            thread_blobs = {k: v for k, v in self.blobs.items() if k[0] == thread_id}

            s_blob = dumps_checkpoint_blob(ns_dict)
            w_blob = dumps_checkpoint_blob(thread_writes)
            b_blob = dumps_checkpoint_blob(thread_blobs)

            with self._connection() as conn:
                conn.execute(
                    """
                    INSERT INTO langgraph_thread_state (thread_id, storage_bytes, writes_bytes, blobs_bytes)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(thread_id) DO UPDATE SET
                        storage_bytes = excluded.storage_bytes,
                        writes_bytes = excluded.writes_bytes,
                        blobs_bytes = excluded.blobs_bytes
                    """,
                    (thread_id, s_blob, w_blob, b_blob),
                )

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        with self._lock:
            return super().get_tuple(config)

    def delete_thread(self, thread_id: str) -> None:
        with self._lock:
            super().delete_thread(thread_id)
            with self._connection() as conn:
                conn.execute(
                    "DELETE FROM langgraph_thread_state WHERE thread_id = ?",
                    (thread_id,),
                )

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        with self._lock:
            updated_config = super().put(config, checkpoint, metadata, new_versions)
            thread_id = str(config["configurable"]["thread_id"])
            self._flush_thread_to_disk(thread_id)
            return updated_config

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        with self._lock:
            super().put_writes(config, writes, task_id, task_path)
            thread_id = str(config["configurable"]["thread_id"])
            self._flush_thread_to_disk(thread_id)
