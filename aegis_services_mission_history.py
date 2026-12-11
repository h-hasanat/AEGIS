"""Durable mission evidence with indexed, independently compressed calculation blocks."""

from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import json
from math import isfinite
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from threading import RLock
from time import perf_counter_ns, sleep
from uuid import uuid4
from zlib import compress, decompress, error as ZlibError

from aegis_navigation_instrumentation import OPERATION, RouteTrace, current_trace

BLOCK_SIZE = 192
BLOCKS_PER_WRITE = 16
MAX_PENDING_WRITES = 32
INSERT_BLOCK = "INSERT INTO block(request,first,size,events) VALUES(?,?,?,?)"
_encode_block = json.JSONEncoder(ensure_ascii=False, separators=(",", ":"), check_circular=False).encode
_encode_json = json.JSONEncoder(ensure_ascii=False, separators=(",", ":")).encode
_encode_portable = json.JSONEncoder(ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode
_DATA_ERRORS = (ValueError, TypeError, OverflowError, RecursionError, ZlibError)
SCHEMA = """
CREATE TABLE IF NOT EXISTS mission (id TEXT PRIMARY KEY, created TEXT, report TEXT, export_path TEXT);
CREATE TABLE IF NOT EXISTS request (
    id INTEGER PRIMARY KEY, robot TEXT, tick INTEGER, objective TEXT, victim TEXT, room TEXT,
    selected TEXT, executed TEXT DEFAULT '[]', result TEXT, steps INTEGER DEFAULT 0, details TEXT);
CREATE INDEX IF NOT EXISTS requests_tick_robot ON request(tick, robot);
CREATE TABLE IF NOT EXISTS block (
    request INTEGER, first INTEGER, size INTEGER, events BLOB, PRIMARY KEY (request, first));
CREATE TABLE IF NOT EXISTS notification (
    id INTEGER PRIMARY KEY, tick INTEGER, level TEXT, message TEXT);
CREATE TABLE IF NOT EXISTS reconstruction (
    id INTEGER PRIMARY KEY, request INTEGER, tick INTEGER, robot TEXT, path TEXT);
CREATE INDEX IF NOT EXISTS reconstruction_request ON reconstruction(request, id);
CREATE TABLE IF NOT EXISTS movement (
    id INTEGER PRIMARY KEY, request INTEGER, tick INTEGER, robot TEXT, evidence TEXT);
CREATE INDEX IF NOT EXISTS movement_request ON movement(request, id);
"""


def encode(value):
    # The internal encoding preserves IEEE infinity. Exports use portable JSON strings.
    return _encode_json(value)


def portable(value):
    def normalize(item):
        if isinstance(item, dict):
            return {str(key): normalize(val) for key, val in item.items()}
        if isinstance(item, (list, tuple)):
            return [normalize(val) for val in item]
        if isinstance(item, float) and not isfinite(item):
            return encode(item)
        return item
    return _encode_portable(normalize(value))


def tuples(value):
    if isinstance(value, dict):
        return {k: tuples(v) for k, v in value.items()}
    if isinstance(value, list):
        return tuple(tuples(item) for item in value)
    return value


def _playback_value(value):
    """Convert arrays in an owned JSON record without copying its scalar fields."""
    if type(value) is list:
        return tuple(_playback_value(item) if type(item) in (list, dict) else item for item in value)
    if type(value) is dict:
        for key, item in value.items():
            if type(item) is list or type(item) is dict:
                value[key] = _playback_value(item)
    return value


def _compress_block(batch):
    return compress(_encode_block(batch).encode("utf-8"), 1)


class MissionArchive:
    def __init__(self, path, *, create=False):
        self.path = Path(path)
        self.id = self.path.stem
        self.error = None
        self._blocks = OrderedDict()
        self._writable = create
        self._queries = OrderedDict()
        self._query_version = None
        self.db = None
        self._last_notices = OrderedDict()
        self._db_lock = RLock()
        self._write_lock = RLock()
        self._writer = None
        self._pending = deque()
        self._staged_blocks = []
        try:
            if create:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.db = sqlite3.connect(self.path, check_same_thread=False)
                self.db.execute("PRAGMA journal_mode=WAL")
                self.db.execute("PRAGMA synchronous=NORMAL")
                self.db.executescript(SCHEMA)
                self.write("INSERT INTO mission VALUES (?,?,NULL,NULL)",
                           (self.id, datetime.now(timezone.utc).isoformat()))
                self.checkpoint()
            else:
                self.db = sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True)
        except (OSError, sqlite3.Error) as error:
            self.fail("Open mission storage", error)

    @classmethod
    def create(cls, directory):
        return cls(Path(directory) / (uuid4().hex + ".sqlite3"), create=True)

    def fail(self, scope, error):
        with self._db_lock:
            if self.error is None:
                self.error = f"{scope}: {error}. Mission evidence may be incomplete."
                self._queries.clear()
                if self._writable:
                    try:
                        self.path.with_suffix(".error.txt").write_text(self.error, encoding="utf-8")
                    except (OSError, ValueError):
                        pass

    def _write(self, sql, args, scope):
        with self._db_lock:
            if self.db is None or not self._writable:
                self.fail(scope, "Archive is closed or read-only")
                return None
            try:
                return self.db.execute(sql, args)
            except (sqlite3.Error, OverflowError, UnicodeError) as error:
                self.fail(scope, error)
                return None

    def write(self, sql, args=(), *, scope="Write mission evidence"):
        if not self.error:
            cursor = self._write(sql, args, scope)
            if cursor is not None:
                return cursor.lastrowid
        return None

    def _json_row(self, sql, columns, value, scope):
        if self.error:
            return
        try:
            data = encode(value)
        except _DATA_ERRORS as error:
            self.fail(scope, error)
            return
        self.write(sql, (*columns, data), scope=scope)

    def select(self, sql, args=()):
        with self._db_lock:
            if self.db is not None:
                try:
                    return self.db.execute(sql, args)
                except sqlite3.Error as error:
                    self.fail("Read mission evidence", error)
        return ()

    def _rows(self, sql, args=()):
        try:
            yield from self.select(sql, args)
        except sqlite3.Error as error:
            self.fail("Read mission evidence", error)

    def _version(self):
        if self.db is None:
            return None
        if self._writable:
            try:
                return self.db.total_changes
            except sqlite3.Error as error:
                self.fail("Read archive version", error)
                return None
        return next(self._rows("PRAGMA data_version"), (None,))[0]

    def _query(self, sql, args=()):
        with self._db_lock:
            version = self._version()
            if version != self._query_version:
                self._queries.clear()
                self._query_version = version
            key = sql, args
            if key not in self._queries:
                rows = tuple(self._rows(sql, args))
                if len(rows) > 256:
                    return rows
                self._queries[key] = rows
                if len(self._queries) > 32:
                    self._queries.popitem(last=False)
            self._queries.move_to_end(key)
            return self._queries[key]

    def _commit(self):
        with self._db_lock:
            if self.db is None:
                return False
            try:
                if self._writable and self.db.in_transaction:
                    self.db.commit()
                return True
            except sqlite3.Error as error:
                self.fail("Commit mission evidence", error)
                return False

    def _finish_write(self):
        future, scope = self._pending.popleft()
        try:
            future.result()
        except Exception as error:
            self.fail(scope, error)

    def _drain_writes(self):
        with self._write_lock:
            self._submit_staged_blocks()
            while self._pending:
                self._finish_write()

    def _queue_block(self, request, first, batch, scope):
        with self._write_lock:
            if self.db is None or not self._writable:
                self.fail(scope, "Archive is closed or read-only")
                return
            self._staged_blocks.append((request, first, batch, scope))
            if len(self._staged_blocks) >= BLOCKS_PER_WRITE:
                self._submit_staged_blocks()

    def _submit_staged_blocks(self):
        if self._staged_blocks:
            blocks, self._staged_blocks = self._staged_blocks, []
            self._submit_write(self._write_block_group, blocks, scope=blocks[0][3])

    def _write_block_group(self, blocks):
        rows = []
        for index, (request, first, batch, scope) in enumerate(blocks, 1):
            try:
                rows.append((request, first, len(batch), _compress_block(batch)))
            except _DATA_ERRORS as error:
                self.fail(scope, error)
            if index % 4 == 0:
                # Give the simulation and native window a turn during long bursts.
                sleep(0)
        if not rows:
            return
        with self._db_lock:
            try:
                self.db.executemany(INSERT_BLOCK, rows)
            except (sqlite3.Error, OverflowError, UnicodeError) as error:
                self.fail(blocks[0][3], error)
                # executemany can stop after inserting an initial prefix. Keep
                # that prefix and retry the other rows without overwriting it.
                for row in rows:
                    self._write(INSERT_BLOCK + " ON CONFLICT(request,first) DO NOTHING", row,
                                f"Recover request {row[0]} block {row[1]}")

    def _queue_write(self, action, *args, scope):
        with self._write_lock:
            if self.db is None or not self._writable:
                self.fail(scope, "Archive is closed or read-only")
                return
            self._submit_staged_blocks()
            self._submit_write(action, *args, scope=scope)

    def _submit_write(self, action, *args, scope):
        while self._pending and self._pending[0][0].done():
            self._finish_write()
        if len(self._pending) >= MAX_PENDING_WRITES:
            # Keep a bounded backlog without dropping events under sustained load.
            self._finish_write()
        if self._writer is None:
            self._writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="aegis-evidence")
        try:
            future = self._writer.submit(action, *args)
        except RuntimeError:
            while self._pending:
                self._finish_write()
            action(*args)
        else:
            self._pending.append((future, scope))

    def checkpoint(self):
        # Commit after the preceding blocks and request metadata. Normal tick
        # checkpoints can return while the writer finishes that work.
        with self._write_lock:
            if self._pending or self._staged_blocks:
                self._queue_write(self._commit, scope="Commit mission evidence")
            else:
                self._commit()

    def close(self):
        with self._write_lock:
            self._drain_writes()
            if self._writer is not None:
                self._writer.shutdown()
                self._writer = None
            with self._db_lock:
                if self.db is not None:
                    self._commit()
                    try:
                        self.db.close()
                    except sqlite3.Error as error:
                        self.fail("Close mission storage", error)
                    self.db = None
                self._queries.clear()
                self._blocks.clear()

    def save_report(self, document, *, state):
        report = {**document, "mission_id": self.id, "record_state": state}
        with self._write_lock:
            if state == "recording" and (self._pending or self._staged_blocks):
                pending = {**report, "evidence_error": self.error, "checkpoint_pending": True}
                self._queue_write(self._save_report, report, scope="Save mission checkpoint")
                return pending
            self._drain_writes()
            return self._save_report(report)

    def _save_report(self, report):
        for _ in range(2):
            report["evidence_error"] = self.error
            try:
                data = encode(report)
            except _DATA_ERRORS as error:
                self.fail("Encode mission report", error)
                report["evidence_error"] = self.error
                previous = self._read_report()
                previous.update(evidence_error=self.error, checkpoint_only=True)
                self._write("UPDATE mission SET report=? WHERE id=?", (encode(previous), self.id),
                            "Mark previous checkpoint incomplete")
                self._commit()
                break
            row = self._write("UPDATE mission SET report=? WHERE id=?", (data, self.id), "Save mission report")
            if row is not None and row.rowcount == 1 and self._commit():
                break
            self.fail("Save mission report", "Mission row was not saved")
        report["evidence_error"] = self.error
        return report

    def _marker(self, suffix):
        try:
            value = self.path.with_suffix(suffix).read_text(encoding="utf-8")
            if not value.strip() or "\0" in value:
                raise ValueError("Empty or invalid marker")
            return value
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as error:
            self.fail(f"Read {suffix} marker", error)
            return None

    def report(self):
        self._drain_writes()
        return self._read_report()

    def _read_report(self):
        row = next(self._rows("SELECT report, export_path FROM mission"), None)
        document = {"mission_id": self.id, "record_state": "unavailable"}
        missing_summary = None
        if row and row[0]:
            try:
                value = json.loads(row[0])
                if not isinstance(value, dict) or not isinstance(value.get("record_state"), str):
                    raise ValueError("Invalid mission summary")
                document = value
            except _DATA_ERRORS as error:
                self.fail("Read mission summary", error)
        else:
            missing_summary = "Mission summary is unavailable"
        if document["record_state"] == "recording" and not self._writable:
            document["record_state"] = "interrupted"
            document["checkpoint_only"] = True
        if not self._writable and self.db is not None and not self.error:
            unfinished = self._query(
                "SELECT id FROM request r WHERE details IS NULL OR steps < 0 OR "
                "(steps + ? - 1)/? != (SELECT count(*) FROM block b WHERE b.request=r.id) LIMIT 1",
                (BLOCK_SIZE, BLOCK_SIZE))
            if unfinished:
                self.fail(f"Check request {unfinished[0][0]}", "Unfinalized request or missing calculation blocks")
        marked = self._marker(".error.txt")
        output = self._marker(".export.txt") or (row[1] if row else None)
        if output:
            try:
                if (Path(output) / ".export-in-progress").exists():
                    output = None
            except (ValueError, TypeError, OSError) as error:
                self.fail("Read export location", error)
                output = None
        document["export_path"] = output
        document["evidence_error"] = self.error or marked or document.get("evidence_error") or missing_summary
        document["evidence_status"] = ("incomplete" if document["evidence_error"] or document.get("checkpoint_only")
                                       else "payloads not verified")
        return document

    def notification(self, tick, message, level="info", *, key=None):
        key = key or (level, message)
        previous = self._last_notices.get(key)
        if previous is not None and tick - previous < 8:
            return
        self._last_notices[key] = tick
        self._last_notices.move_to_end(key)
        if len(self._last_notices) > 256:
            self._last_notices.popitem(last=False)
        self.write("INSERT INTO notification(tick, level, message) VALUES(?,?,?)", (tick, level, message))

    def notices(self, *, offset=0, limit=20):
        return list(self.select("SELECT tick,level,message FROM notification ORDER BY id DESC LIMIT ? OFFSET ?",
                                (limit, offset)))

    def algorithms(self):
        names = {row[0] for row in self._query(
            "SELECT DISTINCT j.value FROM request, "
            "json_each(CASE WHEN json_valid(executed) THEN executed ELSE '[null]' END) j")}
        if None in names:
            self.fail("Read algorithm filters", "Invalid executed algorithm list")
            names.discard(None)
        return names

    def choices(self, field):
        if field not in {"robot", "tick", "objective", "victim", "room", "result"}:
            raise ValueError(field)
        return [row[0] for row in self._query(
            f"SELECT DISTINCT {field} FROM request WHERE {field} IS NOT NULL ORDER BY {field}")]

    def requests(self, *, filters=None, offset=0, limit=15):
        clauses, args = [], []
        for field, value in (filters or {}).items():
            if value is None:
                continue
            if field == "algorithm":
                clauses.append("EXISTS (SELECT 1 FROM json_each(CASE WHEN json_valid(executed) "
                               "THEN executed ELSE '[]' END) WHERE value=?)")
            elif field in {"robot", "tick", "objective", "victim", "room", "result"}:
                clauses.append(f"{field}=?")
            else:
                raise ValueError(field)
            args.append(value)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        return list(self._query(
            "SELECT id,robot,tick,objective,victim,room,selected,executed,result,steps "
            f"FROM request {where} ORDER BY id LIMIT ? OFFSET ?", (*args, limit, offset)
        ))

    def request_count(self):
        rows = self._query("SELECT count(*) FROM request")
        return rows[0][0] if rows else 0

    def _metadata(self, raw, request):
        try:
            data = json.loads(raw)
            if (not isinstance(data, dict) or data.get("request") != request
                    or not all(key in data for key in ("robot", "objective", "request_tick", "selected_algorithm"))
                    or not isinstance(data.get("result"), dict) or not isinstance(data.get("phases"), list)
                    or not all(isinstance(p, dict) and isinstance(p.get("algorithm"), str) for p in data["phases"])
                    or not isinstance(data.get("fallback"), (dict, type(None)))
                    or data.get("fallback") and "reason" not in data["fallback"]
                    or data["result"] and not {"status", "path_length", "path_cost"} <= data["result"].keys()
                    or type(data.get("dropped_steps", 0)) is not int):
                raise ValueError("Invalid request metadata")
            data.setdefault("fallback", None)
            if data.get("evidence_error") or data.get("dropped_steps"):
                self.fail(f"Read request {request}", data.get("evidence_error") or "Recorded events were dropped")
            return data
        except _DATA_ERRORS as error:
            self.fail(f"Read request {request}", error)
            return None

    def trace(self, request_id):
        self._drain_writes()
        row = next(self._rows("SELECT id,details,steps,robot,tick,objective,selected,victim,room "
                              "FROM request WHERE id=?", (request_id,)), None)
        if row is None:
            return None
        request_id, raw, count, robot, tick, purpose, selected, victim, room = row
        data = self._metadata(raw, request_id) if raw else None
        stored, end = next(self._rows("SELECT coalesce(sum(size),0),coalesce(max(first+size),0) "
                                      "FROM block WHERE request=?", (request_id,)), (0, 0))
        if not isinstance(count, int) or count < 0:
            self.fail(f"Read request {request_id}", "Invalid event count")
            count = 0
        if data is None:
            self.fail(f"Read request {request_id}", "Request did not finalize with readable metadata")
            data = dict(request=request_id, robot=robot, request_tick=tick, objective=purpose,
                        selected_algorithm=selected, victim=victim, room=room, phases=[], result={}, fallback=None)
        elif count != stored or end != count:
            self.fail(f"Read request {request_id}", f"Expected {count} events, block rows describe {stored}")
        count = max(end, count)
        data["dropped_steps"] = max(data.get("dropped_steps", 0), count - stored)
        data["persisted_steps"] = stored
        if self.error:
            data["evidence_error"] = self.error
        return StoredTrace(self, _playback_value(data), count)

    def _missing(self, request, index, reason):
        self.fail(f"Read request {request}, event {index}", reason)
        return dict(kind="missing_evidence", phase=None, index=index, reason=reason)

    def _decode_block(self, request, first, size, blob, *, portable_numbers=False):
        try:
            raw = decompress(blob)
            events = json.loads(raw, parse_constant=str) if portable_numbers else json.loads(raw)
            if not isinstance(events, list):
                raise ValueError("Expected an event array")
            if len(events) != size or not 0 < size <= BLOCK_SIZE:
                self.fail(f"Read request {request}, block {first}", "Event count mismatch")
            return events
        except _DATA_ERRORS as error:
            self.fail(f"Read request {request}, block {first}", error)
            return []

    @staticmethod
    def _valid_event(event, index):
        if (not isinstance(event, dict) or not isinstance(event.get("kind"), str) or event.get("index") != index
                or "phase" not in event or event["phase"] is not None and
                (type(event["phase"]) is not int or event["phase"] < 0)):
            return False
        if "operation_item" in event:
            item = event["operation_item"]
            if not isinstance(item, dict) or "node" not in item or not isinstance(event.get("frontier_size"), int):
                return False
            if event["kind"] in ("heap_insert", "heap_remove") and not {"priority", "sequence"} <= item.keys():
                return False
        return True

    def event(self, request, index):
        if type(index) is not int or index < 0:
            return dict(kind="missing_evidence", phase=None, index=index, reason="Invalid playback index")
        self._drain_writes()
        first = index // BLOCK_SIZE * BLOCK_SIZE
        key = request, first
        if key not in self._blocks:
            row = next(self._rows("SELECT size,events FROM block WHERE request=? AND first=?", key), None)
            if row is None:
                limit = next(self._rows("SELECT steps FROM request WHERE id=?", (request,)), (0,))[0]
                if isinstance(limit, int) and index >= limit:
                    return dict(kind="missing_evidence", phase=None, index=index, reason="Index outside request")
                return self._missing(request, index, "Event block unavailable")
            events = self._decode_block(request, first, *row)
            self._blocks[key] = events, set(), row[0]
            if len(self._blocks) > 8:
                self._blocks.popitem(last=False)
        self._blocks.move_to_end(key)
        events, converted, size = self._blocks[key]
        offset = index - first
        if offset not in converted:
            if offset >= len(events) or not self._valid_event(events[offset], index):
                limit = next(self._rows("SELECT steps FROM request WHERE id=?", (request,)), (0,))[0]
                if isinstance(limit, int) and index >= limit:
                    return dict(kind="missing_evidence", phase=None, index=index, reason="Index outside request")
                event = self._missing(request, index, "Event unavailable or invalid")
                if offset < len(events):
                    event["unreadable_range"] = (index, index + 1)
                elif isinstance(size, int) and len(events) < size:
                    event["unreadable_range"] = (first + len(events), first + size)
                return event
            events[offset] = _playback_value(events[offset])
            converted.add(offset)
        return events[offset]

    def _export_rows(self, *, portable_numbers):
        yield "mission", self.report()
        for request, raw, count, robot, tick, objective, selected, victim, room in self._rows(
                "SELECT id,details,steps,robot,tick,objective,selected,victim,room FROM request ORDER BY id"):
            data = self._metadata(raw, request) if raw else None
            if data is None:
                self.fail(f"Export request {request}", "Request did not finalize with readable metadata")
                data = dict(request=request, robot=robot, request_tick=tick, objective=objective,
                            selected_algorithm=selected, victim=victim, room=room, steps=count, evidence_error=self.error)
                if raw:
                    data["unreadable_details"] = raw
            yield "request", data
            expected = 0
            for first, size, blob in self._rows(
                    "SELECT first,size,events FROM block WHERE request=? ORDER BY first", (request,)):
                if type(first) is not int or type(size) is not int or first < 0 or size < 1:
                    yield "calculation", dict(request=request, **self._missing(request, expected,
                                              f"Invalid block coordinates {first!r}, {size!r}"))
                    continue
                if first != expected:
                    yield "calculation", dict(request=request, **self._missing(request, expected,
                                              f"Expected block at {expected}, found {first}"))
                events = self._decode_block(request, first, size, blob, portable_numbers=portable_numbers)
                for offset, event in enumerate(events):
                    index = first + offset
                    if not self._valid_event(event, index):
                        event = self._missing(request, index, "Invalid event")
                    yield "calculation", {"request": request, **event}
                if len(events) < size:
                    yield "calculation", dict(request=request, **self._missing(request, first+len(events),
                                              f"Evidence unavailable through event {first+size-1}"))
                expected = first + size
            if count != expected:
                yield "calculation", dict(request=request, **self._missing(request, expected,
                                          f"Request declares {count} events, block coverage ends at {expected}"))
        for section, field in (("reconstruction", "path"), ("movement", "evidence")):
            for request, tick, robot, raw in self._rows(
                    f"SELECT request,tick,robot,{field} FROM {section} ORDER BY id"):
                entry = dict(request=request, tick=tick, robot=robot)
                try:
                    value = json.loads(raw, parse_constant=str) if portable_numbers else json.loads(raw)
                    if section == "reconstruction" and isinstance(value, list) and value:
                        entry["path"] = value
                    elif section == "movement" and isinstance(value, dict):
                        entry.update(value)
                    else:
                        raise ValueError(f"Invalid {section} record")
                except _DATA_ERRORS as error:
                    self.fail(f"Export {section} for {robot} at tick {tick}", error)
                    entry["evidence_error"] = str(error)
                yield section, entry
        for tick, level, message in self._rows("SELECT tick,level,message FROM notification ORDER BY id"):
            yield "notification", dict(tick=tick, level=level, message=message)

    def iter_export(self):
        yield from self._export_rows(portable_numbers=False)

    def export(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        output = directory / self.id
        if self.db is None:
            raise ValueError("Cannot export a closed or inaccessible mission")
        with TemporaryDirectory(dir=directory) as temporary:
            stage = Path(temporary) / "evidence"
            stage.mkdir()
            document, table = stage / "mission_evidence.json", stage / "mission_evidence.csv"
            issue = None
            prefix = {section: '{"section":' + encode(section) + ',' for section in
                      ("mission", "request", "calculation", "reconstruction", "movement", "notification")}
            with document.open("w", encoding="utf-8") as raw, table.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(("mission_id", "section", "request", "robot", "tick", "evidence_json"))
                raw.write("[\n")
                for ordinal, (section, entry) in enumerate(self._export_rows(portable_numbers=True)):
                    if section == "mission":
                        issue = entry.get("evidence_error")
                    entry.setdefault("mission_id", self.id)
                    try:
                        payload = _encode_portable(entry)
                    except ValueError:
                        payload = portable(entry)
                    if ordinal:
                        raw.write(",\n")
                    raw.write(prefix[section] + payload[1:])
                    writer.writerow((self.id, section, entry.get("request"), entry.get("robot"),
                                     entry.get("tick", entry.get("request_tick")), payload))
                if self.error or issue:
                    diagnostic = portable({"mission_id": self.id, "evidence_error": self.error or issue})
                    raw.write(',\n{"section":"evidence_error",' + diagnostic[1:])
                    writer.writerow((self.id, "evidence_error", None, None, None, diagnostic))
                raw.write("\n]\n")
            if self.error or issue:
                partial = directory / f"{self.id}-incomplete-{uuid4().hex}"
                stage.rename(partial)
                raise ValueError(f"{self.error or issue} Available evidence exported to {partial}")
            if not output.exists():
                stage.rename(output)
            else:
                # A reader must never advertise a half-published JSON/CSV pair.
                marker = output / ".export-in-progress"
                interrupted = marker.exists()
                marker.touch()
                published = []
                previous = []
                try:
                    for file in (document, table):
                        dest = output / file.name
                        if dest.is_file():
                            saved = Path(temporary) / dest.name
                            os.replace(dest, saved)
                            previous.append((saved, dest))
                        os.replace(file, dest)
                        published.append(dest)
                except BaseException:
                    for dest in published:
                        dest.unlink()
                    for saved, dest in previous:
                        os.replace(saved, dest)
                    if not interrupted:
                        marker.unlink()
                    raise
                marker.unlink()
        path = str(output.resolve())
        if self._writable:
            if self._write("UPDATE mission SET export_path=? WHERE id=?", (path, self.id),
                           "Save export location") is None or not self._commit():
                raise ValueError(f"Files exported to {path}. {self.error}")
        else:
            try:
                self.path.with_suffix(".export.txt").write_text(path, encoding="utf-8")
            except OSError as error:
                raise OSError(f"Files exported to {path}. Could not save the export location: {error}") from error
        return output


class PersistentTrace(RouteTrace):
    """Capture an unbounded event stream in fixed-size batches."""

    frontier_limit = None

    def __init__(self, archive, number, robot, selected, purpose, tick, source, target, victim, room,
                 *, background=False):
        super().__init__(number, robot, selected, purpose, tick, source, target, BLOCK_SIZE)
        self.archive = archive
        self.victim = victim
        self.room = room
        self.count = 0
        self._reference = None
        self._route_result = None
        self.interruption = None
        self._background = background

    @property
    def detailed(self):
        return self.archive.error is None

    def _append(self, kind, values):
        index = self.count
        self.count += 1
        if self.archive.error:
            self.dropped_steps += 1
            return
        if self.phase is not None:
            self._counts[kind] += 1
        values["kind"] = kind
        values["phase"] = len(self.phases)-1 if self.phase is not None else None
        values["index"] = index
        self.steps.append(values)
        if self.count % BLOCK_SIZE == 0:
            self._flush(background=self._background)

    def event(self, kind, **values):
        self._append(kind, values)

    def edge(self, source, target, weight, reason, **fields):
        fields.update(source=source, node=target, weight=weight, reason=reason)
        self._append("edge", fields)

    def operation(self, pending, node, depth, insert, *, records, parent=None, **fields):
        size = len(pending)
        if size > self._counts["maximum_frontier"]:
            self._counts["maximum_frontier"] = size
        structure = self.phase["structure"]
        entry = records(pending.last_entry) if structure == "min-heap" else dict(node=node, depth=depth)
        fields.update(node=node, depth=depth, parent=parent, frontier_size=size, operation_item=entry)
        self._append(OPERATION[structure][not insert], fields)

    def note(self, kind, **values):
        if kind in ("reference_route", "route_result"):
            link = (values.get("algorithm"), values.get("path"), values.get("original_request"))
            if kind == "reference_route":
                self._reference = link
            else:
                self._route_result = link
        self._append(kind, values)

    def flush(self):
        self.archive._drain_writes()
        self._flush(background=False)

    def _flush(self, *, background):
        if not self.steps:
            return
        batch, self.steps = self.steps, []
        first = batch[0]["index"]
        scope = f"Write request {self.number} steps {first}-{self.count - 1}"
        if background and first % BLOCK_SIZE == 0:
            self.archive._queue_block(self.number, first, batch, scope)
        elif background:
            self.archive._queue_write(self._persist_background, batch, first, scope, scope=scope)
        else:
            if not self._persist_block(batch, first, scope):
                self.dropped_steps += len(batch)

    def _persist_background(self, batch, first, scope):
        self._persist_block(batch, first, scope)
        # Release the interpreter between batches, even when the writer queue stays full.
        sleep(0)

    def _persist_block(self, batch, first, scope):
        try:
            start = first - first % BLOCK_SIZE
            sql = INSERT_BLOCK
            if start != first:
                # An explicit flush can expose a partial final block before the request ends.
                row = next(self.archive._rows("SELECT size,events FROM block WHERE request=? AND first=?",
                                              (self.number, start)), None)
                if row is None or row[0] != first - start:
                    raise ValueError("Missing prefix of partially flushed block")
                prefix = self.archive._decode_block(self.number, start, *row)
                if len(prefix) != row[0]:
                    raise ValueError("Unreadable prefix of partially flushed block")
                batch = prefix + batch
                sql += " ON CONFLICT(request,first) DO UPDATE SET size=excluded.size,events=excluded.events"
                with self.archive._db_lock:
                    self.archive._blocks.pop((self.number, start), None)
            events = _compress_block(batch)
            return self.archive._write(sql, (self.number, start, len(batch), events), scope) is not None
        except _DATA_ERRORS as error:
            self.archive.fail(scope, error)
            return False

    def save(self):
        self.flush()
        self._finalize()

    def _save_background(self):
        self._flush(background=True)
        self.archive._queue_write(self._finalize, scope=f"Finish request {self.number}")

    def _finalize(self):
        stored = self.count
        if self.archive.error:
            stored = next(self.archive._rows("SELECT coalesce(sum(size),0) FROM block WHERE request=?",
                                             (self.number,)), (0,))[0]
        self.dropped_steps = self.count - stored
        metadata = dict(request=self.number, robot=self.robot, objective=self.purpose, request_tick=self.tick,
                        victim=self.victim, room=self.room, source=self.source, target=self.target,
                        selected_algorithm=self.selected, phases=self.phases, result=self.result,
                        fallback=self.fallback, capture_elapsed_ns=self.elapsed_ns, captured_steps=self.count,
                        persisted_steps=stored, dropped_steps=self.dropped_steps, evidence_error=self.archive.error)
        executed = sorted({phase["algorithm"] for phase in self.phases})
        status = self.result.get("status") or (self.phases[-1].get("reason") if self.phases else "request evaluated")
        if self.interruption:
            status = "request interrupted"
            metadata["capture_error"] = self.interruption
        scope = f"Finish request {self.number}"
        try:
            row = self.archive._write("UPDATE request SET executed=?,result=?,steps=?,details=? WHERE id=?",
                                      (encode(executed), status, self.count, encode(metadata), self.number), scope)
            if row is not None and row.rowcount != 1:
                self.archive.fail(scope, "Request row not found")
        except _DATA_ERRORS as error:
            self.archive.fail(scope, error)


class StoredTrace:
    """An indexed playback view over one persisted request."""

    def __init__(self, archive, data, count):
        self.archive, self.data = archive, data
        self.number = data["request"]
        self.robot = data["robot"]
        self.purpose = data["objective"]
        self.tick = data["request_tick"]
        self.selected = data["selected_algorithm"]
        self.phases = data["phases"]
        self.result = data["result"]
        self.fallback = data["fallback"]
        self.dropped_steps = data.get("dropped_steps", 0)
        self._count = count
        self._unreadable_ranges = set()
        self._commit_version = object()
        self._commit = {}
        size = next(iter(archive.select(
            "SELECT count(*) FROM reconstruction WHERE request=?", (self.number,))), (0,))[0]
        self.playback_count = count + size
        source = data.get("source")
        self.source_floor = source[0] if isinstance(source, tuple) and len(source) == 3 else None

    @property
    def commit(self):
        version = self.archive._version()
        if version != self._commit_version:
            self._commit_version = version
            self._commit = {}
            row = next(self.archive._rows("SELECT tick,evidence FROM movement WHERE request=? "
                                          "ORDER BY id DESC LIMIT 1", (self.number,)), None)
            if row:
                try:
                    movement = json.loads(row[1])
                    if not isinstance(movement, dict) or movement.get("kind") != "committed":
                        raise ValueError("Invalid committed movement")
                    for key in ("required_energy", "usable_before", "usable_after"):
                        if key not in movement:
                            self.archive.fail(f"Read movement for request {self.number}", f"Missing {key}")
                            movement[key] = None
                    self._commit = dict(algorithm=movement.get("algorithm"), last_edge=movement, last_tick=row[0])
                except _DATA_ERRORS as error:
                    self.archive.fail(f"Read movement for request {self.number}", error)
        return self._commit

    def playback_event(self, index):
        if type(index) is not int or not 0 <= index < self.playback_count:
            return dict(kind="missing_evidence", phase=None, index=index, reason="Playback index outside request")
        if index < self._count:
            event = self.archive.event(self.number, index)
            if event["kind"] == "missing_evidence":
                self.data["evidence_error"] = self.archive.error or event["reason"]
                gap = event.get("unreadable_range")
                if gap and gap not in self._unreadable_ranges:
                    self._unreadable_ranges.add(gap)
                    self.dropped_steps = min(self._count, self.dropped_steps + gap[1] - gap[0])
                    self.data["dropped_steps"] = self.dropped_steps
                    self.data["persisted_steps"] = self._count - self.dropped_steps
            if event["phase"] is not None and event["phase"] >= len(self.phases):
                if self.data.get("evidence_error") or self.archive.error:
                    return {**event, "phase": None}
                return self.archive._missing(self.number, index, "Search phase unavailable")
            return event
        row = next(self.archive._rows("SELECT path,tick,robot FROM reconstruction WHERE request=? "
                                      "ORDER BY id LIMIT 1 OFFSET ?", (self.number, index-self._count)), None)
        if row:
            try:
                path = tuples(json.loads(row[0]))
                if not isinstance(path, tuple) or not path:
                    raise ValueError("Reconstructed route is empty or invalid")
                return dict(kind="reconstructed_path", phase=None, index=index, path=path, node=path[-1],
                            reason=f"Path requested by {row[2]} at tick {row[1]} with {len(path)-1} edges")
            except _DATA_ERRORS as error:
                return self.archive._missing(self.number, index, str(error))
        return self.archive._missing(self.number, index, "Reconstructed route unavailable")


class MissionRecorder:
    """Record decisions observed at planner boundaries and commits observed at actual motion."""

    automatic = True
    remaining = True

    def __init__(self, archive):
        self.archive = archive
        self._tracked = {}

    def matches(self, robot, purpose, algorithm):
        return self.archive.error is None

    @contextmanager
    def capture(self, robot, selected, purpose, tick, source, target=None, *, executor=None,
                victim=None, room=None, independent=False):
        active = current_trace.get()
        if (not self.archive.error and active is not None and not independent and active.robot == robot
                and getattr(active, "archive", None) is self.archive):
            yield active
            return
        request = self.archive.write(
            "INSERT INTO request(robot,tick,objective,victim,room,selected) VALUES(?,?,?,?,?,?)",
            (robot, tick, purpose, victim, room, selected), scope=f"Start {robot} route at tick {tick}"
        )
        if request is None:
            token = current_trace.set(None)
            try:
                yield None
            finally:
                current_trace.reset(token)
            return
        trace = PersistentTrace(self.archive, request, robot, selected, purpose, tick, source, target, victim, room,
                                background=True)
        token = current_trace.set(trace)
        try:
            yield trace
        except BaseException as error:
            trace.interruption = type(error).__name__
            trace.note("request_interrupted", reason=trace.interruption)
            raise
        finally:
            current_trace.reset(token)
            trace.elapsed_ns = perf_counter_ns() - trace._started
            trace._save_background()
            if active is not None and getattr(active, "archive", None) is self.archive:
                active.note("related_request", request_id=request, objective=purpose)

    def candidate(self, request, robot, path, tick):
        if request is None or not path:
            return
        self.archive._json_row("INSERT INTO reconstruction(request,tick,robot,path) VALUES(?,?,?,?)",
                               (request, tick, robot.id), path, f"Record reconstruction for request {request}")

    def adopt_tree(self, robot, tree, path):
        self.invalidate(robot.id)
        parents = getattr(tree, "parents", None)
        if (tree.provenance is not None and len(path) > 1 and getattr(tree, "recorder", self) is self
                and (parents is None or all(parents.get(b) == a for a, b in zip(path, path[1:])))):
            self._tracked[robot.id] = (tree.provenance, tuple(path), "BFS", len(path)-1, None)

    def track(self, trace, path, algorithm):
        self.invalidate(trace.robot)
        if len(path) < 2 or getattr(trace, "archive", self.archive) is not self.archive:
            return
        path = tuple(path)
        edges = len(path)-1
        origin = None
        if isinstance(trace, PersistentTrace):
            fallback = trace.fallback and trace.fallback.get("algorithm") == algorithm
            link = trace._reference if fallback and trace._reference else trace._route_result
            if link and link[0] == algorithm and link[1] and tuple(link[1]) == path and link[2] != trace.number:
                origin = link[2]
            if trace.result.get("status") == "bounded recovery candidate":
                # Traffic adopts only the first recovery edge, then may append an older convoy route.
                if tuple(trace.result["path"][:2]) != path[:2]:
                    return
                edges = 1
        self._tracked[trace.robot] = trace.number, path, algorithm, edges, origin

    def invalidate(self, robot):
        self._tracked.pop(robot, None)

    def observing(self, robot):
        return self.archive.error is None

    def held(self, robot, tick, code, detail, **evidence):
        self.archive.notification(tick, f"{robot.id} · {detail}", "warning")
        self._movement(robot, tick, {"kind": "rejected", "code": code, "reason": detail, **evidence})

    def moved(self, robot, target, tick, movement, authoritative):
        tracked = self._tracked.get(robot.id)
        request = None
        origin = None
        if tracked:
            identity, path, algorithm, edges, producer = tracked
            if (tuple(robot.route) == path and movement.get("source", path[0]) == path[0]
                    and target == path[1] and authoritative in (None, algorithm)):
                request = identity
                origin = producer
                authoritative = algorithm
                if edges > 1:
                    self._tracked[robot.id] = identity, path[1:], algorithm, edges-1, producer
            if request is None or edges <= 1:
                self.invalidate(robot.id)
        evidence = {**movement, "kind": "committed", "algorithm": authoritative}
        if origin is not None:
            evidence["original_request"] = origin
        self._movement(robot, tick, evidence, request)

    def _movement(self, robot, tick, evidence, request=None):
        self.archive._json_row("INSERT INTO movement(request,tick,robot,evidence) VALUES(?,?,?,?)",
                               (request, tick, robot.id), evidence, f"Record {robot.id} movement at tick {tick}")

    def log(self, tick, message):
        lower = message.lower()
        if any(word in lower for word in ("cannot", "failed", "incomplete", "unavailable", "insufficient")):
            level = "critical"
        elif any(word in lower for word in ("blocked", "interrupted", "wait", "fallback", "deferred", "lost")):
            level = "warning"
        elif any(word in lower for word in ("delivered", "fully inspected", "complete", "evacuated", "cleared")):
            level = "success"
        else:
            level = "info"
        self.archive.notification(tick, message, level)
