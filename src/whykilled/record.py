"""The on-disk record of one run: where it lives, how it is written and how it is read.

Runs are kept in `<base>/whykilled-runs/<run id>`. A run directory contains

  meta.json         written once at start: command, host, settings
  events.jsonl      spawn, signals, exit, the reading taken after the death; of very many
                    signals, the oldest are dropped
  samples.jsonl     memory samples; old samples are thinned so the file stays small
  output.0.jsonl    a two-file ring with the most recent output of the job
  output.1.jsonl
  py-<pid>.0, .1    stack samples, written by the hook inside each Python process
  fault-<pid>.txt   faulthandler output, if a Python process crashed
  whykilled-hook/   the copy of the hook that the job's Python processes import
  reserve           space for the last entries if the disk is full by then; gone at the end

Everything is written with plain write() calls on append-mode descriptors, so what
was written before a SIGKILL of the writer is still in the file afterwards.

Everything read back is checked: a value of the wrong type is dropped, and text is
cleaned of escape sequences and control characters before it can reach a terminal.
"""

from __future__ import annotations

import codecs
import contextlib
import errno
import json
import math
import os
import re
import shutil
import stat
import time
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

from .probes import pid_space

FORMAT_VERSION = 1
RUNS = "whykilled-runs"  # not `runs`, which TensorBoard and others use for their own folders
RUN_ID = re.compile(r"\d{8}-\d{6}-\d{3}-\d+(?:-\d+)?")
ELSEWHERE = 86400.0  # seconds: an unfinished run of another machine is kept this long
NO_ROOM = (errno.ENOSPC, errno.EDQUOT)  # the disk is full, or the user's share of it


def base_dir(override: str | os.PathLike[str] | None = None) -> Path:
    """Directory that holds all runs: --dir, then WHYKILLED_DIR, then the XDG state dir.

    Always an absolute path, because the job is told about it and may change directory.
    """
    chosen = override or os.environ.get("WHYKILLED_DIR")
    state = os.environ.get("XDG_STATE_HOME")
    try:
        if chosen:
            path = Path(chosen).expanduser()
        elif state:
            path = Path(state).expanduser() / "whykilled"
        else:
            path = Path.home() / ".local" / "state" / "whykilled"
    except RuntimeError:  # no home directory: a user id without an account, and no $HOME
        return fallback_dir()
    return path.absolute()


def fallback_dir() -> Path:
    """Where records go when the usual directory cannot be written, as on a read-only root.

    $TMPDIR, or /tmp. Not tempfile.gettempdir(): that tries other folders when one cannot
    be written, the current directory last, and a record must not land in a project.
    """
    return Path(os.environ.get("TMPDIR") or "/tmp").absolute() / f"whykilled-{os.getuid()}"


def private_dir(path: Path) -> Path:
    """Create `path` for this user alone, or check that it already is. Raise OSError if not."""
    with contextlib.suppress(FileExistsError):
        os.mkdir(path, 0o700)
    st = os.lstat(path)
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o077:
        raise PermissionError(f"{path} is not a directory that only this user can use")
    return path


def new_run_dir(base: Path, now: float | None = None) -> Path:
    now = time.time() if now is None else now
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime(now))
    name = f"{stamp}-{int(now * 1000) % 1000:03d}-{os.getpid()}"
    runs = base / RUNS
    runs.mkdir(parents=True, exist_ok=True)
    path = runs / name
    suffix = 0
    while True:
        try:
            path.mkdir(mode=0o700)
            return path
        except FileExistsError:
            suffix += 1
            path = runs / f"{name}-{suffix}"


def _whykilled_meta(path: Path) -> dict | None:
    """The meta.json of a record that whykilled wrote, or None for any other directory."""
    meta = _read_json(path / "meta.json")
    if meta is None or not isinstance(meta.get("format"), int) or "whykilled" not in meta:
        return None
    return meta


def is_record_dir(path: Path) -> bool:
    """True for a directory with a meta.json that whykilled wrote, whatever its name."""
    try:
        if not path.is_dir():
            return False
    except OSError:
        return False
    return _whykilled_meta(path) is not None


def is_run_dir(path: Path) -> bool:
    """True for a directory that whykilled made: a run id for a name and its own meta.json."""
    if not RUN_ID.fullmatch(path.name):
        return False
    try:
        if path.is_symlink() or not path.is_dir():
            return False
    except OSError:
        return False
    meta = _whykilled_meta(path)
    return meta is not None and meta.get("id") == path.name


def _runs_in(base: Path) -> list[Path]:
    try:
        entries = list((base / RUNS).iterdir())
    except OSError:
        return []
    return [p for p in entries if is_run_dir(p)]


def record_bases(base: Path) -> list[Path]:
    """`base`, and the fallback directory when it exists and belongs to this user."""
    fallback = fallback_dir()
    bases = [] if base == fallback else [base]
    try:
        st = os.lstat(fallback)
    except OSError:
        return bases
    mine = stat.S_ISDIR(st.st_mode) and st.st_uid == os.getuid() and not st.st_mode & 0o077
    if mine and fallback.resolve() not in [path.resolve() for path in bases]:
        bases.append(fallback)
    return bases


def list_runs(base: Path) -> list[Path]:
    """Run directories under `base` and the fallback directory, oldest first.

    Only directories that whykilled made are listed, so a folder that something else keeps
    next to them is never read, and never pruned.
    """
    runs = [p for root in record_bases(base) for p in _runs_in(root)]
    return sorted(runs, key=lambda p: p.name)


def may_read(run: Path) -> bool:
    """False when this user is not allowed to read the record in `run`."""
    try:
        with open(run / "meta.json", "rb"):
            return True
    except OSError as exc:
        return not isinstance(exc, PermissionError)


def locked_runs(base: Path) -> list[Path]:
    """What `list_runs` left out because this user is not allowed to read it, oldest first.

    A run that another user recorded, as with a container that ran as root. The folder of
    all runs stands for itself when it cannot even be listed.
    """
    locked = []
    for root in record_bases(base):
        try:
            entries = [p for p in (root / RUNS).iterdir() if RUN_ID.fullmatch(p.name)]
        except PermissionError:
            locked.append(root / RUNS)
        except OSError:
            continue
        else:
            locked += [p for p in entries if not may_read(p)]
    return sorted(locked, key=lambda p: p.name)


class AmbiguousRun(LookupError):
    """Several runs begin with the letters that were given. The arguments are their ids."""


def find_run(base: Path, ref: str | None) -> Path | None:
    """Resolve a run reference: nothing (latest), a path, a run id or a unique prefix.

    A path must lead to a record that whykilled wrote (see `is_record_dir`). Raises
    AmbiguousRun for a prefix of several ids.
    """
    if ref:
        as_path = Path(ref).expanduser()
        if as_path.is_dir():
            return as_path if is_record_dir(as_path) else None
        matches = [p for p in list_runs(base) if p.name.startswith(ref)]
        whole = [p for p in matches if p.name == ref]
        if len(matches) > 1 and not whole:
            raise AmbiguousRun(*(p.name for p in matches))
        return (whole or matches or [None])[0]
    runs = list_runs(base)
    return runs[-1] if runs else None


def pid_alive(pid: int) -> bool:
    """Is there a live process with this pid? A zombie is not one: in a container without
    an init process, nothing reaps an orphan, and it stays a zombie for good."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        pass  # it exists, and belongs to another user
    try:
        with open(f"/proc/{pid}/stat", "rb") as fh:
            stat = fh.read()
    except OSError:
        return True  # no /proc here, as on macOS
    state = stat.rsplit(b")", 1)[-1].split()[:1]
    return state not in ([b"Z"], [b"X"])


def prune_runs(base: Path, keep: int) -> int:
    """Delete the oldest runs under `base` beyond `keep`. Runs still being written are kept.

    Only directories that whykilled made are counted and deleted (see `is_run_dir`).
    """
    removed = 0
    runs = sorted(_runs_in(base), key=lambda p: p.name)
    for path in runs[: max(0, len(runs) - keep)]:
        if not _in_use(path):
            shutil.rmtree(path, ignore_errors=True)
            removed += 1
    return removed


HERE, BESIDE, AWAY = "here", "another container", "another machine"


def place_of(meta: dict) -> str:
    """Where a run is or was, seen from here.

    HERE: the process ids in its record mean something. BESIDE: on this machine, in another
    pid namespace. AWAY: on another machine, or on this one before it was restarted.
    """
    here = pid_space()
    key = "host" if here["boot_id"] is None else "boot_id"  # a host name can change
    if meta.get(key) != here[key]:
        return AWAY
    since = meta.get("pid_ns_start")
    same = since is None or here["pid_ns_start"] in (None, since)
    return HERE if same and meta.get("pid_ns") == here["pid_ns"] else BESIDE


def _in_use(path: Path) -> bool:
    """May a whykilled still be writing to this run?

    A folder can be shared by several machines or containers. From here, only a process in
    the same place can be looked up. An unfinished run from elsewhere counts as in use
    until nothing has been written to it for a day.
    """
    if _ended(path):
        return False
    meta = _read_json(path / "meta.json") or {}
    pid = meta.get("supervisor_pid")
    if isinstance(pid, int) and place_of(meta) == HERE:
        return pid_alive(pid)
    try:
        newest = max(os.stat(entry).st_mtime for entry in os.scandir(path))
    except (OSError, ValueError):
        return False
    return time.time() - newest < ELSEWHERE


def _ended(path: Path) -> bool:
    """Has the run written its end entry? False when that cannot be read: keep the run."""
    try:
        return any(ev.get("k") == "end" for ev in _read_jsonl(path / "events.jsonl"))
    except OSError:
        return False


def _read_bytes(path: Path, limit: int = -1) -> bytes | None:
    """A file's bytes, or None when it does not exist. Any other error is raised: a file
    that is there but cannot be read must not pass for an empty one."""
    try:
        with open(path, "rb") as fh:
            return fh.read(limit)
    except (FileNotFoundError, NotADirectoryError):
        return None


def _load_meta(path: Path) -> dict | None:
    data = _read_bytes(path)
    if data is None:
        return None
    try:
        meta = json.loads(data)
    except (ValueError, RecursionError):
        return None
    return meta if isinstance(meta, dict) else None


def _read_json(path: Path) -> dict | None:
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError, RecursionError):
        return None
    return data if isinstance(data, dict) else None


def _dumps(obj: object) -> bytes:
    return (json.dumps(obj, separators=(",", ":")) + "\n").encode("ascii")


class _Appender:
    """A file of one JSON object per line, each written with a single write() call.

    A row that the disk has no room for is kept, and written once there is room again. Of
    many such rows the oldest are dropped.
    """

    LATE = 16 << 10  # bytes of such rows to keep

    def __init__(self, path: Path) -> None:
        self.fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        self.size = 0
        self.cut = False  # the last line in the file lacks its end
        self.rows: deque[bytes] = deque()

    def write(self, *rows: bytes) -> None:
        self.rows.extend(rows)
        self.flush()

    def flush(self) -> None:
        """Write the rows that are not in the file yet."""
        try:
            while self.rows:
                data = b"\n" + self.rows[0] if self.cut else self.rows[0]
                done = os.write(self.fd, data)
                self.size += done
                self.cut = done < len(data)
                if done >= len(data) - 1:
                    self.rows.popleft()  # all of it is there, but perhaps the end of its line
                if self.cut:
                    raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
        finally:
            if self.rows:
                late = sum(map(len, self.rows))
                while late > self.LATE and len(self.rows) > 1:
                    late -= len(self.rows.popleft())

    def restart(self, head: bytes) -> None:
        """Make the file empty but for this row."""
        os.ftruncate(self.fd, 0)
        self.size, self.cut = 0, False
        self.rows.clear()
        self.write(head)

    def close(self) -> None:
        if self.fd >= 0:
            with contextlib.suppress(OSError):
                os.close(self.fd)
            self.fd = -1


def _rewrite(path: Path, rows: Iterable[bytes]) -> _Appender:
    """Replace a log in one step, and open it again for appending."""
    tmp = path.with_suffix(".tmp")
    try:
        with open(tmp, "wb") as fh:
            fh.writelines(rows)
        os.replace(tmp, path)
    except OSError:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise
    return _Appender(path)


class EventLog:
    """Append-only events, with a bound on the two kinds that can come without end: those
    about signals, and lines of the kernel log.

    When there are more than `max_rows` rows of one kind, the older half of those is dropped
    and the file is rewritten. Signals are numbered, so a reader sees how many came before
    the first one that is left.
    """

    KINDS: ClassVar[dict[str, int]] = {"signal": 1, "counted": 1, "passed": 1, "kmsg": 2}

    def __init__(self, path: Path, max_rows: int = 1000) -> None:
        self.path = path
        self.max_rows = max(8, max_rows)
        self.rows: list[tuple[int, bytes]] = []
        self.count = {0: 0, 1: 0, 2: 0}
        self.out = _Appender(path)

    def append(self, event: dict) -> None:
        kind = self.KINDS.get(event["k"], 0)
        data = _dumps(event)
        self.rows.append((kind, data))
        self.count[kind] += 1
        try:
            self.out.write(data)
        finally:
            if kind and self.count[kind] > self.max_rows:
                self._compact(kind)

    def _compact(self, kind: int) -> None:
        # "signal" comes first, so no signal is left without what became of it.
        drop = self.count[kind] // 2
        self.count[kind] -= drop
        kept = []
        for row in self.rows:
            if row[0] == kind and drop:
                drop -= 1
            else:
                kept.append(row)
        self.rows = kept
        out = _rewrite(self.path, (data for _, data in kept))
        self.out.close()
        self.out = out

    def close(self) -> None:
        self.out.close()


class SampleLog:
    """Append-only samples with a size bound.

    When more than `max_rows` samples exist, every second sample of the older half is
    dropped and the file is rewritten. The newest half always stays at full
    resolution, the history back to the first sample stays at a coarser one.
    """

    def __init__(self, path: Path, max_rows: int = 2400) -> None:
        self.path = path
        self.max_rows = max(8, max_rows)
        self.rows: list[bytes] = []
        self.out = _Appender(path)

    def append(self, sample: dict) -> None:
        data = _dumps(sample)
        self.rows.append(data)
        try:
            self.out.write(data)
        finally:
            if len(self.rows) > self.max_rows:
                self._compact()

    def _compact(self) -> None:
        half = len(self.rows) // 2
        self.rows = self.rows[:half][::2] + self.rows[half:]
        out = _rewrite(self.path, self.rows)
        self.out.close()
        self.out = out

    def close(self) -> None:
        self.out.close()


class OutputRing:
    """The most recent output of the job, in two files that are overwritten in turn.

    Both stay open. A file that is opened anew and cut to nothing each time costs far more,
    because ext4 then writes it to the disk when it is closed.
    """

    PIECE = 8192  # characters of output per stored line

    def __init__(self, run_dir: Path, seg_bytes: int = 65536) -> None:
        self.seg_bytes = seg_bytes
        self.seq = 0
        self.files: list[_Appender] = []
        try:
            for idx in (0, 1):
                self.files.append(_Appender(run_dir / f"output.{idx}.jsonl"))
            self._next()
        except OSError:
            self.close()
            raise

    def _next(self) -> None:
        """Go on in the other file, once it has its first row."""
        file = self.files[self.seq & 1]
        file.restart(_dumps({"seq": self.seq}))
        self.out = file
        self.seq += 1

    def write(self, stream: str, text: str, t: float) -> None:
        # A large read is stored in pieces, so that a segment ends close to its size limit
        # however far behind the supervisor was when it read.
        failure = None
        for start in range(0, len(text), self.PIECE):
            row = {"t": round(t, 3), "s": stream, "d": text[start : start + self.PIECE]}
            try:
                self.out.write(_dumps(row))
                if self.out.size > self.seg_bytes:
                    self._next()
            except OSError as exc:
                failure = exc  # the file has kept the row for later
        if failure is not None:
            raise failure

    def close(self) -> None:
        for file in self.files:
            file.close()


class RunWriter:
    """Everything the supervisor writes. A failed write is counted and never raised."""

    RESERVE = 4 * _Appender.LATE  # bytes: what the three logs may have kept, and the last entries
    URGENT = 8 << 10  # bytes of it that an event which cannot wait may take, half of it in all

    def __init__(self, path: Path, max_samples: int = 2400, output_bytes: int = 65536) -> None:
        self.path = path
        self.failed = 0
        self.full: list[float] = []  # when the disk had no room for samples last: from, to
        self.is_full = False  # and whether it was so at the latest one
        self.events = EventLog(path / "events.jsonl")
        self.samples = SampleLog(path / "samples.jsonl", max_samples)
        self.output = OutputRing(path, output_bytes)
        self._decoders: dict[str, codecs.IncrementalDecoder] = {}
        self.reserve = path / "reserve"
        with contextlib.suppress(OSError):
            # Random, because a file system that compresses would store zeros in no space.
            self.reserve.write_bytes(os.urandom(self.RESERVE))

    def insist(self) -> None:
        """What became an event just now must not wait for room: a kill may be next. The
        rest of the reserve stays for the end."""
        if not self.events.out.rows:
            return
        with contextlib.suppress(OSError):
            size = self.reserve.stat().st_size
            if size > self.RESERVE // 2:
                os.truncate(self.reserve, size - self.URGENT)
        try:
            self.events.out.flush()
        except OSError:
            self.failed += 1

    def use_reserve(self) -> None:
        """Make room for the last entries. When a job ends because the disk is full, its
        error and the reading after its end are what the record is for."""
        with contextlib.suppress(OSError):
            self.reserve.unlink()
        for out in (self.events.out, self.output.out, self.samples.out):
            try:
                out.flush()
            except OSError:
                self.failed += 1

    def write_meta(self, meta: dict, strict: bool = False) -> None:
        """Write meta.json in one step. With `strict`, a failure is raised, not counted."""
        try:
            tmp = self.path / "meta.json.tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(meta, fh, indent=1)
                fh.write("\n")
            os.replace(tmp, self.path / "meta.json")
        except OSError:
            if strict:
                raise
            self.failed += 1

    def event(self, kind: str, t: float | None = None, **fields: object) -> None:
        row = {"t": round(time.time() if t is None else t, 3), "k": kind}
        row.update(fields)
        try:
            self.events.append(row)
        except (OSError, ValueError, TypeError):
            self.failed += 1

    def sample(self, sample: dict) -> None:
        try:
            self.samples.append(sample)
            self.is_full = False
        except (OSError, ValueError, TypeError) as exc:
            self.failed += 1
            if isinstance(exc, OSError) and exc.errno in NO_ROOM:
                self.full = [self.full[0] if self.is_full else sample["t"], sample["t"]]
                self.is_full = True

    def out(self, stream: str, data: bytes, t: float) -> None:
        decoder = self._decoders.get(stream)
        if decoder is None:
            decoder = self._decoders[stream] = codecs.getincrementaldecoder("utf-8")("replace")
        text = decoder.decode(data)
        if not text:
            return
        try:
            self.output.write(stream, text, t)
        except OSError:
            self.failed += 1

    def close(self) -> None:
        self.events.close()
        self.samples.close()
        self.output.close()


# ----------------------------------------------------------------------------- reading


@dataclass
class Frame:
    file: str
    line: int
    func: str


@dataclass
class StackSample:
    t: float
    threads: dict[int, list[Frame]]  # innermost frame first, main thread first
    cut: frozenset[int] = frozenset()  # threads whose outer frames were cut off
    lag: float = 0.0  # seconds this sample was taken later than it was due


@dataclass
class PyRecord:
    pid: int
    ppid: int | None = None
    argv: list[str] = field(default_factory=list)
    exe: str | None = None
    py: str | None = None
    started: float | None = None
    start: int | None = None  # the same as probes.process_start() gives, on Linux
    interval: float | None = None
    forked_from: int | None = None
    samples: list[StackSample] = field(default_factory=list)
    names: dict[int, str] = field(default_factory=dict)
    exit_t: float | None = None
    blind: tuple[float, str] | None = None  # since when the hook took no stacks, and why
    cut: bool = False  # the disk had no room for what came after the end of its files
    # A write found no room between the whole lines with these times. The first is None
    # when no line with a time came before.
    no_room: list[tuple[float | None, float]] = field(default_factory=list)

    @property
    def last(self) -> StackSample | None:
        """The last sample that shows a stack. One taken while no thread runs Python code,
        as before the first line of the program, shows none."""
        return next((sample for sample in reversed(self.samples) if sample.threads), None)


@dataclass
class OutLine:
    t: float
    stream: str
    text: str


@dataclass
class Record:
    path: Path
    meta: dict = field(default_factory=dict)
    events: list[dict] = field(default_factory=list)
    samples: list[dict] = field(default_factory=list)
    output: dict[str, list[OutLine]] = field(default_factory=dict)
    py: dict[int, PyRecord] = field(default_factory=dict)
    faults: dict[int, str] = field(default_factory=dict)
    watched: set[int] = field(default_factory=set)  # where faulthandler was to write into those
    cut: bool = False  # the disk had no room for whykilled's last entries

    def first(self, kind: str) -> dict | None:
        for ev in self.events:
            if ev.get("k") == kind:
                return ev
        return None

    def all(self, kind: str) -> list[dict]:
        return [ev for ev in self.events if ev.get("k") == kind]

    @property
    def started(self) -> float | None:
        t = self.meta.get("started")
        if isinstance(t, (int, float)):
            return float(t)
        return self.events[0]["t"] if self.events else None

    @property
    def child_pid(self) -> int | None:
        ev = self.first("spawn")
        return ev.get("pid") if ev else None

    @property
    def exit(self) -> dict | None:
        return self.first("exit")

    @property
    def final(self) -> dict | None:
        return self.first("final")

    @property
    def full(self) -> tuple[float, float] | None:
        """From when to when the disk had no room for the record, the last time that it was
        full during the run."""
        since, until = (self.final or {}).get("full") or (None, None)
        return None if since is None or until is None else (since, until)

    def last_activity(self) -> float | None:
        """Latest timestamp found anywhere in the record."""
        times = [ev["t"] for ev in self.events[-1:] if "t" in ev]
        times += [s["t"] for s in self.samples[-1:] if "t" in s]
        for lines in self.output.values():
            times += [line.t for line in lines[-1:]]
        for rec in self.py.values():
            if rec.samples:
                times.append(rec.samples[-1].t)
            if rec.exit_t is not None:
                times.append(rec.exit_t)
        return max(times) if times else None

    def supervisor_last(self) -> float | None:
        """Latest time at which whykilled itself wrote: an event, a sample or copied output."""
        times = [ev["t"] for ev in self.events[-1:]]
        times += [s["t"] for s in self.samples[-1:]]
        for lines in self.output.values():
            times += [line.t for line in lines[-1:] if line.t]
        return max(times) if times else None

    def python_last(self) -> tuple[float, int, bool] | None:
        """Latest stack sample or exit mark of a Python process of the job: (time, pid, and
        whether it is the exit mark)."""
        best: tuple[float, int, bool] | None = None
        for pid, rec in self.py.items():
            last = rec.samples[-1].t if rec.samples else None
            for t, exited in ((last, False), (rec.exit_t, True)):
                if t is not None and (best is None or t > best[0]):
                    best = (t, pid, exited)
        return best


def _cut_short(data: bytes | None) -> bool:
    """Does this file end in the midst of a line? A full disk does that. A kill during a
    write hardly ever does."""
    return bool(data) and not data.endswith(b"\n")


def _read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    data = _read_bytes(path)
    if data is None:
        return rows
    for raw in data.split(b"\n"):
        if not raw:
            continue
        try:
            row = json.loads(raw)
        except (ValueError, RecursionError):
            continue  # a line that was cut short by a kill, or one that is not ours
        if isinstance(row, dict):
            rows.append(row)
    return rows


# ------------------------------------------------------------------- checking what was read

_ANSI = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)?|[@-Z\\-_])")
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")
_SPACING = re.compile(r"[\t\n\r]")
_EVERY_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")


def clean_line(text: str) -> str:
    """What a terminal would have left on screen for this line, without escape codes."""
    text = _ANSI.sub("", text.rstrip("\r"))
    if "\r" in text:
        parts = [p for p in text.split("\r") if p.strip()]
        text = parts[-1] if parts else ""
    return _CONTROL.sub("", text)


def clean_text(text: str) -> str:
    """A name or a path from the record as one line that is safe to print."""
    return _EVERY_CONTROL.sub("", _SPACING.sub(" ", _ANSI.sub("", text)))


def _number(value: object) -> float | int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value if math.isfinite(value) else None


def _int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _time(value: object) -> float | None:
    """A wall-clock time: a number of seconds between 1970 and the year 5000."""
    number = _number(value)
    return float(number) if number is not None and 0 <= number < 1e11 else None


def _text(value: object) -> str | None:
    return clean_text(value) if isinstance(value, str) else None


def _numbers(value: object, strings: tuple[str, ...] = ("dir", "path", "source")) -> dict | None:
    """A reading such as a cgroup's or the host's: numbers only, and its event counters."""
    if not isinstance(value, dict):
        return None
    out: dict = {}
    for key, item in value.items():
        if not isinstance(key, str):
            continue
        if key == "ev":
            counters = _numbers(item, ())
            if counters is not None:
                out[key] = counters
        elif key in strings:
            if isinstance(item, str):
                out[key] = clean_text(item)
        elif item is None or _number(item) is not None:
            out[key] = item
    return out


def _rows(value: object) -> list[list] | None:
    """A small table such as the largest processes or the GPUs: rows of numbers and names."""
    if not isinstance(value, list):
        return None
    rows = []
    for row in value:
        if isinstance(row, list):
            rows.append([clean_text(c) if isinstance(c, str) else _number(c) for c in row])
    return rows


def _static(value: object) -> dict | None:
    out = _numbers(value)
    if out is None:
        return None
    parents = value.get("parents") if isinstance(value, dict) else None
    if isinstance(parents, list):
        out["parents"] = [p for p in (_numbers(row) for row in parents) if p is not None]
    return out


def _counts(value: object) -> list[int | None] | None:
    """Counts in the order of the parent cgroups. None stands for one that was not read."""
    return [_int(item) for item in value] if isinstance(value, list) else None


# What a sample, the baseline and the reading after the end have in common.
_READINGS = {
    "cg": _numbers,
    "host": _numbers,
    "above": _counts,
    "mono": _number,
    "drift": _number,
    "slept": _number,
}
_EVENT_FIELDS = {
    "pid": _int,
    "start": _int,
    "pgid": _int,
    "signal": _int,
    "code": _int,
    "sig": _int,
    "n": _int,
    "bytes": _int,
    "cpu": _number,
    "cpu_all": _number,
    "left": _number,
    "cpu_limit": _int,
    "as_limit": _int,
    "stack_limit": _int,
    "core": lambda v: v if isinstance(v, bool) else None,
    "within": lambda v: v if isinstance(v, bool) else None,
    "tty": lambda v: v if isinstance(v, bool) else None,
    "running": lambda v: v if isinstance(v, bool) else None,
    "crashed": lambda v: v if _ints(v) else None,
    "full": lambda v: [float(t) for t in v] if _times(v) and len(v) == 2 else None,
    "name": _text,
    "scope": _text,
    "to": _text,
    "stream": _text,
    "text": _text,
    "line": _text,
    "error": _text,
    "apart": _text,
    "kills": _counts,
    "static": _static,
    **_READINGS,
}


def _ints(value: object) -> bool:
    return isinstance(value, list) and all(_int(item) is not None for item in value)


def _times(value: object) -> bool:
    return isinstance(value, list) and all(_time(item) is not None for item in value)


def _event(row: dict) -> dict | None:
    t, kind = _time(row.get("t")), row.get("k")
    if t is None or not isinstance(kind, str):
        return None
    out: dict = {"t": t, "k": clean_text(kind)}
    for key, check in _EVENT_FIELDS.items():
        if key in row:
            value = None if row[key] is None else check(row[key])
            if value is not None or row[key] is None:
                out[key] = value  # an explicit null stays, a value of the wrong type goes
    return out


def _sample(row: dict) -> dict | None:
    t = _time(row.get("t"))
    if t is None:
        return None
    out: dict = {"t": t}
    for key in ("mem", "rss", "n", "child"):
        value = _int(row.get(key))
        if value is not None:
            out[key] = value
    for key, check in {**_READINGS, "top": _rows, "gpu": _rows, "apart": _text}.items():
        value = check(row.get(key))
        if value is not None:
            out[key] = value
    took = _number(row.get("took"))
    if took is not None and took >= 0:
        out["took"] = took
    for key in ("dying", "within", "more"):
        if isinstance(row.get(key), bool):
            out[key] = row[key]
    shm = row.get("shm")
    if isinstance(shm, list) and len(shm) == 2 and _ints(shm):
        out["shm"] = shm
    return out


_META_TEXTS = (
    *("id", "cwd", "host", "platform", "kernel", "machine", "libc", "python", "whykilled"),
    *("boot_id", "pid_ns", "mem_kind", "kernel_log", "gpu_tool", "job_group", "no_hook"),
)


def _meta(raw: dict | None) -> dict:
    if not raw:
        return {}
    out: dict = {}
    argv = raw.get("argv")
    if isinstance(argv, list):
        out["argv"] = [a for a in argv if isinstance(a, str)]  # shown through fmt_command
    for key in _META_TEXTS:
        if isinstance(raw.get(key), str):
            out[key] = clean_text(raw[key])
    for key in ("format", "supervisor_pid", "supervisor_start", "pid_ns_start"):
        if _int(raw.get(key)) is not None:
            out[key] = raw[key]
    started = _time(raw.get("started"))
    if started is not None:
        out["started"] = started
    for key in ("interval", "stack_interval"):
        number = _number(raw.get(key))
        if number is not None and number >= 0:
            out[key] = number
    for key in ("pid1", "line_buffer", "faulthandler", "pdeathsig", "guarded", "no_gpu"):
        if isinstance(raw.get(key), bool):
            out[key] = raw[key]
    capture = raw.get("capture")
    if isinstance(capture, dict):
        out["capture"] = {
            clean_text(k): clean_text(v)
            for k, v in capture.items()
            if isinstance(k, str) and isinstance(v, str)
        }
    cgroup = raw.get("cgroup")
    if isinstance(cgroup, dict):
        cg = _numbers(cgroup) or {}
        for key in ("own", "whole"):
            if isinstance(cgroup.get(key), bool):
                cg[key] = cgroup[key]
        out["cgroup"] = cg
    return out


# ----------------------------------------------------------------------------- reading


def _read_output(run_dir: Path) -> dict[str, list[OutLine]]:
    segments = []
    for idx in (0, 1):
        rows = _read_jsonl(run_dir / f"output.{idx}.jsonl")
        if rows and _int(rows[0].get("seq")) is not None:
            segments.append((rows[0]["seq"], rows[1:]))
    segments.sort(key=lambda item: item[0])
    rotated = bool(segments) and segments[0][0] > 0
    buffers: dict[str, str] = {}
    stamps: dict[str, float] = {}
    lines: dict[str, list[OutLine]] = {}
    skipped: set[str] = set()
    for _seq, rows in segments:
        for row in rows:
            stream, text, t = row.get("s"), row.get("d"), _time(row.get("t"))
            if stream not in ("o", "e", "t") or not isinstance(text, str):
                continue
            t = 0.0 if t is None else t
            buf = buffers.get(stream, "") + text
            while "\n" in buf:
                line, buf = buf.split("\n", 1)
                if rotated and stream not in skipped:
                    skipped.add(stream)  # its beginning was in a file that was overwritten
                    continue
                lines.setdefault(stream, []).append(OutLine(t, stream, clean_line(line)))
            buffers[stream] = buf
            stamps[stream] = t
    for stream, buf in buffers.items():
        rest = clean_line(buf)  # an unfinished last line: a prompt, or output cut by the kill
        if rest:
            lines.setdefault(stream, []).append(OutLine(stamps.get(stream, 0.0), stream, rest))
    return lines


def _finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(text)
    return value


def _parse_py_segment(data: bytes) -> tuple[dict, PyRecord, float | None] | None:
    """The header of one file of the ring, what the file holds, and the time on its last
    whole line that has one."""
    lines = data.decode("ascii", "replace").split("\n")
    lines.pop()  # empty after a complete last line, a torn line otherwise
    header: dict | None = None
    codes: dict[str, tuple[str, str]] = {}
    part = PyRecord(0)
    last: StackSample | None = None
    lag = 0.0
    seen: float | None = None  # the time on the last whole line that has one
    failed = False  # a write after that line found no room
    after: float | None = None
    for line in lines:
        tag, rest = line[:2], line[2:]
        if "\0" in line:  # a full disk cut it short, and all that the same write had to say
            lag = 0.0
            if not failed:
                failed, after = True, seen
            continue
        t: float | None = None
        try:
            if tag == "L ":
                lag = max(0.0, _finite_float(rest))
            elif tag == "S ":
                stamp, _, body = rest.partition(" ")
                threads: dict[int, list[Frame]] = {}
                cut: set[int] = set()
                for item in body.split(" "):
                    if not item:
                        continue
                    tid_text, _, segs = item.partition("=")
                    tid = int(tid_text)
                    frames: list[Frame] = []
                    for seg in segs.split(","):
                        if seg == "+":
                            cut.add(tid)
                            continue
                        if not seg:
                            continue
                        cid, _, lineno = seg.partition(":")
                        file, func = codes.get(cid, ("?", "?"))
                        frames.append(Frame(file, int(lineno), func))
                    threads[tid] = frames
                last = StackSample(_finite_float(stamp), threads, frozenset(cut), lag)
                part.samples.append(last)
                part.blind = None
                lag = 0.0
                t = last.t
            elif tag == "= ":
                t = _finite_float(rest)
                if last is not None:
                    last = StackSample(t, last.threads, last.cut, lag)
                    part.samples.append(last)
                    part.blind = None
                lag = 0.0
            elif tag == "N ":
                stamp, _, reason = rest.partition(" ")
                t = _finite_float(stamp)
                part.blind = (t, clean_text(reason))
            elif tag == "C ":
                cid, file, func, _first = json.loads(rest)
                if isinstance(file, str) and isinstance(func, str):
                    codes[str(cid)] = (clean_text(file), clean_text(func))
            elif tag == "T ":
                tid, name = json.loads(rest)
                if isinstance(name, str):
                    part.names[int(tid)] = clean_text(name)
            elif tag == "H ":
                parsed = json.loads(rest)
                if isinstance(parsed, dict):
                    header = parsed
                    t = _time(parsed.get("t"))
            elif tag == "X ":
                part.exit_t = t = _finite_float(rest)
        except (ValueError, TypeError, RecursionError):
            continue
        if t is not None:
            if failed:
                part.no_room.append((after, t))
                failed = False
            seen = t
    return None if header is None else (header, part, seen)


def _read_py(run_dir: Path) -> dict[int, PyRecord]:
    records: dict[int, PyRecord] = {}
    pids: set[int] = set()
    try:
        names = os.listdir(run_dir)
    except FileNotFoundError:
        return records
    for name in names:
        match = re.fullmatch(r"py-(\d+)\.[01]", name)
        if match:
            pids.add(int(match.group(1)))
    for pid in sorted(pids):
        files = [_read_bytes(run_dir / f"py-{pid}.{idx}") for idx in (0, 1)]
        cut = any(map(_cut_short, files))
        parts: list[tuple[float, int, dict, PyRecord, float | None]] = []
        for idx, data in enumerate(files):
            found = _parse_py_segment(data or b"")
            if found is not None:
                born, seq = _time(found[0].get("born")), _int(found[0].get("seq"))
                parts.append((born or 0.0, idx if seq is None else seq, *found))
        if not parts:  # not one whole header: the hook had no room for it, or no time
            begun = [data for data in files if data and data.startswith((b"H {", b"\0\nH {"))]
            torn = any(_cut_short(data) or b"\0" in data for data in begun)
            if torn or (not any(files) and files != [None, None]):
                records[pid] = PyRecord(pid, cut=torn)
            continue
        # A program that restarts itself with os.execv() keeps its pid and begins a new ring.
        # What is left of the old one says nothing about the program that ran last.
        parts.sort(key=lambda item: item[:2])
        parts = [part for part in parts if part[0] == parts[-1][0]]
        newest = parts[-1][2]
        argv = newest.get("argv")
        # A segment can begin long after the process: on a full disk, with its exit.
        times = [_time(p[2].get(key)) for p in parts for key in ("t", "born")]
        starts = [t for t in times if t is not None]
        interval = _number(newest.get("interval"))
        rec = PyRecord(
            pid=pid,
            ppid=_int(newest.get("ppid")),
            argv=[a for a in argv if isinstance(a, str)] if isinstance(argv, list) else [],
            exe=_text(newest.get("exe")),
            py=_text(newest.get("py")),
            started=min(starts) if starts else None,
            start=_int(newest.get("start")),
            interval=interval if interval is not None and interval > 0 else None,
            forked_from=_int(newest.get("forked_from")),
            cut=cut,
        )
        before: tuple[int, float | None] | None = None
        for _born, seq, _header, part, seen in parts:
            if part.no_room and part.no_room[0][0] is None and before and before[0] == seq - 1:
                # The start of this segment found no room: the mark is in front of it. That
                # write came after the last line of the segment before.
                part.no_room[0] = (before[1], part.no_room[0][1])
            before = (seq, seen)
            rec.samples.extend(part.samples)
            rec.names.update(part.names)
            rec.no_room.extend(part.no_room)
            if part.exit_t is not None:
                rec.exit_t = part.exit_t
            if part.samples or part.blind is not None:
                rec.blind = part.blind
        records[pid] = rec
    return records


def _read_faults(run_dir: Path) -> dict[int, str]:
    """What faulthandler wrote in each process where it was to write into the record."""
    faults: dict[int, str] = {}
    try:
        names = os.listdir(run_dir)
    except FileNotFoundError:
        return faults
    for name in names:
        match = re.fullmatch(r"fault-(\d+)\.txt", name)
        if not match:
            continue
        data = _read_bytes(run_dir / name, 64 * 1024)
        if data is None:
            continue
        text = data.decode("utf-8", "replace")
        text = "\n".join(clean_text(line) for line in text.splitlines()).strip()
        faults[int(match.group(1))] = text
    return faults


def load_record(path: Path) -> Record:
    path = Path(path)
    events = [ev for ev in map(_event, _read_jsonl(path / "events.jsonl")) if ev is not None]
    samples = [s for s in map(_sample, _read_jsonl(path / "samples.jsonl")) if s is not None]
    watched = _read_faults(path)
    faults = {pid: text for pid, text in watched.items() if text}
    crashed = [ev["crashed"] for ev in events if ev["k"] == "end" and ev.get("crashed") is not None]
    if crashed:  # a process that outlived the run can crash later, which is not part of it
        faults = {pid: text for pid, text in faults.items() if pid in crashed[-1]}
    return Record(
        path=path,
        meta=_meta(_load_meta(path / "meta.json")),
        events=events,
        samples=samples,
        output=_read_output(path),
        py=_read_py(path),
        faults=faults,
        watched=set(watched),
        cut=any(_cut_short(_read_bytes(path / f"{name}.jsonl")) for name in ("events", "samples")),
    )
