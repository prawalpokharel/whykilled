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
  whykilled-hook/   there for as long as the run goes on, with the copy of the hook that the
                    job's Python processes import, if nobody else can put one there
  reserve           space for the last entries if the disk is full by then; gone at the end

Everything is written with plain write() calls on append-mode descriptors, so what
was written before a SIGKILL of the writer is still in the file afterwards.

Everything read back is checked: a value of the wrong type is dropped, and text is
cleaned of escape sequences and control characters before it can reach a terminal. The
command and the names in a stack are kept as they are, and written out where they are shown.

Other users may be able to write to the folder that holds the runs, as when it is a volume
of a container. Such a user can move a run away and put another folder in its place, also one
that belongs to this user. So nothing is loaded from there (see closed_to_others). A run's
folder is opened once, all goes to that one and comes from it, and nobody else can write to it
(see _check_new). In it, only files are deleted that have one of the names above. And only a
regular file is read, up to a size that whykilled itself never reaches.
"""

from __future__ import annotations

import codecs
import contextlib
import ctypes
import errno
import io
import json
import os
import re
import stat
import sys
import time
from collections import deque
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

from .probes import absolute_path, pid_space

FORMAT_VERSION = 1
RUNS = "whykilled-runs"  # not `runs`, which TensorBoard and others use for their own folders
RUN_ID = re.compile(r"\d{8}-\d{6}-\d{3}-\d+(?:-\d+)?")
HOOK_NAME = "whykilled-hook"  # a folder in each run directory for as long as the run goes on
# Every file that is made in a run directory, and in the folder of the hook. Nothing else is
# deleted there. The Finder puts the last one into each folder that somebody looks at.
RUN_FILES = re.compile(
    r"meta\.json(\.tmp)?|(events|samples)\.(jsonl|tmp)|output\.[01]\.jsonl|reserve"
    r"|py-\d+\.[01]|fault-\d+\.txt|\.DS_Store"
)
HOOK_FILES = re.compile(r"sitecustomize\..+")
ELSEWHERE = 86400.0  # seconds: an unfinished run of another machine is kept this long
NO_ROOM = (errno.ENOSPC, errno.EDQUOT)  # the disk is full, or the user's share of it
ARGV_MOST = 256 << 10  # characters of a command line, which take up to 12 bytes each in JSON
# What is read of one file at most, and more than whykilled writes to any. The longest command
# line takes 3 MiB of one, and took more in a record of 0.1.0.
READ_MOST = 16 << 20
THEIRS_MOST = 4 << 20  # and of a file of another user
LINES_MOST = 200_000  # and lines, where there is one for each entry
METAS_MOST = 32 << 20  # bytes of each meta.json that others can have made large, to find runs
META_USUAL = 64 << 10  # and up to which size it is not
OUTPUT_MOST = 320 << 10  # OutputRing goes on in the other file after 64 KiB and two more pieces
END_MOST = 256 << 10  # bytes at the end of the events, where the entry of the run's end is
FAULT_MOST = 64 << 10  # and of what faulthandler wrote, where the main thread is
LEFT_OUT = b"..."  # the line for what there is before that, which is not read
NAME_MOST = 4096  # characters of a name in a stack. The hook writes no longer ones
FAULTS_MOST = 4 << 20  # bytes of all that faulthandler wrote in the processes of a run
STACKS_MOST = 64 << 20  # and of all their stacks, where short items count for more (_weight)
FIRST_MOST = 16 << 20  # and of those of the first processes, one of which a report leads with


def base_dir(override: str | os.PathLike[str] | None = None) -> Path:
    """Directory that holds all runs: --dir, then WHYKILLED_DIR, then the XDG state dir.

    Always an absolute path, because the job is told about it and may change directory, and one
    that means the same folder to whykilled and to the Python of the job.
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
    return absolute_path(path)


def fallback_dir() -> Path:
    """Where records go when the usual directory cannot be written, as on a read-only root.

    $TMPDIR, or /tmp. Not tempfile.gettempdir(): that tries other folders when one cannot
    be written, the current directory last, and a record must not land in a project.
    """
    return absolute_path(os.environ.get("TMPDIR") or "/tmp") / f"whykilled-{os.getuid()}"


def private_dir(path: Path) -> Path:
    """Create `path` for this user alone, or check that it already is. Raise OSError if not."""
    with contextlib.suppress(FileExistsError):
        os.mkdir(path, 0o700)
    st = os.lstat(path)
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o077:
        raise PermissionError(f"{path} is not a directory that only this user can use")
    return path


def _way_to(path: Path) -> list[os.stat_result]:
    """What is on the way to this absolute path: each folder from "/" on, and each link before the
    folders that it leads through. The last one is the folder that the path leads to.

    This goes from folder to folder by what is open, so nobody can change the way meanwhile.
    """
    search = 0x40000000 if sys.platform == "darwin" else 0  # O_SEARCH: it needs no right to list
    flags = getattr(os, "O_PATH", search) | os.O_DIRECTORY | os.O_NOFOLLOW
    folder, ahead = os.open("/", flags), deque(path.parts[1:])
    try:
        way = [os.fstat(folder)]
        while ahead:
            if len(way) > 1000:  # more than there is on any way that is no circle of links
                raise OSError(errno.ELOOP, os.strerror(errno.ELOOP), str(path))
            name, here = ahead.popleft(), folder
            st = os.stat(name, dir_fd=here, follow_symlinks=False)
            if not stat.S_ISLNK(st.st_mode):
                folder = os.open(name, flags, dir_fd=here)
                os.close(here)
                way.append(os.fstat(folder))
                continue
            way.append(st)
            target = Path(os.readlink(name, dir_fd=here))
            if target.is_absolute():
                folder = os.open("/", flags)
                os.close(here)
                way.append(os.fstat(folder))
            ahead.extendleft(part for part in reversed(target.parts) if part != target.root)
        return way
    finally:
        os.close(folder)


def closed_to_others(path: Path) -> bool:
    """Can nobody but this user and root change what is found under this absolute path?

    Whoever can write to a folder on the way there can put something else in the place of what
    comes next. The sticky bit, which /tmp has, keeps a folder in its place that has the record
    in it. A link can go during the run, as when old files are cleaned up there.

    Owner and mode show this on the file systems that the way to the home folder goes through, or
    nothing that this user runs is safe. Those of another one can be made up, as for a network
    share that others can write to.
    """
    try:
        way = _way_to(path)
        known = {st.st_dev for st in _way_to(Path.home().absolute())}
    except (OSError, RuntimeError):  # RuntimeError: this user has no home folder
        return False
    trusted, folder = (0, os.geteuid()), way[0]
    for st in way:
        if st.st_dev not in known or st.st_uid not in trusted:
            return False
        link = stat.S_ISLNK(st.st_mode)
        folder = folder if link else st
        if folder.st_mode & 0o022 and (link or not folder.st_mode & stat.S_ISVTX):
            return False
    return not folder.st_mode & 0o022


def _led_by_link(path: Path, opened: int) -> bool:
    """Can a link have led from this absolute path to the folder that was opened there?"""
    try:
        way = _way_to(path)
    except OSError:
        return True
    linked = any(stat.S_ISLNK(st.st_mode) for st in way)
    return linked or not os.path.samestat(way[-1], os.fstat(opened))


def new_run_dir(base: Path, now: float | None = None) -> Path:
    now = time.time() if now is None else now
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime(now))
    name = f"{stamp}-{int(now * 1000) % 1000:03d}-{os.getpid()}"
    runs = base / RUNS
    umask = os.umask(0o077)
    try:
        os.umask(umask | 0o022)  # what is made here is for no other user to write to
        runs.mkdir(mode=0o755, parents=True, exist_ok=True)
    finally:
        os.umask(umask)
    path = runs / name
    suffix = 0
    while True:
        try:
            path.mkdir(mode=0o700)
            return path
        except FileExistsError:
            suffix += 1
            path = runs / f"{name}-{suffix}"


def _open_folder(path: str | Path, parent: int | None = None) -> int:
    """Open a folder, or raise an OSError for anything else, a link to one included. A relative
    path begins at the open folder `parent`, if that is given."""
    return os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)


@contextlib.contextmanager
def _opened(name: str, parent: int) -> Iterator[int]:
    folder = _open_folder(name, parent)
    try:
        yield folder
    finally:
        os.close(folder)


def _whykilled_meta(path: str | Path, folder: int | None = None) -> dict | None:
    """The meta.json at this path, or None if it is not one that whykilled wrote."""
    meta = _read_json(path, folder)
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
    return _whykilled_meta(path / "meta.json") is not None


def is_run_dir(path: Path) -> bool:
    """True for a directory that whykilled made: a run id for a name and its own meta.json."""
    if not RUN_ID.fullmatch(path.name):
        return False
    try:
        if path.is_symlink() or not path.is_dir():
            return False
    except OSError:
        return False
    meta = _whykilled_meta(path / "meta.json")
    return meta is not None and meta.get("id") == path.name


def _runs_in(base: Path) -> list[Path]:
    """The runs there. Another user can have made any number of folders with a large meta.json,
    or with one large file of this user under many names. So not all of these are read."""
    runs, left = [], METAS_MOST
    try:
        names = os.listdir(base / RUNS)
    except OSError:
        return []
    for name in sorted(filter(RUN_ID.fullmatch, names), reverse=True):
        path = base / RUNS / name
        with contextlib.suppress(OSError):
            st = os.lstat(path / "meta.json")
            mine = st.st_uid == os.lstat(path).st_uid == os.geteuid()
            if st.st_size > META_USUAL and not mine:
                left -= min(st.st_size, _most(st))
                if left < 0:
                    continue
            if is_run_dir(path):
                runs.append(path)
    return runs


def record_bases(base: Path) -> list[Path]:
    """`base`, and the fallback directory when it exists and belongs to this user."""
    fallback = fallback_dir()
    bases = [] if base == fallback else [base]
    try:
        st = os.lstat(fallback)
    except OSError:
        return bases
    mine = stat.S_ISDIR(st.st_mode) and st.st_uid == os.getuid() and not st.st_mode & 0o077
    if mine and os.path.realpath(fallback) not in map(os.path.realpath, bases):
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
        os.close(open_regular(run / "meta.json"))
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
    if not 0 < pid < 1 << 31:  # from a damaged record: kill() has another use for these, or fails
        return False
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


def _clear(folder: int, files: re.Pattern[str]) -> None:
    """Delete the files that have such a name from an open folder.

    shutil.rmtree() goes by a path, and deletes all that it finds. Another user who can write
    to the folder around could put any folder of this user at that path.
    """
    with os.scandir(folder) as entries:
        own = [entry for entry in entries if files.fullmatch(entry.name)]
        names = [entry.name for entry in own if not entry.is_dir(follow_symlinks=False)]
    # meta.json goes last. Without it, nobody would know what the rest is after a kill.
    for name in sorted(names, key="meta.json".__eq__):
        with contextlib.suppress(OSError):
            os.unlink(name, dir_fd=folder)


def remove_hook(run: int) -> None:
    """Delete the folder of the hook, with the copy in it, from the open folder of a run."""
    with _opened(HOOK_NAME, run) as hook:
        with contextlib.suppress(OSError):  # there is none, or it is not empty
            with _opened("__pycache__", hook) as compiled:
                _clear(compiled, HOOK_FILES)
            os.rmdir("__pycache__", dir_fd=hook)
        _clear(hook, HOOK_FILES)
    os.rmdir(HOOK_NAME, dir_fd=run)


def _clear_run(folder: int, path: str | Path, parent: int | None = None) -> None:
    """Delete a run, which is open as `folder`. Its path begins at the open folder `parent`, if
    that is given. The folder itself is left when there is anything else in it, and when another
    one is in its place by now."""
    with contextlib.suppress(OSError):
        remove_hook(folder)
    _clear(folder, RUN_FILES)
    there = os.stat(path, dir_fd=parent, follow_symlinks=False)
    if os.path.samestat(there, os.fstat(folder)):
        os.rmdir(path, dir_fd=parent)


def prune_runs(base: Path, keep: int, owner: int | None = None) -> int:
    """Delete the oldest runs under `base` beyond `keep`. Runs still being written are kept.

    Only directories that whykilled made are counted and deleted (see `is_run_dir`), and only
    those of `owner`, who is this user if no other id is given. Nothing is read in the others.
    Where a link has led, only those count that were recorded under this path. Another user who
    can write to a folder on the way can have put the link there, and it can lead to any folder
    of this user, where more runs are to be kept.
    """
    owner = os.geteuid() if owner is None else owner
    removed = 0
    try:
        runs = os.open(base / RUNS, os.O_RDONLY | os.O_DIRECTORY)
    except OSError:
        return 0
    try:
        linked = _led_by_link(base / RUNS, runs)
        for name in sorted(filter(RUN_ID.fullmatch, os.listdir(runs)), reverse=True):
            with contextlib.suppress(OSError), _opened(name, runs) as folder:
                if os.fstat(folder).st_uid != owner:
                    continue
                meta = _whykilled_meta("meta.json", folder)
                if meta is None or meta.get("id") != name:
                    continue
                if linked and meta.get("dir") != str(base):
                    continue
                if keep > 0:
                    keep -= 1
                elif not _in_use(folder, meta):
                    removed += 1
                    _clear_run(folder, name, runs)
    finally:
        os.close(runs)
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


def _in_use(folder: int, meta: dict) -> bool:
    """May a whykilled still be writing to the run in this open folder?

    A folder can be shared by several machines or containers. From here, only a process in
    the same place can be looked up. An unfinished run from elsewhere counts as in use
    until nothing has been written to it for a day.
    """
    if _ended(folder):
        return False
    pid = meta.get("supervisor_pid")
    if isinstance(pid, int) and place_of(meta) == HERE:
        return pid_alive(pid)
    newest = max(_written(name, folder) for name in ("meta.json", *os.listdir(folder)))
    return time.time() - newest < ELSEWHERE


def _written(name: str, folder: int) -> float:
    return os.stat(name, dir_fd=folder, follow_symlinks=False).st_mtime


def _ended(folder: int) -> bool:
    """Has the run written its end entry? False when that cannot be read: keep the run."""
    try:
        rows = _rows_of(_read_ends("events.jsonl", folder, END_MOST))
        return any(ev.get("k") == "end" for ev in rows)
    except OSError:
        return False


def open_regular(
    path: str | Path, flags: int = os.O_RDONLY, links: bool = False, folder: int | None = None
) -> int:
    """Open a regular file. Returns the descriptor. Anything else is an OSError: to open a
    FIFO waits for the other side of it, and a device may have no end. A symbolic link is one
    too, unless `links` is true. For `folder`, see _anew()."""
    flags |= os.O_NONBLOCK | (0 if links else os.O_NOFOLLOW)
    fd = os.open(path, flags, dir_fd=folder)
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise OSError(errno.EINVAL, "not a regular file", str(path))
    return fd


def read_start(fd: int, most: int) -> bytes:
    """The first `most` bytes of an open file, or all of it if there are not that many. Closes
    it. The first read is for all: whykilled may be about to write the file anew."""
    try:
        data = b""
        while more := os.read(fd, min(most - len(data), os.fstat(fd).st_size + 4096)):
            data += more
        return data
    finally:
        os.close(fd)


def _most(file: os.stat_result) -> int:
    """How many bytes are read of this file at most."""
    return READ_MOST if file.st_uid == os.geteuid() else THEIRS_MOST


def _read_bytes(path: str | Path, folder: int | None = None) -> bytes | None:
    """A file's bytes, or None when it does not exist. Any other error is raised: a file that
    is there but cannot be read must not pass for an empty one. One that whykilled cannot have
    written, because it is too long, is an error too."""
    try:
        fd = open_regular(path, folder=folder)
    except (FileNotFoundError, NotADirectoryError):
        return None
    most = _most(os.fstat(fd))
    data = read_start(fd, most + 1)
    if len(data) > most:
        raise OSError(errno.EFBIG, os.strerror(errno.EFBIG), str(path))
    return data


def _read_lines(name: str, folder: int) -> bytes | None:
    """The same for a file with a line for each entry."""
    data = _read_bytes(name, folder)
    if data is not None and data.count(b"\n") > LINES_MOST:
        raise OSError(errno.EFBIG, "Too many lines", name)
    return data


def _read_ends(name: str, folder: int, most: int) -> bytes:
    """The first line of a file, and what comes after it. When that is longer than `most`, it is
    the last lines of it, behind one that says so. None of a file that does not exist."""
    try:
        fd = open_regular(name, folder=folder)
    except FileNotFoundError:
        return b""
    with open(fd, "rb") as fh:
        first = fh.readline(most)
        skipped = os.fstat(fd).st_size - len(first) - most
        if skipped > 0:
            fh.seek(skipped, os.SEEK_CUR)
            fh.readline(most)
            first = first.rstrip(b"\n") + b"\n" + LEFT_OUT + b"\n"
        return first + fh.read(most)


def _load_meta(path: str | Path, folder: int | None = None) -> dict | None:
    data = _read_bytes(path, folder)
    if data is None:
        return None
    try:
        meta = json.loads(data)
    except (ValueError, RecursionError):
        return None
    return meta if isinstance(meta, dict) else None


def _read_json(path: str | Path, folder: int | None = None) -> dict | None:
    try:
        return _load_meta(path, folder)
    except OSError:
        return None


def _dumps(obj: object) -> bytes:
    return (json.dumps(obj, separators=(",", ":")) + "\n").encode("ascii")


def _anew(path: Path, folder: int | None = None) -> int:
    """Make this file, and open it for appending. Returns the descriptor. With `folder`, the
    descriptor of one, that is where a relative path begins.

    What has the name already is not written to: it can be a link to any file of this user.
    """
    flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_EXCL  # which follows no link
    try:
        return os.open(path, flags, 0o600, dir_fd=folder)
    except FileExistsError:
        os.unlink(path, dir_fd=folder)
        return os.open(path, flags, 0o600, dir_fd=folder)


class _Appender:
    """A new file of one JSON object per line, each written with a single write() call.

    A row that the disk has no room for is kept, and written once there is room again. Of
    many such rows the oldest are dropped, but never the first of the file: it can say what
    the file is.
    """

    LATE = 16 << 10  # bytes of such rows to keep

    def __init__(self, path: Path, folder: int | None = None) -> None:
        self.fd = _anew(path, folder)
        self.size = 0
        self.begun = False  # the first row is in the file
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
                    self.begun = True
                if self.cut:
                    raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
        finally:
            if self.rows:
                late = sum(map(len, self.rows))
                oldest = 0 if self.begun else 1
                while late > self.LATE and len(self.rows) > oldest + 1:
                    late -= len(self.rows[oldest])
                    del self.rows[oldest]

    def restart(self, *rows: bytes) -> None:
        """Make the file empty but for these rows."""
        os.ftruncate(self.fd, 0)
        self.size, self.begun, self.cut = 0, False, False
        self.rows.clear()
        self.write(*rows)

    def close(self) -> None:
        if self.fd >= 0:
            with contextlib.suppress(OSError):
                os.close(self.fd)
            self.fd = -1


def _rewrite(path: Path, rows: Iterable[bytes], folder: int | None) -> _Appender:
    """Replace a log in one step. Returns the new one, open for appending."""
    tmp = path.with_suffix(".tmp")
    out = _Appender(tmp, folder)
    try:
        with open(out.fd, "wb", closefd=False) as fh:
            fh.writelines(rows)
        os.replace(tmp, path, src_dir_fd=folder, dst_dir_fd=folder)
    except OSError:
        out.close()
        with contextlib.suppress(OSError):
            os.unlink(tmp, dir_fd=folder)
        raise
    return out


class EventLog:
    """Append-only events, with a bound on the kinds that can come without end: those about
    signals, lines of the kernel log, and the stops of a command that cpulimit slows down.

    When there are more than `max_rows` rows of one kind, the older half of those is dropped
    and the file is rewritten. Signals are numbered, so a reader sees how many came before
    the first one that is left.
    """

    KINDS: ClassVar[dict[str, int]] = {
        "signal": 1,
        "counted": 1,
        "passed": 1,
        "kmsg": 2,
        "stop": 3,
        "cont": 3,
    }

    def __init__(self, path: Path, max_rows: int = 1000, folder: int | None = None) -> None:
        self.path = path
        self.folder = folder
        self.max_rows = max(8, max_rows)
        self.rows: list[tuple[int, bytes]] = []
        self.count = dict.fromkeys((0, *self.KINDS.values()), 0)
        self.out = _Appender(path, folder)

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
        out = _rewrite(self.path, (data for _, data in kept), self.folder)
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

    def __init__(self, path: Path, max_rows: int = 2400, folder: int | None = None) -> None:
        self.path = path
        self.folder = folder
        self.max_rows = max(8, max_rows)
        self.rows: list[bytes] = []
        self.out = _Appender(path, folder)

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
        out = _rewrite(self.path, self.rows, self.folder)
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

    def __init__(self, path: Path, seg_bytes: int = 65536, folder: int | None = None) -> None:
        self.seg_bytes = seg_bytes
        self.seq = 0
        self.files: list[_Appender] = []
        try:
            for idx in (0, 1):
                self.files.append(_Appender(path / f"output.{idx}.jsonl", folder))
            self.out = self.files[1]
            self._next()
        except OSError:
            self.close()
            raise

    def _next(self, *rows: bytes) -> None:
        """Go on in the other file with these rows. Before them come its number, and the rows for
        which the disk had no room."""
        late, seq = list(self.out.rows), self.seq
        self.out.rows.clear()
        self.out = self.files[seq & 1]
        self.seq += 1
        self.out.restart(_dumps({"seq": seq}), *late, *rows)

    def write(self, stream: str, text: str, t: float) -> None:
        # A large read is stored in pieces, so that a segment ends close to its size limit
        # however far behind the supervisor was when it read.
        failure = None
        for start in range(0, len(text), self.PIECE):
            row = {"t": round(t, 3), "s": stream, "d": text[start : start + self.PIECE]}
            write = self._next if self.out.size > self.seg_bytes else self.out.write
            try:
                write(_dumps(row))
            except OSError as exc:
                failure = exc  # the file has kept the row for later
        if failure is not None:
            raise failure

    def close(self) -> None:
        for file in self.files:
            file.close()


ACL_TYPE_EXTENDED = 0x100  # from <sys/acl.h> of macOS


def _has_list(folder: int, drop: bool = False) -> bool:
    """Has this open folder an access control list? With `drop`, it is taken away first.

    By such a list, macOS lets others write to a folder whose mode says that nobody can. A
    folder that is shared in the Finder hands its own on to each new one in it. On Linux the
    mode limits what a list allows.
    """
    if sys.platform != "darwin":
        return False
    libc = ctypes.CDLL(None)
    libc.acl_init.restype = libc.acl_get_fd_np.restype = ctypes.c_void_p
    if drop:
        empty = ctypes.c_void_p(libc.acl_init(0))
        libc.acl_set_fd_np(folder, empty, ACL_TYPE_EXTENDED)
        libc.acl_free(empty)
    found = ctypes.c_void_p(libc.acl_get_fd_np(folder, ACL_TYPE_EXTENDED))
    if found:
        libc.acl_free(found)
    return bool(found)


def _only_ours(folder: int) -> bool:
    """Can only this user, or root, have written what is in this open folder?"""
    trusted = (0, os.geteuid())
    around = os.fstat(folder)
    if around.st_uid not in trusted or around.st_mode & 0o022 or _has_list(folder):
        return False
    for name in os.listdir(folder):
        with contextlib.suppress(FileNotFoundError):  # whykilled has just deleted it
            st = os.stat(name, dir_fd=folder, follow_symlinks=False)
            # What the mode of a file allows is for those only who can get into the folder.
            if st.st_uid not in trusted or (around.st_mode & 0o077 and st.st_mode & 0o022):
                return False
    return True


def _check_new(folder: int) -> None:
    """Raise a PermissionError if this open folder cannot be the one that whykilled has just made
    for a run, which is empty and for this user only.

    Another user can have put an older folder of this one in its place. If that one is open to
    others, they could read the record, or put something into it that whykilled then reads. Not
    every file system keeps the owner and the mode. Where they are not as they should be, a file
    that is made in there shows whether this one keeps them.
    """
    if os.listdir(folder):
        raise PermissionError(errno.EPERM, "another user has replaced its folder")
    made = os.fstat(folder)
    if made.st_uid != os.geteuid() or made.st_mode & 0o077:
        name = RunWriter.reserve
        fd = _anew(name, folder)
        try:
            file = os.fstat(fd)
        finally:
            os.close(fd)
            os.unlink(name, dir_fd=folder)
        if made.st_uid != file.st_uid:
            raise PermissionError(errno.EPERM, "another user has replaced its folder")
        if made.st_mode & 0o077 and not file.st_mode & 0o077:
            raise PermissionError(errno.EPERM, "others can get into its folder")


def shortened(argv: list[str]) -> list[str]:
    """A command line as it goes into the record: "..." stands for the end of a very long one."""
    left = ARGV_MOST
    for number, arg in enumerate(argv):
        left -= len(arg) + 1
        if left < 0:
            return [*argv[:number], "..."]
    return list(argv)


class RunWriter:
    """Everything the supervisor writes. A failed write is counted and never raised.

    The run's folder is held open, and all goes to that one. Who can write to the folder around
    it can move it away, and put another folder of this user in its place. That one is refused
    unless it is empty and nobody else can get into it (see _check_new).
    """

    reserve = Path("reserve")
    RESERVE = 4 * _Appender.LATE  # bytes: what the three logs may have kept, and the last entries
    URGENT = 8 << 10  # bytes of it that an event which cannot wait may take, half of it in all

    def __init__(self, path: Path, max_samples: int = 2400, output_bytes: int = 65536) -> None:
        self.path = path
        self.failed = 0
        self.full: list[float] = []  # when the disk had no room for samples last: from, to
        self.is_full = False  # and whether it was so at the latest one
        self.logs: list[EventLog | SampleLog | OutputRing] = []
        self.folder = folder = _open_folder(path)
        try:
            _check_new(folder)
            if _has_list(folder, drop=True):
                self.discard()
                raise PermissionError(errno.EPERM, "others can write to its folder")
            if os.listdir(folder):  # by such a list, until now
                raise PermissionError(errno.EPERM, "another user has written to its folder")
        except OSError:
            self.close()
            raise
        try:
            self.events = EventLog(Path("events.jsonl"), folder=folder)
            self.logs.append(self.events)
            self.samples = SampleLog(Path("samples.jsonl"), max_samples, folder)
            self.logs.append(self.samples)
            self.output = OutputRing(Path(), output_bytes, folder)
            self.logs.append(self.output)
        except OSError:
            self.discard()
            raise
        self._decoders: dict[str, codecs.IncrementalDecoder] = {}
        with contextlib.suppress(OSError), open(_anew(self.reserve, folder), "wb") as fh:
            # Random, because a file system that compresses would store zeros in no space.
            fh.write(os.urandom(self.RESERVE))

    def insist(self) -> None:
        """What became an event just now must not wait for room: a kill may be next. The
        rest of the reserve stays for the end."""
        if not self.events.out.rows:
            return
        with contextlib.suppress(OSError):
            fd = open_regular(self.reserve, os.O_WRONLY, folder=self.folder)
            try:
                size = os.fstat(fd).st_size
                if size > self.RESERVE // 2:
                    os.ftruncate(fd, size - self.URGENT)
            finally:
                os.close(fd)
        try:
            self.events.out.flush()
        except OSError:
            self.failed += 1

    def use_reserve(self) -> None:
        """Make room for the last entries. When a job ends because the disk is full, its
        error and the reading after its end are what the record is for."""
        with contextlib.suppress(OSError):
            os.unlink(self.reserve, dir_fd=self.folder)
        for out in (self.events.out, self.output.out, self.samples.out):
            try:
                out.flush()
            except OSError:
                self.failed += 1

    def write_meta(self, meta: dict, strict: bool = False) -> None:
        """Write meta.json in one step. With `strict`, a failure is raised, not counted."""
        tmp, folder = Path("meta.json.tmp"), self.folder
        try:
            with open(_anew(tmp, folder), "w", encoding="utf-8") as fh:
                json.dump(meta, fh, indent=1)
                fh.write("\n")
            os.replace(tmp, "meta.json", src_dir_fd=folder, dst_dir_fd=folder)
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
        for log in self.logs:
            log.close()
        if self.folder >= 0:
            os.close(self.folder)
            self.folder = -1

    def discard(self) -> None:
        """Delete the record, and close it."""
        for log in self.logs:  # first, or NFS keeps the files for as long as they are open
            log.close()
        with contextlib.suppress(OSError):
            _clear_run(self.folder, self.path)
        self.close()


# ----------------------------------------------------------------------------- reading


@dataclass(slots=True)
class Frame:
    """Its names are as the program has them, to find the file. To print one, use visible()."""

    file: str
    line: int
    func: str


@dataclass(slots=True)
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
    names: dict[int, str] = field(default_factory=dict)  # of its threads. Print with visible()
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
    unread: set[int] = field(default_factory=set)  # with too many stacks to read them as well
    mine: bool = True  # only this user, or root, can have written it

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


def _rows_of(data: bytes | None) -> Iterator[dict]:
    for raw in io.BytesIO(data or b""):
        try:
            row = json.loads(raw)
        except (ValueError, RecursionError):
            continue  # a line that was cut short by a kill, or one that is not ours
        if isinstance(row, dict):
            yield row


# ------------------------------------------------------------------- checking what was read

_ANSI = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)?|[@-Z\\-_])")
# Marks that have a terminal show the text around them in another order.
_BIDI = r"\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069"
_CONTROL = re.compile(rf"[\x00-\x08\x0b-\x1f\x7f-\x9f{_BIDI}]")
_SPACING = re.compile(r"[\t\n\r]")
_EVERY_CONTROL = re.compile(rf"[\x00-\x1f\x7f-\x9f{_BIDI}]")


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
    """A number of a size that whykilled can have written, and can reckon with: the largest are
    counters of 64 bits. Infinity, and what is not a number, are none."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value if abs(value) < 1e20 else None


def _int(value: object) -> int | None:
    return value if isinstance(value, int) and _number(value) is not None else None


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


def _host(value: object) -> dict | None:
    """The host's reading. What could not be read is not in it, so there is no null."""
    out = _numbers(value)
    return None if out is None else {key: item for key, item in out.items() if item is not None}


def _static(value: object) -> dict | None:
    out = _numbers(value)
    if out is None:
        return None
    parents = value.get("parents") if isinstance(value, dict) else None
    out.pop("parents", None)
    if isinstance(parents, list):
        out["parents"] = [p for p in (_numbers(row) for row in parents) if p is not None]
    return out


def _counts(value: object) -> list[int | None] | None:
    """Counts in the order of the parent cgroups. None stands for one that was not read."""
    return [_int(item) for item in value] if isinstance(value, list) else None


# What a sample, the baseline and the reading after the end have in common.
_READINGS = {
    "cg": _numbers,
    "host": _host,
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
    *("boot_id", "pid_ns", "mem_kind", "kernel_log", "gpu_tool", "job_group", "no_hook", "hook"),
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


def _read_output(folder: int) -> dict[str, list[OutLine]]:
    segments = []
    for idx in (0, 1):
        rows = list(_rows_of(_read_ends(f"output.{idx}.jsonl", folder, OUTPUT_MOST)))
        if rows and _int(rows[0].get("seq")) is not None:
            segments.append((rows[0]["seq"], rows[1:]))
    segments.sort(key=lambda item: item[0])
    rotated = bool(segments) and segments[0][0] > 0
    begun: dict[str, list[str]] = {}  # the pieces of a line that has no end yet
    stamps: dict[str, float] = {}
    lines: dict[str, list[OutLine]] = {}
    skipped: set[str] = set()
    for _seq, rows in segments:
        for row in rows:
            stream, text, t = row.get("s"), row.get("d"), _time(row.get("t"))
            if stream not in ("o", "e", "t") or not isinstance(text, str):
                continue
            stamps[stream] = t = 0.0 if t is None else t
            end, *more = text.split("\n")
            begun.setdefault(stream, []).append(end)
            for piece in more:
                line = "".join(begun[stream])
                begun[stream] = [piece]
                if rotated and stream not in skipped:
                    skipped.add(stream)  # its beginning was in a file that was overwritten
                    continue
                lines.setdefault(stream, []).append(OutLine(t, stream, clean_line(line)))
    for stream, pieces in begun.items():
        # An unfinished last line: a prompt, or output cut by the kill.
        rest = clean_line("".join(pieces))
        if rest:
            lines.setdefault(stream, []).append(OutLine(stamps[stream], stream, rest))
    return lines


def _seconds(text: str) -> float:
    """A time in a line of a stack record. A program can have set its clock to before 1970."""
    value = float(text)
    if not abs(value) < 1e11:
        raise ValueError(text)
    return value


def _parse_py_segment(data: bytes) -> tuple[dict, PyRecord, float | None] | None:
    """The header of one file of the ring, what the file holds, and the time on its last
    whole line that has one."""
    header: dict | None = None
    codes: dict[str, tuple[str, str]] = {}
    part = PyRecord(0)
    last: StackSample | None = None
    lag = 0.0
    seen: float | None = None  # the time on the last whole line that has one
    failed = False  # a write after that line found no room
    after: float | None = None
    for raw in io.BytesIO(data):
        if not raw.endswith(b"\n"):
            break  # a torn line, at the end
        line = raw[:-1].decode("ascii", "replace")
        tag, rest = line[:2], line[2:]
        if "\0" in line:  # a full disk cut it short, and all that the same write had to say
            lag = 0.0
            if not failed:
                failed, after = True, seen
            continue
        t: float | None = None
        try:
            if tag == "L ":
                lag = max(0.0, _seconds(rest))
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
                last = StackSample(_seconds(stamp), threads, frozenset(cut), lag)
                part.samples.append(last)
                part.blind = None
                lag = 0.0
                t = last.t
            elif tag == "= ":
                t = _seconds(rest)
                if last is not None:
                    last = StackSample(t, last.threads, last.cut, lag)
                    part.samples.append(last)
                    part.blind = None
                lag = 0.0
            elif tag == "N ":
                stamp, _, reason = rest.partition(" ")
                t = _seconds(stamp)
                part.blind = (t, clean_text(reason))
            elif tag == "C ":
                cid, file, func, _first = json.loads(rest)
                if isinstance(file, str) and isinstance(func, str):
                    codes[str(cid)] = (file[:NAME_MOST], func[:NAME_MOST])
            elif tag == "T ":
                number, name = json.loads(rest)
                if _int(number) is not None and isinstance(name, str):
                    part.names[number] = name[:NAME_MOST]
            elif tag == "H ":
                parsed = json.loads(rest)
                if isinstance(parsed, dict):
                    header = parsed
                    t = _time(parsed.get("t"))
            elif tag == "X ":
                part.exit_t = t = _seconds(rest)
        except (ValueError, TypeError, RecursionError):
            continue
        if t is not None:
            if failed:
                part.no_room.append((after, t))
                failed = False
            seen = t
    return None if header is None else (header, part, seen)


_VICTIM = re.compile(r"Killed process ([0-9]{1,10})\b")  # in a line of the kernel log


def _telling(samples: list[StackSample]) -> list[StackSample]:
    """The samples that a report is made from: the last that shows a stack, the one after that,
    and the last."""
    at = next((n for n in reversed(range(len(samples))) if samples[n].threads), None)
    if at is None:
        return samples[-1:]
    return samples[at : at + 2] + samples[max(at + 2, len(samples) - 1) :]


def _by_process(folder: int, pattern: str, wanted: list[int]) -> dict[int, list[str]]:
    """The files of each process: those of the ones that are wanted most, in this order, and then
    those that were written to last."""
    names: dict[int, list[str]] = {}
    times: dict[int, float] = {}
    for name in os.listdir(folder):
        match = re.fullmatch(pattern, name)
        if match:
            with contextlib.suppress(FileNotFoundError):  # whykilled has just deleted it
                pid = int(match.group(1))
                times[pid] = max(times.get(pid, 0.0), _written(name, folder))
                names.setdefault(pid, []).append(name)
    rank = {pid: number for number, pid in reversed(list(enumerate(wanted)))}
    order = sorted(names, key=lambda pid: (rank.get(pid, len(wanted)), -times[pid], pid))
    return {pid: names[pid] for pid in order}


def _weight(data: bytes) -> int:
    """How much a file of stacks counts, in bytes. Most of what it says becomes objects, and as
    one, a short item takes many times the room that it has in the file."""
    # In a row, a thread comes after each space from the second on, and a frame after each comma.
    rows = b"".join(re.findall(rb"^S [^ \n]*( .*)", data, re.M))
    # In JSON, no value comes without one of these before it.
    values = b"".join(re.findall(rb"^[HCT] (.*)", data, re.M))
    small = rows.count(b",") + values.count(b",") + values.count(b"[") + values.count(b"{")
    return max(len(data), 16 * small + 32 * data.count(b"\n") + 64 * rows.count(b" "))


def _read_process(folder: int, pid: int, every: bool, most: int) -> tuple[PyRecord | None, int]:
    """What the hook wrote in this process, and how much that counts. It is an error like that of
    a file that is too long when this is more than `most`."""
    files = [_read_lines(f"py-{pid}.{idx}", folder) for idx in (0, 1)]
    weight = sum(_weight(data) for data in files if data)
    if weight > most:
        raise OSError(errno.EFBIG, os.strerror(errno.EFBIG))
    parts: list[tuple[float, int, dict, PyRecord, float | None]] = []
    for idx, data in enumerate(files):
        found = _parse_py_segment(data or b"")
        if found is not None:
            born, seq = _time(found[0].get("born")), _int(found[0].get("seq"))
            parts.append((born or 0.0, idx if seq is None else seq, *found))
    if not parts:  # not one whole header: the hook had no room for it, or no time
        begun = [data for data in files if data and data.startswith((b"H {", b"\0\nH {"))]
        torn = any(_cut_short(data) or b"\0" in data for data in begun)
        there = torn or (not any(files) and files != [None, None])
        return PyRecord(pid, cut=torn) if there else None, weight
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
        cut=any(map(_cut_short, files)),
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
    if not every:
        rec.samples = _telling(rec.samples)
    return rec, weight


def _start_of(folder: int, names: list[str]) -> tuple[float, int, int]:
    """When the process with these files began, how many segments it has begun since, and the id of
    the process that started it. The hook writes this before the command line."""
    found = []
    for name in names:
        with contextlib.suppress(OSError, ValueError):
            line = read_start(open_regular(name, folder=folder), 512).partition(b"H ")[2]
            head = json.loads(line.partition(b', "argv"')[0] + b"}")
            born, seq, ppid = _time(head.get("born")), _int(head.get("seq")), _int(head.get("ppid"))
            found.append((born or 0.0, seq or 0, ppid or 0))
    return max(found, default=(float("inf"), 0, 0))


def _read_py(folder: int, wanted: list[int], every: bool) -> tuple[dict[int, PyRecord], set[int]]:
    """The Python processes of the job, and the ids of those that are not read because there is too
    much. Those that are wanted most go first, and then those that no other Python process has
    started, unless that is the command: a diagnosis is about them and not about their workers.
    """
    files = _by_process(folder, r"py-([1-9][0-9]*)\.[01]", wanted)
    starts = {pid: _start_of(folder, names) for pid, names in files.items()}
    command, above = wanted[:1], {pid: ppid for pid, (_born, _seq, ppid) in starts.items()}
    workers = {pid for pid in files if above[pid] in files and above[pid] not in command}
    records: dict[int, PyRecord] = {}
    left, unread = STACKS_MOST, set(files)

    def read(pid: int, most: int) -> int:
        try:
            rec, weight = _read_process(folder, pid, every, most)
        except OSError as exc:
            if exc.errno != errno.EFBIG:
                raise
            return READ_MOST
        unread.remove(pid)
        if rec is not None:
            records[pid] = rec
        return weight

    for pid in sorted(files, key=(workers - set(wanted)).__contains__):
        if left > 0:
            left -= read(pid, left)
    if not records.keys() & command:
        # The command is no Python process. A report leads with the first one that has a sample.
        left = FIRST_MOST
        for pid in sorted(files, key=starts.__getitem__):
            if left > 0 and pid in unread:
                left -= read(pid, left)
            if pid in records and records[pid].samples:
                break
    return {pid: records[pid] for pid in sorted(records)}, unread


def _read_faults(folder: int, wanted: list[int]) -> dict[int, str]:
    """What faulthandler wrote in each process where it was to write into the record."""
    faults: dict[int, str] = {}
    left = FAULTS_MOST
    for pid, (name,) in _by_process(folder, r"fault-([1-9][0-9]*)\.txt", wanted).items():
        data = _read_ends(name, folder, FAULT_MOST) if left > 0 else b""
        left -= len(data)
        first, cut, rest = data.partition(b"\n" + LEFT_OUT + b"\n")
        if cut:  # begin with the thread that crashed, or else with a whole one
            whole = re.search(rb"^Current thread 0x", rest, re.M) or re.search(
                rb"^Thread 0x", rest, re.M
            )
            data = first + cut + rest[whole.start() if whole else 0 :]
        text = data.decode("utf-8", "replace")
        faults[pid] = "\n".join(clean_text(line) for line in text.splitlines()).strip()
    return faults


def load_record(path: Path, folder: int | None = None, every: bool = True) -> Record:
    """Read the record in `path`, or in `folder` if that is given: the descriptor of the folder
    that had this path. Another user who can write around it may have put his own there.

    With `every` false, only those stack samples are kept that a report is made from. A job with
    hundreds of Python processes leaves millions.
    """
    path = Path(path)
    opened = os.open(path, os.O_RDONLY | os.O_DIRECTORY) if folder is None else folder
    try:
        record = _load(path, opened, every)
        record.mine = _only_ours(opened)
        return record
    finally:
        if folder is None:
            os.close(opened)


def _load(path: Path, folder: int, every: bool) -> Record:
    logs = [_read_lines(name, folder) for name in ("events.jsonl", "samples.jsonl")]
    events = [ev for ev in map(_event, _rows_of(logs[0])) if ev is not None]
    samples = [s for s in map(_sample, _rows_of(logs[1])) if s is not None]
    # The processes that a diagnosis is about: the command, and those that the kernel killed.
    wanted = [ev["pid"] for ev in events if ev["k"] == "spawn" and ev.get("pid") is not None][:1]
    lines = [ev.get("line") or "" for ev in events if ev["k"] == "kmsg"]
    wanted += [int(pid) for line in lines for pid in _VICTIM.findall(line)]
    watched = _read_faults(folder, wanted)
    faults = {pid: text for pid, text in watched.items() if text}
    crashed = [ev["crashed"] for ev in events if ev["k"] == "end" and ev.get("crashed") is not None]
    if crashed:  # a process that outlived the run can crash later, which is not part of it
        faults = {pid: text for pid, text in faults.items() if pid in crashed[-1]}
    py, unread = _read_py(folder, wanted, every)
    return Record(
        path=path,
        meta=_meta(_load_meta("meta.json", folder)),
        events=events,
        samples=samples,
        output=_read_output(folder),
        py=py,
        unread=unread,
        faults=faults,
        watched=set(watched),
        cut=any(map(_cut_short, logs)),
    )
