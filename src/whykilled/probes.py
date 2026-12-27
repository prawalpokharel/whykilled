"""Readers for the numbers whykilled samples.

Every Linux reader takes a `root` argument so the tests can point it at a fake
/proc and /sys tree. Nothing here raises on a missing or unreadable file: a
value that cannot be read is left out of the result.
"""

from __future__ import annotations

import ctypes
import errno
import os
import re
import shutil
import signal
import socket
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

V1_UNLIMITED = 1 << 62  # cgroup v1 reports "no limit" as a huge page-rounded number
KEPT = 16  # files of cgroups that a Probe keeps open at most


def _join(root: str, path: str) -> str:
    if root in ("", "/"):
        return path
    return os.path.join(root, path.lstrip("/"))


def _read_bytes(path: str, limit: int = 1 << 18) -> bytes | None:
    try:
        with open(path, "rb") as fh:
            return fh.read(limit)
    except OSError:
        return None


def _read_text(path: str) -> str | None:
    data = _read_bytes(path)
    return None if data is None else data.decode("ascii", "replace")


class KeptFiles:
    """Reads files of cgroups again and again. It opens each once, up to `most` of them.

    To open one, the kernel takes a lock that it also needs to make and to remove cgroups. On a
    machine where other containers came and went, that could take seconds for one sample, and
    whykilled passes no signal on in that time. To read an open file again took milliseconds.

    It takes as long to find that there is no such file, and each kernel lacks some of them. So
    one that is not there the first time is not looked for again. One that was there may come
    back, when its cgroup is made anew. Other errors may pass.
    """

    def __init__(self, most: int = KEPT) -> None:
        self.most = most
        self.fds: dict[str, int] = {}
        self.known: dict[str, bool] = {}  # was it there the first time?

    def read(self, path: str) -> str | None:
        if self.known.get(path) is False:
            return None
        try:
            data = self._read(path)
        except OSError as err:
            if err.errno in (errno.ENOENT, errno.EOPNOTSUPP):  # the second for psi=0
                self.known.setdefault(path, False)
            return None
        self.known[path] = True
        return data.decode("ascii", "replace")

    def _read(self, path: str) -> bytes:
        fd = self.fds.pop(path, None)
        if fd is None:
            fd = os.open(path, os.O_RDONLY)
        data = b""
        try:
            while chunk := os.pread(fd, 1 << 14, len(data)):
                data += chunk
            if len(self.fds) < self.most:
                self.fds[path] = fd
        finally:
            if path not in self.fds:  # no room, or the cgroup was removed
                os.close(fd)
        return data

    def close(self) -> None:
        while self.fds:
            os.close(self.fds.popitem()[1])


Reader = Callable[[str], "str | None"]  # from the path of a file to its text


def _read_int(path: str, read: Reader = _read_text) -> int | None:
    text = read(path)
    if text is None:
        return None
    try:
        return int(text.strip())
    except ValueError:
        return None


def _flat_keyed(text: str | None) -> dict[str, int]:
    out: dict[str, int] = {}
    for line in (text or "").splitlines():
        key, _, value = line.partition(" ")
        try:
            out[key] = int(value)
        except ValueError:
            continue
    return out


def parse_pressure(text: str | None) -> dict[str, float]:
    """Parse a PSI file into {"some": avg10, "full": avg10}."""
    out: dict[str, float] = {}
    for line in (text or "").splitlines():
        kind, _, rest = line.partition(" ")
        for item in rest.split():
            key, _, value = item.partition("=")
            if key == "avg10":
                try:
                    out[kind] = float(value)
                except ValueError:
                    pass
    return out


# ------------------------------------------------------------------------------ cgroups


@dataclass
class Cgroup:
    version: int  # 1 or 2
    path: str  # the path listed in /proc/<pid>/cgroup
    dir: str  # directory whose memory files are read
    own: bool = True  # False when `dir` is an ancestor shared with other cgroups
    # cgroup v2 parents that have memory files, nearest first
    ancestors: list[str] = field(default_factory=list)
    whole: bool = False  # cgroup v2: every parent is visible, up to the root of the tree
    source: str = "auto"
    top: str = ""  # the path, as /proc/<pid>/cgroup has it, of the cgroup that `dir` stands for
    leaf: str = ""  # the directory of the process's own cgroup, where that is not `dir`

    def covers(self, path: str) -> bool:
        """Do the numbers read here include a process that /proc shows in this cgroup? On
        cgroup v2 they are those of a whole tree, and on v1 of one cgroup."""
        top = self.top or self.path
        if path == top or self.version == 1:
            return path == top
        if path.startswith("/..") and not top.startswith("/.."):
            return False  # outside the part of the tree that this namespace shows
        return path.startswith(top.rstrip("/") + "/")

    def describe(self) -> dict:
        return {
            "version": self.version,
            "path": self.path,
            "dir": self.dir,
            "own": self.own,
            "whole": self.whole,
            "source": self.source,
        }


def parse_proc_cgroup(text: str) -> tuple[str | None, str | None]:
    """Return (cgroup v1 memory path, cgroup v2 path) from /proc/<pid>/cgroup."""
    v1 = v2 = None
    for line in text.splitlines():
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        hierarchy, controllers, path = parts
        if hierarchy == "0" and controllers == "":
            v2 = path
        elif "memory" in controllers.split(","):
            v1 = path
    return v1, v2


def _unescape(text: str) -> str:
    return re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), text)


def parse_mountinfo(text: str) -> list[tuple[str, str, str, str]]:
    """Return (fstype, root, mount point, super options) for every cgroup mount."""
    out = []
    for line in text.splitlines():
        left, sep, right = line.partition(" - ")
        if not sep:
            continue
        lf, rf = left.split(" "), right.split(" ")
        if len(lf) < 5 or not rf or rf[0] not in ("cgroup", "cgroup2"):
            continue
        out.append((rf[0], _unescape(lf[3]), _unescape(lf[4]), rf[2] if len(rf) > 2 else ""))
    return out


def _resolve(mount_point: str, mount_root: str, cgroup_path: str) -> str:
    """Directory of `cgroup_path` under a mount that shows `mount_root` of the hierarchy."""
    rel = cgroup_path
    base = mount_root.rstrip("/")
    if base:
        if cgroup_path == base:
            rel = ""
        elif cgroup_path.startswith(base + "/"):
            rel = cgroup_path[len(base) :]
    rel = rel.strip("/")
    if not rel or ".." in rel.split("/"):
        return mount_point
    return os.path.join(mount_point, rel)


def _under(top: str, path: str) -> str | None:
    """The directory of `path` below `top`, the mount point of its hierarchy."""
    rel = path.strip("/")
    if ".." in rel.split("/"):
        return None
    return os.path.join(top, rel) if rel else top


def _listed(directory: str, pid: int) -> bool:
    """Is `pid` a member of the cgroup that this directory stands for?"""
    text = _read_text(os.path.join(directory, "cgroup.procs"))
    return text is not None and str(pid) in text.split()


def _v2_cgroup(path: str, top: str, leaf: str) -> Cgroup | None:
    """The nearest directory with memory files, from `leaf` up to the mount point `top`."""
    chain = [leaf]
    while chain[-1] != top:
        parent = os.path.dirname(chain[-1])
        if parent == chain[-1] or not (parent == top or parent.startswith(top + os.sep)):
            break
        chain.append(parent)
    with_memory = [d for d in chain if os.path.exists(os.path.join(d, "memory.events"))]
    if not with_memory:
        return None
    # Every cgroup but the root has a type. In a container the top is not the root as a rule.
    top_files = [os.path.exists(os.path.join(top, f"cgroup.{f}")) for f in ("controllers", "type")]
    whole = chain[-1] == top and top_files == [True, False]
    shown = path
    for _ in range(chain.index(with_memory[0])):
        shown = os.path.dirname(shown)
    own = with_memory[0] == leaf
    return Cgroup(2, path, with_memory[0], own, with_memory[1:], whole, top=shown, leaf=leaf)


def _at_standard_mounts(
    root: str, v1_path: str | None, v2_path: str | None, pid: int
) -> tuple[bool, Cgroup | None]:
    """Look under /sys/fs/cgroup alone. Returns (settled, cgroup).

    A directory is taken only when its cgroup.procs lists `pid`, which proves it is the
    process's own cgroup whatever part of the hierarchy the mount shows.
    """
    if v1_path is not None:
        top = os.path.normpath(_join(root, "/sys/fs/cgroup/memory"))
        for directory in (_under(top, v1_path), top):
            if (
                directory is not None
                and os.path.exists(os.path.join(directory, "memory.usage_in_bytes"))
                and _listed(directory, pid)
            ):
                return True, Cgroup(1, v1_path, directory)
        return False, None
    if v2_path is not None:
        top = os.path.normpath(_join(root, "/sys/fs/cgroup"))
        if os.path.exists(os.path.join(top, "cgroup.controllers")):
            for directory in (_under(top, v2_path), top):
                if directory is not None and _listed(directory, pid):
                    return True, _v2_cgroup(v2_path, top, directory)
    return False, None


def locate_cgroup(pid: int | str = "self", root: str = "/") -> Cgroup | None:
    """Find the memory cgroup of `pid`, or None when there is none to read.

    The standard mount points are tried first. /proc/<pid>/mountinfo is read only when
    they do not settle it: on a machine whose mount table is busy that read can block for
    many seconds, and a job must not wait for it.
    """
    proc = _join(root, "/proc")
    text = _read_text(os.path.join(proc, str(pid), "cgroup"))
    if text is None:
        text = _read_text(os.path.join(proc, "self", "cgroup"))
    if text is None:
        return None
    v1_path, v2_path = parse_proc_cgroup(text)
    number = os.getpid() if pid == "self" else int(pid)
    settled, found_here = _at_standard_mounts(root, v1_path, v2_path, number)
    if settled:
        return found_here

    info = _read_text(os.path.join(proc, str(pid), "mountinfo"))
    if info is None:
        info = _read_text(os.path.join(proc, "self", "mountinfo"))
    mounts = parse_mountinfo(info or "")

    if v1_path is not None:
        found = [m for m in mounts if m[0] == "cgroup" and "memory" in m[3].split(",")]
        mount_point, mount_root = (
            (found[0][2], found[0][1]) if found else ("/sys/fs/cgroup/memory", "/")
        )
        top = _join(root, mount_point)
        for candidate in (_join(root, _resolve(mount_point, mount_root, v1_path)), top):
            if os.path.exists(os.path.join(candidate, "memory.usage_in_bytes")):
                return Cgroup(1, v1_path, candidate)

    if v2_path is not None:
        found = [m for m in mounts if m[0] == "cgroup2"]
        mount_point, mount_root = (found[0][2], found[0][1]) if found else ("/sys/fs/cgroup", "/")
        top = os.path.normpath(_join(root, mount_point))
        leaf = os.path.normpath(_join(root, _resolve(mount_point, mount_root, v2_path)))
        if not os.path.isdir(leaf):
            leaf = top
        return _v2_cgroup(v2_path, top, leaf)
    return None


def absolute_path(path: str | os.PathLike[str]) -> Path:
    """This path as an absolute one without "..", which leads to the same folder.

    To the system, link/.. is the folder above the one that the link leads to. os.path.abspath()
    drops both parts, and so does Python with each folder in PYTHONPATH. That can be another
    folder. Without a .. the path stays as it is: a container may have the folder there only.
    """
    path = Path(path).absolute()
    return Path(os.path.realpath(path)) if ".." in path.parts else path


def cgroup_from_dir(path: str) -> Cgroup | None:
    """Build a Cgroup for a directory the user named with --cgroup-dir."""
    path = str(absolute_path(path))
    if os.path.exists(os.path.join(path, "memory.events")) or os.path.exists(
        os.path.join(path, "memory.current")
    ):
        return Cgroup(2, path, path, source="override")
    if os.path.exists(os.path.join(path, "memory.usage_in_bytes")):
        return Cgroup(1, path, path, source="override")
    return None


def _read_limit(
    path: str, out: dict, key: str, unlimited_from: int | None = None, read: Reader = _read_text
) -> None:
    """Store a limit under `key`: an int, or None for "no limit". Unreadable: key left out."""
    text = read(path)
    if text is None:
        return
    text = text.strip()
    if text == "max":
        out[key] = None
        return
    try:
        value = int(text)
    except ValueError:
        return
    out[key] = None if unlimited_from is not None and value >= unlimited_from else value


_EVENT_KEYS = ("low", "high", "max", "oom", "oom_kill", "oom_group_kill")


def _events_file(directory: str) -> str:
    """The file with the events of this cgroup alone, or before Linux 5.2 the one that has
    those of the cgroups below it as well."""
    alone = "memory.events.local"
    return alone if os.path.exists(os.path.join(directory, alone)) else "memory.events"


def _read_events(path: str, read: Reader = _read_text) -> dict[str, int]:
    events = _flat_keyed(read(path))
    return {k: events[k] for k in _EVENT_KEYS if k in events}


def read_cgroup(cg: Cgroup, read: Reader = _read_text) -> dict:
    """One reading of a cgroup's memory files, in version-neutral keys.

    cur, peak, swap: bytes. max: byte limit, None for no limit. ev: event counters
    (oom_kill, oom, max, ...). anon, file, shmem, kernel: bytes by kind. psi, psi_full:
    share of the last 10 s that some or all tasks were stalled on memory, in percent.
    """
    d = cg.dir
    out: dict = {}

    def put(key: str, value: object) -> None:
        if value is not None:
            out[key] = value

    if cg.version == 2:
        put("cur", _read_int(os.path.join(d, "memory.current"), read))
        put("peak", _read_int(os.path.join(d, "memory.peak"), read))
        put("swap", _read_int(os.path.join(d, "memory.swap.current"), read))
        _read_limit(os.path.join(d, "memory.max"), out, "max", read=read)
        ev = _read_events(os.path.join(d, "memory.events"), read)
        if ev:
            out["ev"] = ev
        stat = _flat_keyed(read(os.path.join(d, "memory.stat")))
        for key in ("anon", "file", "shmem", "kernel"):
            put(key, stat.get(key))
        psi = parse_pressure(read(os.path.join(d, "memory.pressure")))
        put("psi", psi.get("some"))
        put("psi_full", psi.get("full"))
        return out

    usage = _read_int(os.path.join(d, "memory.usage_in_bytes"), read)
    put("cur", usage)
    put("peak", _read_int(os.path.join(d, "memory.max_usage_in_bytes"), read))
    _read_limit(os.path.join(d, "memory.limit_in_bytes"), out, "max", V1_UNLIMITED, read)
    memsw = _read_int(os.path.join(d, "memory.memsw.usage_in_bytes"), read)
    if memsw is not None and usage is not None:
        out["swap"] = max(0, memsw - usage)
    ev = {}
    failcnt = _read_int(os.path.join(d, "memory.failcnt"), read)
    if failcnt is not None:
        ev["max"] = failcnt
    control = _flat_keyed(read(os.path.join(d, "memory.oom_control")))
    if "oom_kill" in control:
        ev["oom_kill"] = control["oom_kill"]
    if ev:
        out["ev"] = ev
    put("under_oom", control.get("under_oom"))
    stat = _flat_keyed(read(os.path.join(d, "memory.stat")))
    put("anon", stat.get("total_rss", stat.get("rss")))
    put("file", stat.get("total_cache", stat.get("cache")))
    put("shmem", stat.get("total_shmem", stat.get("shmem")))
    return out


def read_cgroup_static(cg: Cgroup) -> dict:
    """Settings that rarely change: read at start and again after the death.

    parents: for each parent cgroup its limit, memory.oom.group, and `alone`: 1 if its events
    are read without those of the cgroups below it, which takes Linux 5.2.
    """
    out: dict = {}
    if cg.version == 2:
        _read_limit(os.path.join(cg.dir, "memory.high"), out, "high")
        _read_limit(os.path.join(cg.dir, "memory.swap.max"), out, "swap_max")
        group = _read_int(os.path.join(cg.dir, "memory.oom.group"))
        if group is not None:
            out["oom_group"] = group
        parents = []
        for path in cg.ancestors:
            row: dict = {"dir": path, "alone": int(_events_file(path).endswith(".local"))}
            _read_limit(os.path.join(path, "memory.max"), row, "max")
            group = _read_int(os.path.join(path, "memory.oom.group"))
            if group is not None:
                row["oom_group"] = group
            parents.append(row)
        if parents:
            out["parents"] = parents
    else:
        swappiness = _read_int(os.path.join(cg.dir, "memory.swappiness"))
        if swappiness is not None:
            out["swappiness"] = swappiness
    return out


# ---------------------------------------------------------------------------- Linux /proc

_MEMINFO = re.compile(rb"^(MemTotal|MemAvailable|SwapTotal|SwapFree):\s+(\d+) kB", re.M)
_MEMINFO_KEYS = {
    b"MemTotal": "total",
    b"MemAvailable": "avail",
    b"SwapTotal": "swap_total",
    b"SwapFree": "swap_free",
}
_VMSTAT_OOM = re.compile(rb"^oom_kill (\d+)", re.M)


def _rise(before: int | None, now: int | None) -> int:
    return 0 if before is None or now is None else now - before


def _host_oom_kills(root: str) -> int | None:
    match = _VMSTAT_OOM.search(_read_bytes(_join(root, "/proc/vmstat")) or b"")
    return int(match.group(1)) if match else None


def read_host_linux(root: str = "/") -> dict:
    """Host memory: total, avail, swap_total, swap_free (bytes), oom_kill (count), psi."""
    proc = _join(root, "/proc")
    out: dict = {}
    for name, kb in _MEMINFO.findall(_read_bytes(os.path.join(proc, "meminfo")) or b""):
        out[_MEMINFO_KEYS[name]] = int(kb) * 1024
    kills = _host_oom_kills(root)
    if kills is not None:
        out["oom_kill"] = kills
    psi = parse_pressure(_read_text(os.path.join(proc, "pressure", "memory")))
    if "some" in psi:
        out["psi"] = psi["some"]
    return out


TREE_LIMIT = 1024  # processes that one reading of a tree counts at most


def read_tree_linux(pid: int, root: str = "/", limit: int = TREE_LIMIT) -> dict:
    """Resident memory of `pid` and its descendants.

    mem: bytes for the whole tree. child: bytes for `pid` alone. n: process count.
    top: the three largest processes as [pid, bytes, name], when there is more than one.
    more: True when the tree has more processes than were counted.
    """
    proc = _join(root, "/proc")
    try:
        page = os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError):
        page = 4096
    sizes: list[tuple[int, int]] = []
    queue = [pid]
    seen: set[int] = set()
    while queue and len(seen) < limit:
        current = queue.pop()
        if current in seen:
            continue
        seen.add(current)
        statm = _read_text(os.path.join(proc, str(current), "statm"))
        if statm is None:
            continue
        try:
            fields = statm.split()
            if int(fields[0]) > 0:  # all zeros: the process is exiting and has no memory
                sizes.append((int(fields[1]) * page, current))
        except (IndexError, ValueError):
            continue
        try:
            tasks = os.listdir(os.path.join(proc, str(current), "task"))
        except OSError:
            tasks = []
        for task in tasks:
            children = _read_text(os.path.join(proc, str(current), "task", task, "children"))
            for word in (children or "").split():
                if word.isdigit():
                    queue.append(int(word))
    if not sizes:
        return {}
    out: dict = {"mem": sum(s for s, _ in sizes), "n": len(sizes)}
    if not seen.issuperset(queue):
        out["more"] = True
    for size, current in sizes:
        if current == pid:
            out["child"] = size
    if len(sizes) > 1:
        top = sorted(sizes, reverse=True)[:3]
        out["top"] = [
            [p, s, (_read_text(os.path.join(proc, str(p), "comm")) or "?").strip()] for s, p in top
        ]
    return out


_PENDING = re.compile(r"^(?:SigPnd|ShdPnd):\s+([0-9a-fA-F]+)\s*$", re.M)


def read_dying(pid: int, root: str = "/") -> bool | None:
    """Has process `pid` been sent SIGKILL? None when that cannot be read.

    The signal is listed as pending until the process has been waited for, also while a
    process that was killed takes long to end, as under a tight CPU limit.
    """
    pending = _PENDING.findall(_read_text(_join(root, f"/proc/{pid}/status")) or "")
    bit = 1 << (signal.SIGKILL - 1)
    return any(int(signals, 16) & bit for signals in pending) if pending else None


_KMSG_OOM = re.compile(r"out of memory|oom-kill|oom_reaper|invoked oom-killer|Killed process", re.I)
KMSG_KILL = re.compile(
    r"(Memory cgroup out of memory|Out of memory)[^:]*: Killed process (\d+) \(([^)]*)\)"
)


def parse_kmsg(raw: bytes) -> tuple[float, str] | None:
    """(time, message) of one /dev/kmsg record ("prio,seq,usec,flags;message"). See
    `read_clocks` about that time, which is given in seconds here."""
    first = raw.split(b"\n", 1)[0].decode("utf-8", "replace")
    head, sep, message = first.partition(";")
    fields = head.split(",")
    if not sep or len(fields) < 3 or not fields[2].isdecimal():
        return None
    return int(fields[2]) / 1e6, message


def read_clocks() -> dict:
    """Linux: the clock to compare the times in the kernel log with.

    mono: CLOCK_MONOTONIC, in seconds since the machine started. The log goes by a clock that
    starts at the same moment, but which NTP does not correct on most machines. drift: by how
    much a clock without these corrections is ahead of `mono` by now. slept: seconds that the
    machine was suspended for since then, when it was. They are not in `mono`, and it depends
    on the kind of suspend whether the clock of the log has them.
    """
    try:
        mono = time.clock_gettime(time.CLOCK_MONOTONIC)
        drift = time.clock_gettime(time.CLOCK_MONOTONIC_RAW) - mono
        slept = time.clock_gettime(time.CLOCK_BOOTTIME) - mono
    except (AttributeError, OSError):
        return {}
    out = {"mono": round(mono, 3), "drift": round(drift, 3)}
    if slept >= 0.01:
        out["slept"] = round(slept, 3)
    return out


class KernelLog:
    """Reads kernel log lines about the OOM killer: those that appear after it was opened
    and, with `past`, those that the log still has from before."""

    def __init__(self, path: str = "/dev/kmsg", past: bool = False) -> None:
        self.fd = -1
        self.error: str | None = None
        try:
            self.fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
            if not past:
                os.lseek(self.fd, 0, os.SEEK_END)
        except OSError as exc:
            self.error = exc.strerror or str(exc)
            self.close()

    @property
    def readable(self) -> bool:
        return self.fd >= 0

    def read_new(self) -> list[tuple[float, str]]:
        """(time, line) for each line about the OOM killer that has come since the last call."""
        lines: list[tuple[float, str]] = []
        if self.fd < 0:
            return lines
        for _ in range(1000000):  # more than any log has
            try:
                raw = os.read(self.fd, 8192)
            except BlockingIOError:
                break
            except BrokenPipeError:
                continue  # older records were overwritten; the next read carries on
            except OSError as exc:
                self.error = exc.strerror or str(exc)
                self.close()
                break
            if not raw:
                break
            record = parse_kmsg(raw)
            if record is not None and _KMSG_OOM.search(record[1]):
                lines.append((record[0], record[1][:500]))
        return lines

    def close(self) -> None:
        if self.fd >= 0:
            try:
                os.close(self.fd)
            except OSError:
                pass
            self.fd = -1


# ---------------------------------------------------------------------------------- macOS


class _RUsageInfoV2(ctypes.Structure):
    _fields_ = [("ri_uuid", ctypes.c_uint8 * 16)] + [
        (name, ctypes.c_uint64)
        for name in (
            "ri_user_time",
            "ri_system_time",
            "ri_pkg_idle_wkups",
            "ri_interrupt_wkups",
            "ri_pageins",
            "ri_wired_size",
            "ri_resident_size",
            "ri_phys_footprint",
            "ri_proc_start_abstime",
            "ri_proc_exit_abstime",
            "ri_child_user_time",
            "ri_child_system_time",
            "ri_child_pkg_idle_wkups",
            "ri_child_interrupt_wkups",
            "ri_child_pageins",
            "ri_child_elapsed_abstime",
            "ri_diskio_bytesread",
            "ri_diskio_byteswritten",
        )
    ]


class MacProbe:
    """Process memory through libproc and host memory pressure through sysctl."""

    def __init__(self) -> None:
        self.libproc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
        self.libproc.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        self.libproc.proc_listchildpids.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
        self.libc = ctypes.CDLL(None, use_errno=True)

    def memory(self, pid: int) -> tuple[int, int] | None:
        """(resident bytes, physical footprint bytes) of one process."""
        info = _RUsageInfoV2()
        if self.libproc.proc_pid_rusage(pid, 2, ctypes.byref(info)) != 0:
            return None
        return int(info.ri_resident_size), int(info.ri_phys_footprint)

    def children(self, pid: int) -> list[int]:
        # With so many that some do not fit, `tree` stops counting before it needs them.
        buf = (ctypes.c_int * TREE_LIMIT)()
        count = self.libproc.proc_listchildpids(pid, buf, ctypes.sizeof(buf))
        return [int(p) for p in buf[: max(0, min(count, TREE_LIMIT))]]

    def sysctl_int(self, name: str) -> int | None:
        value = ctypes.c_uint64(0)
        size = ctypes.c_size_t(ctypes.sizeof(value))
        rc = self.libc.sysctlbyname(
            name.encode(), ctypes.byref(value), ctypes.byref(size), None, ctypes.c_size_t(0)
        )
        return int(value.value) if rc == 0 else None

    def tree(self, pid: int, limit: int = TREE_LIMIT) -> dict:
        """mem: footprint of the tree. rss: resident size of the tree. The rest as on Linux."""
        sizes: list[tuple[int, int, int]] = []
        queue = [pid]
        seen: set[int] = set()
        while queue and len(seen) < limit:
            current = queue.pop()
            if current in seen:
                continue
            seen.add(current)
            memory = self.memory(current)
            if memory is None:
                continue
            sizes.append((memory[1], memory[0], current))
            queue.extend(self.children(current))
        if not sizes:
            return {}
        out: dict = {
            "mem": sum(s[0] for s in sizes),
            "rss": sum(s[1] for s in sizes),
            "n": len(sizes),
        }
        if not seen.issuperset(queue):
            out["more"] = True
        for footprint, _rss, current in sizes:
            if current == pid:
                out["child"] = footprint
        if len(sizes) > 1:
            out["top"] = [[p, f, "?"] for f, _r, p in sorted(sizes, reverse=True)[:3]]
        return out

    def host(self) -> dict:
        """total: bytes of RAM. pressure: 1 normal, 2 warning, 4 critical. free_pct: percent."""
        out: dict = {}
        for key, name in (
            ("total", "hw.memsize"),
            ("pressure", "kern.memorystatus_vm_pressure_level"),
            ("free_pct", "kern.memorystatus_level"),
        ):
            value = self.sysctl_int(name)
            if value is not None:
                out[key] = value
        return out


# ------------------------------------------------------------------------- process start

PROC_PIDTBSDINFO = 3
BSDINFO_SIZE = 136  # sizeof(struct proc_bsdinfo)
BSDINFO_START = 120  # offset of pbi_start_tvsec; pbi_start_tvusec follows it


def _start_linux(pid: int, root: str) -> int | None:
    stat = _read_text(_join(root, f"/proc/{pid}/stat"))
    fields = stat.rsplit(")", 1)[-1].split() if stat else []
    return int(fields[19]) if len(fields) >= 20 and fields[19].isdigit() else None  # field 22


def _start_mac(pid: int) -> int | None:
    try:
        libproc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    except OSError:
        return None
    libproc.proc_pidinfo.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_int,
    ]
    buf = ctypes.create_string_buffer(BSDINFO_SIZE)
    if libproc.proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, buf, BSDINFO_SIZE) != BSDINFO_SIZE:
        return None
    sec = int.from_bytes(buf.raw[BSDINFO_START : BSDINFO_START + 8], sys.byteorder)
    usec = int.from_bytes(buf.raw[BSDINFO_START + 8 : BSDINFO_START + 16], sys.byteorder)
    return sec * 1_000_000 + usec


def process_start(pid: int, root: str = "/") -> int | None:
    """When process `pid` started: on Linux in clock ticks since the machine did, on macOS in
    microseconds since 1970. None if that cannot be read.

    It tells a process from a later one that was given the same pid. The kernel does not
    change it when the clock is set.
    """
    if sys.platform.startswith("linux"):
        return _start_linux(pid, root)
    if sys.platform == "darwin":
        return _start_mac(pid)
    return None


def read_shm(root: str = "/") -> list[int] | None:
    """Linux: [bytes used, bytes that fit] of /dev/shm, where it is a file system of its own."""
    path = _join(root, "/dev/shm")
    try:
        if os.stat(path).st_dev == os.stat(root).st_dev:
            return None
        st = os.statvfs(path)
    except OSError:
        return None
    total = st.f_blocks * st.f_frsize
    return [total - st.f_bfree * st.f_frsize, total] if total else None


def exit_readings(pid: int, root: str = "/") -> dict:
    """Linux: what there is to read about a process that has ended, until it is waited for.

    cpu: seconds of CPU time that its threads used. cpu_limit: its hard RLIMIT_CPU in
    seconds. as_limit, stack_limit: its RLIMIT_AS and RLIMIT_STACK in bytes. A limit that is
    not set is left out.
    """
    out: dict = {}
    stat = _read_text(_join(root, f"/proc/{pid}/stat"))
    if stat and ")" in stat:
        fields = stat.rsplit(")", 1)[1].split()
        try:
            ticks = int(fields[11]) + int(fields[12])  # fields 14 and 15 of the whole line
            out["cpu"] = ticks / os.sysconf("SC_CLK_TCK")
        except (IndexError, ValueError, OSError):
            pass
    import resource  # Windows has none, where the command line only says so

    for key, which, limit in (
        ("cpu_limit", resource.RLIMIT_CPU, 1),
        ("as_limit", resource.RLIMIT_AS, 0),
        ("stack_limit", resource.RLIMIT_STACK, 0),
    ):
        try:
            value = resource.prlimit(pid, which)[limit]
        except (AttributeError, OSError, ValueError):
            continue
        if value != resource.RLIM_INFINITY:
            out[key] = value
    return out


def libc_version() -> str | None:
    """Such as "glibc 2.41", or None where the C library is another one, as on Alpine."""
    try:
        return os.confstr("CS_GNU_LIBC_VERSION")
    except (OSError, ValueError):
        return None


# ------------------------------------------------------------------ where a pid is valid


def _boot_session() -> str | None:
    """macOS: an id that changes whenever the machine starts."""
    try:
        sysctlbyname = ctypes.CDLL(None, use_errno=True).sysctlbyname
    except (OSError, AttributeError):
        return None
    value = ctypes.create_string_buffer(64)
    size = ctypes.c_size_t(ctypes.sizeof(value))
    name = b"kern.bootsessionuuid"
    if sysctlbyname(name, value, ctypes.byref(size), None, ctypes.c_size_t(0)) != 0:
        return None
    return value.value.decode("ascii", "replace") or None


def pid_space(root: str = "/") -> dict[str, str | int | None]:
    """Where a process id of this moment means something: on this machine until its next
    start and, on Linux, in this pid namespace. A container has a namespace of its own.

    The kernel gives the number of a namespace that has ended to a later one, so a container
    often has the number of the container before it. A namespace lasts as long as its first
    process, and the start of that process tells the two apart.
    """
    boot = pid_ns = since = None
    if sys.platform == "darwin":
        boot = _boot_session()
    else:
        boot = (_read_text(_join(root, "/proc/sys/kernel/random/boot_id")) or "").strip() or None
        try:
            pid_ns = os.readlink(_join(root, "/proc/self/ns/pid"))
        except OSError:
            pid_ns = None
        since = _start_linux(1, root)
    host = socket.gethostname()
    return {"host": host, "boot_id": boot, "pid_ns": pid_ns, "pid_ns_start": since}


# ------------------------------------------------------------------------------------ GPU

NVIDIA_FIELDS = "index,memory.used,memory.total,utilization.gpu"


def nvidia_smi_command(interval: float) -> list[str] | None:
    """Command line that prints one CSV line per GPU every `interval` seconds."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    return [
        exe,
        f"--query-gpu={NVIDIA_FIELDS}",
        "--format=csv,noheader,nounits",
        "-lms",
        str(max(100, int(interval * 1000))),
    ]


def parse_nvidia_line(line: str) -> list[int | None] | None:
    """Parse "0, 1234, 24564, 87" into [index, used MiB, total MiB, utilisation %]."""
    parts = [p.strip() for p in line.split(",")]
    if len(parts) != 4 or not parts[0].isdigit():
        return None
    values: list[int | None] = [int(parts[0])]
    for part in parts[1:]:
        try:
            values.append(int(float(part)))
        except ValueError:
            values.append(None)  # "[N/A]" and "[Not Supported]"
    return values


# ------------------------------------------------------------------------------- bundling


class Probe:
    """The readers that apply on this machine, behind one sample() call."""

    def __init__(self, cgroup_dir: str | None = None, root: str = "/", keep: int = KEPT) -> None:
        self.root = root
        self.files = KeptFiles(keep)
        self.notes: list[str] = []
        self.linux = sys.platform.startswith("linux")
        self.mac: MacProbe | None = None
        self.cgroup: Cgroup | None = None
        self.kernel_log: KernelLog | None = None
        self.oom_kills: dict[str, int] = {}  # as counted by the cgroup and on the host
        self.oom_killed = False  # one of the two has risen with the last reading
        self.oom_elsewhere = 0  # by how much more the second one has
        self.apart: str | None = None  # the cgroup that the command has moved to
        self.looked: list[float] = []  # when that was looked up first, and when last
        self.mem_kind = "rss"
        if cgroup_dir:
            self.cgroup = cgroup_from_dir(cgroup_dir)
            if self.cgroup is None:
                self.notes.append(f"no cgroup memory files in {cgroup_dir}")
        elif self.linux:
            self.cgroup = locate_cgroup("self", root)
        parents = self.cgroup.ancestors if self.cgroup is not None else []
        self.parents = [os.path.join(path, _events_file(path)) for path in parents]
        if self.linux:
            self.kernel_log = KernelLog(_join(root, "/dev/kmsg"))
        elif sys.platform == "darwin":
            try:
                self.mac = MacProbe()
                self.mem_kind = "footprint"
            except (OSError, AttributeError) as exc:
                self.notes.append(f"libproc not usable: {exc}")

    def host(self) -> dict:
        if self.linux:
            return read_host_linux(self.root)
        if self.mac is not None:
            return self.mac.host()
        return {}

    def environment(self) -> dict:
        """Readings that do not depend on the child: the cgroup, the host and the clocks.

        above: how often each parent cgroup has hit its limit, nearest first.
        """
        out: dict = {}
        if self.cgroup is not None:
            out["cg"] = read_cgroup(self.cgroup, self.files.read)
            if self.parents:
                events = [_read_events(path, self.files.read) for path in self.parents]
                out["above"] = [counts.get("oom") for counts in events]
        host = self.host()
        if host:
            out["host"] = host
        if self.linux:
            out.update(read_clocks())
        before = self.oom_kills
        now = {"cg": (out.get("cg") or {}).get("ev") or {}, "host": host}
        self.oom_kills = {k: row["oom_kill"] for k, row in now.items() if "oom_kill" in row}
        job, machine = (_rise(before.get(k), self.oom_kills.get(k)) for k in ("cg", "host"))
        self.oom_killed, self.oom_elsewhere = bool(job or machine), max(0, machine - job)
        return out

    def oom_counts(self) -> list[int | None]:
        """How many OOM kills the job's cgroup and the machine have counted by now."""
        job = None
        if self.cgroup is not None:
            name = "memory.events" if self.cgroup.version == 2 else "memory.oom_control"
            text = self.files.read(os.path.join(self.cgroup.dir, name))
            job = _flat_keyed(text).get("oom_kill")
        return [job, _host_oom_kills(self.root) if self.linux else None]

    def sample(self, pid: int) -> dict:
        """One sample. The size of the job comes first and the counters come last.

        dying: when an OOM-kill counter has just risen, whether `pid` had been sent SIGKILL
        by then. The kernel counts first and sends the signal at once after that.
        apart: the cgroup of `pid` when it was last looked up and these readings were not
        about that one. within: they were, for a `pid` that had been sent SIGKILL when the
        machine had counted an OOM kill, and this cgroup had not.
        """
        out: dict = {}
        if self.linux:
            out.update(read_tree_linux(pid, self.root))
            shm = read_shm(self.root)
            if shm is not None:
                out["shm"] = shm
            self._look_for_a_move(pid)
            if self.apart is not None:
                out["apart"] = self.apart
        elif self.mac is not None:
            out.update(self.mac.tree(pid))
        out.update(self.environment())
        if self.oom_killed:
            dying = read_dying(pid, self.root)
            if dying is not None:
                out["dying"] = dying
            if dying and self.oom_elsewhere and self.apart is None:
                self._look_again(pid, out)
        return out

    def _look_again(self, pid: int, out: dict) -> None:
        """Can it have been `pid` that the kernel killed, when the machine has counted an OOM
        kill and this cgroup has not?

        The cgroup is read before the machine, and the kill can have come in between. The kernel
        counts in both places before it sends the signal, so by now this cgroup would have it.
        """
        if self.cgroup is None:
            return
        out["cg"] = read_cgroup(self.cgroup, self.files.read)
        count = out["cg"].get("ev", {}).get("oom_kill")
        self.oom_elsewhere = max(0, self.oom_elsewhere - _rise(self.oom_kills.get("cg"), count))
        if count is not None:
            self.oom_kills["cg"] = count
        if self.oom_elsewhere:
            found = self._whereabouts(pid)
            out.update(found)
            self.apart = found.get("apart")  # one that needs long to die takes more samples

    def _look_for_a_move(self, pid: int) -> None:
        """Look up whether `pid` has left whykilled's cgroup, as the command of `systemd-run
        --scope` does. The time between two looks doubles: most that move do so as they start.
        """
        cg = self.cgroup
        if cg is None or cg.source == "override":
            return
        now = time.monotonic()
        first, last = self.looked or (now, now)
        if self.looked and now < last + (last - first) + 0.4:
            return
        self.looked = [first, now]
        if _listed(cg.leaf or cg.dir, pid):
            self.apart = None
        elif found := self._whereabouts(pid):  # it stays where it was when nothing tells
            self.apart = found.get("apart")

    def whereabouts_at_the_end(self, pid: int) -> dict:
        """`apart` or `within`, as in a sample, for a command that has ended and that nobody
        has collected yet.

        It is looked up when an OOM kill may have ended the command: one that the machine has
        counted and whykilled's cgroup has not. The command may have moved since the last look,
        or that kill was one of another process.
        """
        if self.apart is not None:
            return {"apart": self.apart}
        job, machine = self.oom_counts()
        was_job, was_machine = (self.oom_kills.get(key) for key in ("cg", "host"))
        rise = _rise(was_machine, machine) - _rise(was_job, job)
        return self._whereabouts(pid) if self.oom_elsewhere + rise > 0 else {}

    def _whereabouts(self, pid: int) -> dict:
        """`within` when the numbers read here include process `pid`, and otherwise `apart`
        with its cgroup. Nothing when that is not known.

        This file is not one to read with every sample. The kernel took up to 13 s for it on a
        machine where other containers came and went, and whykilled can pass no signal on then.
        """
        cg = self.cgroup
        if cg is None or cg.source == "override":
            return {}
        text = _read_text(_join(self.root, f"/proc/{pid}/cgroup"))
        path = parse_proc_cgroup(text)[cg.version - 1] if text else None
        if path is None or (cg.version == 1 and path == "/"):
            return {}  # on v1 a process that has ended is shown in the root
        path = path.removesuffix(" (deleted)")
        return {"within": True} if cg.covers(path) else {"apart": path}

    def static(self) -> dict:
        return read_cgroup_static(self.cgroup) if self.cgroup is not None else {}

    def close(self) -> None:
        self.files.close()
        if self.kernel_log is not None:
            self.kernel_log.close()
