"""Turn a record into a likely cause, with the evidence for it.

`classify` goes by the record alone, except for a run without an end. There it looks up
whether the processes of the run are still there, and what the machine's kernel has counted
and logged since. It never claims more than these show: every cause is "likely", every
evidence line quotes a number, and what could not be seen is listed next to it.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from functools import cached_property
from itertools import chain

from .probes import KMSG_KILL, KernelLog, pid_space, process_start, read_host_linux
from .record import AWAY, BESIDE, HERE, PyRecord, Record, pid_alive, place_of
from .text import fmt_bytes, fmt_clock, fmt_command, fmt_pct, fmt_secs

SIGKILL = 9
OOM_WINDOW = 30.0  # seconds before the end in which an OOM kill may have to do with it
OOM_NEAR = 10.0  # seconds: an ordinary exit this soon after an OOM kill may come from it
LAUNCHER = 5.0  # seconds after which a command surely has left when what it waited for is killed
# Whom did an OOM kill hit? Where the kernel's word on it (`dying` in the sample) is missing,
# a process has survived it when its stack is sampled this many seconds after the kill, or
# when it still holds its memory this many seconds after.
ALIVE_STACK, ALIVE_MEMORY = 0.2, 1.0
DYING = 2.0  # seconds a killed process needs at most to be gone, if nothing else tells
# The kernel writes a core dump before the process ends. That hardly ever takes longer than these
# seconds, even on a machine with far too much to do, and one more for so many bytes of memory.
CORE_DUMP, CORE_SPEED = 60.0, 50 << 20
NEAR_LIMIT = 0.9  # share of the limit that counts as "at the limit"
TREND_STEP = 32 << 20  # bytes: memory changes smaller than this are not called growth
# The signals that ask a program to stop, and how the C library describes them.
STOP_SIGNALS = {
    "SIGTERM": "Terminated",
    "SIGINT": "Interrupt",
    "SIGHUP": "Hangup",
    "SIGQUIT": "Quit",
}
SURE_STOPS = ("SIGTERM", "SIGINT")
# Some programs take the others for something else.
OTHER_USE = {"SIGHUP": "reading their settings again", "SIGQUIT": "printing their stacks"}
STOP_CLUSTER = 60.0  # stop signals closer together than this are one stop attempt
TEARDOWN = 2.0  # seconds before the end in which a shrinking sample shows a dying process
RECENT = 3.0  # seconds before the end searched for the tightest host memory reading
PRESSURE_AVAIL = 0.10  # host MemAvailable under this share of RAM counts as running out
PRESSURE_SWAP = 0.10  # so does swap with less than this share left
SWAP_SHARE = 0.05  # unless the job's cgroup held less of the swap than this
PRESSURE_PSI = 40.0  # and tasks stalled on memory for this percentage of the last 10 s
OOM_SHARE = 0.5  # share of the host's used memory a job must hold to be named a memory victim
GRACE_HIGH = 120.0  # seconds: a stop request this close before SIGKILL is surely its first step
STOP_PROMPT = 2.0  # seconds: SIGTERM or SIGINT this close before an ordinary exit led to it
GRACE_MAX = 900.0  # seconds: one further back is not counted as the first step of the kill
# Seconds of stack samples after whykilled's last entry that show that the job ran on, unless
# whykilled was that slow before: this many of its longest recent waits between two samples.
OUTLIVED, OUTLIVED_WAITS = 5.0, 3.0
STANDSTILL = 60.0  # seconds that whykilled may have stood still for, where memory is short
AT_ONCE = 1.0  # seconds: a record that stops this soon after a stop signal shows no grace period
SOON = 60.0  # seconds: an OOM kill on the machine this soon after the last sample may be ours
REACTION = 5.0  # seconds: a stop request this soon after an OOM kill is an answer to it
# How far the clock of the kernel log can be off from CLOCK_MONOTONIC: this many seconds, and
# what NTP has corrected since the machine started. Where the record does not say how much that
# was, this share of the time is the most.
LOG_OFF, LOG_DRIFT = 1.0, 500e-6
# The processes of a run in another container or on another machine cannot be looked up. It
# writes an entry per interval while it goes on, so it counts as over after this many seconds
# and intervals without one. A network file system can hold entries back for a while.
SILENCE = {BESIDE: (5.0, 10), AWAY: (90.0, 20)}

# Default waits between the stop signal and SIGKILL, from each tool's documentation.
GRACE_DEFAULTS = (
    (10.0, "`docker stop` (10 s)"),
    (30.0, "Kubernetes pods (terminationGracePeriodSeconds, 30 s) and Slurm (KillWait, 30 s)"),
    (90.0, "systemd units (TimeoutStopSec, 90 s)"),
)

# The PID namespace of the machine itself, which has this number on every Linux.
MACHINE_PID_NS = "pid:[4026531836]"

# Address space that the sampler's thread takes where the C library is glibc: the heap that
# glibc reserves for a thread, and its stack, which is as large as `ulimit -s` says, or this
# without a limit. Little of that is memory in use, but `ulimit -v` counts all of it.
THREAD_HEAP, THREAD_STACK = 64 << 20, 2 << 20

CRASH_SIGNALS = {
    "SIGSEGV": "an invalid memory access in native code",
    "SIGBUS": "a bus error: a bad address, or a memory-mapped file that shrank or ran out of space",
    "SIGABRT": "abort(): a failed assertion, an uncaught C++ exception or detected heap corruption",
    "SIGFPE": "an arithmetic error in native code",
    "SIGILL": "an illegal instruction: a binary built for a newer CPU, or corrupted code",
}
OTHER_SIGNALS = {
    "SIGINT": "an interrupt, usually Ctrl-C",
    "SIGHUP": "a hangup: the terminal or session it belonged to went away",
    "SIGQUIT": "a quit request, usually Ctrl-\\",
    "SIGPIPE": "a write to a pipe or socket whose reader had gone",
    "SIGXCPU": "a CPU time limit (ulimit -t or a batch system)",
    "SIGXFSZ": "a file size limit",
    "SIGALRM": "a timer that went off with no handler installed",
    "SIGUSR1": "a user-defined signal with no handler installed",
    "SIGUSR2": "a user-defined signal with no handler installed",
}
# Signal numbers that are the same on Linux and macOS, used to read exit codes above 128.
SIGNAL_NUMBERS = {
    1: "SIGHUP",
    2: "SIGINT",
    3: "SIGQUIT",
    4: "SIGILL",
    6: "SIGABRT",
    8: "SIGFPE",
    9: "SIGKILL",
    11: "SIGSEGV",
    13: "SIGPIPE",
    14: "SIGALRM",
    15: "SIGTERM",
    24: "SIGXCPU",
    25: "SIGXFSZ",
}
LINUX_SIGNAL_NUMBERS = {7: "SIGBUS", 10: "SIGUSR1", 12: "SIGUSR2"}
MACOS_SIGNAL_NUMBERS = {10: "SIGBUS", 30: "SIGUSR1", 31: "SIGUSR2"}

# How a program begins to report the error of its own that ends it: Python, Go, Rust, Java.
OWN_ERROR = re.compile(
    r"Traceback \(most recent call last\):\s*$|^(?:panic|fatal error): "
    r"|^thread '.*' (?:\(\d+\) )?panicked at |^Exception in thread \""
)

# Commands that wait for a process which runs where this run cannot observe it.
REMOTE_CLIENTS = {
    "docker": "inside the container",
    "podman": "inside the container",
    "nerdctl": "inside the container",
    "docker-compose": "inside a container",
    "kubectl": "in the pod",
    "oc": "in the pod",
    "ssh": "on the remote host",
    "srun": "in the Slurm step",
}

# What a line of output says about the end. The kinds: "gpu"; "alloc", a memory allocation
# that failed; "heap", a JavaScript heap that is full; "shm", shared memory; "worker", a
# process of the job that was killed, or that may have been; and "crashed", one that ended
# with another signal.
OUTPUT_HINTS = (
    (
        "gpu",
        re.compile(r"CUDA out of memory|OutOfMemoryError: CUDA|torch\.(?:cuda\.)?OutOfMemoryError"),
        "the output reports CUDA out of memory: the GPU ran out, which raises an exception "
        "and is not a kill",
    ),
    (
        "worker",
        re.compile(
            r"DataLoader worker \(pid(?:\(s\))? [\d, ]+\) "
            r"(?:is killed by signal: Killed|exited unexpectedly)"
        ),
        "PyTorch reports that a DataLoader worker process died",
    ),
    (
        "crashed",
        re.compile(r"DataLoader worker \(pid(?:\(s\))? [\d, ]+\) is killed by signal: (?!Killed)"),
        "PyTorch reports that a DataLoader worker process died",
    ),
    (
        "worker",
        re.compile(r"BrokenProcessPool|TerminatedWorkerError"),
        "the output reports that a worker process died abruptly",
    ),
    (
        "worker",
        re.compile(
            r"died with <Signals\.SIGKILL|Signal 9 \(SIGKILL\) received by PID"
            r"|line \d+: +\d+ Killed\b|^make(?:\[\d+\])?: \*\*\* .*(?:Killed|Error 137)\s*$"
        ),
        "the output reports that a process of the job was killed by SIGKILL",
    ),
    (
        "alloc",
        re.compile(r"\bMemoryError\b"),
        "the output shows a Python MemoryError: an allocation failed inside the process",
    ),
    (
        "alloc",
        re.compile(r"std::bad_alloc|Cannot allocate memory"),
        "the output shows a failed memory allocation",
    ),
    (
        "heap",
        re.compile(r"JavaScript heap out of memory"),
        "the output reports that the JavaScript heap is full",
    ),
    (
        "shm",
        re.compile(r"insufficient shared memory|out of shared memory"),
        "the output suspects a lack of shared memory",
    ),
)

TITLES = {
    "oom-cgroup": "cgroup out-of-memory kill",
    "oom-host": "host out-of-memory kill",
    "oom-unattributed": "out-of-memory kill (the limit that was hit is not visible from here)",
    "term-then-kill": "stop request, then SIGKILL after the grace period",
    "cpu-limit": "CPU time limit of the process (RLIMIT_CPU)",
    "sigkill": "SIGKILL sent by a process, with no memory pressure",
    "pressure-kill": "SIGKILL sent by a process while memory was running out",
    "vanished": "everything was stopped at once, with no warning and no memory pressure",
    "supervisor-gone": "whykilled was stopped, but the job ran on",
    "sigterm": "ended by SIGTERM, a request to stop",
    "stopped": "stopped on request",
    "crash": "crash in native code",
    "signal": "ended by a signal",
    "exit-code": "exited by itself with an error code",
    "ok": "exited normally",
    "running": "still running",
    "unknown": "unknown",
}

CHECK_OOM_CGROUP = [
    "Raise the memory limit or lower the job's peak memory use.",
    "To confirm from outside: `kubectl describe pod <pod>` (Reason: OOMKilled), "
    "`docker inspect -f '{{.State.OOMKilled}}' <container>` (Docker misses some of these kills "
    "and says `false`), or on the host `dmesg -T | grep -i 'killed process'`.",
]
CHECK_OOM_HOST = [
    "On the host, `dmesg -T | grep -i -E 'out of memory|killed process'` names the victim "
    "and shows which processes held the memory.",
    "Other jobs on the same machine may have used the memory: check what else was running.",
]
CHECK_STOP = [
    "Find who stopped the job: `docker events`, `kubectl describe pod <pod>`, scheduler "
    "records such as `sacct -j <jobid>`, a job time limit, a spot or preemption notice.",
    "To leave cleanly next time, handle the stop signal and exit within the grace period.",
]
CHECK_EXTERNAL = [
    "Something sent SIGKILL without a warning: `kill -9`, `docker kill`, a watchdog or job "
    "runner timeout, a platform limit on time or spend, or the job's own code. The "
    "platform's event log or the parent process's log is where the sender shows up.",
]
CHECK_PRESSURE = [
    "A userspace memory watchdog kills with a plain SIGKILL before the kernel's OOM killer "
    "acts: `journalctl -u systemd-oomd`, `journalctl -u earlyoom`, or the log of the "
    "framework that started the process (Ray's memory monitor, Dask's nanny, a batch "
    "system's memory enforcement).",
    "Lower the job's peak memory use, or give it more memory.",
]
CHECK_CLIENT = [
    "Run whykilled inside the container or on the remote host, around the job itself: "
    "`docker run ... whykilled run -- python train.py`.",
    "`kubectl describe pod <pod>` (Reason: OOMKilled) and `docker inspect -f "
    "'{{.State.OOMKilled}}' <container>` tell of a kill at a memory limit. Docker misses some of "
    "them, so its `false` rules none out.",
]
CHECK_CPU = [
    "Look for the limit where the job starts: `ulimit -t` in the shell, a batch system's CPU "
    "time limit, or the cpu lines in /etc/security/limits.conf. It counts CPU time of one "
    "process with all its threads, so a process with many threads reaches it early.",
]
CHECK_ALLOC = [
    "A request for memory is refused when it goes over a limit on the process (`ulimit -v`) "
    "or over the kernel's commit limit (`sysctl vm.overcommit_memory` is 2), and when it is "
    "larger than the machine could ever give: check the size that was asked for.",
]
CHECK_HEAP = [
    "`node --max-old-space-size=<MiB>` sets the size of the heap, also in the variable "
    "NODE_OPTIONS. When more room only delays the end, the program keeps objects that it no "
    "longer needs.",
]
CHECK_NATIVE = [
    "To see where in the native code it crashed, run it under a debugger such as gdb or lldb, "
    "or let it leave a core dump (`ulimit -c unlimited`).",
]
CHECK_CORE = [
    "The kernel made a core dump of the crash. To see where in the native code it was, open that "
    "in a debugger such as gdb or lldb. /proc/sys/kernel/core_pattern names the file, or after a "
    "`|` the program on the host that got the dump. Where that is systemd-coredump, `coredumpctl "
    "debug` opens the last one. Ubuntu's apport often keeps none: run the job once more after "
    "`ulimit -c unlimited` then, or under the debugger.",
]
CHECK_CORE_MAC = [
    "The crash left a core dump. To see where in the native code it was, open that in lldb. macOS "
    "keeps them in /cores.",
]
CHECK_STACK = [
    "Look for a very deep recursion. `ulimit -s` shows how large the stack of the main thread can "
    "get, in KiB. If the job gets through after `ulimit -s 1000000`, that was it.",
]
CHECK_SHM = [
    "Look at `df -h /dev/shm` while the job runs. Docker gives a container 64 MiB there "
    "unless it is started with `--shm-size` or `--ipc=host`. PyTorch DataLoader workers pass "
    "their batches through it.",
]
CHECK_APART = [
    "Start whykilled inside the cgroup of the job, and the report shows the memory and the "
    "limit there: `systemd-run --scope -p MemoryMax=2G whykilled run -- python train.py`.",
]
CHECK_OOM_STOP = [
    "systemd stops a unit when the kernel kills one of its processes for memory: "
    "`systemctl show -p OOMPolicy <unit>` says `stop` then. `OOMPolicy=continue` in the unit "
    "leaves the other processes running.",
]
CHECK_VANISHED = [
    "Check the platform's events for this job: a forced kill, a time or spend limit, "
    "a node failure or a reboot.",
]


@dataclass
class Diagnosis:
    cause: str
    title: str
    headline: str
    summary: str
    confidence: str | None = None  # "high", "medium" or "low"
    evidence: list[str] = field(default_factory=list)
    unseen: list[str] = field(default_factory=list)  # what could not be observed
    checks: list[str] = field(default_factory=list)  # what to look at next
    facts: dict = field(default_factory=dict)
    # For a run in another container that seems to go on: when that will be certain, in seconds.
    settles_in: float | None = None


@dataclass
class _Counter:
    first: int
    last: int
    rise_t: float | None = None  # time of the reading that showed the last rise
    since: float = 0.0  # and of the reading before that one

    @property
    def rise(self) -> int:
        return self.last - self.first


@dataclass
class _Kill:
    """An OOM kill that the kernel log tells of."""

    t: float  # when, by the clock of the record. With `late`, the earliest that it can have been
    kind: str  # "Memory cgroup out of memory" or "Out of memory"
    pid: int
    name: str
    line: str
    late: bool  # it came after the last sample of a run that left no end


def _kill(line: str, t: float, late: bool = False) -> _Kill | None:
    match = KMSG_KILL.search(line)
    if match is None:
        return None
    return _Kill(t, match.group(1), int(match.group(2)), match.group(3), line, late)


@dataclass
class _Later:
    """What the kernel has done since the last reading of a run that left no end."""

    first: int  # the machine's count of OOM kills in that reading
    last: int  # and now
    seconds: float  # between the two
    log: list[_Kill] | None  # these kills, if the kernel log can be read and has them all

    @property
    def kills(self) -> int:
        return self.last - self.first

    def line(self) -> str:
        name, span = "/proc/vmstat oom_kill", fmt_secs(self.seconds)
        if not self.kills:
            return (
                f"{name} is still {self.last} now, {span} after the last sample: the kernel's OOM "
                "killer has killed nothing on this machine since, this job included"
            )
        # The count is not one of processes: a group kill counts its first victim twice.
        return (
            f"{name} has risen from {self.first} to {self.last} since the last sample: the "
            f"kernel's OOM killer has acted on this machine in the {span} up to now"
        )


def _values(
    readings: list[tuple[float, dict]], group: str | None, key: str | int
) -> list[tuple[float, int]]:
    """The readings of one counter: (time, count)."""
    values = []
    for t, row in readings:
        source = row.get(group) if group else row
        if isinstance(source, dict) and isinstance(source.get(key), int):
            values.append((t, source[key]))
    return values


def _counter(values: list[tuple[float, int]]) -> _Counter | None:
    if not values:
        return None
    counter = _Counter(values[0][1], values[-1][1])
    for (before, old), (t, new) in zip(values, values[1:], strict=False):
        if new > old:
            counter.rise_t, counter.since = t, before
    return counter


def _signals(rec: Record) -> list[dict]:
    """The signals that whykilled received, each with what became of it, and with the OOM
    kills that had been counted when it came."""
    more: dict[int, dict] = {}
    for ev in rec.all("passed") + rec.all("counted"):
        if ev.get("n") is not None:
            row = {key: ev[key] for key in ("scope", "to", "tty", "kills") if key in ev}
            more.setdefault(ev["n"], {}).update(row)
    return [{**ev, **more.get(ev.get("n"), {})} for ev in rec.all("signal")]


class _View:
    """Numbers pulled out of a record once, for the rules below."""

    def __init__(self, rec: Record, now: float | None) -> None:
        self.rec = rec
        self.meta = rec.meta
        self.now = time.time() if now is None else now
        # From the start of the command. whykilled's own can take long on a busy machine.
        self.start = (rec.first("spawn") or {}).get("t", rec.started)
        self.exit = rec.exit
        self.last_t = rec.last_activity()
        self.end = self.exit["t"] if self.exit and "t" in self.exit else self.last_t
        # Rounded once here, so the headline, `list` and the JSON facts show the same value.
        self.duration = (
            round(self.end - self.start, 3)
            if self.end is not None and self.start is not None
            else None
        )
        self.linux = str(self.meta.get("platform", "")).startswith("linux")
        self.mac = self.meta.get("platform") == "darwin"
        self.baseline = rec.first("baseline") or {}
        self.final = rec.final or {}
        cgroup = self.meta.get("cgroup")
        self.cgroup: dict | None = cgroup if isinstance(cgroup, dict) else None
        self.own = self.cgroup is None or bool(self.cgroup.get("own", True))
        self.v1 = self.cgroup is not None and self.cgroup.get("version") == 1

        self.readings = [r for r in (self.baseline, *rec.samples, self.final) if "t" in r]
        self.cg = [(r["t"], r["cg"]) for r in self.readings if isinstance(r.get("cg"), dict)]
        self.host = [(r["t"], r["host"]) for r in self.readings if isinstance(r.get("host"), dict)]
        # Readings taken while the command was alive: the state just before the end.
        self.live_cg = [(s["t"], s["cg"]) for s in rec.samples if isinstance(s.get("cg"), dict)]
        self.live_host = [
            (s["t"], s["host"]) for s in rec.samples if isinstance(s.get("host"), dict)
        ]
        self.host_kills = _counter(_values(self.host, None, "oom_kill"))
        # The cgroup of the command, when the numbers in the record are not about that one.
        self.apart, self.within = self._whereabouts()
        if self.apart is not None:
            self.cg = self.live_cg = []
        self.cg_kills = _counter(_values(self.cg, "ev", "oom_kill"))
        self.cg_ooms = _counter(_values(self.cg, "ev", "oom"))
        self.cg_max = _counter(_values(self.cg, "ev", "max"))
        # The counter to go by: the machine's when the job's cgroup has none.
        self.kills = self.cg_kills if self.cg_kills is not None else self.host_kills
        self.signals = _signals(rec)
        self.place = place_of(self.meta)
        self.running = self._running()
        self.kill_time = self._kill_time()

    def _whereabouts(self) -> tuple[str | None, bool]:
        """See Probe.sample() about `apart` and `within`."""
        ex, samples = self.exit or {}, self.rec.samples
        if ex.get("within") or any(sample.get("within") for sample in samples):
            return None, True
        return ex.get("apart") or (samples[-1].get("apart") if samples else None) or None, False

    @cached_property
    def dying_then(self) -> bool:
        """Had the command been sent SIGKILL when the machine counted an OOM kill which the
        job's cgroup did not count?"""
        kills, host = self.cg_kills, self.host_kills
        if kills is None or host is None or not self.dying(host):
            return False
        return (kills.rise_t or 0.0) < (host.rise_t or 0.0)

    @cached_property
    def unplaced(self) -> bool:
        """And can that have been the command itself? It can when nothing tells whether it was
        still in that cgroup. cgroup v1 does not say so of a process that has ended."""
        return self.dying_then and not self.within and self.spared is None

    @cached_property
    def later(self) -> _Later | None:
        """What this machine tells about OOM kills since a run stopped without an end. None
        on another machine, after a restart, and where the kernel does not count them."""
        rows = [r for r in self.readings if isinstance((r.get("host") or {}).get("oom_kill"), int)]
        if self.exit is not None or self.running or self.place == AWAY or not rows:
            return None
        then, now = rows[-1]["host"]["oom_kill"], read_host_linux().get("oom_kill")
        if now is None or now < then:
            return None
        log = self._logged_since(rows[-1], now - then) if now > then else []
        return _Later(then, now, max(0.0, self.now - rows[-1]["t"]), log)

    def _logged_since(self, reading: dict, count: int) -> list[_Kill] | None:
        """The last `count` OOM kills in the kernel log, when all of them came after this
        reading. None when the log cannot be read, or lacks one of them.

        Each kill has one line there. When the last ones are too few, or one of them is older,
        there is a line missing.
        """
        mono = reading.get("mono")
        if mono is None:
            return None
        log = KernelLog(past=True)
        lines = log.read_new()
        log.close()
        off = LOG_OFF + abs(reading.get("drift", LOG_DRIFT * mono))
        began = self._seen(reading["t"])
        kills = [kill for at, line in lines if (kill := _kill(line, at - mono, late=True))]
        kills = kills[-count:]
        if len(kills) < count or kills[0].t < -off:
            return None
        for kill in kills:
            kill.t = began + max(0.0, kill.t - off - reading.get("slept", 0.0))
        return kills

    @cached_property
    def log(self) -> list[_Kill]:
        """The OOM kills that the kernel log tells of, from the start of the run to shortly
        after it. A later one has nothing to do with it, whatever its process id."""
        found = [_kill(str(ev.get("line", "")), ev["t"]) for ev in self.rec.all("kmsg")]
        late = self.later.log if self.later is not None and self.later.log else []
        near = [kill for kill in late if kill.t <= (self.last_t or 0.0) + SOON]
        return [kill for kill in found if kill is not None] + near

    @cached_property
    def pids(self) -> set[int]:
        """The processes of the job that the record knows."""
        pids = {self.rec.child_pid, *self.rec.py, *self.rec.unread}
        for sample in self.rec.samples:
            pids.update(row[0] for row in sample.get("top") or [] if row)
        return {pid for pid in pids if isinstance(pid, int)}

    def whose(self, kill: _Kill) -> str | None:
        """Whom the kernel killed there: "command", "whykilled", "job" for another process of
        the job, or None when it is not one of these, as far as the log and the record tell."""
        if not self.log_pids:
            return None
        if kill.pid == self.rec.child_pid:
            return "command"
        if kill.late and kill.pid == self.meta.get("supervisor_pid"):
            return "whykilled"
        python = self.rec.py.get(kill.pid)
        if python is not None and python.exit_t is not None and python.exit_t < kill.t - AT_ONCE:
            return None  # that one had left by itself, and another process got its id
        return "job" if kill.pid in self.pids else None

    def killed(self, *whom: str, since: float = 0.0, until: float = 1e12) -> _Kill | None:
        """The last OOM kill of one of these that the kernel log tells of in this time. Those
        that are named first go first."""
        rows = [(self.whose(kill), kill) for kill in self.log if since <= kill.t <= until]
        return next((k for who in whom for w, k in reversed(rows) if w == who), None)

    def logged(self, counter: _Counter | None) -> list[_Kill]:
        """The lines of the kernel log about the last rise of this OOM-kill counter. The kernel
        counts first and writes the line then, and whykilled reads the log after the counters.
        So a line that came too late for one reading is in the record with the next one."""
        if counter is None or counter.rise_t is None:
            return []
        following = [r["t"] for r in self.readings if r["t"] > counter.rise_t]
        until = self._seen(following[0]) + AT_ONCE if following else float("inf")
        return [k for k in self.log if not k.late and counter.since <= k.t <= until]

    @cached_property
    def spared(self) -> _Kill | None:
        """A line of the kernel log that names another process, when the log shows that the OOM
        killer did not kill the command during the run. It shows that when it has a line for
        each kill that the machine has counted."""
        lines = [kill for kill in self.log if not kill.late]
        if not lines or not self.log_pids or self.host_kills is None:
            return None
        if len(lines) < self.host_kills.rise or any(self.whose(k) == "command" for k in lines):
            return None
        return lines[-1]

    @cached_property
    def acted(self) -> bool | None:
        """Can the kernel's OOM killer have ended a run that left no end? Not when it has killed
        nothing on this machine since, or by the kernel log only others, or only much later.
        None: not known."""
        if self.later is None:
            return None
        if self.later.log is None:
            return True
        near = [kill for kill in self.log if kill.late]
        if self.log_pids:
            return any(self.whose(kill) in ("command", "whykilled") for kill in near)
        return bool(near)

    @property
    def soon(self) -> bool:
        """And did it act within a minute of the last sample? The log tells when it did."""
        if self.later is None or not self.acted:
            return False
        return bool(self.later.log) or self.later.seconds <= SOON

    def cleared(self) -> str:
        """Why the kernel's OOM killer did not end the run, when `acted` is False."""
        if self.later is None or not self.later.log:
            return "its counter for this machine has not moved since"
        if any(kill.late for kill in self.log):
            return "by the kernel log, it killed other processes"
        return "by the kernel log, it acted only later"

    def log_line(self) -> str | None:
        """An evidence line with what the kernel log says about the kills since the end."""
        if self.later is None or not self.later.log:
            return None
        near = [kill for kill in self.log if kill.late]
        if not near:
            after = self.later.log[0].t - (self.last_t or 0.0)
            return f"by the kernel log, that was {fmt_secs(after)} or more after the record stops"
        names = []
        for kill in near[:3]:
            job = ", a process of this job" if self.whose(kill) == "job" else ""
            names.append(f"pid {kill.pid} ({kill.name}{job})")
        more = f" and {len(near) - 3} more" if len(near) > 3 else ""
        later = len(self.later.log) - len(near)
        when = " within a minute of the last sample" if later else ""
        text = f"the kernel log says whom it killed{when}: {', '.join(names)}{more}"
        if not self.log_pids:
            text += (
                ". These are ids on the host, and in the container of this run the same "
                "processes have others"
            )
        elif not self.acted:
            text += ". Neither the command nor whykilled is among them"
        return f"{text}. It killed {later} more later" if later else text

    def _running(self) -> bool:
        if self.exit is not None or self.rec.first("end") is not None:
            return False
        if self.place != HERE:
            return self.silent_for is not None and self.silent_for < self.silence
        pid = self.meta.get("supervisor_pid")
        if not isinstance(pid, int) or not pid_alive(pid):
            return False
        started, then = process_start(pid), self.meta.get("supervisor_start")
        if started is not None and then is not None:
            return started == then  # the same whykilled, even if stopped with Ctrl-Z
        if self.last_t is None:
            return False
        allowed = max(30.0, 20.0 * float(self.meta.get("interval") or 0.5))
        return self.now - self.last_t < allowed

    @property
    def silent_for(self) -> float | None:
        """Seconds since whykilled itself last wrote. The clock of another machine may differ."""
        last = self.rec.supervisor_last()
        return None if last is None else max(0.0, self.now - last)

    @property
    def silence(self) -> float:
        """Seconds without an entry after which a run that is elsewhere counts as over."""
        least, entries = SILENCE[self.place]
        return max(least, entries * float(self.meta.get("interval") or 0.5))

    def _kill_time(self) -> float | None:
        """When an OOM-kill counter rose for the end of this run, if a reading shows it."""
        counter = self.kills
        if counter is None or not (self.tied(counter) or self.dying(counter)):
            return None
        return counter.rise_t

    def _trim(self, rows: list[tuple[float, int]]) -> list[tuple[float, int]]:
        """Drop trailing samples that caught a dying process giving its memory back."""
        if self.exit is None or self.end is None:
            return rows
        kept = list(rows)
        while len(kept) >= 2 and self.end - self._seen(kept[-1][0]) <= TEARDOWN:
            if kept[-1][1] >= 0.5 * max(value for _t, value in kept[-4:-1]):
                break
            kept.pop()
        return kept

    def name(self, key: str) -> str:
        """The file behind a number, for the evidence lines."""
        v1 = {
            "oom_kill": "memory.oom_control oom_kill",
            "oom": "memory.oom_control under_oom",
            "max_ev": "memory.failcnt",
            "cur": "memory.usage_in_bytes",
            "peak": "memory.max_usage_in_bytes",
            "limit": "memory.limit_in_bytes",
        }
        v2 = {
            "oom_kill": "memory.events oom_kill",
            "oom": "memory.events oom",
            "max_ev": "memory.events max",
            "cur": "memory.current",
            "peak": "memory.peak",
            "limit": "memory.max",
        }
        return (v1 if self.v1 else v2)[key]

    def risen(self, counter: _Counter | None) -> float | None:
        """By when the last rise of this counter had been read. What it counts came before."""
        return None if counter is None or counter.rise_t is None else self._seen(counter.rise_t)

    def tied(self, counter: _Counter | None, window: float = OOM_WINDOW) -> bool:
        """Did this counter rise close enough to the end to have to do with it?"""
        risen = self.risen(counter)
        if counter is None or counter.rise <= 0 or risen is None or self.end is None:
            return False
        return risen >= self.end - window

    def dying(self, counter: _Counter | None) -> bool | None:
        """Had the command been sent SIGKILL when the last rise of this OOM-kill counter was
        read? It was the victim then. None when that is not recorded."""
        if counter is None or counter.rise_t is None:
            return None
        rise = counter.rise_t
        return next((s.get("dying") for s in self.rec.samples if s["t"] == rise), None)

    def before(self, counter: _Counter | None, stop: dict | None) -> bool:
        """Did the counter last rise before the stop signal, for another process than the
        command, so that it is not the end itself?"""
        risen = self.risen(counter)
        return bool(
            risen is not None and stop and risen < stop["t"] and self.dying(counter) is not True
        )

    def fatal(self, counter: _Counter | None, wrapped: bool = False) -> bool:
        """Was it the end of the job that this OOM-kill counter rose for?

        The counter covers every process of the cgroup, and the command may have gone on when
        another one was killed. With `wrapped`, the command reports the end of a process that
        it waited for, and may have done something else before it left itself.
        """
        if counter is None or counter.rise_t is None or self.end is None:
            return False
        if wrapped:
            return self.tied(counter) and not self._waited_for_another(counter.rise_t)
        alive = self.went_on(counter)[0]
        if alive is None:
            return self.end - self._seen(counter.rise_t) <= DYING
        # A process that was killed can take long to be gone.
        return not alive and (self.tied(counter) or bool(self.dying(counter)))

    def _seen(self, t: float) -> float:
        """When the sample that began at `t` had been taken. A kill that it shows came before."""
        return t + next((s.get("took", 0.0) for s in self.rec.samples if s["t"] == t), 0.0)

    def went_on(self, counter: _Counter | None) -> tuple[bool | None, str]:
        """Did the command itself survive the OOM kill that this counter last rose for? None
        when the record does not tell. Also what shows it."""
        if counter is None or counter.rise_t is None:
            return None, ""
        t, dying, other = counter.rise_t, self.dying(counter), self.spared
        if other is not None:
            return True, f"the kernel log names pid {other.pid} ({other.name})"
        if dying:
            return False, ""
        seen = self._seen(t)
        own = self.rec.py.get(self.rec.child_pid) if self.rec.child_pid is not None else None
        if own is not None and own.samples and own.samples[-1].t > seen + ALIVE_STACK:
            return True, f"its stack was sampled {fmt_secs(own.samples[-1].t - seen)} later"
        if dying is False:
            return True, "it had not been sent SIGKILL when that was read"
        sizes = [(s["t"], s.get("child", 0)) for s in self.rec.samples]
        before = [size for when, size in sizes if when < t and size]
        after = [(when, size) for when, size in sizes if when >= t]
        if not before or not after:
            return None, ""
        when, size = after[-1]
        if not size or size < before[-1] / 2 - TREND_STEP:
            return False, ""  # a process that was killed gives its memory back
        if when > seen + ALIVE_MEMORY and size >= before[-1] / 2:
            return True, f"it held {fmt_bytes(size)} of memory {fmt_secs(when - seen)} later"
        return None, ""

    def _waited_for_another(self, t: float) -> bool:
        """Do the stacks show that the process which the command waited for survived the OOM
        kill at `t`? The victim was another one then, such as a worker of that process."""
        py, child, seen = self.rec.py, self.rec.child_pid, self._seen(t)
        python = {*py, *self.rec.unread}
        last = [
            rec.samples[-1].t
            for pid, rec in py.items()
            if pid != child
            and (rec.ppid == child or rec.ppid not in python)
            and rec.samples
            and rec.exit_t is None
        ]
        gone = any(t - OOM_WINDOW <= when <= seen + ALIVE_STACK for when in last)
        return not gone and any(when > seen + ALIVE_STACK for when in last)

    def when(self, counter: _Counter) -> str:
        """When the last rise of this counter was read, for the evidence lines."""
        risen = self.risen(counter)
        if counter.rise_t is None or risen is None or self.end is None:
            return "during the run"
        if self.exit is not None and counter.rise_t >= self.end:
            return "in the reading taken right after the end"
        return f"{fmt_secs(max(0.0, self.end - risen))} before the end"

    @property
    def limit_known(self) -> bool:
        return any("max" in cg for _t, cg in self.cg)

    @property
    def limit(self) -> int | None:
        """The cgroup's memory limit in bytes, or None when unlimited or unknown."""
        for _t, cg in reversed(self.cg):
            if "max" in cg:
                return cg["max"]
        return None

    def usage(self, oom: bool = False) -> tuple[float, dict, str] | None:
        """The cgroup reading that shows the state at the end: (time, reading, which).

        `which` is "last" for the last sample, "kill" for the last sample before the
        OOM-kill counter rose, and "released" when later samples were left out because
        they caught the dying process giving its memory back.
        """
        live = [row for row in self.live_cg if isinstance(row[1].get("cur"), int)]
        if not live:
            return None
        if oom and self.kill_time is not None:
            before = [row for row in live if row[0] < self.kill_time]
            if before and len(before) < len(live):
                return (*before[-1], "kill")
        kept = self._trim([(t, cg["cur"]) for t, cg in live])
        return (*live[len(kept) - 1], "last" if len(kept) == len(live) else "released")

    def mem_points(self, oom: bool = False) -> tuple[list[tuple[float, int]], str]:
        """Process tree memory over time, cut the same way as `usage`."""
        points = [
            (s["t"], s["mem"])
            for s in self.rec.samples
            if isinstance(s.get("mem"), int) and s["mem"] > 0
        ]
        if oom and self.kill_time is not None:
            before = [point for point in points if point[0] < self.kill_time]
            if before and len(before) < len(points):
                return before, "kill"
        kept = self._trim(points)
        return kept, "last" if len(kept) == len(points) else "released"

    @property
    def log_pids(self) -> bool:
        """Does a process id in the kernel log mean the same process as one in the record?
        That is not so in a container, which has a PID namespace of its own."""
        return self.meta.get("pid_ns") in (None, MACHINE_PID_NS)

    def partial(self, t: float) -> int | None:
        """The number of processes that the sample at `t` counted, if there were more."""
        for sample in self.rec.samples:
            if sample["t"] == t and sample.get("more"):
                return sample.get("n") or 0
        return None

    def host_reading(self, oom: bool = False) -> tuple[float, dict] | None:
        """The host reading with the least memory among the last ones before the end."""
        rows = self.live_host
        if oom and self.kill_time is not None:
            rows = [row for row in rows if row[0] < self.kill_time] or rows
        if not rows:
            return None
        window = [row for row in rows if row[0] >= rows[-1][0] - RECENT]
        best = window[-1]
        for row in reversed(window[:-1]):
            if (
                "avail" in row[1]
                and row[1]["avail"] < best[1].get("avail", float("inf"))
                or "avail" not in row[1]
                and row[1].get("pressure", 0) > best[1].get("pressure", 0)
            ):
                best = row
        return best

    def run_peak(self) -> int | None:
        """Highest cgroup usage that belongs to this run."""
        values = [cg["cur"] for _t, cg in self.live_cg if isinstance(cg.get("cur"), int)]
        base_peak = (self.baseline.get("cg") or {}).get("peak")
        final_peak = (self.final.get("cg") or {}).get("peak")
        if isinstance(final_peak, int) and (
            not isinstance(base_peak, int) or final_peak > base_peak
        ):
            values.append(final_peak)  # the kernel's high-water mark rose during the run
        return max(values) if values else None

    def timely(self, hits: _Counter | None) -> bool:
        """Did this count of a limit that was hit last rise for the kill that the report is
        about, or if no reading shows one, for the end? An older rise was for another kill."""
        if hits is None or hits.rise_t is None:
            return False
        kill = self.kill_time
        if kill is None and self.cg_kills is not None:
            kill = self.cg_kills.rise_t
        if kill is None:
            kill = self.end
        return kill is None or hits.rise_t >= kill - OOM_WINDOW

    def limit_hit(self) -> bool:
        """Was it this cgroup's own limit that ran out?"""
        if self.cg_ooms is not None:
            # cgroup v2 counts this exactly: `oom` rises only when this cgroup, or one
            # below it, reaches its limit.
            return self.timely(self.cg_ooms)
        if self.tied(self.cg_max):
            return True
        limit, peak = self.limit, self.run_peak()
        return bool(limit and peak is not None and peak >= NEAR_LIMIT * limit)

    @staticmethod
    def tight(cg: dict) -> int | None:
        """Usage without the page cache, which the kernel drops when memory runs short."""
        cur = cg.get("cur")
        if not isinstance(cur, int):
            return None
        file, shmem = cg.get("file"), cg.get("shmem")
        if not isinstance(file, int):
            return cur
        cache = file - shmem if isinstance(shmem, int) else file  # tmpfs pages stay
        return max(0, cur - max(0, cache))

    def at_limit(self) -> bool:
        """Was the memory that cannot be dropped at the cgroup's limit in the last sample?"""
        limit, last = self.limit, self.usage()
        if not limit or last is None:
            return False
        tight = self.tight(last[1])
        return tight is not None and tight >= NEAR_LIMIT * limit

    def on_course(self) -> tuple[float, float] | None:
        """(bytes per second, seconds) when that memory was growing so fast that it would
        have been at the limit so many seconds after the last sample, before the next one."""
        limit, last = self.limit, self.usage()
        if not limit or last is None or not self.live_cg:
            return None
        t, now = last[0], self.tight(last[1])
        before = [(at, self.tight(cg)) for at, cg in self.cg if at <= t - 0.2]
        if now is None or not before or before[-1][1] is None or before[-1][1] >= now:
            return None
        pace = (now - before[-1][1]) / (t - before[-1][0])
        left = max(0.0, limit - now) / pace
        due = max(float(self.meta.get("interval") or 0.5), (self.end or t) - t)
        return (pace, left) if left <= due else None

    def swap_full(self) -> tuple[str, bool] | None:
        """Host swap that was nearly full at the end: what to say, and whether it counts.

        Swap that filled up during an earlier shortage stays full long after it, so by
        itself it says little. It counts as a sign that memory was running out when RAM
        was short too, or when this job's cgroup held a real share of the swap, or when
        that share is not known. A watchdog that acts on full swap picks its victim among
        the cgroups that hold swap: systemd-oomd skips those under 5% of it.
        """
        reading = self.host_reading()
        if reading is None:
            return None
        host = reading[1]
        swap_total, swap_free = host.get("swap_total"), host.get("swap_free")
        if not swap_total or swap_free is None or swap_free > PRESSURE_SWAP * swap_total:
            return None
        used = f"host swap was {fmt_pct(swap_total - swap_free, swap_total)} used"
        total, avail = host.get("total"), host.get("avail")
        last = self.usage()
        held = last[1].get("swap") if last is not None and self.own else None
        if (
            not total
            or avail is None
            or avail <= PRESSURE_AVAIL * total
            or not isinstance(held, int)
            or held >= SWAP_SHARE * swap_total
        ):
            return used, True
        text = (
            f"{used}, but the job's cgroup held {fmt_bytes(held)} of it and "
            f"{fmt_pct(avail, total)} of RAM was available: swap stays full long after a "
            "shortage has passed, so this is not counted as memory running out"
        )
        return text, False

    def pressure(self) -> list[str]:
        """Signs in the last sample that memory was running out. Empty: none was seen."""
        return self.host_pressure() + self.cgroup_pressure()

    def host_pressure(self) -> list[str]:
        """Signs that the host as a whole was running out of memory."""
        signs = []
        reading = self.host_reading()
        if reading is not None:
            host = reading[1]
            total, avail = host.get("total"), host.get("avail")
            if total and avail is not None and avail <= PRESSURE_AVAIL * total:
                signs.append(f"host MemAvailable was down to {fmt_pct(avail, total)} of RAM")
            swap = self.swap_full()
            if swap is not None and swap[1]:
                signs.append(swap[0])
            psi = host.get("psi")
            if isinstance(psi, (int, float)) and psi >= PRESSURE_PSI:
                signs.append(f"tasks on the host were stalled on memory {psi:.0f}% of the time")
            if self.mac and host.get("pressure") == 4:
                signs.append("macOS reported critical memory pressure")
        return signs

    def cgroup_pressure(self) -> list[str]:
        """Signs that the job's own cgroup was running out of memory."""
        signs = []
        last = self.usage()
        if last is not None:
            psi = last[1].get("psi")
            if isinstance(psi, (int, float)) and psi >= PRESSURE_PSI:
                signs.append(f"tasks of the cgroup were stalled on memory {psi:.0f}% of the time")
            tight = self.tight(last[1])
            if self.at_limit() and tight is not None and self.limit:
                signs.append(
                    f"the cgroup's memory outside the page cache was at "
                    f"{fmt_pct(tight, self.limit)} of its limit"
                )
        return signs

    def _parents(self) -> list[tuple[dict, _Counter | None]]:
        """The parent cgroups that are visible, nearest first, and how often the limit of each
        was hit. For a command in a cgroup of its own these are not known to be parents."""
        rows = (self.final.get("static") or self.baseline.get("static") or {}).get("parents") or []
        if self.apart is not None:
            return []
        counts = [(r["t"], dict(enumerate(r.get("above") or []))) for r in self.readings]
        return [(row, _counter(_values(counts, None, at))) for at, row in enumerate(rows)]

    def parent_hit(self) -> tuple[dict, bool] | None:
        """The nearest visible parent cgroup whose limit was hit for the kill at the end, and
        whether that is certain.

        A parent's memory.events counts what happens in the cgroups below it as well, this
        one included. Its memory.events.local (Linux 5.2 and later) has its own alone.
        """
        own = self.cg_ooms is not None and self.timely(self.cg_ooms)
        for parent, hits in self._parents():
            exact = bool(parent.get("alone"))
            if self.timely(hits) and parent.get("max") and (exact or not own):
                return parent, exact
        return None

    def no_limit_hit(self) -> bool:
        """Is it certain that no cgroup limit was reached at the end? That takes a view of the
        whole tree of cgroups, and every counter in it from before and after the end."""
        if not (self.cgroup or {}).get("whole") or self.cg_ooms is None or self.limit_hit():
            return False
        ends = [self.baseline, self.final]
        if any("static" not in r or not isinstance(r.get("cg"), dict) for r in ends):
            return False
        for at, (_, hits) in enumerate(self._parents()):
            counts = [r.get("above") or [] for r in ends]
            if any(at >= len(row) or row[at] is None for row in counts) or self.timely(hits):
                return False
        return True

    def group_kill(self) -> str | None:
        """An evidence line when an OOM kill takes every process of the job's cgroup, and
        whykilled with them. The kubelet sets that for each container on cgroup v2."""
        static = self.baseline.get("static") or {}
        rows = [(static, "", "this cgroup")]
        for parent in static.get("parents") or []:
            rows.append((parent, f" on the parent cgroup {parent.get('dir')}", "that cgroup"))
        for row, where, which in rows:
            if row.get("oom_group") == 1:
                return (
                    f"memory.oom.group is 1{where}: on an OOM the kernel kills every process of "
                    f"{which} together, which stops whykilled too"
                )
        return None

    def share_of_used(self) -> tuple[int, int] | None:
        """(memory of the job's processes, memory in use on the host) at the end, if known."""
        reading = self.host_reading()
        points, _which = self.mem_points()
        if reading is None or not points or self.partial(points[-1][0]) is not None:
            return None
        total, avail = reading[1].get("total"), reading[1].get("avail")
        free_pct = reading[1].get("free_pct")
        if avail is None and total and isinstance(free_pct, (int, float)):
            avail = total * free_pct / 100.0  # macOS: the kernel's own share of free memory
        if not total or avail is None or avail >= total:
            return None
        return points[-1][1], int(total - avail)

    def host_low(self, oom: bool = False) -> bool:
        reading = self.host_reading(oom)
        if reading is None:
            return False
        total, avail = reading[1].get("total"), reading[1].get("avail")
        if not total or avail is None:
            return False
        return avail <= min(max(0.05 * total, 64 << 20), 1 << 30)

    def small_job(self) -> bool:
        """Whether the job held too little of the host's memory to be why that ran out."""
        share = self.share_of_used()
        return share is not None and share[0] < OOM_SHARE * share[1]

    def before_end(self, *names: str) -> list[dict]:
        """The signals with these names that whykilled received before the end."""
        if self.end is None:
            return []
        return [
            sig
            for sig in self.signals
            if sig.get("name") in names and sig.get("running", True) and sig["t"] <= self.end + 0.05
        ]

    def stop_signal(self) -> dict | None:
        """The first signal of the last stop attempt that came before the end."""
        attempt = self.stop_attempt()
        return _surest(attempt)[0] if attempt else None

    def stop_attempt(self) -> list[dict]:
        """The signals of the last stop attempt that came before the end, in their order."""
        stops = self.before_end(*STOP_SIGNALS)
        attempt = stops[-1:]
        for sig in reversed(stops[:-1]):
            if attempt[0]["t"] - sig["t"] > STOP_CLUSTER:
                break
            attempt.insert(0, sig)
        return attempt

    @property
    def dump(self) -> float:
        """How many seconds it can have taken to write a core dump of the job. The last sample
        often shows no memory any more."""
        mem = max((sample.get("mem") or 0 for sample in self.rec.samples), default=0)
        return CORE_DUMP + mem / CORE_SPEED

    @cached_property
    def _crashed(self) -> float | None:
        """The earliest time that the command can have crashed at, when the kernel made a core
        dump: it writes that before the process ends. After a crash comes no more output from it,
        and no Python stack. Without a core dump this is the end."""
        if self.end is None or not (self.exit or {}).get("core"):
            return self.end
        signs = [lines[-1].t for lines in self.rec.output.values() if lines]
        py = self.rec.py.get(self.rec.child_pid)
        signs += [sample.t for sample in py.samples[-1:]] if py is not None else []
        return min(self.end, max([self.end - self.dump, *signs]))

    def near_end(self, t: float) -> bool:
        return self._crashed is not None and t >= self._crashed - OOM_WINDOW


# ----------------------------------------------------------------------- evidence lines


def _moment(v: _View, t: float, which: str) -> str:
    """How an evidence line names the sample it quotes."""
    if v.end is None or v.running:
        return "at the last sample"
    age = f"{fmt_secs(v.end - t)} before the end"
    if which == "kill":
        return f"{age}, in the last sample before the kill"
    if which == "released":
        return f"{age}, before the dying process gave its memory back"
    return f"at the last sample, {age}"


def _trend(v: _View, oom: bool = False) -> str | None:
    points, which = v.mem_points(oom)
    if not points:
        return None
    kind = "RSS" if v.meta.get("mem_kind", "rss") == "rss" else "memory footprint"
    last_t, last = points[-1]
    peak = max(value for _t, value in points)
    text = f"process tree {kind} was {fmt_bytes(last)} {_moment(v, last_t, which)}"
    counted = v.partial(last_t)
    if counted is not None:
        text += f", in {counted} of its processes: there were more"
    if peak > 1.05 * last and peak - last > TREND_STEP:
        text += f", after a peak of {fmt_bytes(peak)}"
    # Growth over the last ten seconds, then growth since the start. Small changes are
    # left out: an interpreter that is still importing modules is not a trend.
    earlier = [(t, value) for t, value in points if t <= last_t - 10.0]
    ref_t, ref = earlier[-1] if earlier else points[0]
    span = last_t - ref_t
    if span >= 0.3 and last - ref >= TREND_STEP:
        rate = (last - ref) / span
        text += f"; it grew from {fmt_bytes(ref)} in the {fmt_secs(span)} before that"
        text += f" ({fmt_bytes(rate)}/s)"
    elif earlier:
        settled = [(t, value) for t, value in points if t >= points[0][0] + 1.0] or points
        start_t, start = settled[0]
        if last - start >= TREND_STEP and last >= 1.5 * start:
            text += f"; it grew from {fmt_bytes(start)} in the {fmt_secs(last_t - start_t)}"
            text += " before that"
    return text


def _usage_line(v: _View, oom: bool = False) -> str | None:
    found = v.usage(oom)
    if found is None:
        return None
    t, cg, which = found
    cur = cg["cur"]
    moment = _moment(v, t, which)
    if not v.limit_known:
        return f"{v.name('cur')} was {fmt_bytes(cur)} {moment}"
    limit = v.limit
    if limit is None:
        return (
            f"this cgroup has no memory limit ({v.name('limit')} is unlimited); "
            f"{v.name('cur')} was {fmt_bytes(cur)} {moment}"
        )
    text = (
        f"{v.name('limit')} is {fmt_bytes(limit)}; {v.name('cur')} was {fmt_bytes(cur)} "
        f"({fmt_pct(cur, limit)}) {moment}"
    )
    peak = v.run_peak()
    if peak is not None and peak > cur:
        text += f"; the highest value seen during this run is {fmt_bytes(peak)}"
    return text


def _breakdown_line(v: _View, oom: bool = False) -> str | None:
    found = v.usage(oom)
    if found is None:
        return None
    cg = found[1]
    parts = []
    for key, label in (
        ("anon", "anonymous memory (heap and stacks)"),
        ("file", "page cache"),
        ("shmem", "shared memory and tmpfs (counted inside page cache)"),
        ("kernel", "kernel memory"),
    ):
        if isinstance(cg.get(key), int) and cg[key] >= 1 << 20:
            parts.append(f"{fmt_bytes(cg[key])} {label}")
    if not parts:
        return None
    return "in that sample the cgroup held " + ", ".join(parts)


def _swap_line(v: _View, oom: bool = False) -> str | None:
    static = v.final.get("static") or v.baseline.get("static") or {}
    last = v.usage(oom)
    swap = last[1].get("swap") if last else None
    if "swap_max" in static and static["swap_max"] == 0:
        return "swap is not available to this cgroup (memory.swap.max is 0)"
    if isinstance(swap, int) and swap > 0:
        limit = static.get("swap_max")
        suffix = f" of a {fmt_bytes(limit)} swap limit" if isinstance(limit, int) else ""
        return f"the cgroup also had {fmt_bytes(swap)} in swap{suffix}"
    return None


def _host_line(v: _View, oom: bool = False) -> str | None:
    reading = v.host_reading(oom)
    if reading is None:
        return None
    t, host = reading
    which = "last" if t == v.live_host[-1][0] else ("kill" if oom else "low")
    moment = _moment(v, t, which)
    if which == "low" and v.end is not None:
        moment = f"{fmt_secs(v.end - t)} before the end, its lowest in the last samples"
    if v.linux and host.get("total") and host.get("avail") is not None:
        text = (
            f"host MemAvailable was {fmt_bytes(host['avail'])} of {fmt_bytes(host['total'])} "
            f"({fmt_pct(host['avail'], host['total'])}) {moment}"
        )
        if host.get("swap_total"):
            text += (
                f"; swap free {fmt_bytes(host.get('swap_free'))} of {fmt_bytes(host['swap_total'])}"
            )
        return text
    if v.mac and host.get("pressure") is not None:
        level = {1: "normal", 2: "warning", 4: "critical"}.get(
            host["pressure"], str(host["pressure"])
        )
        text = f"macOS memory pressure level was {level} {moment}"
        if host.get("free_pct") is not None:
            text += f" ({host['free_pct']}% of memory free by the kernel's count)"
        return text
    return None


def _gpu_line(v: _View) -> str | None:
    rows = [s["gpu"] for s in v.rec.samples if s.get("gpu")]
    if not rows:
        return None
    parts = []
    for row in rows[-1]:
        if len(row) >= 3 and row[1] is not None and row[2]:
            parts.append(f"GPU {row[0]} had {row[1]} of {row[2]} MiB in use")
    return ("at the last sample " + ", ".join(parts)) if parts else None


def _signal_lines(v: _View, limit: int = 6) -> list[str]:
    lines = []
    shown = v.signals[-limit:]
    if shown:
        # Signals are numbered from 1, and of very many the record holds only the last ones.
        before = max(len(v.signals) - len(shown), (shown[0].get("n") or 1) - 1)
        if before:
            plural = "signals that whykilled received are" if before > 1 else "signal is"
            lines.append(f"{before} earlier {plural} not listed here")
    for sig in shown:
        to = sig.get("to")
        if not sig.get("running", True):
            what = " after the command had ended"
        elif to == "command":
            what = " and forwarded it to the command"
        elif to == "group":
            what = (
                ", sent to its whole process group, and forwarded it to the process group of "
                "the command"
            )
        elif sig.get("tty"):
            what = " from the terminal, which sends it to the command as well"
        elif to == "nobody":
            whole = "every process" if sig.get("scope") == "all" else "the whole process group"
            what = f", sent to {whole}, so the command received it directly as well"
        elif to == "failed":
            what = " and could not forward it"
        elif v.exit is not None:
            what = ", and the command ended before it was passed on"
        else:
            what = ", and the record stops before it was passed on"
        lines.append(f"whykilled received {sig.get('name')} at {fmt_clock(sig.get('t'))}{what}")
    return lines


def _no_oom(v: _View) -> tuple[list[str], str]:
    """Evidence that the OOM killer was not involved at the end, and how strong it is.

    The strength is "counters" when a kernel counter rules an OOM kill out, "partial"
    when the counter was not read after the end, "macos-calm" when macOS reported normal
    memory pressure, "macos-warning" when it reported the warning level (one below
    critical), and "none" otherwise.
    """
    lines: list[str] = []
    strength = "none"
    where = "" if v.own else " (counted in the nearest parent cgroup)"
    kills = v.cg_kills
    read_after = isinstance(v.final.get("cg"), dict)
    if kills is not None:
        if kills.rise == 0:
            lines.append(
                f"{v.name('oom_kill')} stayed at {kills.last} "
                + (
                    f"from the start to after the end{where}: the OOM killer killed no process "
                    "of this cgroup"
                    if read_after
                    else f"up to the last sample{where}: the OOM killer had killed no process "
                    "of this cgroup by then. The record has no reading from after the end"
                )
            )
        else:
            text = (
                f"{v.name('oom_kill')} rose by {kills.rise} earlier in the run "
                f"({v.when(kills)}) and not again{where}: a process of this cgroup was "
                "OOM-killed then, but not at the end"
            )
            alive, how = v.went_on(kills)
            lines.append(text + (f". The command went on: {how}" if alive else ""))
        strength = "counters" if read_after else "partial"
    host_kills = v.host_kills
    if host_kills is not None:
        if host_kills.rise == 0 and v.later is not None:
            pass  # the line about that comes next, and says more
        elif host_kills.rise == 0:
            line = f"/proc/vmstat oom_kill stayed at {host_kills.last}: the kernel OOM killer "
            if isinstance(v.final.get("host"), dict):
                line += "killed nothing on this host during the run"
                strength = "counters"
            else:
                line += "had killed nothing on this host by the last sample"
                strength = "partial" if strength == "none" else strength
            lines.append(line)
        else:
            line = f"/proc/vmstat oom_kill rose by {host_kills.rise} on the host during the run"
            if not v.dying_then:
                line += f", the last time {v.when(host_kills)}"
            if kills is None:
                line += ", and not at the end"
                strength = "counters" if isinstance(v.final.get("host"), dict) else "partial"
            elif v.dying_then:
                line += ", the last time when the command had already been sent SIGKILL. "
                if v.unplaced:
                    line += (
                        "If it had left whykilled's cgroup by then, that kill may have been its own"
                    )
                else:
                    line += "The kernel killed another process then, outside of this cgroup"
            if v.spared is not None and not (kills is not None and kills.rise):
                line += f". The kernel log names pid {v.spared.pid} ({v.spared.name})"
            lines.append(line)
    if v.later is not None:
        lines += [line for line in (v.later.line(), v.log_line()) if line]
        if v.acted is False:
            strength = "counters"
    usage = _usage_line(v)
    if usage:
        lines.append(usage)
    host = _host_line(v)
    level = None
    if host:
        lines.append(host)
        level = (v.host_reading() or (0.0, {}))[1].get("pressure")
    elif v.mac:
        # The command ended before the first sample. The reading taken right after the end
        # is then the closest one to its last moments.
        level = (v.final.get("host") or {}).get("pressure")
        if level in (1, 2):
            name = "normal" if level == 1 else "warning"
            lines.append(
                f"macOS memory pressure level was {name} right after the end; the command "
                "ended before the first sample"
            )
    if strength == "none" and v.mac and level in (1, 2):
        strength = "macos-calm" if level == 1 else "macos-warning"
    return lines, strength


def _oom_lines(v: _View) -> list[str]:
    lines = []
    kills = v.cg_kills
    if kills is not None and kills.rise > 0:
        where = (
            "" if v.own else " (counted in the nearest parent cgroup, which other jobs may share)"
        )
        lines.append(
            f"{v.name('oom_kill')} rose from {kills.first} to {kills.last}{where}; "
            f"the rise showed {v.when(kills)}"
            + (", and the command had been sent SIGKILL by then" if v.dying(kills) else "")
        )
    if v.cg_ooms is not None and v.cg_ooms.rise > 0:
        lines.append(
            f"{v.name('oom')} rose from {v.cg_ooms.first} to {v.cg_ooms.last}: "
            "the cgroup reached its limit and reclaim could not free enough"
            + ("" if v.timely(v.cg_ooms) else f", the last time {v.when(v.cg_ooms)}")
        )
    if v.cg_max is not None and v.cg_max.rise > 0:
        lines.append(
            f"{v.name('max_ev')} rose from {v.cg_max.first} to {v.cg_max.last}: "
            "allocations ran into the limit that many times"
        )
    hit = v.parent_hit()
    if hit is not None:
        parent, exact = hit
        name = f"the parent cgroup {parent.get('dir')}"
        limit = f"(memory.max {fmt_bytes(parent.get('max'))})"
        if not exact:
            lines.append(
                f"memory.events oom rose on {name} {limit} and not on this one: its limit was "
                "hit, or that of another cgroup below it"
            )
        elif v.limit_hit():
            lines.append(f"{name} reached its own limit as well {limit}")
        else:
            lines.append(f"the limit that was hit is on {name} {limit}")
    for line in (_usage_line(v, True), _breakdown_line(v, True), _swap_line(v, True)):
        if line:
            lines.append(line)
    if v.host_kills is not None and v.host_kills.rise > 0:
        kills = v.host_kills
        lines.append(
            f"/proc/vmstat oom_kill rose from {kills.first} to {kills.last} on this machine; "
            f"the rise showed {v.when(kills)}"
            + (
                ", and the command had been sent SIGKILL by then"
                if v.dying(kills) and (v.cg_kills is None or not v.cg_kills.rise)
                else ""
            )
        )
    return lines


def _named(v: _View, kill: _Kill) -> str:
    """The evidence line about a process of this run that the kernel log names."""
    whose = {"command": "the command itself", "job": "a process of this job"}
    return f"the kernel log names pid {kill.pid} ({kill.name}), {whose[str(v.whose(kill))]}"


def _remote_client(v: _View) -> tuple[str, str] | None:
    """(name, where) when the command is a client that waits for a job running elsewhere."""
    for word in (v.meta.get("argv") or [])[:4]:
        name = str(word).rsplit("/", 1)[-1]
        if name in REMOTE_CLIENTS:
            return name, REMOTE_CLIENTS[name]
    return None


def _grace_hint(gap: float) -> str | None:
    for seconds, who in GRACE_DEFAULTS:
        if abs(gap - seconds) <= max(1.0, 0.05 * seconds):
            return f"a gap of about {seconds:.0f} s is the default grace period of {who}"
    return None


def lost_output(rec: Record) -> list[str]:
    """What the job printed and whykilled could not write, as when the disk is full."""
    last = {ev.get("stream"): ev for ev in rec.all("lost")}
    lines = []
    for tag, name in (("t", "output"), ("e", "stderr"), ("o", "stdout")):
        if tag in last:
            amount = last[tag].get("bytes")
            part = fmt_bytes(amount) if amount else "a part"
            error = last[tag].get("error") or "the write failed"
            lines.append(f"{part} of the command's {name} could not be written: {error}")
    return lines


def _full_disk(rec: Record) -> list[str]:
    """Evidence that the disk with the record was full, so that something is missing in it."""
    if rec.full is not None:
        since, until = rec.full
        when = f"from {fmt_clock(since)} to {fmt_clock(until)}" if until > since else ""
        return [
            f"the disk with the record had no room for samples {when or f'at {fmt_clock(since)}'}"
            ", the last time that it was full: what the job did then may be missing here"
        ]
    if rec.cut:
        return [
            "the last line that whykilled wrote is cut short, which a full disk does: it may "
            "have run on for longer than the record shows"
        ]
    return []


@dataclass
class _Hint:
    kind: str  # see OUTPUT_HINTS
    t: float  # when the line was printed
    text: str  # the evidence line


def _surest(attempt: list[dict]) -> list[dict]:
    """Those of these signals that surely ask a program to stop, or all if none does."""
    return [sig for sig in attempt if sig.get("name") in SURE_STOPS] or attempt


def _doubt(stop: dict) -> str:
    """What to add about a stop signal that a program can also take for something else."""
    name = str(stop.get("name"))
    if name not in OTHER_USE:
        return ""
    return (
        f" Some programs take {name} for something else, such as {OTHER_USE[name]}. For such a "
        "program the two may not belong together."
    )


def _quoted(text: str) -> str:
    return f'"{text if len(text) <= 160 else text[:157] + "..."}"'


def _output_hints(v: _View, lines: int = 60) -> list[_Hint]:
    """The last output lines of each stream that say something about the end."""
    hints = []
    tail = [line for stream in v.rec.output.values() for line in stream[-lines:]]
    for kind, pattern, meaning in OUTPUT_HINTS:
        for line in reversed(tail):
            if pattern.search(line.text):
                hints.append(_Hint(kind, line.t, f"{meaning}: {_quoted(line.text.strip())}"))
                break
    return hints


def _shm_line(v: _View) -> tuple[str, bool] | None:
    """How full /dev/shm was at the last sample, and whether that is nearly full."""
    rows = [(s["t"], s["shm"]) for s in v.rec.samples if s.get("shm")]
    if not rows:
        return None
    t, (used, total) = rows[-1]
    text = f"/dev/shm held {fmt_bytes(used)} of the {fmt_bytes(total)} that fit, "
    return text + _moment(v, t, "last"), used >= NEAR_LIMIT * total


def _limit_line(v: _View) -> str | None:
    ex = v.exit or {}
    limit = ex.get("as_limit")
    if limit is None:
        return None
    text = f"the command could use at most {fmt_bytes(limit)} of address space (`ulimit -v`)"
    taken = THREAD_HEAP + (ex.get("stack_limit") or THREAD_STACK)
    sampled = v.rec.py and v.meta.get("stack_interval")
    if sampled and str(v.meta.get("libc")).startswith("glibc") and limit < 40 * taken:
        without = "`--stack-interval 0`"
        if v.meta.get("faulthandler"):  # another thread turns that on
            without = "`--stack-interval 0 --no-faulthandler`"
        text += (
            f", and whykilled's sampler thread takes about {taken >> 20} MiB of that in each "
            f"Python process: {without} runs the job without it"
        )
    return text


def _cpu_limit(v: _View, wrapped: bool) -> Diagnosis | None:
    """The kernel's own SIGKILL for a process that reaches its hard CPU time limit."""
    ex = v.exit or {}
    limit = ex.get("cpu_limit")
    used = ex.get("cpu_all") if wrapped else ex.get("cpu")
    # The limit goes by a count in clock ticks, and /proc shows a finer one: they differ a bit.
    if not limit or used is None or used < 0.98 * limit - 0.1:
        return None
    evidence = [
        f"the hard CPU time limit (RLIMIT_CPU) was {fmt_secs(limit)} per process",
        f"the command {'and the processes it waited for' if wrapped else 'itself'} had used "
        f"{fmt_secs(used)} of CPU time at the end",
    ]
    summary = (
        "The kernel sends SIGKILL to a process that reaches its hard CPU time limit. "
        "`ulimit -t` sets the soft limit to the same value, so no SIGXCPU comes first."
    )
    confidence = "high"
    if wrapped:
        summary += (
            " Which process used the time is not recorded, so this is the likely reason and "
            "not a certain one."
        )
        confidence = "medium" if used <= 1.2 * limit + 5.0 else "low"
    return _make(
        v,
        "cpu-limit",
        summary,
        confidence,
        evidence=evidence + [line for line in (_trend(v),) if line] + _signal_lines(v),
        unseen=_unseen(v, kill=False),
        checks=CHECK_CPU,
        facts={"cpu_limit": limit, "cpu_time": used},
    )


def _quiet(v: _View, what: str, stale: bool, unheard: float | None = None) -> list[str]:
    """Evidence that no stop request came first, or only one that came too long before."""
    if unheard is not None:
        return [
            f"whykilled wrote nothing in its last {fmt_secs(unheard)}, although the job ran on: a "
            "signal that came then is not in the record",
            *_signal_lines(v),
        ]
    if stale:
        return [f"no stop request reached whykilled in the {fmt_secs(GRACE_MAX)} before the {what}"]
    if not v.signals:
        return [f"whykilled recorded no signal before the {what}"]
    return [f"whykilled passed no stop request on before the {what}", *_signal_lines(v)]


def _recent_stop(v: _View) -> tuple[dict | None, list[str]]:
    """The stop request before the end, unless its whole stop attempt came too long before
    to be the first step of the end.

    Returns the request, or None, and an evidence line about one that was left out.
    """
    stop = v.stop_signal()
    if stop is None or v.end is None or v.end - v.stop_attempt()[-1]["t"] <= GRACE_MAX:
        return stop, []
    line = (
        f"whykilled received {stop.get('name')} {fmt_secs(v.end - stop['t'])} before the end, "
        f"longer than any usual grace period: a stop request more than {fmt_secs(GRACE_MAX)} "
        "before the kill is not counted as its first step"
    )
    return None, [line]


def _unheard(v: _View) -> float | None:
    """How long whykilled had written nothing when a record just stops, if that was long and the
    job went on. whykilled had no CPU time then, or waited for the kernel."""
    last, sample = v.rec.supervisor_last(), (v.rec.samples or [{}])[-1]
    if last is None or v.last_t is None:
        return None
    gap = v.last_t - max(last, sample.get("t", 0.0) + sample.get("took", 0.0))
    return gap if gap > 2 * float(v.meta.get("interval") or 0.5) + 2.0 else None


def _before_it(stale: bool) -> str:
    """For what a summary says about a stop request that did not come."""
    return f"in the {fmt_secs(GRACE_MAX)} before it" if stale else "before it"


def _small_job(v: _View) -> tuple[int, int] | None:
    """(job, used) when memory was short on the host and the job held little of it.

    Memory watchdogs and the kernel's OOM killer pick the processes or cgroups that hold
    the most memory, so a job this small is an unlikely victim of a shortage elsewhere.
    systemd-oomd also picks by swap when swap is full, so a job that held a real share
    of the swap, or whose share is not known, does not count as small.
    """
    if not v.pressure() or v.at_limit():
        return None
    if v.limit and v.cgroup_pressure():
        return None  # stalled inside a limit of its own: the limit, not the host, is short
    swap, reading, last = v.swap_full(), v.host_reading(), v.usage()
    if swap is not None and swap[1] and reading is not None:
        held = last[1].get("swap") if last is not None and v.own else None
        if not isinstance(held, int) or held >= SWAP_SHARE * reading[1]["swap_total"]:
            return None
    share = v.share_of_used()
    if share is None or share[0] >= OOM_SHARE * share[1]:
        return None
    return share


def _share_line(share: tuple[int, int]) -> str:
    return (
        f"the job's processes held {fmt_bytes(share[0])} of the {fmt_bytes(share[1])} in use "
        "on the host, and memory watchdogs and the kernel's OOM killer go first for the "
        "processes that hold the most, unless their oom_score_adj was raised"
    )


CAUGHT_UNSEEN = (
    "signals sent straight to the command that it caught or ignored: only signals that passed "
    "through whykilled, or that ended the command, are recorded"
)


def _unseen(v: _View, kill: bool) -> list[str]:
    out = []
    if kill:
        out.append("who sent the SIGKILL: the kernel does not tell the target or its parent")
    if v.exit is None and not v.running and v.later is None:
        out.append("the kernel's counters after the end: whykilled was not running then")
    if v.apart is not None:
        out.append(
            f"the memory and the limit of {v.apart}, the cgroup that the command ran in: "
            "whykilled was started in another one"
        )
    elif not v.cgroup:
        if v.mac:
            out.append("cgroup limits and OOM-kill counters: macOS has none")
        elif v.linux:
            out.append("cgroup memory counters: no cgroup with memory files was found")
    if v.linux:
        log = v.meta.get("kernel_log")
        if v.later is not None and v.later.log and (v.log_pids or v.acted is False):
            pass  # `why` has read it
        elif log != "readable":
            out.append(f"the kernel log: /dev/kmsg could not be read ({log or 'not tried'})")
        elif not v.log_pids:
            out.append(
                "the kernel log: it names processes by their ids on the host, and in this "
                "container they have other ids"
            )
    elif v.mac:
        out.append("the kernel log: whykilled does not read it on macOS")
    else:
        out.append("memory, cgroup and kernel log data: this platform is not supported")
    out.append(CAUGHT_UNSEEN)
    gpu_errors = [ev["error"] for ev in v.rec.all("gpu") if ev.get("error")]
    if v.meta.get("no_gpu"):
        out.append("GPU memory: turned off with --no-gpu")
    elif not v.meta.get("gpu_tool"):
        out.append("GPU memory: nvidia-smi was not found")
    elif gpu_errors:
        out.append(f"GPU memory: {gpu_errors[0]}")
    capture = v.meta.get("capture") or {}
    if capture and all(mode == "inherit" for mode in capture.values()):
        out.append("the command's output: it ran with --no-capture")
    return out


# -------------------------------------------------------------------------------- rules


def _headline(v: _View) -> str:
    command = fmt_command(v.meta.get("argv") or [])
    after = f" after {fmt_secs(v.duration)}" if v.duration is not None else ""
    ex = v.exit
    if ex is None:
        if v.running and v.place == HERE:
            return f"`{command}` is still running ({fmt_secs(v.duration)} so far)"
        if v.running:
            return f"`{command}` was still running {fmt_secs(v.silent_for)} ago"
        return f"`{command}`: the record stops{after} with no exit entry"
    if ex.get("signal") is not None:
        name = ex.get("name") or f"signal {ex['signal']}"
        return f"`{command}` was killed by {name}{after} (exit status {128 + ex['signal']})"
    return f"`{command}` exited with code {ex.get('code')}{after}"


def _make(
    v: _View,
    cause: str,
    summary: str,
    confidence: str | None,
    evidence: list[str] | None = None,
    unseen: list[str] | None = None,
    checks: list[str] | None = None,
    title: str | None = None,
    facts: dict | None = None,
) -> Diagnosis:
    ex = v.exit or {}
    all_facts = {
        "started": v.start,
        "ended": None if v.running else v.end,
        "duration": v.duration,
        "exit_code": ex.get("code"),
        "signal": ex.get("name") if ex.get("signal") is not None else None,
        "exit_recorded": v.exit is not None,
    }
    if v.running:
        all_facts.update(read_at=round(v.now, 3), last_entry=v.last_t)
    all_facts.update(facts or {})
    return Diagnosis(
        cause=cause,
        title=title or TITLES[cause],
        headline=_headline(v),
        summary=summary,
        confidence=confidence,
        evidence=[*(evidence or []), *_full_disk(v.rec), *lost_output(v.rec)],
        unseen=list(unseen or []),
        checks=list(checks or []),
        facts=all_facts,
    )


def _oom(
    v: _View,
    prefix: list[str],
    victim: str,
    inferred: bool = False,
    elsewhere: bool = False,
    after: list[str] | None = None,
    kernel: _Kill | None = None,
    sure: bool = True,
) -> Diagnosis:
    """An OOM kill, attributed to the cgroup, to the host, or to neither. `kernel` is the line
    of the kernel log that names the victim, if one does. Without it, and when it is not
    `sure`, only the time of the kill speaks for that victim."""
    evidence = prefix + _oom_lines(v) + list(after or [])
    if kernel is None:
        lines = {str(v.whose(kill)): kill for kill in v.logged(v.kills)}
        kernel = lines.get("command") or lines.get("job")
        if kernel is None and lines and v.log_pids:
            evidence.append(
                f'kernel log, about a process that the record does not know: "{lines["None"].line}"'
            )
    if kernel is not None:
        evidence.append(f'kernel log: "{kernel.line}"')
        level = "cgroup" if kernel.kind.startswith("Memory cgroup") else "host"
    elif elsewhere:
        level = "elsewhere"
    elif v.limit_hit() or v.parent_hit():
        level = "cgroup"
    elif v.host_low(oom=True) or v.no_limit_hit():
        level = "host"
    else:
        level = "unknown"
    killed = "killed" if sure or kernel is not None else "probably killed"
    host = _host_line(v, oom=True)
    if host and level != "cgroup":
        evidence.append(host)
    for line in (_trend(v, oom=True), _gpu_line(v)):
        if line:
            evidence.append(line)
    evidence += _signal_lines(v) or ["whykilled recorded no signal before the kill"]

    if level == "cgroup":
        limit, whose, certain = v.limit, "the cgroup", v.own
        hit = None if v.limit_hit() else v.parent_hit()
        if hit is not None:
            limit, whose = hit[0].get("max"), f"the parent cgroup {hit[0].get('dir')}"
            certain = certain and hit[1]
        if v.apart is not None:
            whose, certain = f"its own cgroup ({v.apart})", True  # the kernel log says so
        limit_text = f" of {fmt_bytes(limit)}" if limit else ""
        summary = (
            f"The kernel's OOM killer {killed} {victim} because {whose} reached its memory "
            f"limit{limit_text}."
        )
        return _make(
            v,
            "oom-cgroup",
            summary,
            "high" if certain and not inferred else "medium",
            evidence=evidence,
            unseen=_unseen(v, kill=False),
            checks=CHECK_OOM_CGROUP + (CHECK_APART if v.apart is not None else []),
            facts={"limit": limit},
        )
    if level == "host":
        summary = (
            f"The kernel's OOM killer {killed} {victim} because the whole machine ran out of "
            "memory. "
        )
        if v.no_limit_hit():
            summary += (
                "No memory limit was reached, neither on this job's cgroup nor on one above it: "
                "all of them are visible here."
            )
        elif v.apart is None:
            summary += "No limit of this job's own cgroup was reached."
        elif kernel is None:
            summary += (
                f"The command ran in another cgroup ({v.apart}) than the one that whykilled was "
                "started in, and a limit there would not show here."
            )
        if not (kernel or v.host_low(oom=True)):
            summary += (
                " The samples do not show the shortage. So the memory went in one go, or the job "
                "was bound to a part of the machine's memory, as with `numactl`."
            )
        certain = kernel or (v.no_limit_hit() and v.host_low(oom=True))
        return _make(
            v,
            "oom-host",
            summary,
            "high" if certain and not inferred else "medium",
            evidence=evidence,
            unseen=_unseen(v, kill=False),
            checks=CHECK_OOM_HOST,
        )
    if level == "elsewhere":
        kills = v.host_kills
        at_the_end = kills is None or kills.rise_t is None or v.end is None
        when = "as the command ended" if at_the_end or kills.rise_t >= v.end else v.when(kills)
        summary = (
            f"The kernel's OOM killer killed a process on this machine {when}, "
            "in a cgroup other than this job's own. A command that starts its work in a "
            "container or in a separate unit reports that kill with exit code 137. The limit "
            "that was hit belongs to that container or unit."
        )
        return _make(
            v,
            "oom-unattributed",
            summary,
            "low",
            evidence=evidence,
            unseen=_unseen(v, kill=False) + ["the cgroup that the killed process ran in"],
            checks=CHECK_CLIENT,
        )
    summary = (
        f"The kernel's OOM killer {killed} {victim}, but neither a limit of this cgroup nor "
        "an exhausted host shows in the record. "
    )
    checks = CHECK_OOM_CGROUP[1:] + CHECK_OOM_HOST[:1]
    if v.apart is not None:
        summary = (
            f"The kernel's OOM killer {killed} {victim}. The command ran in another cgroup "
            f"({v.apart}) than the one that whykilled was started in, so the memory limit there "
            "is not in the record. That limit is the usual reason. The machine can also have run "
            "out of memory after the last sample."
        )
        checks = CHECK_APART + checks
    elif v.cgroup is None:
        summary += "No cgroup with memory files was found, so a limit would not show here."
    else:
        summary += (
            "A limit on a parent cgroup that is not visible from here is the usual reason. The "
            "machine can also have run out of memory after the last sample."
        )
    return _make(
        v,
        "oom-unattributed",
        summary,
        "medium",
        evidence=evidence,
        unseen=_unseen(v, kill=False) + ["memory limits of cgroups above the visible ones"],
        checks=checks,
    )


def _oom_by_host(v: _View, prefix: list[str], victim: str, sure: bool) -> Diagnosis:
    """An OOM kill that only the machine's counter shows, with nothing that the job's cgroup
    has counted. `sure`: the command had been sent SIGKILL when that counter had risen."""
    note = None
    if v.apart is not None:
        note = (
            f"the command ran in another cgroup ({v.apart}) than the one that whykilled was "
            "started in, which did not count that kill"
        )
    elif not sure:
        note = "no cgroup counter is readable here, so nothing ties that kill to this job by name"
    known = sure or victim == "a process on this machine"
    diagnosis = _oom(v, prefix, victim, after=[note] if note else None, sure=known)
    if v.spared is not None:
        diagnosis.confidence = "low"  # the kernel log names a process that the record lacks
    elif diagnosis.confidence == "high" and not sure:
        diagnosis.confidence = "medium"
    return diagnosis


def _killed(v: _View, wrapped: bool) -> Diagnosis:
    cpu = _cpu_limit(v, wrapped)
    if cpu is not None and not wrapped:
        return cpu  # exact: the command's own time and its own limit
    prefix: list[str] = []
    victim = "the command"
    if wrapped:
        prefix.append(
            "exit code 137 is 128 + 9: the command reports that a process it waited for "
            "was killed by SIGKILL"
        )
        victim = "a process of the job"
    stop, stale = _recent_stop(v)
    kills, host_kills = v.cg_kills, v.host_kills

    if wrapped and v.end is not None:
        kernel = v.killed("job", since=v.end - OOM_WINDOW)
        if kernel is not None and (
            v._waited_for_another(kernel.t) or (stop is not None and kernel.t < stop["t"])
        ):
            kernel = None
    else:
        kernel = v.killed("command")
    if kernel is not None:
        # A command that ends long after the kill may have had another reason to.
        late = wrapped and v.end is not None and v.end - kernel.t > LAUNCHER
        return _oom(v, [*prefix, _named(v, kernel)], victim, inferred=late, kernel=kernel)
    if v.fatal(kills, wrapped) and not v.before(kills, stop):
        late = wrapped and not v.tied(kills, LAUNCHER)
        return _oom(v, prefix, victim, inferred=late)
    # One that came before the stop request can still be what the exit code tells of.
    earlier = kills if wrapped and v.fatal(kills, wrapped) else None
    if v.fatal(host_kills, wrapped):
        window = OOM_WINDOW if _remote_client(v) else LAUNCHER
        if v.before(host_kills, stop):
            pass  # the command went on until something else asked it to stop
        elif kills is None:
            return _oom_by_host(v, prefix, victim, sure=not wrapped and bool(v.dying(host_kills)))
        elif wrapped and v.tied(host_kills, window):
            note = (
                f"{v.name('oom_kill')} of this job's own cgroup stayed at {kills.last}: "
                "the process that was killed ran in another cgroup"
            )
            return _oom(v, prefix, victim, elsewhere=True, after=[note])
        if wrapped and earlier is None:
            earlier = host_kills

    diagnosis = _killed_by_a_process(v, wrapped, prefix, victim, cpu, stop, stale)
    if earlier is not None:
        where, how, checks = "on this machine", "had waited for that one", CHECK_OOM_HOST
        if earlier is kills:
            where, checks = "of this job's cgroup", CHECK_OOM_CGROUP
        elif kills is not None:
            where, checks = "outside of this job's cgroup", CHECK_CLIENT
            how = "had started that one, as in a container,"
        diagnosis.summary += (
            f" The OOM killer killed a process {where} {v.when(earlier)}. If the command {how} "
            "and then took that long to end, that kill was the reason."
        )
        diagnosis.confidence = "medium" if diagnosis.confidence == "high" else "low"
        diagnosis.checks += [check for check in checks if check not in diagnosis.checks]
    return diagnosis


def _killed_by_a_process(
    v: _View,
    wrapped: bool,
    prefix: list[str],
    victim: str,
    cpu: Diagnosis | None,
    stop: dict | None,
    stale: list[str],
) -> Diagnosis:
    """The part of _killed() for an end that no OOM kill in the record explains."""
    calm, strength = _no_oom(v)
    extra = [line for line in (_trend(v), _gpu_line(v)) if line]
    if stop is not None and v.end is not None:
        gap = v.end - stop["t"]
        evidence = prefix + _signal_lines(v)
        end = "left with exit code 137" if wrapped else "was killed by SIGKILL"
        evidence.append(
            f"the command kept running for {fmt_secs(gap)} after {stop.get('name')} and then {end}"
        )
        hint = _grace_hint(gap)
        if hint:
            evidence.append(hint)
        whom = f" to {victim}" if wrapped else ""
        summary = (
            f"Something asked the job to stop with {stop.get('name')}, waited "
            f"{fmt_secs(gap)}, and then sent SIGKILL{whom}. This is how an orchestrator stop, "
            "a preemption or a time limit ends a job that does not exit in time."
        )
        doubt = _doubt(stop)
        return _make(
            v,
            "term-then-kill",
            summary + doubt,
            "high" if gap <= GRACE_HIGH and not doubt else "medium",
            evidence=evidence + calm + extra,
            unseen=_unseen(v, kill=True),
            checks=CHECK_STOP,
            facts={"stop_signal": stop.get("name"), "grace": round(gap, 3)},
        )

    if cpu is not None:
        cpu.evidence[:0] = prefix
        return cpu
    quiet, before = _quiet(v, "kill", bool(stale)), _before_it(bool(stale))
    extra += stale
    client = _remote_client(v) if wrapped else None
    if client:
        name, where = client
        summary = (
            f"`{name}` reported that the process it waited for was killed by SIGKILL. That "
            f"process ran {where}, where this run could not observe it, so the record does "
            "not show the cause."
        )
        return _make(
            v,
            "unknown",
            summary,
            "low",
            evidence=prefix + calm + extra + quiet,
            unseen=[f"the job itself: it ran {where}, and whykilled ran around `{name}`"]
            + _unseen(v, kill=True),
            checks=CHECK_CLIENT,
        )

    signs = v.pressure()
    small = _small_job(v)
    earlier, survived = _earlier_oom(v, wrapped)
    acted = _what_the_oom_killer_did(v, earlier, survived)
    if signs and small is None:
        evidence = prefix + ["at the last sample " + "; ".join(signs)] + calm + extra + quiet
        if strength == "counters":
            summary = (
                "A process sent SIGKILL while memory was running out. The kernel's own OOM "
                f"killer {acted}. A userspace memory watchdog such as systemd-oomd or earlyoom, "
                f"or the framework that started the process, is the likely sender.{earlier}"
            )
            return _make(
                v,
                "pressure-kill",
                summary,
                "medium" if survived else "low",
                evidence=evidence,
                unseen=_unseen(v, kill=True),
                checks=CHECK_PRESSURE,
            )
        summary = (
            "Memory was running out at the last sample, and the command was then killed by "
            "SIGKILL. An out-of-memory kill fits that. "
        )
        if strength == "partial":
            summary += "The kernel's counters, which could confirm it, were not read after the end."
        else:
            summary += "No kernel counter was readable here to confirm it."
        return _make(
            v,
            "oom-host",
            summary,
            "low",
            evidence=evidence,
            unseen=_unseen(v, kill=True),
            checks=CHECK_OOM_HOST if v.linux else CHECK_PRESSURE[1:],
        )

    sender = (
        f"A process sent SIGKILL to {victim}: any with the right to do that, the job itself "
        "included."
    )
    swap = v.swap_full()
    aside = [swap[0]] if swap is not None and not swap[1] else []  # nearly full, not counted
    if small is not None:
        aside = ["at the last sample " + "; ".join(signs), _share_line(small)]
    evidence = prefix + calm + aside + extra + quiet
    if small is not None:
        summary = (
            f"{sender} No stop request came {before}. Memory was running short, but this job "
            f"held only {fmt_bytes(small[0])} of the {fmt_bytes(small[1])} in use on the "
            "host, so it was an unlikely pick for a memory watchdog or the OOM killer."
        )
        if earlier:
            summary += earlier
        elif strength == "counters":
            summary += f" The kernel's OOM killer {acted}."
        levels = ("medium", "low") if strength == "counters" else ("low", "low")
        return _make(
            v,
            "sigkill",
            summary,
            levels[0] if survived and not wrapped else levels[1],
            title="SIGKILL sent by a process",
            evidence=evidence,
            unseen=_unseen(v, kill=True),
            checks=CHECK_EXTERNAL + CHECK_PRESSURE[:1],
            facts={"job_memory": small[0], "host_used": small[1]},
        )
    if strength == "macos-warning":
        summary = (
            f"SIGKILL ended {victim} with no stop request {before}. macOS reported memory "
            "pressure at the warning level, one below critical. That makes a kill for memory "
            "unlikely, but macOS has no counter that rules it out. The likely sender is a "
            "process: any with the right to do that, the job itself included."
        )
        return _make(
            v,
            "sigkill",
            summary,
            "low",
            title="SIGKILL sent by a process",
            evidence=evidence,
            unseen=_unseen(v, kill=True),
            checks=CHECK_EXTERNAL,
        )
    if strength == "counters" and aside:
        summary = (
            f"{sender} The kernel's OOM killer {acted.partition(':')[0]}, and "
            f"no stop request came {before}. Host swap was nearly full, but this job held "
            "almost none of it and RAM was still available, which makes a kill for memory "
            f"unlikely.{earlier}"
        )
        return _make(
            v,
            "sigkill",
            summary,
            "low" if wrapped or not survived else "medium",
            title="SIGKILL sent by a process",
            evidence=evidence,
            unseen=_unseen(v, kill=True),
            checks=CHECK_EXTERNAL + CHECK_PRESSURE[:1],
        )
    if earlier:  # only a cgroup's counter tells that, so nothing here is about macOS
        summary = (
            f"{sender} No stop request came {before}, and the last sample shows no memory "
            f"running out.{earlier}"
        )
        return _make(
            v,
            "sigkill",
            summary,
            "medium" if survived and strength == "counters" else "low",
            title="SIGKILL sent by a process",
            evidence=evidence,
            unseen=_unseen(v, kill=True),
            checks=CHECK_EXTERNAL,
        )
    if strength in ("counters", "macos-calm"):
        elsewhere = v.host_kills is not None and v.host_kills.rise > 0
        summary = (
            f"{sender} The record shows no out-of-memory kill{' of this job' if elsewhere else ''}"
            f", no sign of memory running out and no stop request {before}."
        )
        levels = ("high", "medium") if strength == "counters" else ("medium", "low")
        return _make(
            v,
            "sigkill",
            summary,
            levels[1] if wrapped else levels[0],
            evidence=evidence,
            unseen=_unseen(v, kill=True),
            checks=CHECK_EXTERNAL,
        )
    summary = (
        "The command was killed by SIGKILL, and this system exposed nothing that separates "
        "an out-of-memory kill from a kill sent by another process."
    )
    if strength == "partial":
        summary = (
            "The command was killed by SIGKILL. The record has no reading of the kernel's "
            "OOM-kill counters from after the end, and that reading would tell an "
            "out-of-memory kill from a kill sent by another process."
        )
    return _make(
        v,
        "unknown",
        summary,
        "low",
        evidence=evidence,
        unseen=_unseen(v, kill=True),
        checks=CHECK_EXTERNAL + CHECK_OOM_HOST[:1],
    )


def _earlier_oom(v: _View, wrapped: bool) -> tuple[str, bool]:
    """For a job that was not OOM-killed, but ended soon after an OOM kill: what to say
    about that one, and whether the record shows that the job survived it."""
    kills, risen = v.cg_kills, v.risen(v.cg_kills)
    if not v.tied(kills) or risen is None or v.end is None:
        return "", True
    gap = fmt_secs(max(0.0, v.end - risen))
    may = " Whatever watches over the job may have ended it for that."
    if wrapped or v.went_on(kills)[0]:
        return (
            f" The OOM killer had killed another process of the cgroup {gap} before, and the "
            f"job ran on.{may}"
        ), True
    return (
        f" The OOM killer had killed a process of the cgroup {gap} before. The record does not "
        "say which one. The command was probably not it, because a process that is killed is "
        f"mostly gone sooner.{may}"
    ), False


def _what_the_oom_killer_did(v: _View, earlier: str, survived: bool) -> str:
    """For a job that it did not kill, as the kernel's counters show. See _earlier_oom()."""
    if earlier:
        return "did not do it" if survived else "probably did not do it"
    kills, host = v.cg_kills, v.host_kills
    if not (kills and kills.rise) and not (host and host.rise):
        return "did not act: its counters did not move"
    if kills is None:
        return "killed nothing at the end"
    return "killed no process of this job's cgroup" + (" at the end" if kills.rise else "")


def _still_running(v: _View) -> tuple[int, str] | None:
    """(pid, what) of a process of the job that is still alive, when `why` runs on its host.

    A pid counts only when the process behind it started when the record says that one
    did, so a process that got the pid later is not taken for it.
    """
    if v.place != HERE:
        return None
    child, spawn = v.rec.child_pid, v.rec.first("spawn") or {}
    if child is not None and pid_alive(child):
        started = process_start(child)
        if started is not None and started == spawn.get("start"):
            return child, "the command"
    for pid, py in sorted(v.rec.py.items()):
        if pid == child or py.exit_t is not None or not pid_alive(pid):
            continue
        started = process_start(pid)
        if started is None:
            continue
        same = started == py.start
        if py.start is None and v.mac and py.started is not None:
            # Python itself cannot read that on macOS. There it is a time of the clock.
            low = (py.started if v.start is None else v.start) - 2.0
            same = low <= started / 1e6 <= py.started + 2.0
        if same:
            return pid, "a Python process of the job"
    return None


def _outlived(v: _View) -> tuple[float, float, int, bool] | None:
    """(whykilled's last entry, a later entry in the stack record, its pid, and whether that
    entry is the exit mark) when the job ran on well after whykilled had stopped."""
    last, python = v.rec.supervisor_last(), v.rec.python_last()
    if last is None or python is None or v.rec.cut:  # cut: it may only have had no room to write
        return None
    command = v.rec.py.get(v.rec.child_pid) if v.rec.child_pid is not None else None
    if v.meta.get("pdeathsig") and command is not None:
        # The kernel kills that one with whykilled. So whykilled was there for as long, even if
        # it wrote nothing: on a machine that is short of memory it can stand still for long.
        last = max([last, *(s.t for s in command.samples[-1:]), command.exit_t or last])
    elif v.meta.get("guarded") and command is not None and command.exit_t is None:
        # On macOS a helper process does that, and it may have been killed as well.
        seen = max([last, *(s.t for s in command.samples[-1:])])
        last = seen if seen - last <= STANDSTILL else last
    times = [s["t"] for s in v.rec.samples[-100:]]
    waits = [after - before for before, after in zip(times, times[1:], strict=False)]
    slack = max(OUTLIVED, OUTLIVED_WAITS * max(waits, default=0.0))
    slack = max(slack, 4.0 * float(v.meta.get("interval") or 0.5))
    return (last, *python) if python[0] - last > slack else None


def _supervisor_gone(
    v: _View, alive: tuple[int, str] | None, outlived: tuple[float, float, int, bool] | None
) -> Diagnosis:
    last, confidence = v.rec.supervisor_last(), "high"
    evidence = [f"whykilled's last entry in the record is at {fmt_clock(last)}, with no exit"]
    last = last if outlived is None else outlived[0]
    own = v.killed("whykilled")
    if own is not None:
        evidence.append(f'the kernel log names pid {own.pid}, which was whykilled: "{own.line}"')
    evidence += _signal_lines(v)
    if outlived is not None:
        stopped, later, pid, exited = outlived
        did = "exited at" if exited else "wrote stack samples until"
        evidence.append(
            f"pid {pid}, a Python process of the job, {did} {fmt_clock(later)}, "
            f"{fmt_secs(later - stopped)} after that"
        )
    if alive is not None:
        pid, what = alive
        evidence.append(f"pid {pid} is still running, and it started when {what} did")
        summary = (
            f"whykilled was stopped at {fmt_clock(last)}, but the job was not: {what} is "
            f"still running as pid {pid}. The record covers the job only up to the moment "
            "whykilled stopped."
        )
    else:
        assert outlived is not None
        more = fmt_secs(outlived[1] - outlived[0])
        ran = (
            f"exited {more} later" if outlived[3] else f"kept writing stack samples for {more} more"
        )
        summary = (
            f"whykilled was stopped at {fmt_clock(last)}, but the job ran on: a Python "
            f"process of it {ran}. How the job ended is not recorded."
        )
        if outlived[1] - outlived[0] <= STANDSTILL:
            confidence = "medium"
            summary += (
                " It is also possible that whykilled only stood still in that time, as it can "
                "where memory is short, and was stopped later. A stop request that came in "
                "between would then be missing in the record."
            )
    checks = [
        "Find out what stopped whykilled: a kill of its own pid, a memory watchdog that "
        "picked it, or the end of the session that started it.",
    ]
    child = v.rec.child_pid
    tied = bool(v.meta.get("pdeathsig") or v.meta.get("guarded"))
    if tied and alive is not None and alive[0] == child:
        checks.append(
            "The command normally dies with whykilled. One that runs as another user, as with "
            "`sudo`, does not: stop it by its pid if it should not run on."
        )
    elif tied:
        line = "The command itself dies with whykilled, but processes it started do not"
        if child is not None and v.meta.get("job_group") == "own":
            line += f": `pgrep -a -g {child}` lists those still in its process group"
        checks.append(line + ".")
    else:
        checks.append(
            "On this system the command is not killed with whykilled: stop it by its pid if "
            "it should not run on."
        )
    return _make(
        v,
        "supervisor-gone",
        summary,
        confidence,
        evidence=evidence,
        unseen=["how the job ended: whykilled was not running to see it", *_unseen(v, False)],
        checks=checks,
        facts={"still_running": alive[0] if alive else None},
    )


def _together(v: _View) -> tuple[str, bool]:
    """What the record says about whether the command stopped when whykilled did, and
    whether that is known."""
    if v.meta.get("pdeathsig"):
        return (
            "whykilled has the kernel kill the command when whykilled dies (PR_SET_PDEATHSIG), "
            "so the command ended with it, even if only whykilled was killed. A command that "
            "runs as another user, as with `sudo`, is the exception: it may have run on"
        ), True
    if v.meta.get("guarded"):
        return (
            "a helper process of whykilled kills the command when whykilled is killed, so the "
            "command ended with it. It may have run on if it runs as another user, as with "
            "`sudo`, or if the helper was killed as well"
        ), True
    last, python = v.rec.supervisor_last(), v.rec.python_last()
    if last is not None and python is not None:
        after = max(0.0, python[0] - last)
        if not after:
            line = "no Python process of the job wrote a stack sample after whykilled's last entry"
        elif python[2]:
            line = (
                f"a Python process of the job exited {fmt_secs(after)} after whykilled's last entry"
            )
        else:
            line = (
                "the last stack sample of the job's Python processes came "
                f"{fmt_secs(after)} after whykilled's last entry"
            )
        return line, True
    return (
        "whether the command stopped at the same moment is not recorded: here the command "
        "is not killed with whykilled, and it left no stack samples to show when it stopped"
    ), False


def _logged(v: _View, prefix: list[str]) -> Diagnosis | None:
    """For a run without an end: an OOM kill at that moment that the kernel log tells of."""
    last, own, named = v.last_t or 0.0, v.killed("whykilled"), v.killed("command")
    itself = named is not None
    if named is None:
        # The kill of another process may be why the rest was stopped, if it came right then.
        named = v.killed("job", since=last - DYING, until=last + DYING)
    if named is None and own is None:
        return None
    evidence, victim = list(prefix), "whykilled"
    if named is not None:
        victim = "the command" if itself else "a process of the job"
        evidence.append(_named(v, named))
    if own is not None:
        also = " as well" if named is not None else ""
        evidence.append(f"the kernel log names pid {own.pid}{also}, which was whykilled itself")
    group = v.group_kill() if own is not None else None
    if group is not None:
        evidence.append(group)
    found = _oom(v, evidence, victim, inferred=not itself and own is None, kernel=named or own)
    if own is not None and named is not None:
        why = "which happens while the memory of the command is not free yet"
        if group is not None:
            why = "because memory.oom.group has it kill all processes of the cgroup together"
        found.summary += f" It killed whykilled as well, {why}. So the record has no end."
    elif own is not None:
        found.summary += " The command normally dies with whykilled."
    elif not itself:
        found.summary += (
            " The record stops right after that. So whatever watches over the job has probably "
            "stopped the rest of it for this."
        )
    return found


def _unlogged(v: _View, prefix: list[str], gap: float | None, extra: list[str]) -> Diagnosis | None:
    """For a run without an end: an OOM kill that nothing names, if the signs are there.

    `gap` is the time from a stop request to the last entry, if there was one.
    """
    if v.acted is False:
        return None  # ruled out
    later, group, course = v.later, v.group_kill(), v.on_course()
    evidence = list(prefix)
    if v.at_limit():
        evidence.append("at the last sample " + "; ".join(v.pressure()))
        summary = "The cgroup was at its memory limit when the record stops."
    elif course is not None:
        evidence.append(
            f"at the pace of the last samples ({fmt_bytes(int(course[0]))}/s), the cgroup would "
            f"have been at its limit {fmt_secs(course[1])} after the last one"
        )
        summary = "The cgroup was about to reach its memory limit when the record stops."
    elif group and v.soon and not (v.host_low() and not v.small_job()):
        summary = (
            "The record stops, and the kernel's OOM killer acted on this machine soon after the "
            "last sample. Memory that is taken in one go does not show in the samples."
        )
    else:
        return None  # what has happened on the machine since is in the evidence all the same
    if group:
        summary += " A group OOM kill that took every process, whykilled included, fits this."
    else:
        summary += (
            " An OOM kill fits this. The kernel can kill whykilled right after the command, "
            "while the memory of that is not free yet."
        )
    if later is None:
        summary += (
            " The kernel's counter could not be read afterwards, so this is an inference from "
            "the last samples."
        )
    else:
        evidence += [line for line in (later.line(), v.log_line()) if line]
    evidence += ([group] if group else []) + _oom_lines(v) + extra
    signals = _signal_lines(v)
    evidence += signals
    if signals and gap is not None:
        evidence.append(
            f"the last entry of the record is {fmt_secs(gap)} after that, which is no grace "
            "period. systemd sends SIGTERM to all processes of a unit when the kernel kills one "
            "of them for memory"
        )
    return _make(
        v,
        "oom-cgroup",
        summary,
        "medium" if (group or v.soon) and not v.rec.cut else "low",
        evidence=evidence,
        unseen=_unseen(v, kill=False),
        checks=CHECK_OOM_CGROUP,
        facts={"limit": v.limit},
    )


def _stopped_for_oom(v: _View, prefix: list[str]) -> Diagnosis | None:
    """An OOM kill right before the stop request that ended the job. The kill is the cause then:
    systemd stops all of a unit when the kernel has killed one process of it for memory.

    The record has the counters from the moment that whykilled received the request. Only the
    first kill of the run counts here: a later one shows that nothing stops the job for that.
    """
    first = next(iter(v.stop_attempt()), {})
    at, own = first.get("t", v.end), v.cg_kills is not None
    rows = _values(v.cg, "ev", "oom_kill") if own else _values(v.host, None, "oom_kill")
    if at is None or not rows or rows[0][0] > at:
        return None
    base = rows[0][1]
    counted = dict(enumerate(first.get("kills") or [])).get(0 if own else 1)
    exact = counted is not None or not first  # and not from a sample that came after it
    if counted is None:
        counted = next((count for t, count in rows if t > at), rows[-1][1])
    since = max(t for t, count in rows if t <= at and count == base)
    shown = next((t for t, count in rows if count > base), at)
    if counted <= base or at - v._seen(shown) > AT_ONCE:
        return None
    v.kill_time = shown
    kernel = v.killed("job", since=since, until=max(at, v._seen(shown)) + AT_ONCE)
    if kernel is None and not own and v.spared is not None:
        return None  # the machine's counter has risen for others
    evidence = list(prefix)
    if kernel is not None:
        evidence.append(_named(v, kernel))
    name = str(first.get("name") or (v.exit or {}).get("name") or "SIGTERM")
    what = v.name("oom_kill") if own else "/proc/vmstat oom_kill"
    before = f"before {name} came" if first else "before the end"
    span = f"in the {fmt_secs(at - since)} {before}"
    if not exact and shown > at:
        span = f"between the readings {fmt_secs(at - since)} before and "
        span += f"{fmt_secs(shown - at)} after {name} came"
    evidence.append(f"{what} rose from {base} to {counted} {span}")
    victim = "a process of the job"
    if kernel is None:
        victim = "a process of this cgroup" if own else "a process on this machine"
    found = _oom(v, evidence, victim, inferred=True, kernel=kernel)
    # That has a line about the same rise, timed from the end of the run.
    again = f"{what} rose from {base} to {counted}{'' if own else ' on this machine'}; "
    found.evidence = [
        line for line in found.evidence if not line.startswith(again) or "SIGKILL" in line
    ]
    if not own and kernel is None or at - since > REACTION or not v.own:
        found.confidence = "low"
    gap = max(0.0, (v.end or at) - at)
    ex, after = v.exit or {}, fmt_secs(gap)
    if v.exit is None:
        how = f"The record stops after another {after}."
    elif not first:
        how = f"{name} ended the command."
    elif ex.get("signal") is not None:
        how = f"After another {after} the command was ended by {ex.get('name')}."
    else:
        how = f"After another {after} the command left with exit code {ex.get('code')}."
    found.title += f", and then a stop request ({name})"
    found.summary += (
        f" A stop request ({name}) came right after that kill. systemd sends one to all "
        "processes of a unit when the kernel has killed one of them for memory, and other "
        f"programs that watch over a job do the same. {how}"
    )
    hint = _grace_hint(gap)
    if hint and (v.exit is None or ex.get("signal") == SIGKILL or ex.get("code") == 128 + SIGKILL):
        found.evidence.append(hint)
    found.checks = found.checks + CHECK_OOM_STOP
    if first:
        found.facts.update(stop_signal=name, grace=round(gap, 3))
    return found


def _no_exit(v: _View) -> Diagnosis:
    """whykilled never recorded an exit: it was stopped before the command's end."""
    alive, outlived = _still_running(v), _outlived(v)
    if alive is not None or outlived is not None:
        return _supervisor_gone(v, alive, outlived)
    together, known = _together(v)
    stops = "has" if v.last_t is None else f"stops at {fmt_clock(v.last_t)} with"
    prefix = [
        f"the record {stops} no exit entry: whykilled was stopped, so the end itself was not "
        "observed",
        together,
    ]
    if v.rec.child_pid is None:
        return _make(
            v,
            "unknown",
            "whykilled was stopped before it had started the command. A machine that went down "
            "at once leaves such a record as well, if the latest entries had not reached the "
            "disk.",
            "low" if v.rec.cut else "medium",
            title="whykilled was stopped before the command was started",
            evidence=[prefix[0], "the record has no entry about the start of the command"],
        )
    logged = _logged(v, prefix)
    if logged is not None:
        return logged
    stop, stale = _recent_stop(v)
    if v.fatal(v.cg_kills) and not v.before(v.cg_kills, stop):
        dying = bool(v.dying(v.cg_kills))
        victim = "the command" if dying else "processes of the job"
        return _oom(v, prefix, victim, inferred=not dying)
    if v.cg_kills is None and v.fatal(v.host_kills) and not v.before(v.host_kills, stop):
        dying = bool(v.dying(v.host_kills))
        victim = "the command" if dying else "a process on this machine"
        return _oom_by_host(v, prefix, victim, sure=dying)
    asked = _stopped_for_oom(v, prefix) if stop is not None else None
    if asked is not None:
        return asked
    calm, strength = _no_oom(v)
    group = v.group_kill()
    extra = [line for line in (_trend(v), _gpu_line(v)) if line] + stale
    gap = v.last_t - stop["t"] if stop is not None and v.last_t is not None else None
    if gap is None or gap < AT_ONCE:
        unlogged = _unlogged(v, prefix, gap, extra)
        if unlogged is not None:
            return unlogged
    if stop is not None and gap is not None:
        evidence = prefix + _signal_lines(v)
        evidence.append(f"the last entry of the record is {fmt_secs(gap)} after {stop.get('name')}")
        hint = _grace_hint(gap)
        if hint:
            evidence.append(hint)
        summary = (
            f"Something asked the job to stop with {stop.get('name')} and, about "
            f"{fmt_secs(gap)} later, killed whykilled"
            + (", and the command with it" if known else "")
            + ". This is how an orchestrator stop, a preemption or a time limit ends a job "
            "that does not exit in time."
        )
        doubt = _doubt(stop)
        return _make(
            v,
            "term-then-kill",
            summary + doubt,
            "medium" if gap <= GRACE_HIGH and not doubt and not v.rec.cut else "low",
            evidence=evidence + calm + extra,
            unseen=_unseen(v, kill=True),
            checks=CHECK_STOP,
            facts={"stop_signal": stop.get("name"), "grace": round(gap, 3)},
        )
    acted, share, small = v.acted, v.share_of_used(), v.small_job()
    if v.host_low() and not small and acted is not False:
        summary = (
            "The host was almost out of memory when the record stops. A host OOM kill, or "
            "the machine going down under memory pressure, fits this."
        )
        return _make(
            v,
            "oom-host",
            summary,
            "medium" if v.soon and not v.rec.cut else "low",
            evidence=prefix + calm + extra,
            unseen=_unseen(v, kill=False),
            checks=CHECK_OOM_HOST,
        )
    unheard, before = _unheard(v), _before_it(bool(stale))
    quiet = _quiet(v, "end", bool(stale), unheard)
    nothing, missing = "no stop request", ""
    if unheard is not None:
        nothing += " in the record"
        missing = (
            f" But whykilled wrote nothing in its last {fmt_secs(unheard)}, so a stop request or "
            "a shortage of memory in that time would be missing there."
        )
    no_warning = "" if stale or unheard else " with no warning"
    at_once = f"everything was stopped at once{',' if no_warning else ''}{no_warning}"
    alone = (
        " So does a SIGKILL to whykilled alone, because the command dies with it."
        if v.meta.get("pdeathsig") or v.meta.get("guarded")
        else ""
    )
    signs = v.pressure()
    pressure: list[str] = [group] if group else []
    checks = CHECK_VANISHED + (CHECK_OOM_CGROUP[1:] if group else [])
    if signs:
        pressure.append("at the last sample " + "; ".join(signs))
        checks += CHECK_PRESSURE[:1]
        if small and share is not None:
            pressure.append(_share_line(share))
            checks += CHECK_OOM_HOST[:1]
    calm_memory, memory = False, " and no sign of memory running out in the last samples"
    if acted is False:
        calm_memory = True
        memory += f", and the kernel's OOM killer did not do it: {v.cleared()}"
    elif acted:
        memory += (
            ". An out-of-memory kill is possible all the same: the kernel's OOM killer has acted "
            "on this machine since the last sample"
        )
    elif group:
        memory = (
            ". An out-of-memory kill fits as well: here it takes every process at once, and "
            "memory that is taken in one go does not show in the samples"
        )
    elif strength == "macos-warning":  # and macOS has no counter that would tell
        memory = (
            ". macOS reported memory pressure at the warning level, one below critical, in the "
            "last samples, so a kill for memory is unlikely but not ruled out"
        )
    else:
        calm_memory = True
    maybe = "so a kill for memory is possible"
    if acted is False:
        maybe = (
            "so a kill by a memory watchdog such as systemd-oomd is possible, but not by the "
            f"kernel's OOM killer: {v.cleared()}"
        )
    if not known:
        if signs:
            memory = f", while memory was running short in the last samples, {maybe}"
        summary = (
            f"whykilled was stopped, with no stop request {before}{memory}. Whether the command "
            "stopped with it is not recorded: here the command runs on when only whykilled "
            "is killed."
        )
        return _make(
            v,
            "vanished",
            summary,
            "low",
            title=f"whykilled was stopped{no_warning}",
            evidence=prefix + pressure + calm + extra + quiet,
            unseen=_unseen(v, kill=True),
            checks=checks,
        )
    if signs:
        others = "a SIGKILL to the whole container or the machine going away"
        if alone:
            others = (
                "a SIGKILL to the whole container, the machine going away, or a SIGKILL to "
                "whykilled alone, which the command dies with"
            )
        summary = (
            f"Every process of the job, whykilled included, stopped at once, with {nothing} "
            f"{before}. Memory was running short in the last samples, {maybe}. The record cannot "
            f"tell that from {others}.{missing}"
        )
        return _make(
            v,
            "vanished",
            summary,
            "low",
            title=at_once,
            evidence=prefix + pressure + calm + extra + quiet,
            unseen=_unseen(v, kill=True),
            checks=checks,
        )
    swap = v.swap_full()
    aside = [swap[0]] if swap is not None and not swap[1] else []  # nearly full, not counted
    summary = (
        f"Every process of the job, whykilled included, stopped at once. There was {nothing} "
        f"{before}{memory}.{missing} A SIGKILL to the whole container or process group does "
        "this, and so does the machine going away." + alone
    )
    return _make(
        v,
        "vanished",
        summary,
        "medium" if calm_memory and not unheard and not v.rec.cut else "low",
        title=at_once if aside or stale or unheard or not calm_memory else None,
        evidence=prefix + pressure + calm + aside + extra + quiet,
        unseen=_unseen(v, kill=True),
        checks=checks,
    )


def _asked(v: _View) -> tuple[list[dict], float] | None:
    """The stop request that may belong to an end which was no SIGKILL: its signals of one
    kind, and the seconds from the first of them to the end."""
    attempt = _surest([sig for sig in v.stop_attempt() if sig.get("to") != "failed"])
    if not attempt or v.end is None or v.end - attempt[-1]["t"] > GRACE_HIGH:
        return None
    requests = [sig for sig in attempt if sig.get("name") == attempt[-1].get("name")]
    return requests, max(0.0, v.end - requests[0]["t"])


def _own_errors(v: _View, since: float) -> list[tuple[float, str]]:
    """The errors of its own that the program has reported since then, and when."""
    found = []
    for lines in v.rec.output.values():
        for at, line in enumerate(lines):
            begin = OWN_ERROR.search(line.text)
            if begin is None or line.t < since:
                continue
            message = line.text
            if "Traceback" in begin.group():
                # The exception is named after the indented lines. Some launchers put the
                # rank of the process before each line.
                before = line.text[: begin.start()]
                rest = (after.text.removeprefix(before) for after in lines[at + 1 :])
                message = next((text for text in rest if text.strip() and text[0] != " "), message)
            found.append((line.t, message.strip()))
    return sorted(found, key=lambda error: error[0])


def _names(message: str, sig: dict) -> bool:
    """Does an error message name this signal?"""
    name = str(sig.get("name"))
    told = rf"{name}|(?i:\bsignal: {STOP_SIGNALS[name]}\b)"
    told += rf"|(?i:\b(?:got|received|caught|by) signal:? {sig.get('sig')}\b)"
    if name == "SIGINT":
        told += "|KeyboardInterrupt"
    return re.search(told, message) is not None


def _stopped(v: _View, code: int) -> Diagnosis | None:
    """The command was asked to stop and left by itself soon after that, with any exit code.

    None when an error of its own explains the end as well or better. A program can answer a
    signal, as many servers read their settings again on SIGHUP, and fail later by itself.
    """
    asked = _asked(v)
    if asked is None or v.end is None:
        return None
    requests, gap = asked
    first, last = requests[0], requests[-1]
    name = first.get("name")
    summary = (
        f"The job was asked to stop with {name}, and after {fmt_secs(gap)} the command left with "
        f"exit code {code}. An orchestrator, a batch system, a parent process or `kill <pid>` "
        "sends such a request, and Ctrl-C is one."
    )
    evidence = _signal_lines(v)
    errors = _own_errors(v, first["t"]) if code else []
    named = next((error for error in reversed(errors) if _names(error[1], first)), None)
    if named is not None and errors[-1][0] - named[0] > STOP_PROMPT:
        named = None  # it went on after that one, and has reported something else since
    same = next((s for s in v.stop_attempt() if code == 128 + (s.get("sig") or -1)), None)
    soon, sure = v.end - last["t"] <= STOP_PROMPT, name in SURE_STOPS
    confidence = "high"
    if same is not None:
        summary += (
            f" {code} is 128 + {same['sig']}, the usual code for an end by {same.get('name')}."
        )
    elif named is not None:
        evidence.append(f"an error in the output names the signal: {_quoted(named[1])}")
        if v.end - named[0] > STOP_PROMPT and not (soon and sure):
            confidence = "medium"
            summary += (
                f" An error in its output names the signal, {fmt_secs(v.end - named[0])} before "
                "the end. Most programs leave for such an error, but one can also report it and "
                "go on."
            )
    elif errors:
        if not (soon and sure):
            return None
        confidence = "medium"
        summary += " It reported an error so soon after the request that one probably led to it."
        evidence.append(f"the output shows an error after that: {_quoted(errors[-1][1])}")
    elif not (soon and sure):
        if code and not (soon or sure):
            return None
        confidence = "medium"
        summary += " That the request led to the end is likely, but nothing in the record shows it."
        summary += _doubt(first)
        if code and (v.meta.get("capture") or {}).get("stderr") == "inherit":
            confidence = "low"
            summary += (
                " The output was not recorded, so an error of its own may have ended it as well."
            )
    evidence += _oom_on_the_way(v)
    return _make(
        v,
        "stopped",
        summary,
        confidence,
        title=f"stopped on request ({name})",
        evidence=evidence + [line for line in (_trend(v),) if line],
        unseen=[f"who sent the {name}: the kernel does not tell the target or its parent"],
        checks=CHECK_STOP[:1],
        facts={"stop_signal": name, "grace": round(gap, 3)},
    )


def _oom_on_the_way(v: _View) -> list[str]:
    """An evidence line about OOM kills in this cgroup during a run that they did not end."""
    kills = v.cg_kills
    if kills is None or not kills.rise:
        return []
    when = v.when(kills)
    # The kills had been counted once more when a stop request came.
    stop = next((sig for sig in v.signals if (sig.get("kills") or [None])[0] == kills.last), None)
    if stop is not None and kills.since <= stop["t"] < (kills.rise_t or 0.0):
        when = f"in the {fmt_secs(stop['t'] - kills.since)} before {stop.get('name')} came"
    return [
        f"{v.name('oom_kill')} rose by {kills.rise} during the run, the last time {when}: the OOM "
        "killer killed a process of this cgroup then"
    ]


def _signalled(v: _View, name: str, wrapped: bool) -> Diagnosis:
    """The command was ended by a signal or, with `wrapped`, left with the code for that."""
    prefix = []
    confidence, title = "high", None
    code = (v.exit or {}).get("code")
    if wrapped:
        number = int(code or 0) - 128
        prefix.append(
            f"exit code {code} is 128 + {number}: a shell reports this way that {name} ended a "
            f"process it waited for, and a program that handles {name} may leave with it too"
        )
        confidence, title = "medium", f"exit code {code}, which stands for {name}"
    extra = _oom_on_the_way(v) + [line for line in (_trend(v),) if line]
    if name == "SIGTERM":
        evidence = prefix + _signal_lines(v)
        received = v.before_end(name)
        if received and v.end is not None:
            which = "that" if len(received) == 1 else "the last"
            after = fmt_secs(v.end - received[-1]["t"])
            evidence.append(f"the command ended {after} after {which} SIGTERM")
        else:
            whom = "a process of the job" if wrapped else "the command"
            evidence.append(
                "no SIGTERM reached whykilled before the end: whoever sent it sent it straight "
                f"to {whom}"
            )
        summary = (
            "The command or a process that it waited for was asked to stop with SIGTERM."
            if wrapped
            else "SIGTERM, a request to stop, ended the command. It had no handler for that "
            "signal, or one that let the signal end it after all."
        )
        summary += " An orchestrator, a batch system, a parent process or `kill <pid>` sends it."
        return _make(
            v,
            "sigterm",
            summary,
            confidence,
            title=title,
            evidence=evidence + extra,
            unseen=_unseen(v, kill=False)
            + ["who sent the SIGTERM: the kernel does not tell the target or its parent"],
            checks=CHECK_STOP,
        )
    if name in CRASH_SIGNALS:
        return _crash(v, name, prefix, extra)
    meaning = OTHER_SIGNALS.get(name)
    evidence = prefix + ([f"{name} means {meaning}"] if meaning else []) + _signal_lines(v)
    how = f"left with the code for an end by {name}" if wrapped else f"was ended by {name}"
    summary = f"The command {how}" + (f": {meaning}." if meaning else ".")
    left = (v.rec.first("timer") or {}).get("left")
    if name == "SIGALRM" and left is not None and v.duration is not None:
        evidence.append(
            f"whykilled was started with a timer that was to go off {fmt_secs(left)} later, and "
            "handed it on to the command"
        )
        if abs(v.duration - left) <= 1.0:
            summary += (
                " The program that started whykilled had set that timer, as "
                "`perl -e 'alarm 60; exec @ARGV'` does for a time limit."
            )
    return _make(
        v,
        "signal",
        summary,
        confidence,
        title=title or f"ended by {name}",
        evidence=evidence + extra,
        unseen=_unseen(v, kill=False),
    )


def _gone(v: _View, py: PyRecord, after: float) -> bool:
    """Do the stacks of this process end more than `after` seconds before the end of the run, so
    that it may well have been no Python process any more? os.execv() makes another program of
    it, and os._exit() ends it, as in forked workers. Neither leaves a note. But a native call
    that holds the interpreter lock ends the stacks as well."""
    if py.blind is not None:
        return False  # something else ended them
    last = py.samples[-1].t if py.samples else py.started
    after = max(after, 10 * (py.interval or 0.0))
    return v.end is not None and last is not None and v.end - last > after


def _noted(v: _View, wrapped: bool) -> bool:
    """Did faulthandler write down the Python stack of the crash that ended the run? If the
    command has crashed and is a Python process, only its own note counts: the job can have got
    over the crash of another one. `timeout` and others pass on the crash of the job as theirs."""
    command = v.rec.child_pid
    if not wrapped and command in v.rec.watched:
        return command in v.rec.faults
    return bool(v.rec.faults)


def _unnoted(v: _View, wrapped: bool) -> bool:
    """Can a Python process have crashed without a word from faulthandler, which whykilled had
    turned on there? With `wrapped` it was not the command itself, and not known which it was."""
    if not wrapped:
        py = v.rec.py.get(v.rec.child_pid)
        return v.rec.child_pid in v.rec.watched and (py is None or py.exit_t is None)
    there = [v.rec.py[pid] for pid in v.rec.watched if pid in v.rec.py]
    return any(py.exit_t is None and not _gone(v, py, v.dump) for py in there)


def _crash(v: _View, name: str, prefix: list[str], extra: list[str]) -> Diagnosis:
    hints = _output_hints(v)
    evidence = prefix + [f"{name} means {CRASH_SIGNALS[name]}", *(hint.text for hint in hints)]
    noted = _noted(v, bool(prefix))
    if noted:
        evidence.append("faulthandler wrote the Python stack at the crash (shown below)")
    elif v.rec.faults:
        evidence.append(
            "faulthandler wrote the Python stack of another process that crashed (shown below)"
        )
    evidence += _signal_lines(v)
    near = [hint for hint in hints if v.near_end(hint.t)]
    said = {hint.kind for hint in near}
    # With a core dump, a message from long before the end counts as well, but less: the program
    # may have got over what it says, and nothing shows how long the kernel took for the dump.
    kind = next((kind for kind in ("alloc", "heap", "shm") if kind in said), None)
    age = min((v.end - hint.t for hint in near if hint.kind == kind), default=0.0)
    when = "just before the end"
    if age > OOM_WINDOW:
        when = (
            f"{fmt_secs(age)} before the end (the kernel can have been writing the core dump "
            "since then)"
        )
    title = f"crash in native code ({name})"
    # An exit code that stands for the signal (`prefix`) is less than the signal itself.
    sure = (not prefix or noted or said) and age <= OOM_WINDOW
    confidence = "high" if sure else "medium"
    if noted:
        checks = ["The Python stack at the crash shows which call entered the native code."]
    else:
        checks = CHECK_NATIVE.copy()
        if (v.exit or {}).get("core"):
            checks = CHECK_CORE_MAC.copy() if v.mac else CHECK_CORE.copy()
        if v.mac:
            checks[0] += (
                " macOS also writes a crash report with the native stack into "
                "~/Library/Logs/DiagnosticReports."
            )
        if v.rec.py and v.meta.get("faulthandler") is False:
            checks.append("Without `--no-faulthandler` the report has the Python stack as well.")
    shm = _shm_line(v) if name == "SIGBUS" else None
    if shm is not None:
        evidence.append(shm[0])
    if "alloc" in said:
        title = f"a memory allocation failed, and the process ended with {name}"
        refused = (
            f"The process was refused memory and did not go on without it: it ended with {name}."
        )
        if age > OOM_WINDOW:
            refused = (
                f"The process was refused memory then, and it ended with {name}. It can also have "
                "gone on without that memory and crashed for another reason."
            )
        summary = (
            f"The output reports a failed memory allocation {when}. {refused} An OOM kill is "
            "something else: it is a SIGKILL, and the process cannot print anything."
        )
        limit = _limit_line(v)
        evidence += [line for line in (limit, _usage_line(v), _host_line(v)) if line]
        checks = CHECK_ALLOC
    elif "heap" in said:
        title = f"the JavaScript heap was full, and the process ended with {name}"
        summary = (
            "V8, the JavaScript engine of Node.js, has a limit of its own for the heap. The "
            f"output reports that the heap was full {when}, and V8 then ends the "
            "process itself. An OOM kill is something else: it is a SIGKILL, and the process "
            "cannot print anything."
        )
        checks = CHECK_HEAP
    elif "shm" in said or (shm is not None and shm[1]):
        title = f"shared memory ran out ({name})"
        summary = (
            f"The process ended with {name}, which is what it gets for writing to shared "
            "memory when /dev/shm is full."
        )
        sure = "shm" in said and age <= OOM_WINDOW and shm is not None and shm[1]
        confidence = "high" if sure else "medium"
        checks = CHECK_SHM
    else:
        # A program that has turned faulthandler on for itself has its words in the output.
        lines = chain(*v.rec.output.values())
        told = noted or any("Fatal Python error" in x.text and v.near_end(x.t) for x in lines)
        command = v.rec.child_pid
        py = v.rec.py.get(command)
        where = "an extension module, a library or the interpreter"
        if not told:
            if prefix or (py is None and command not in v.rec.watched):
                where = "the program itself or a library"
            elif py is None or py.exit_t is None:
                where += ", or another program if os.exec() had put one in its place"
        summary = f"The process crashed with {name}. The fault is in native code: {where}."
        if v.linux and name == "SIGSEGV" and not told and _unnoted(v, bool(prefix)):
            evidence.append("faulthandler wrote no Python stack of the crash into the record")
            summary += (
                f" If it was {'a Python process' if prefix else 'still Python'}, it may have used "
                "up its stack, as in a very deep recursion. faulthandler cannot write anything "
                "then."
            )
            unlikely = prefix or (py is not None and _gone(v, py, 5 * DYING))
            checks = checks + CHECK_STACK if unlikely else CHECK_STACK + checks
        if name == "SIGBUS":
            summary += (
                " A file or shared memory that is mapped into memory gives the same signal "
                "when its disk or /dev/shm is full."
            )
            checks = checks + CHECK_SHM
    return _make(
        v,
        "crash",
        summary,
        confidence,
        title=title,
        evidence=evidence + extra,
        unseen=_unseen(v, kill=False),
        checks=checks,
    )


def _exit_code(v: _View, code: int, note: str | None = None) -> Diagnosis:
    hints = _output_hints(v)
    evidence = [hint.text for hint in hints]
    kills = v.cg_kills
    # The counter covers every process of the cgroup over the whole run. Only a kill just
    # before the end, or a message about a lost worker at the end, ties it to this exit.
    told = any(hint.kind == "worker" and v.near_end(hint.t) for hint in hints)
    if not (told and v.tied(kills)):
        stopped = _stopped(v, code)
        if stopped is not None:
            return stopped
    if kills is not None and kills.rise > 0:
        if v.tied(kills, OOM_NEAR) or told:
            line = f"the command itself was not killed: it exited with code {code}"
            risen = v.risen(kills)
            if risen is not None and v.end is not None and (kills.rise_t or 0.0) < v.end:
                gap = fmt_secs(max(0.0, v.end - risen))
                line += f", {gap} after the OOM-kill counter rose"
            victim = "a process of the job" if told else "a process of this cgroup"
            victim += " other than the command itself"
            diagnosis = _oom(v, [line, *evidence], victim)
            if diagnosis.confidence == "high" and not (told and v.tied(kills)):
                diagnosis.confidence = "medium"
            return diagnosis
        evidence.append(
            f"{v.name('oom_kill')} rose by {kills.rise} during the run, the last time "
            f"{v.when(kills)}: a process of this cgroup was OOM-killed then, and "
            "nothing in the record ties that to this exit"
        )
    if any(hint.kind == "alloc" for hint in hints):
        evidence += [line for line in (_limit_line(v),) if line]
    summary = (
        f"The command ended by itself with exit code {code}. Nothing killed it: its own "
        "error output is the place to look."
    )
    title, facts = None, {}
    asked = _asked(v)
    if asked is not None:  # and an error of its own may have ended it (see _stopped)
        requests, gap = asked
        first = requests[0]
        name = first.get("name")
        facts = {"stop_signal": name, "grace": round(gap, 3)}
        title = f"exited with an error {fmt_secs(gap)} after a stop request ({name})"
        summary += (
            f" {name} had asked it to stop {fmt_secs(gap)} before that. Whether the error has "
            "to do with it is not recorded: a program can answer a signal, go on, and fail "
            "later by itself."
        )
        for _, error in _own_errors(v, first["t"])[-1:]:
            evidence.append(f"the output shows an error after {name}: {_quoted(error)}")
    evidence += [line for line in (note, *_signal_lines(v), _trend(v)) if line]
    return _make(
        v,
        "exit-code",
        summary,
        None,
        title=title,
        evidence=evidence,
        unseen=[CAUGHT_UNSEEN],
        facts=facts,
    )


def _running_elsewhere(v: _View) -> Diagnosis:
    """The run is in another container or on another machine, and wrote something just now."""
    age = v.silent_for or 0.0
    if v.place == BESIDE:
        where = "in another container of this machine"
    elif v.meta.get("host") == pid_space()["host"]:
        where = "on another machine of the same name, or on this one before it was restarted"
    else:
        where = f"on another machine ({v.meta.get('host') or 'name not recorded'})"
    summary = (
        f"The record has no end, and its last entry is {fmt_secs(age)} old. The run is {where}, "
        "so its processes cannot be looked up from here. A run that is killed there stops "
        f"writing: after {fmt_secs(v.silence)} without a new entry it counts as over."
    )
    diagnosis = _make(
        v,
        "running",
        summary,
        None,
        title="still running, as far as the record shows",
        evidence=[line for line in (_trend(v), _usage_line(v)) if line],
        facts={"place": v.place, "last_entry_age": round(age, 3)},
    )
    if v.place == BESIDE:
        diagnosis.settles_in = v.silence - age
    return diagnosis


def classify(rec: Record, now: float | None = None) -> Diagnosis:
    """Name the likely cause of the end of the run stored in `rec`."""
    v = _View(rec, now)
    found = _classify(v)
    asked = found.cause in ("stopped", "sigterm", "term-then-kill") or (
        found.cause == "signal" and (v.exit or {}).get("name") in STOP_SIGNALS
    )
    if v.exit is not None and asked:
        found = _stopped_for_oom(v, []) or found
    if v.unplaced and found.cause in ("sigkill", "term-then-kill") and found.confidence == "high":
        found.confidence = "medium"
    return found


def _classify(v: _View) -> Diagnosis:
    rec = v.rec
    if not rec.meta and not rec.events:
        return Diagnosis(
            cause="unknown",
            title=TITLES["unknown"],
            headline=f"no readable record in {rec.path}",
            summary="The record is empty or unreadable.",
            confidence="low",
        )
    ex = v.exit
    if ex is None:
        if v.running and v.place != HERE:
            return _running_elsewhere(v)
        if v.running:
            return _make(
                v,
                "running",
                "The run has not ended. The sections below show its latest state.",
                None,
                evidence=[line for line in (_trend(v), _usage_line(v)) if line],
            )
        return _no_exit(v)
    sig, code = ex.get("signal"), ex.get("code")
    if sig == SIGKILL:
        return _killed(v, wrapped=False)
    if sig is not None:
        return _signalled(v, str(ex.get("name") or f"signal {sig}"), wrapped=False)
    if code == 0:
        stopped = _stopped(v, 0)
        if stopped is not None:
            return stopped
        note = _signal_lines(v)
        if v.cg_kills is not None and v.cg_kills.rise > 0:
            note.append(
                f"{v.name('oom_kill')} rose by {v.cg_kills.rise} during the run: a process of "
                "the cgroup was OOM-killed, though the command still exited with code 0"
            )
        return _make(v, "ok", "The command exited with code 0.", None, evidence=note)
    if isinstance(code, int) and code - 128 == SIGKILL:
        return _killed(v, wrapped=True)
    if not isinstance(code, int):
        return _exit_code(v, -1)
    names = {**SIGNAL_NUMBERS, **(MACOS_SIGNAL_NUMBERS if v.mac else LINUX_SIGNAL_NUMBERS)}
    name = names.get(code - 128)
    if name is None or (name in STOP_SIGNALS and _stopped(v, code) is not None):
        return _exit_code(v, code)
    if name == "SIGHUP" and not v.before_end(name):
        # A hangup of the terminal or the session reaches whykilled as well.
        note = (
            "129 is also the code for a process that SIGHUP ended (128 + 1), but no SIGHUP "
            "reached whykilled before the end, and some programs, such as git, use it for a "
            "wrong option"
        )
        return _exit_code(v, code, note)
    return _signalled(v, name, wrapped=True)
