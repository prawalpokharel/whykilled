"""Shared helpers: a builder for synthetic records, fake cgroup trees, CLI runners."""

from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from whykilled.record import HOOK_NAME, Record
from whykilled.supervisor import HOOK_DIR

# A shell without job control that starts the suite with `&` ignores SIGINT, and every
# process started from here would inherit that. whykilled leaves a signal alone that was
# ignored when it started, as under nohup, so the forwarding tests need SIGINT back.
if signal.getsignal(signal.SIGINT) == signal.SIG_IGN:
    signal.signal(signal.SIGINT, signal.default_int_handler)

LINUX = sys.platform.startswith("linux")  # asked here: tests put other names there
MIB = 1 << 20
GIB = 1 << 30

CG2 = {"version": 2, "path": "/", "dir": "/sys/fs/cgroup", "own": True, "source": "auto"}
CG1 = {
    "version": 1,
    "path": "/docker/abc",
    "dir": "/sys/fs/cgroup/memory",
    "own": True,
    "source": "auto",
}


def cg(cur, limit=256 * MIB, oom_kill=0, oom=0, hits=0, **more):
    """One cgroup v2 reading. `limit=None` is "max"; `limit=...` leaves the limit out."""
    out = {"cur": cur, "ev": {"low": 0, "high": 0, "max": hits, "oom": oom, "oom_kill": oom_kill}}
    if limit is not ...:
        out["max"] = limit
    out.update(more)
    return out


def cg_v1(cur, limit=256 * MIB, oom_kill=0, failcnt=0, **more):
    out = {"cur": cur, "max": limit, "ev": {"max": failcnt, "oom_kill": oom_kill}}
    out.update(more)
    return out


def host(avail, total=16 * GIB, oom_kill=0, **more):
    out = {"total": total, "avail": avail, "oom_kill": oom_kill}
    out.update(more)
    return out


class RecordBuilder:
    """Builds the Record that a run would have left, with times given as seconds after start."""

    START = 1_700_000_000.0
    UP = 5000.0  # seconds that the machine had been running for then

    def __init__(self, platform="linux", argv=("python", "train.py"), cgroup=CG2, **meta):
        self.meta = {
            "format": 1,
            "argv": list(argv),
            "started": self.START,
            "host": "some-other-host",
            "platform": platform,
            "supervisor_pid": 4242,
            "interval": 0.5,
            "stack_interval": 0.1,
            "capture": {"stdout": "pipe", "stderr": "pipe"},
            "mem_kind": "rss" if platform == "linux" else "footprint",
            "cgroup": cgroup if platform == "linux" else None,
            "kernel_log": "Permission denied" if platform == "linux" else None,
            "gpu_tool": None,
            "job_group": "own",
            "pdeathsig": platform == "linux",  # as whykilled records it on each system
        }
        self.meta.update(meta)
        self.events: list[dict] = []
        self.samples: list[dict] = []
        self.output: dict = {}
        self.py: dict = {}
        self.faults: dict = {}
        self.watched: set = set()
        self.cut = False
        self.child_pid = 100
        self.child_start = None  # what process_start() gave for the command

    def _event(self, t, kind, **fields):
        self.events.append({"t": self.START + t, "k": kind, **fields})
        return self

    def _reading(self, t, cg, host, more):
        fields = {"cg": cg, "host": host, **more}
        if host is not None and self.meta["platform"] == "linux":
            fields.setdefault("mono", self.UP + t)
        return {key: value for key, value in fields.items() if value is not None}

    def baseline(self, cg=None, host=None, static=None, **more):
        fields = self._reading(0.0, cg, host, more)
        self._event(0.0, "baseline", static=static or {}, **fields)
        return self._event(0.0, "spawn", pid=self.child_pid, start=self.child_start)

    def sample(self, t, mem=None, cg=None, host=None, **more):
        self.samples.append(
            {"t": self.START + t, **self._reading(t, cg, host, {"mem": mem, **more})}
        )
        return self

    def signal(
        self, t, name="SIGTERM", scope="process", to="command", tty=False, running=True, kills=None
    ):
        """A signal that whykilled received, and what it did with it unless `to` is None. With
        `kills`, the OOM kills that the cgroup and the machine had counted by then."""
        sig = {"SIGTERM": 15, "SIGINT": 2, "SIGHUP": 1, "SIGQUIT": 3, "SIGUSR1": 10}[name]
        n = 1 + sum(ev["k"] == "signal" for ev in self.events)
        self._event(t, "signal", n=n, sig=sig, name=name, running=running)
        if kills is not None:
            self._event(t, "counted", n=n, kills=kills)
        if running and to is not None:
            self._event(t, "passed", n=n, scope=scope, to=to, tty=tty)
        return self

    def kmsg(self, t, line):
        return self._event(t, "kmsg", line=line)

    def exit(self, t, signal=None, code=None, name=None, **more):
        names = {9: "SIGKILL", 15: "SIGTERM", 11: "SIGSEGV", 2: "SIGINT", 6: "SIGABRT"}
        fields = {"pid": self.child_pid, "signal": signal, "code": code, **more}
        if signal is not None:
            fields["name"] = name or names.get(signal, f"signal {signal}")
            fields.setdefault("core", False)
        self._exit_t = t
        return self._event(t, "exit", **fields)

    def final(self, cg=None, host=None, static=None, t=None, **more):
        t = self._exit_t + 0.002 if t is None else t
        self._event(t, "final", static=static or {}, **self._reading(t, cg, host, more))
        return self._event(t + 0.01, "end")

    def out(self, t, text, stream="t"):
        from whykilled.record import OutLine

        self.output.setdefault(stream, []).append(OutLine(self.START + t, stream, text))
        return self

    def build(self, path="/nonexistent/run") -> Record:
        return Record(
            path=Path(path),
            meta=dict(self.meta),
            events=list(self.events),
            samples=list(self.samples),
            output=dict(self.output),
            py=dict(self.py),
            faults=dict(self.faults),
            watched=self.watched | set(self.faults),
            cut=self.cut,
        )


@pytest.fixture
def rb():
    return RecordBuilder


# --------------------------------------------------------------------------- fake cgroups


def write_tree(root: Path, files: dict[str, str]) -> None:
    for name, text in files.items():
        path = root / name.lstrip("/")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


def v2_files(
    current=100 * MIB,
    limit: int | str = 256 * MIB,
    oom=0,
    oom_kill=0,
    hits=0,
    peak: int | None = None,
) -> dict[str, str]:
    files = {
        "memory.current": f"{current}\n",
        "memory.max": f"{limit}\n",
        "memory.events": f"low 0\nhigh 0\nmax {hits}\noom {oom}\noom_kill {oom_kill}\n"
        "oom_group_kill 0\n",
        "memory.swap.current": "0\n",
        "memory.swap.max": "0\n",
        "memory.high": "max\n",
        "memory.oom.group": "0\n",
        "memory.stat": f"anon {current - 6 * MIB}\nfile {4 * MIB}\nkernel {2 * MIB}\n"
        "shmem 0\nsock 0\n",
        "memory.pressure": "some avg10=1.50 avg60=0.40 avg300=0.10 total=1234\n"
        "full avg10=0.75 avg60=0.20 avg300=0.05 total=617\n",
    }
    if peak is not None:
        files["memory.peak"] = f"{peak}\n"
    return files


@pytest.fixture
def fake_cgroup(tmp_path):
    """A directory with the memory files of a cgroup v2 limited to 256 MiB."""
    path = tmp_path / "cgroup"
    path.mkdir()
    write_tree(path, v2_files(current=24 * MIB, peak=24 * MIB))
    return path


# ----------------------------------------------------------------------------- processes


def processes() -> list[tuple[int, int, int, str]]:
    """(pid, parent, process group, command line) of every process on the machine."""
    found = []
    if LINUX:  # slim images have no ps
        for entry in os.listdir("/proc"):
            try:
                with open(f"/proc/{int(entry)}/stat") as fh:
                    fields = fh.read().rsplit(")", 1)[1].split()
                with open(f"/proc/{int(entry)}/cmdline", "rb") as fh:
                    words = fh.read().rstrip(b"\0").replace(b"\0", b" ").decode("utf-8", "replace")
            except (ValueError, OSError):
                continue
            found.append((int(entry), int(fields[1]), int(fields[2]), words))
    else:
        done = subprocess.run(["ps", "-axo", "pid=,ppid=,pgid=,command="], capture_output=True)
        for line in done.stdout.decode("utf-8", "replace").splitlines():
            pid, parent, group, *words = line.split(None, 3)
            found.append((int(pid), int(parent), int(group), "".join(words)))
    return found


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    """End the jobs that a failed test has left behind. Their scripts are in its folder."""
    report = yield
    if report.when == "call" and report.failed and "tmp_path" in item.funcargs:
        for pid, _parent, _group, words in processes():
            if f"{item.funcargs['tmp_path']}/" in words:
                with contextlib.suppress(OSError):
                    os.kill(pid, signal.SIGKILL)
    return report


# ------------------------------------------------------------------------------ CLI runs


crashes = pytest.mark.skipif(
    sys.platform == "darwin" and not os.environ.get("WHYKILLED_TEST_CRASH"),
    reason="a deliberate crash leaves a report in ~/Library/Logs/DiagnosticReports; "
    "set WHYKILLED_TEST_CRASH=1 to run it",
)

# A crash for lack of stack, on Linux. macOS has a limit that only counts from the next exec() on.
USES_UP_ITS_STACK = """
import os, resource, sys

print(os.getpid(), flush=True)
sys.setrecursionlimit(1_000_000)
resource.setrlimit(resource.RLIMIT_STACK, (256 << 10, resource.getrlimit(resource.RLIMIT_STACK)[1]))
deep = []
for _ in range(100_000):
    deep = [deep]
repr(deep)
"""


def cli(*args: str) -> list[str]:
    return [sys.executable, "-m", "whykilled", *args]


def run_cli(*args, base: Path, timeout: float = 60, **kwargs) -> subprocess.CompletedProcess:
    env = dict(os.environ, WHYKILLED_DIR=str(base))
    env.pop("PYTHONPATH", None)
    env.update(kwargs.pop("env", {}))
    return subprocess.run(
        cli(*args),
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=timeout,
        **kwargs,
    )


def start_cli(*args, base: Path, only: bool = False, **kwargs) -> subprocess.Popen:
    """Start whykilled. `env` adds to the environment. With `only` it gets nothing else."""
    env = {**({} if only else os.environ), "WHYKILLED_DIR": str(base)}
    env.pop("PYTHONPATH", None)
    env.update(kwargs.pop("env", {}))
    return subprocess.Popen(
        cli(*args),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        **kwargs,
    )


def hook_of(run: Path) -> str:
    """Where the job of this run loaded the hook from, in a folder that no other user can write to
    and on the file system of $HOME: a copy in the record. On macOS it is the installed one."""
    return HOOK_DIR if sys.platform == "darwin" else str(run / HOOK_NAME)


def why_json(base: Path, *args: str) -> dict:
    done = run_cli("why", "--json", *args, base=base)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def external_kill(report: dict) -> None:
    """Check a report on a SIGKILL that the test sent from outside the job.

    A test's job holds a tiny share of the machine's memory, so the verdict must be a kill
    by another process even when memory is short; the report then names the shortage and
    the job's share of it. When the kernel's OOM killer acted on this machine during the
    test, the record cannot tell that apart from the test's own kill, and the test is skipped.
    """
    if report["cause"] == "oom-host":
        pytest.skip("the OOM killer acted on this machine during the test: " + report["summary"])
    assert report["cause"] == "sigkill", report["summary"]
    assert report["title"].startswith("SIGKILL sent by a process")
    if "job_memory" in report["facts"]:
        evidence = "\n".join(report["evidence"])
        assert "at the last sample" in evidence and "the job's processes held" in evidence


def wait_for(predicate, timeout: float = 60.0, step: float = 0.02):
    """Poll until `predicate()` returns something true, and return it."""
    deadline = time.monotonic() + timeout
    while True:
        value = predicate()
        if value:
            return value
        if time.monotonic() > deadline:
            raise AssertionError("timed out waiting for the condition")
        time.sleep(step)


def read_line(proc: subprocess.Popen, prefix: str, timeout: float = 60.0) -> str:
    """Read stdout lines of `proc` until one starts with `prefix`; return the rest of it."""
    seen = []
    timer = threading.Timer(timeout, proc.kill)  # ends a read that would block for ever
    timer.start()
    try:
        for line in iter(proc.stdout.readline, ""):
            if line.startswith(prefix):
                return line[len(prefix) :].strip()
            seen.append(line)
    finally:
        timer.cancel()
    proc.kill()
    _out, err = proc.communicate()
    raise AssertionError(
        f"no line starting with {prefix!r} from the command within {timeout} s. "
        f"Lines read: {seen!r}. Exit status: {proc.returncode}. stderr: {err[-2000:]!r}"
    )


@pytest.fixture(autouse=True)
def own_temp_folder(tmp_path, monkeypatch):
    """whykilled falls back to a folder in $TMPDIR, and looks for runs there too. Keep the
    tests out of the user's."""
    path = tmp_path / "tmpdir"
    path.mkdir()
    monkeypatch.setenv("TMPDIR", str(path))


@pytest.fixture(autouse=True)
def own_blocked_signals():
    """whykilled's signal handler leaves the signal blocked, for the loop to fetch the next one.
    A test that calls it without a loop must not hand that on to the tests and programs after it."""
    blocked = signal.pthread_sigmask(signal.SIG_BLOCK, ())
    yield
    signal.pthread_sigmask(signal.SIG_SETMASK, blocked)


@pytest.fixture
def base(tmp_path):
    path = tmp_path / "records"
    path.mkdir()
    return path


@pytest.fixture
def run_dir(tmp_path):
    """An empty folder, as whykilled makes one for each run."""
    path = tmp_path / "run"
    path.mkdir(mode=0o700)
    return path
