"""Process groups, signals and terminals: how many times the job gets a signal, and what
happens to it when whykilled itself goes.

Every whykilled here is started in a session of its own, so the outcome does not depend
on whether the test run itself has a terminal.
"""

from __future__ import annotations

import errno
import fcntl
import os
import select
import signal
import subprocess
import sys
import termios
import time
from pathlib import Path

import pytest

from conftest import cli, read_line, start_cli, wait_for, why_json
from whykilled.record import list_runs, load_record, pid_alive

PY = sys.executable
LINUX = sys.platform.startswith("linux")

COUNTS = """
import os, signal, sys, time

got = []
for name in ("SIGTERM", "SIGUSR1", "SIGINT", "SIGHUP", "SIGQUIT"):
    signal.signal(getattr(signal, name), lambda signum, frame: got.append(signum))
print("pid", os.getpid(), os.getpgrp(), flush=True)
quiet_since = None
while True:
    time.sleep(0.05)
    if got and quiet_since is None:
        quiet_since = time.time()
    if quiet_since is not None and time.time() - quiet_since > 1.5:
        break
print("got", " ".join(signal.Signals(s).name for s in got), flush=True)
"""


def script(tmp_path: Path, source: str, name: str = "job.py") -> str:
    path = tmp_path / name
    path.write_text(source)
    return str(path)


def counted(proc: subprocess.Popen) -> list[str]:
    out, _err = proc.communicate(timeout=60)
    lines = [line for line in out.splitlines() if line.startswith("got")]
    assert lines, out
    return lines[-1].split()[1:]


@pytest.mark.parametrize("target", ["pid", "group"])
def test_a_signal_reaches_the_job_once(base, tmp_path, target):
    proc = start_cli("run", "--", PY, script(tmp_path, COUNTS), base=base, start_new_session=True)
    job, job_group = (int(word) for word in read_line(proc, "pid ").split())
    assert job_group == job != os.getpgid(proc.pid)  # the job has a process group of its own
    if target == "pid":
        os.kill(proc.pid, signal.SIGUSR1)  # kill <pid of whykilled>
    else:
        os.killpg(os.getpgid(proc.pid), signal.SIGUSR1)  # kill -USR1 -<its group>
    assert counted(proc) == ["SIGUSR1"]
    assert proc.returncode == 0
    received = load_record(list_runs(base)[-1]).all("signal")
    assert [(ev["name"], ev["forwarded"]) for ev in received] == [("SIGUSR1", True)]


def test_a_stop_request_reaches_every_process_of_the_job(base, tmp_path):
    # The job's own children are in its process group, so a forwarded signal reaches them.
    source = "import subprocess, sys\nsubprocess.run([sys.executable, sys.argv[1]])\n"
    child = script(tmp_path, COUNTS, "child.py")
    proc = start_cli(
        "run", "--", PY, script(tmp_path, source), child, base=base, start_new_session=True
    )
    read_line(proc, "pid ")
    os.kill(proc.pid, signal.SIGUSR1)
    assert counted(proc) == ["SIGUSR1"]


SLEEPER = """
import os, time
print("pid", os.getpid(), flush=True)
while True:
    time.sleep(0.05)
"""


@pytest.mark.skipif(not LINUX, reason="PR_SET_PDEATHSIG is Linux only")
def test_on_linux_the_job_dies_with_whykilled(base, tmp_path):
    proc = start_cli("run", "--", PY, script(tmp_path, SLEEPER), base=base, start_new_session=True)
    job = int(read_line(proc, "pid "))
    os.kill(proc.pid, signal.SIGKILL)
    proc.wait(timeout=60)
    wait_for(lambda: not pid_alive(job), timeout=30)
    assert load_record(list_runs(base)[-1]).meta["pdeathsig"] is True


@pytest.mark.skipif(LINUX, reason="on Linux the job dies with whykilled")
def test_where_the_job_outlives_whykilled_why_says_so(base, tmp_path):
    proc = start_cli("run", "--", PY, script(tmp_path, SLEEPER), base=base, start_new_session=True)
    job = int(read_line(proc, "pid "))
    try:
        time.sleep(0.5)
        os.kill(proc.pid, signal.SIGKILL)
        proc.wait(timeout=60)
        assert pid_alive(job)
        report = why_json(base)
        assert report["cause"] == "supervisor-gone" and report["confidence"] == "high"
        assert report["facts"]["still_running"] == job
        assert f"the command is still running as pid {job}" in report["summary"]
        assert "Every process" not in report["summary"]
    finally:
        os.kill(job, signal.SIGKILL)


def test_output_written_after_the_command_ended_still_arrives(base):
    # The command exits at once; a process it left in the background writes a second
    # later. Without whykilled that line reaches the terminal or file, so it must here too.
    command = "(sleep 1; echo late) & echo early"
    proc = start_cli("run", "--", "sh", "-c", command, base=base, start_new_session=True)
    out, _err = proc.communicate(timeout=60)  # returns once the last writer has closed
    assert proc.returncode == 0
    assert out.split() == ["early", "late"]
    run = list_runs(base)[-1]
    wait_for(lambda: [line.text for line in load_record(run).output.get("o", [])][-1:] == ["late"])


# ---------------------------------------------------------------------------- terminals

# An interactive shell in miniature: it leads the terminal's session, runs its command as
# a job (a process group of its own, in the foreground), takes the terminal back when the
# job stops or ends, and on a line typed after a stop does what `fg` does. A session
# leader's own group is orphaned, and the kernel discards terminal stops sent to an
# orphaned group, so whykilled has to run under a shell like this for Ctrl-Z to work.
JOB_SHELL = """
import os, signal, sys

QUIET = ("SIGTTOU", "SIGTTIN", "SIGTSTP", "SIGINT", "SIGQUIT")
for name in QUIET:
    signal.signal(getattr(signal, name), signal.SIG_IGN)
pid = os.fork()
if pid == 0:
    os.setpgid(0, 0)
    os.tcsetpgrp(0, os.getpid())
    for name in QUIET:
        signal.signal(getattr(signal, name), signal.SIG_DFL)
    os.execvp(sys.argv[1], sys.argv[1:])
try:
    os.setpgid(pid, pid)
except OSError:
    pass  # the job did it first
os.tcsetpgrp(0, pid)
print("shell: job", pid, flush=True)
while True:
    _, status = os.waitpid(pid, os.WUNTRACED)
    os.tcsetpgrp(0, os.getpgrp())
    if not os.WIFSTOPPED(status):
        break
    print("shell: stopped by", signal.Signals(os.WSTOPSIG(status)).name, flush=True)
    sys.stdin.readline()
    os.tcsetpgrp(0, pid)
    os.killpg(pid, signal.SIGCONT)
print("shell: status", os.waitstatus_to_exitcode(status), flush=True)
"""


class Terminal:
    """A new pseudo-terminal with JOB_SHELL running a command on it, and what it shows."""

    def __init__(self, tmp_path: Path, base: Path, args: list[str]) -> None:
        self.master, slave = os.openpty()
        env = dict(os.environ, WHYKILLED_DIR=str(base))
        env.pop("PYTHONPATH", None)

        def lead_a_session() -> None:
            os.setsid()
            fcntl.ioctl(0, termios.TIOCSCTTY, 0)

        self.shell = subprocess.Popen(
            [PY, script(tmp_path, JOB_SHELL, "shell.py"), *args],
            stdin=slave,
            stdout=slave,
            stderr=slave,
            env=env,
            preexec_fn=lead_a_session,
        )
        os.close(slave)
        self.text = ""
        self.pids: list[int] = []

    def _read(self, timeout: float) -> bool:
        """Add what arrives within `timeout` to the text; False once nothing more can come."""
        ready, _, _ = select.select([self.master], [], [], timeout)
        if not ready:
            return True
        try:
            data = os.read(self.master, 65536)
        except OSError as exc:
            if exc.errno == errno.EIO:  # every process has closed the terminal
                return False
            raise
        self.text += data.decode("utf-8", "replace")
        return bool(data)

    def wait(self, pattern: str, timeout: float = 60.0) -> None:
        deadline = time.monotonic() + timeout
        while pattern not in self.text and time.monotonic() < deadline:
            if not self._read(0.2):
                break
        assert pattern in self.text, self.text[-3000:]

    def line(self, prefix: str) -> str:
        """The rest of the first line that starts with `prefix`, once it is complete."""
        self.wait(prefix)
        self.wait(prefix + self.text.split(prefix, 1)[1].split("\n", 1)[0] + "\n")
        return self.text.split(prefix, 1)[1].split("\n", 1)[0].strip()

    def type(self, data: bytes) -> None:
        os.write(self.master, data)

    def foreground(self) -> int:
        return os.tcgetpgrp(self.master)

    def finish(self, timeout: float = 60.0) -> str:
        """Read on until the shell has exited and the terminal is quiet; the shell's status.

        A process that exits with output still unread on its terminal waits for it to be
        read, on macOS, so the terminal has to be read to the end.
        """
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            before = len(self.text)
            if not self._read(0.2):
                break
            if self.shell.poll() is not None and len(self.text) == before:
                break
        return self.line("shell: status ")

    def close(self) -> None:
        for pid in self.pids:
            try:
                os.killpg(pid, signal.SIGKILL)
            except OSError:
                pass
        self.shell.kill()
        os.close(self.master)  # hangs the terminal up, which frees any process still on it
        self.shell.wait(timeout=60)


@pytest.fixture
def terminal(tmp_path, base):
    made: list[Terminal] = []

    def start(*args: str) -> Terminal:
        made.append(Terminal(tmp_path, base, list(args)))
        return made[-1]

    yield start
    for term in made:
        term.close()


def test_ctrl_c_reaches_the_job_once_and_the_job_holds_the_terminal(base, tmp_path, terminal):
    term = terminal(*cli("run", "--", PY, script(tmp_path, COUNTS)))
    supervisor = int(term.line("shell: job "))
    term.pids.append(supervisor)
    job, job_group = (int(word) for word in term.line("pid ").split())
    term.pids.append(job)
    assert job_group == job != supervisor
    wait_for(lambda: term.foreground() == job, timeout=30)  # the job is in front
    term.type(b"\x03")  # Ctrl-C
    assert term.line("got ") == "SIGINT"
    assert term.finish() == "0"
    run = load_record(list_runs(base)[-1])
    assert run.meta["job_group"] == "own"
    assert run.all("signal") == []  # the terminal sent it to the job alone


def stopped(pid: int) -> bool:
    try:
        with open(f"/proc/{pid}/stat") as fh:  # Linux; slim images have no ps
            return fh.read().rsplit(")", 1)[1].split()[0] == "T"
    except FileNotFoundError:
        state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True)
        return state.stdout.decode().strip().startswith("T")


TYPED = """
import os, sys
print("pid", os.getpid(), flush=True)
line = sys.stdin.readline()  # reading the terminal needs the foreground
print("read", line.strip(), flush=True)
"""


def test_ctrl_z_stops_the_job_and_whykilled_and_fg_resumes_both(base, tmp_path, terminal):
    term = terminal(*cli("run", "--", PY, script(tmp_path, TYPED)))
    supervisor = int(term.line("shell: job "))
    job = int(term.line("pid "))
    term.pids += [supervisor, job]
    wait_for(lambda: term.foreground() == job, timeout=30)
    term.type(b"\x1a")  # Ctrl-Z: the job stops, and whykilled stops after it
    assert term.line("shell: stopped by ") == "SIGTSTP"  # the shell saw its job stop
    assert stopped(supervisor) and stopped(job)
    term.type(b"fg\n")
    wait_for(lambda: term.foreground() == job, timeout=30)  # whykilled passed it on again
    term.type(b"hello\n")
    assert term.line("read ") == "hello"
    assert term.finish() == "0"
    kinds = [ev["k"] for ev in load_record(list_runs(base)[-1]).events]
    assert kinds.count("stop") == 1 and kinds.count("cont") == 1


def test_in_a_script_ctrl_c_reaches_the_script_and_the_job_once(base, tmp_path, terminal):
    # whykilled started by a script, not as a job of its own: the command stays in the
    # script's process group, so Ctrl-C reaches the script too, as it would without it.
    term = terminal(
        "sh",
        "-c",
        '"$@"; echo "script: done"',
        "sh",
        *cli("run", "--", PY, script(tmp_path, COUNTS)),
    )
    script_group = int(term.line("shell: job "))
    job, job_group = (int(word) for word in term.line("pid ").split())
    term.pids += [script_group, job]
    assert job_group == script_group
    term.type(b"\x03")
    assert term.line("got ") == "SIGINT"
    term.finish()
    run = load_record(list_runs(base)[-1])
    assert run.meta["job_group"] == "shared"
    received = [(ev["name"], ev["tty"], ev["forwarded"]) for ev in run.all("signal")]
    assert received == [("SIGINT", True, False)]  # seen, and not sent on a second time


def test_in_a_script_a_sigterm_to_the_whole_group_also_goes_through_whykilled(
    base, tmp_path, terminal
):
    # Sent to the script's whole group, a SIGTERM reaches the command directly. whykilled
    # cannot tell it from one sent to whykilled alone, so it passes it on as well. The
    # script traps SIGTERM: a signal it ignored would stay ignored for whykilled too.
    term = terminal(
        "sh",
        "-c",
        'trap "echo script: got TERM" TERM; "$@"; echo "script: done"',
        "sh",
        *cli("run", "--", PY, script(tmp_path, COUNTS)),
    )
    script_group = int(term.line("shell: job "))
    job, job_group = (int(word) for word in term.line("pid ").split())
    term.pids += [script_group, job]
    assert job_group == script_group
    os.killpg(script_group, signal.SIGTERM)
    got = term.line("got ").split()
    assert set(got) == {"SIGTERM"} and len(got) <= 2  # two that come close together are one
    term.wait("script: done")
    assert term.finish() == "0"
    run = load_record(list_runs(base)[-1])
    received = [(ev["name"], ev["tty"], ev["forwarded"]) for ev in run.all("signal")]
    assert received == [("SIGTERM", False, True)]


def test_on_a_terminal_the_report_follows_the_death(base, tmp_path, terminal):
    source = "import os, signal; print('working', flush=True); os.kill(os.getpid(), signal.SIGTERM)"
    term = terminal(*cli("run", "--", PY, "-c", source))
    term.pids.append(int(term.line("shell: job ")))
    assert term.finish() == str(128 + signal.SIGTERM)
    report = term.text.split("whykilled: ", 1)[1]
    assert "was killed by SIGTERM" in report
    assert "  | working" in report  # the last lines of output are in the report
    assert why_json(base)["cause"] == "sigterm"
