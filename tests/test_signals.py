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
    run = load_record(list_runs(base)[-1])
    assert [ev["name"] for ev in run.all("signal")] == ["SIGUSR1"]
    assert [ev["to"] for ev in run.all("passed")] == ["command" if target == "pid" else "group"]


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


# ------------------------------------------------- who in the job gets a signal, and how often

# A command with a child process of its own. Each counts the SIGUSR1 it gets.
FAMILY = """
import os, signal, subprocess, sys, time

got = []
signal.signal(signal.SIGUSR1, lambda signum, frame: got.append(signum))
if sys.argv[1:] == ["child"]:
    print("child", os.getpid(), flush=True)
    while sys.stdin.readline():
        pass  # until the command closes the pipe
    print("child got", len(got), flush=True)
else:
    child = subprocess.Popen([sys.executable, __file__, "child"], stdin=subprocess.PIPE)
    print("command", os.getpid(), os.getppid(), flush=True)
    while not got:
        time.sleep(0.02)
    time.sleep(1.0)  # time for one that comes a second time
    child.stdin.close()
    child.wait()
    print("command got", len(got), flush=True)
"""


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


def family_of(pid: int) -> list[int]:
    """`pid` and every process below it."""
    table = processes()
    tree = [pid]
    for member in tree:
        tree += [child for child, parent, _group, _words in table if parent == member]
    return tree


def send(how: str, pid: int) -> None:
    """Send SIGUSR1 as three kinds of sender do: to `pid`, to its process group, or to it and
    every process below it, one after the other."""
    if how == "process":
        os.kill(pid, signal.SIGUSR1)
    elif how == "group":
        os.killpg(os.getpgid(pid), signal.SIGUSR1)
    else:
        # `pid` stands still meanwhile, so that a test that is not given the processor in the
        # middle of this does not look like a sender that takes its time.
        members = family_of(pid)
        os.kill(pid, signal.SIGSTOP)
        for member in members:
            os.kill(member, signal.SIGUSR1)
        os.kill(pid, signal.SIGCONT)


REACHED = {"process": (1, 0), "group": (1, 1), "every process": (1, 1)}


@pytest.mark.parametrize("how", list(REACHED))
def test_every_process_of_the_job_gets_the_signals_it_gets_without_whykilled(base, tmp_path, how):
    def counts(*command: str) -> tuple[int, int]:
        proc = subprocess.Popen(
            command,
            env=dict(os.environ, WHYKILLED_DIR=str(base)),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            start_new_session=True,
        )
        lines = [proc.stdout.readline().split()[0] for _ in range(2)]
        assert sorted(lines) == ["child", "command"]
        send(how, proc.pid)
        rest = dict(line.rsplit(None, 1) for line in proc.communicate(timeout=60)[0].splitlines())
        assert proc.returncode == 0
        return int(rest["command got"]), int(rest["child got"])

    job = [PY, script(tmp_path, FAMILY)]
    assert counts(*job) == REACHED[how]
    assert counts(*cli("run", "--", *job)) == REACHED[how]
    run = load_record(list_runs(base)[-1])
    (passed,) = run.all("passed")
    assert (passed["scope"], passed["to"]) == {
        "process": ("process", "command"),
        "group": ("group", "group"),
        "every process": ("all", "nobody"),
    }[how]


def test_a_signal_to_everything_called_whykilled_reaches_no_witness(base, tmp_path):
    # `pkill -f whykilled` goes by the command line. A witness that it reached would make
    # whykilled take it for a signal to the whole process group.
    proc = start_cli("run", "--", PY, script(tmp_path, SLEEPER), base=base, start_new_session=True)
    job = int(read_line(proc, "pid "))
    table = processes()
    helpers = {pid: words for pid, parent, _, words in table if parent == proc.pid and pid != job}
    assert len(helpers) == 2
    title = f"(signal witness of {proc.pid})"
    assert [words.strip() for words in helpers.values()] == [title] * 2
    assert "whykilled" in next(words for pid, _, _, words in table if pid == proc.pid)
    proc.terminate()
    proc.communicate(timeout=60)
    assert proc.returncode == 128 + signal.SIGTERM
    wait_for(lambda: not any(pid_alive(pid) for pid in helpers))


def test_without_a_witness_a_signal_goes_to_the_command(base, tmp_path):
    # A witness can be killed, like any other process. whykilled then passes signals on to
    # the command alone, and the job goes on.
    proc = start_cli("run", "--", PY, script(tmp_path, COUNTS), base=base, start_new_session=True)
    job = int(read_line(proc, "pid ").split()[0])
    for pid in [p for p, parent, _, _ in processes() if parent == proc.pid and p != job]:
        os.kill(pid, signal.SIGKILL)
    os.killpg(os.getpgid(proc.pid), signal.SIGUSR1)
    assert counted(proc) == ["SIGUSR1"]
    (passed,) = load_record(list_runs(base)[-1]).all("passed")
    assert (passed["scope"], passed["to"]) == (None, "command")


STARTS_LATE = """
import os, signal, sys
from whykilled import cli, supervisor

start = supervisor.spawn

def signalled_first(argv, *args, **kwargs):
    if argv[0] == "sh":  # the command itself, and not a helper
        os.kill(os.getpid(), signal.SIGTERM)
    return start(argv, *args, **kwargs)

supervisor.spawn = signalled_first
sys.exit(cli.main(["run", "--no-gpu", "--", "sh", "-c", "sleep 5; echo finished"]))
"""


def test_a_stop_request_that_comes_before_the_command_has_started_is_passed_on(base, tmp_path):
    env = dict(os.environ, WHYKILLED_DIR=str(base))
    done = subprocess.run(
        [PY, script(tmp_path, STARTS_LATE, "late.py")],
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=60,
        start_new_session=True,
    )
    assert done.returncode == 128 + signal.SIGTERM, done.stderr
    assert done.stdout == ""
    run = load_record(list_runs(base)[-1])
    (arrived,), (passed,), (spawned,) = run.all("signal"), run.all("passed"), run.all("spawn")
    assert arrived["t"] < spawned["t"] and passed["to"] == "command"
    assert why_json(base)["cause"] == "sigterm"


# ------------------------------------------------------ output that nobody takes at the moment

PRINTS_ON = """
import os
print("pid", os.getpid(), flush=True)
number = 0
while True:
    print("line %07d" % number, flush=True)
    number += 1
"""


def test_a_reader_that_takes_nothing_delays_neither_a_signal_nor_the_end(base, tmp_path):
    # Like a pager that shows its first page. Without whykilled the job would end at once:
    # a signal interrupts the write that it is waiting in.
    proc = start_cli("run", "--", PY, script(tmp_path, PRINTS_ON), base=base)
    job = int(read_line(proc, "pid "))
    run = list_runs(base)[-1]

    def stalled() -> bool:
        before = [f.stat().st_mtime_ns for f in run.glob("output.*")]
        time.sleep(0.5)
        return before == [f.stat().st_mtime_ns for f in run.glob("output.*")]

    wait_for(stalled)
    asked = time.monotonic()
    proc.send_signal(signal.SIGTERM)
    assert proc.wait(timeout=60) == 128 + signal.SIGTERM
    assert time.monotonic() - asked < 30  # about two seconds, on a machine that is not busy
    assert not pid_alive(job)
    # The rest of the output is delivered to a reader that comes back, with nothing missing.
    out, _err = proc.communicate(timeout=60)
    numbers = [int(line.split()[1]) for line in out.splitlines() if len(line) == 12]
    assert len(numbers) > 1000 and numbers == list(range(numbers[0], numbers[0] + len(numbers)))


def test_a_program_that_reads_only_when_whykilled_has_ended_gets_everything(base):
    # A pipe holds 64 KiB, so this works without whykilled too.
    code = "import sys; sys.stdout.write('x' * 59999 + '\\n')"
    proc = start_cli("run", "-q", "--", PY, "-c", code, base=base)
    assert proc.wait(timeout=60) == 0
    assert proc.stdout.read() == "x" * 59999 + "\n"
    proc.stdout.close()
    proc.stderr.close()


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
    assert [ev["name"] for ev in run.all("signal")] == ["SIGINT"]
    passed = [(ev["scope"], ev["to"], ev["tty"]) for ev in run.all("passed")]
    assert passed == [("group", "nobody", True)]  # seen, and not sent on a second time


@pytest.mark.parametrize("how", list(REACHED))
def test_signals_in_a_script_where_the_job_shares_its_process_group(base, tmp_path, terminal, how):
    # The script traps the signal and does not ignore it: whykilled would inherit that.
    words = ["sh", "-c", 'trap : USR1; "$@"; echo "script: done"', "sh"]
    term = terminal(*words, *cli("run", "--", PY, script(tmp_path, FAMILY)))
    term.pids.append(int(term.line("shell: job ")))
    job, supervisor = (int(word) for word in term.line("command ").split())
    term.line("child ")
    assert os.getpgid(job) == os.getpgid(supervisor) != supervisor
    send(how, supervisor)
    assert (int(term.line("command got ")), int(term.line("child got "))) == REACHED[how]
    term.wait("script: done")
    term.finish()
    run = load_record(list_runs(base)[-1])
    assert run.meta["job_group"] == "shared"
    (passed,) = run.all("passed")
    assert passed["to"] == ("command" if how == "process" else "nobody")


# What a shell does for `whykilled run -- job | less`: both are one job, in one process group
# that whykilled leads, and the pager reads its keys from the terminal.
PIPELINE = """
import os, sys
read_end, write_end = os.pipe()
if os.fork() == 0:
    os.close(write_end)
    with os.fdopen(read_end) as text:
        print("pager: shows", text.readline().strip(), flush=True)
        with open("/dev/tty") as keys:
            print("pager: key", keys.readline().strip(), flush=True)
        open(sys.argv[1], "w").close()  # the job waits for this
        rest = text.read()
    # Into a file: this small shell does not wait for the pager, as a real one would.
    with open(sys.argv[1] + ".rest", "w") as fh:
        fh.write(rest)
    os._exit(0)
os.dup2(write_end, 1)
os.close(read_end)
os.close(write_end)
os.execvp(sys.argv[2], sys.argv[2:])
"""

WAITS_FOR_A_FILE = """
import os, sys, time
print("first page", flush=True)
deadline = time.time() + 50
while not os.path.exists(sys.argv[1]) and time.time() < deadline:
    time.sleep(0.02)
print("second page", flush=True)
sys.exit(3)
"""


def test_a_pager_behind_whykilled_can_read_its_keys(base, tmp_path, terminal):
    key = str(tmp_path / "key")
    job = [PY, script(tmp_path, WAITS_FOR_A_FILE), key]
    term = terminal(PY, script(tmp_path, PIPELINE, "pipeline.py"), key, *cli("run", "--", *job))
    term.pids.append(int(term.line("shell: job ")))
    assert term.line("pager: shows ") == "first page"
    time.sleep(1.0)  # whykilled looks at the terminal every half second
    term.type(b"q\n")
    assert term.line("pager: key ") == "q"
    assert term.finish() == "3"
    rest = Path(key + ".rest")
    wait_for(lambda: rest.exists() and rest.read_text() == "second page\n")
    assert load_record(list_runs(base)[-1]).meta["job_group"] == "shared"


def test_on_a_terminal_the_report_follows_the_death(base, tmp_path, terminal):
    source = "import os, signal; print('working', flush=True); os.kill(os.getpid(), signal.SIGTERM)"
    term = terminal(*cli("run", "--", PY, "-c", source))
    term.pids.append(int(term.line("shell: job ")))
    assert term.finish() == str(128 + signal.SIGTERM)
    report = term.text.split("whykilled: ", 1)[1]
    assert "was killed by SIGTERM" in report
    assert "  | working" in report  # the last lines of output are in the report
    assert why_json(base)["cause"] == "sigterm"
