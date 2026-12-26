"""Process groups, signals and terminals: how many times the job gets a signal, and what
happens to it when whykilled itself goes.

Every whykilled here is started in a session of its own, so the outcome does not depend
on whether the test run itself has a terminal.
"""

from __future__ import annotations

import contextlib
import errno
import fcntl
import os
import select
import shutil
import signal
import socket
import subprocess
import sys
import termios
import time
from pathlib import Path

import pytest

from conftest import LINUX, cli, processes, read_line, start_cli, wait_for, why_json
from whykilled.process import _fit_mac
from whykilled.record import list_runs, load_record, pid_alive

PY = sys.executable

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


BLOCKED_BEFORE = """
import os, signal, time

got = []
for kind in (signal.SIGTERM, signal.SIGUSR1):
    signal.signal(kind, lambda signum, frame: got.append(signal.Signals(signum).name))
before = signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGUSR1})
print("pid", os.getpid(), *sorted(signal.Signals(kind).name for kind in before), flush=True)
end = time.monotonic() + 30
while not (got and signal.sigpending()) and time.monotonic() < end:
    time.sleep(0.02)
print("got", *got, *("waiting " + signal.Signals(kind).name for kind in signal.sigpending()))
"""


def test_the_job_gets_signals_that_were_blocked_when_whykilled_was_started(base, tmp_path):
    # A program that blocks signals for itself often starts others like that. They can unblock
    # what they want to have.
    usual = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM, signal.SIGUSR1})
    try:
        job = script(tmp_path, BLOCKED_BEFORE)
        proc = start_cli("run", "--", PY, job, base=base, start_new_session=True)
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, usual)
    assert read_line(proc, "pid ").split()[1:] == ["SIGTERM", "SIGUSR1"]
    proc.send_signal(signal.SIGTERM)
    proc.send_signal(signal.SIGUSR1)
    assert counted(proc) == ["SIGUSR1", "waiting", "SIGTERM"]
    assert proc.returncode == 0


def test_whykilled_ends_by_sigint_also_where_that_was_blocked(base, tmp_path):
    job = script(
        tmp_path,
        "import os, signal; signal.signal(signal.SIGINT, signal.SIG_DFL)\n"
        "signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGINT})\n"
        "os.kill(os.getpid(), signal.SIGINT)\n",
    )
    usual = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT})
    try:
        proc = start_cli("run", "--", PY, job, base=base, start_new_session=True)
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, usual)
    proc.communicate(timeout=60)
    assert proc.returncode == -signal.SIGINT  # as the shell would see the job itself


@pytest.mark.parametrize("name", ["ALRM", "XCPU"])
def test_the_signals_of_a_time_limit_reach_the_job(base, name):
    # Perl's `alarm 60; exec @ARGV` sends the first one, and a batch system the other.
    job = f"trap 'echo got; exit 5' {name}; echo ready; while :; do sleep 0.05; done"
    proc = start_cli("run", "--", "sh", "-c", job, base=base, start_new_session=True)
    read_line(proc, "ready")
    os.kill(proc.pid, getattr(signal, f"SIG{name}"))
    out, err = proc.communicate(timeout=60)
    assert (proc.returncode, out) == (5, "got\n"), err
    assert f"whykilled received SIG{name}" in " ".join(why_json(base)["evidence"])


WITH_A_TIMER = """
import os, signal, sys
signal.setitimer(signal.ITIMER_REAL, float(sys.argv[1]))
os.execv(sys.argv[2], sys.argv[2:])
"""


def test_a_timer_that_was_set_before_whykilled_started_goes_on_to_the_job(base, tmp_path):
    # It ended whykilled, as SIGALRM does by default, and the job with it: also one that has a
    # handler for it, or that stops the timer because it sets one of its own.
    code = "import signal; print('left', signal.setitimer(signal.ITIMER_REAL, 0)[0], flush=True)"
    started = time.monotonic()
    done = subprocess.run(
        [PY, script(tmp_path, WITH_A_TIMER, "timer.py"), "3600", *cli("run", "--", PY, "-c", code)],
        env=dict(os.environ, WHYKILLED_DIR=str(base)),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=60,
    )
    spent = time.monotonic() - started
    assert done.returncode == 0, done.stderr
    assert 3600 - spent - 1 <= float(done.stdout.split()[1]) <= 3600
    (timer,) = load_record(list_runs(base)[-1]).all("timer")
    assert 3600 - spent - 1 <= timer["left"] <= 3600


A_BUSY_WHYKILLED = """
import os, sys, time
from pathlib import Path
from whykilled.cli import main
from whykilled.probes import Probe

def busy(self, pid):
    if time.process_time() >= 1.5:
        Path(sys.argv[-1]).touch()  # whykilled has passed its signals on since the last sample
    while time.process_time() < 1.5:
        os.stat("/")  # macOS does not see the limit reached in a loop that asks only for the time
    return sample(self, pid)

sample, Probe.sample = Probe.sample, busy
sys.exit(main())
"""


def test_a_limit_on_cpu_time_counts_for_the_job_and_not_for_whykilled(base, tmp_path):
    # The kernel counts for each process, and sent whykilled a SIGXCPU for its own use. The job,
    # which had used next to nothing, got that passed on.
    job = 'while [ ! -e "$0" ]; do sleep 0.05; done; ulimit -St; exit 5'
    whykilled = [PY, script(tmp_path, A_BUSY_WHYKILLED, "busy.py")]
    limited = ["sh", "-c", 'ulimit -St 1; exec "$@"', "sh", *whykilled]
    done = subprocess.run(
        [*limited, "run", "--", "sh", "-c", job, str(tmp_path / "busy")],
        env=dict(os.environ, WHYKILLED_DIR=str(base)),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert (done.returncode, done.stdout) == (5, "1\n"), done.stderr
    assert not load_record(list_runs(base)[-1]).all("signal")


def test_signals_that_come_while_whykilled_is_busy_all_reach_the_job(base, tmp_path):
    # The kernel keeps one of a kind until whykilled takes it. A witness that gets no CPU time
    # kept whykilled from that, so that 3 of these 6 reached the job.
    proc = start_cli("run", "--", PY, script(tmp_path, COUNTS), base=base, start_new_session=True)
    job = int(read_line(proc, "pid ").split()[0])
    witnesses = [p for p, parent, _, _ in processes() if parent == proc.pid and p != job]
    assert len(witnesses) == 2
    for pid in witnesses:
        os.kill(pid, signal.SIGSTOP)
    for _ in range(6):
        os.kill(proc.pid, signal.SIGUSR1)
        time.sleep(0.1)
    for pid in witnesses:
        os.kill(pid, signal.SIGCONT)
    # On a busy machine one can be lost on the way to whykilled, and more on the way to the job,
    # which gets them 10 ms apart.
    assert len(counted(proc)) >= 4
    assert len(load_record(list_runs(base)[-1]).all("passed")) >= 5


def test_signals_without_a_pause_do_not_keep_whykilled_from_ending(base, tmp_path):
    begun = tmp_path / "begun"
    job = f"trap '' TERM; echo ready; until [ -e {begun} ]; do sleep 0.05; done; sleep 0.5; exit 7"
    proc = start_cli("run", "--", "sh", "-c", job, base=base, start_new_session=True)
    try:
        read_line(proc, "ready")
        until_it_is_gone = 'kill "$0" && : > "$1"; while kill "$0" 2>/dev/null; do :; done'
        sending = ["sh", "-c", until_it_is_gone, str(proc.pid), str(begun)]
        with subprocess.Popen(sending) as sender:
            try:
                assert proc.wait(60) == 7
            finally:
                sender.kill()
    finally:
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
        proc.communicate(timeout=60)
    run = load_record(list_runs(base)[-1])
    assert run.first("exit")["code"] == 7 and len(run.all("signal")) > 1


SLEEPER = """
import os, time
print("pid", os.getpid(), flush=True)
while True:
    time.sleep(0.05)
"""


# A wrapper that becomes another program. It is still the same process.
REPLACED = """
import os, sys, time
time.sleep(1.0)
os.execv(sys.executable, [sys.executable, sys.argv[1]])
"""


@pytest.mark.parametrize("replaced", [False, True], ids=["", "after it became another program"])
@pytest.mark.parametrize("target", ["pid", "group"])
def test_the_job_dies_with_whykilled(base, tmp_path, target, replaced):
    # As with subprocess.run(..., timeout=60), which sends SIGKILL to what it started: the job
    # must not go on without its record, and without anybody who knows about it.
    job = [script(tmp_path, SLEEPER)]
    if replaced:
        job.insert(0, script(tmp_path, REPLACED, "wrapper.py"))
    proc = start_cli("run", "--", PY, *job, base=base, start_new_session=True)
    pid = int(read_line(proc, "pid "))
    helpers = [p for p, parent, _, _ in processes() if parent == proc.pid and p != pid]
    (os.kill if target == "pid" else os.killpg)(proc.pid, signal.SIGKILL)
    proc.wait(timeout=60)
    wait_for(lambda: not pid_alive(pid), timeout=30)
    wait_for(lambda: not any(pid_alive(helper) for helper in helpers), timeout=30)
    meta = load_record(list_runs(base)[-1]).meta
    assert (meta["pdeathsig"], meta["guarded"]) == (LINUX, not LINUX)
    report = why_json(base)
    assert report["cause"] == "vanished"
    assert (
        "So does a SIGKILL to whykilled alone, because the command dies with it"
        in (report["summary"])
    )


@pytest.mark.skipif(LINUX, reason="on Linux the kernel ends the job with whykilled")
def test_where_the_job_outlives_whykilled_why_says_so(base, tmp_path):
    proc = start_cli("run", "--", PY, script(tmp_path, SLEEPER), base=base, start_new_session=True)
    job = int(read_line(proc, "pid "))
    try:
        time.sleep(0.5)
        for pid in [p for p, parent, _, _ in processes() if parent == proc.pid and p != job]:
            os.kill(pid, signal.SIGKILL)  # the helpers that would end the job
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


# A command with a worker, which goes on when the command is gone. It looks ten times a second
# whether the run has ended, and not every 5 seconds.
WITH_A_WORKER = """
import os, subprocess, sys, time
import _whykilled_hook as hook

if sys.argv[2:] != ["worker"]:
    worker = subprocess.Popen([sys.executable, *sys.argv, "worker"], start_new_session=True)
    print("worker", worker.pid, flush=True)
    worker.wait()
    sys.exit()
hook.RUN_CHECK = 0.1
sampler = hook._STATE["sampler"]
sampler.holds[0] = True  # start its thread anew, so that it knows that
sampler.pause()
sampler.holds.clear()
sampler.resume()
command = os.getppid()
with open(sys.argv[1], "w", buffering=1) as out:
    while os.getppid() == command:
        time.sleep(0.02)
    later = "import os, time; time.sleep(0.5); print(os.getpid())"
    later = subprocess.run([sys.executable, "-c", later], stdout=subprocess.PIPE, text=True)
    print("later", later.stdout, file=out)
    while not sampler.finished:
        time.sleep(0.02)
    print("finished", file=out)
"""


def test_what_outlives_a_killed_whykilled_is_sampled_until_its_record_is_deleted(base, tmp_path):
    said = tmp_path / "said"
    job = [PY, script(tmp_path, WITH_A_WORKER), str(said)]
    proc = start_cli("run", "--", *job, base=base, start_new_session=True)
    worker = int(read_line(proc, "worker "))
    try:
        wait_for(said.exists)
        os.kill(proc.pid, signal.SIGKILL)
        killed = time.time()
        proc.wait(timeout=60)
        [run] = list_runs(base)

        def sampled_on(pid: int, until: float) -> bool:
            record = load_record(run).py.get(pid)
            return bool(record and record.samples and record.samples[-1].t > until)

        wait_for(lambda: sampled_on(worker, killed + 1.5))
        # So is what starts later.
        later = int(wait_for(lambda: said.read_text().partition("later ")[2]))
        assert sampled_on(later, killed)
        report = why_json(base)
        assert report["cause"] == "supervisor-gone", report["summary"]
        assert f"a Python process of the job is still running as pid {worker}" in report["summary"]
        assert "finished" not in said.read_text()
        shutil.rmtree(run, ignore_errors=True)
        wait_for(lambda: "finished" in said.read_text())
        assert not list_runs(base)
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.kill(worker, signal.SIGKILL)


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


@pytest.mark.parametrize(
    "given, shown",
    [
        ("/bin/python3 /bin/whykilled run -q -- sleep 9", "whykilled|run|-q|(12)| | | "),
        ("/bin/python3 /bin/whykilled run -q", "whykilled|run|-q|(12)"),
        ("/bin/python3 /bin/whykilled ls", "whykilled|run|-q (12)"),
        ("python -m whykilled", "whykilled|run|-q"),  # the last word does not fit
        ("p -m whykilled", "whykilled | | "),  # and here the text is cut
        ("p -m w ls", "why| | | "),
        ("p", "w"),
    ],
)
def test_a_command_line_keeps_its_number_of_arguments(given, shown):
    # macOS keeps that number, and `pgrep -f` reads on until it has found as many.
    given = given.split()
    room = len(" ".join(given)) + 1
    block = _fit_mac(["whykilled", "run", "-q", "(12)"], len(given), room)
    assert block == shown.replace("|", "\0").encode().ljust(room, b"\0")
    assert block.endswith(b"\0") and shown.count("|") + 1 == len(given)
    assert _fit_mac(["whykilled"], 3, 4) is None  # as when two of three arguments are empty


def test_a_short_command_line_does_not_keep_the_job_in_it(base, tmp_path):
    # `python -m whykilled run -- ./j` has too little room for what a witness shows on macOS.
    # The witness kept the command line, and with that a signal to the group reached it twice.
    job = tmp_path / "j"
    job.write_text("#!/bin/sh\necho pid $$\nexec sleep 60\n")
    job.chmod(0o755)
    where, name = os.path.split(PY)
    proc = subprocess.Popen(
        [name, "-m", "whykilled", "run", "--", "./j"],
        executable=PY,
        cwd=tmp_path,
        env=dict(os.environ, WHYKILLED_DIR=str(base), PATH=where + os.pathsep + os.environ["PATH"]),
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        start_new_session=True,
    )
    pid = int(read_line(proc, "pid "))
    wait_for(lambda: any("sleep 60" in words for p, _, _, words in processes() if p == pid))
    own = [member for member in family_of(proc.pid) if member != pid]
    shown = {p: words for p, _, _, words in processes() if p in own}
    assert len(shown) == 3 and not [words for words in shown.values() if "./j" in words]
    os.killpg(proc.pid, signal.SIGTERM)
    proc.communicate(timeout=60)
    assert proc.returncode == 128 + signal.SIGTERM
    (sent,) = load_record(list_runs(base)[-1]).all("passed")
    assert sent["scope"] == "group"


@pytest.mark.skipif(not shutil.which("pgrep"), reason="needs pgrep")
def test_what_whykilled_shows_as_its_command_line_does_not_run_on_into_its_environment(
    base, tmp_path
):
    # On macOS `pgrep -fl` printed all of it, keys and tokens too, and `pkill -f WORD` reached
    # whykilled and its witnesses when WORD was in it.
    job = [PY, script(tmp_path, SLEEPER)]
    # Nothing but this in the environment, so that a failure here prints nobody's real tokens.
    env = {"PATH": os.environ["PATH"], "MADE_UP_KEY": "a-made-up-value"}
    for more in (), ("--no-gpu", "--keep", "7"):
        proc = start_cli(
            "run", *more, "--", *job, base=base, start_new_session=True, env=env, only=True
        )
        pid = int(read_line(proc, "pid "))
        own = [member for member in family_of(proc.pid) if member != pid]
        titles = [f"whykilled run {' '.join(more)}".strip() + f" (pid {pid})"]
        titles += [f"(signal witness of {proc.pid})"] * 2
        found = {}
        for pattern in ("a-made-up-value", "MADE_UP_KEY", "whykilled", "signal witness"):
            done = subprocess.run(["pgrep", "-fl", pattern], stdout=subprocess.PIPE, text=True)
            for line in done.stdout.splitlines():
                number, _, words = line.partition(" ")
                if number in map(str, own):  # the command lines of others can have many lines
                    found.setdefault(pattern, {})[int(number)] = " ".join(words.split())
        assert set(found) == {"whykilled", "signal witness"}
        if not LINUX:  # there, `pgrep -l` prints the name of the process alone
            shown = {**found["whykilled"], **found["signal witness"]}
            assert sorted(shown[p] for p in own if p in shown) == sorted(titles)
        else:
            assert proc.pid in found["whykilled"] and len(found["signal witness"]) == 2
        proc.terminate()
        proc.communicate(timeout=60)
        assert proc.returncode == 128 + signal.SIGTERM


@pytest.mark.parametrize("pattern", ["job.py", "python"])
def test_a_signal_sent_by_the_command_line_reaches_the_job_once(base, tmp_path, pattern):
    # `pkill -f job.py`: the command line of whykilled had the job's in it, so both got the
    # signal, and whykilled passed its own on.
    job = [PY, script(tmp_path, COUNTS)]
    proc = start_cli("run", "-q", "--no-gpu", "--", *job, base=base, start_new_session=True)
    pid = int(read_line(proc, "pid ").split()[0])
    # In lower case: a Python that is a macOS framework runs as `Python`.
    words = {p: line.lower() for p, _, _, line in processes()}
    assert words[proc.pid].strip() == f"whykilled run -q --no-gpu (pid {pid})"
    if LINUX:  # what `pkill whykilled` and `killall` go by
        assert Path(f"/proc/{proc.pid}/comm").read_text() == "whykilled\n"
    assert pattern in words[pid]
    for member in family_of(proc.pid):
        if pattern in words[member]:
            os.kill(member, signal.SIGUSR1)
    assert counted(proc) == ["SIGUSR1"]
    assert proc.returncode == 0


# What `timeout 10 whykilled run ...` does when the time is up. It leads a process group, it
# signals the process that it started, and then the whole group.
TIMEOUT = """
import os, signal, subprocess, sys, time
proc = subprocess.Popen(sys.argv[2:])
while not os.path.exists(sys.argv[1]):
    time.sleep(0.02)
signal.signal(signal.SIGTERM, signal.SIG_IGN)
began = time.monotonic()
os.kill(proc.pid, signal.SIGTERM)
time.sleep(0.01)  # so that the first one has arrived when the second one is sent
os.kill(0, signal.SIGTERM)
took = time.monotonic() - began
code = proc.wait()
print("took", took, "code", code, flush=True)
"""

COUNTS_STOPS = """
import os, signal, sys, time
got = []
signal.signal(signal.SIGTERM, lambda signum, frame: got.append(signum))
open(sys.argv[1], "w").close()
while not got:
    time.sleep(0.01)
time.sleep(1.0)  # time for one that comes a second time
print("got", len(got), flush=True)
"""


def test_a_signal_to_the_process_and_then_to_its_group_arrives_once(base, tmp_path):
    job = [PY, script(tmp_path, COUNTS_STOPS)]
    for attempt in range(10):
        ready = str(tmp_path / f"ready{attempt}")
        done = subprocess.run(
            [PY, script(tmp_path, TIMEOUT, "timeout.py"), ready, *cli("run", "--", *job, ready)],
            env=dict(os.environ, WHYKILLED_DIR=str(base)),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            text=True,
            timeout=60,
            start_new_session=True,
        )
        shown = {line.split()[0]: line.split()[1:] for line in done.stdout.splitlines()}
        if float(shown["took"][0]) < 0.04:  # or it was not in quick succession
            break
    else:
        pytest.skip("this machine is too busy to send two signals in quick succession")
    assert shown["got"] == ["1"]
    run = load_record(list_runs(base)[-1])
    assert {(ev["scope"], ev["to"]) for ev in run.all("passed")} == {("group", "nobody")}
    # The record has how many OOM kills there were by the time of each stop request.
    counted = run.all("counted")
    assert [ev["n"] for ev in counted] == [ev["n"] for ev in run.all("signal")] != []
    kinds = {type(ev["kills"][1]) for ev in counted}  # those of the whole machine
    assert kinds == {type(None) if sys.platform == "darwin" else int}


@pytest.mark.skipif(shutil.which("timeout") is None, reason="no `timeout` command here")
def test_the_timeout_command_stops_the_job_once(base, tmp_path):
    ready, job = str(tmp_path / "ready"), [PY, script(tmp_path, COUNTS_STOPS)]
    done = subprocess.run(
        ["sh", "-c", 'timeout 3 "$@"; echo code $?', "sh", *cli("run", "--", *job, ready)],
        env=dict(os.environ, WHYKILLED_DIR=str(base)),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        text=True,
        timeout=60,
        start_new_session=True,
    )
    # GNU's gives 124, and BusyBox's the exit status of the command.
    assert done.stdout.split() in (["got", "1", "code", "124"], ["got", "1", "code", "0"])


OWN_SESSION = """
import os
os.setsid()  # so that os.killpg() reaches this job and its workers, and nothing else
print("session", os.getsid(0) == os.getpid(), flush=True)
"""


def test_a_job_started_by_a_script_may_make_a_session_of_its_own(base, tmp_path):
    # With cron, in CI or under a batch system: there is no terminal, and the script leads the
    # process group. The leader of a group may not call setsid().
    job = [PY, script(tmp_path, OWN_SESSION)]
    for command in (job, cli("run", "--", *job)):
        done = subprocess.run(
            ["sh", "-c", '"$@"; echo code $?', "sh", *command],
            env=dict(os.environ, WHYKILLED_DIR=str(base)),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            text=True,
            timeout=60,
            start_new_session=True,
        )
        assert done.stdout.split() == ["session", "True", "code", "0"]
    assert load_record(list_runs(base)[-1]).meta["job_group"] == "shared"


SLOW_WITNESS = """
import os, signal, sys, time
from whykilled import cli, witness

witness.ANSWER = 0.2
witnesses = []
start = witness.Witness.__init__

def noted(self, *args, **kwargs):
    start(self, *args, **kwargs)
    witnesses.append(self.pid)
    if len(witnesses) == 2:
        for pid in witnesses:
            os.kill(pid, signal.SIGSTOP)  # as on a machine that has swapped them out
        print("witnesses", *witnesses, flush=True)

witness.Witness.__init__ = noted
sys.exit(cli.main(["run", "--no-gpu", "--", "sh", "-c", "trap 'echo asked' TERM; echo ready; "
                   "for i in 1 2 3 4 5 6 7 8 9 10 11 12; do sleep 1; done"]))
"""


@pytest.mark.parametrize("alone", ["", "near", "far"])
def test_a_witness_that_gave_no_answer_still_guards_the_command(base, tmp_path, alone):
    proc = subprocess.Popen(
        [PY, script(tmp_path, SLOW_WITNESS, "slow.py")],
        env=dict(os.environ, WHYKILLED_DIR=str(base)),
        stdout=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        near, far = (int(pid) for pid in read_line(proc, "witnesses ").split())
        read_line(proc, "ready")
        proc.send_signal(signal.SIGTERM)  # nobody says who this was sent to
        read_line(proc, "asked")
        command = load_record(list_runs(base)[-1]).child_pid
        assert pid_alive(command)
        if alone:
            os.kill(near if alone == "far" else far, signal.SIGKILL)
        else:
            for pid in near, far:
                os.kill(pid, signal.SIGCONT)
            time.sleep(0.3)
        proc.kill()
        proc.wait(timeout=60)
        for pid in near, far:  # nobody is there any more to take a late answer
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGCONT)
        wait_for(lambda: not pid_alive(command), timeout=10)
    finally:
        proc.kill()
        proc.communicate(timeout=30)


SHORT_WAIT = """
import signal, sys, time
from whykilled import cli, witness

witness.ANSWER = 0.5
stand_by, pending = witness._stand_by, signal.sigpending

def takes_a_while():
    time.sleep(0.05)
    return pending()

def slowly(*args):  # in a witness
    signal.sigpending = takes_a_while
    stand_by(*args)

witness._stand_by = slowly
sys.exit(cli.main(["run", "--no-gpu", "--", *sys.argv[1:]]))
"""


def test_a_witness_that_gives_no_answer_does_not_silence_the_other_one(base, tmp_path):
    # It was asked first, and when it had not answered in time, there was no time left for the
    # other one. From then on the job got each signal twice that was sent to every process.
    job = [PY, script(tmp_path, COUNTS)]
    proc = subprocess.Popen(
        [PY, script(tmp_path, SHORT_WAIT, "short.py"), *job],
        env=dict(os.environ, WHYKILLED_DIR=str(base)),
        stdout=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    pid = int(read_line(proc, "pid ").split()[0])
    witnesses = {p: group for p, parent, group, _ in processes() if parent == proc.pid and p != pid}
    (near,) = [p for p, group in witnesses.items() if group == os.getpgid(proc.pid)]
    os.kill(near, signal.SIGSTOP)
    for each in (*witnesses, proc.pid, pid):
        os.kill(each, signal.SIGUSR1)
    assert counted(proc) == ["SIGUSR1"]
    (passed,) = load_record(list_runs(base)[-1]).all("passed")
    assert (passed["scope"], passed["to"]) == ("all", "nobody")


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


@pytest.mark.parametrize("kind", ["pipe", "socket"])
def test_a_reader_that_takes_nothing_delays_neither_a_signal_nor_the_end(base, tmp_path, kind):
    # Like a pager that shows its first page. Without whykilled the job would end at once:
    # a signal interrupts the write that it is waiting in. Node.js gives the programs that it
    # starts sockets and not pipes.
    command = cli("run", "--", PY, script(tmp_path, PRINTS_ON))
    ours, theirs = socket.socketpair()
    with theirs:
        proc = subprocess.Popen(
            command,
            env=dict(os.environ, WHYKILLED_DIR=str(base)),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE if kind == "pipe" else theirs,
            stderr=subprocess.PIPE,
            text=True,
        )
    with ours:
        if kind == "socket":
            proc.stdout = ours.makefile("r")
        check_a_stalled_reader(base, proc)


def check_a_stalled_reader(base, proc):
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
    # This works without whykilled too, as long as the pipe can hold it all: 64 KiB by
    # default. Linux gives less to a user who already has many pipes.
    read_end, write_end = os.pipe()
    size = fcntl.fcntl(write_end, fcntl.F_GETPIPE_SZ) if LINUX else 65536
    count = size - 5000 if size > 5000 else size // 2
    code = f"import sys; sys.stdout.write('x' * {count - 1} + '\\n')"
    proc = subprocess.Popen(
        cli("run", "-q", "--", PY, "-c", code),
        env=dict(os.environ, WHYKILLED_DIR=str(base)),
        stdin=subprocess.DEVNULL,
        stdout=write_end,
        stderr=subprocess.DEVNULL,
    )
    os.close(write_end)
    assert proc.wait(timeout=60) == 0
    with os.fdopen(read_end) as out:
        assert out.read() == "x" * (count - 1) + "\n"


MANY_FILES = """
import os, resource, sys
_soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
resource.setrlimit(resource.RLIMIT_NOFILE, (1300, hard))
for _ in range(1100):
    os.set_inheritable(os.open(os.devnull, os.O_RDONLY), True)
os.execv(sys.executable, [sys.executable, "-m", "whykilled", "run", "--", *sys.argv[1:]])
"""


@pytest.mark.skipif(not LINUX, reason="only Linux has a poll() that works with everything")
def test_more_open_files_than_select_can_watch(base, tmp_path):
    # A program that has many files open starts whykilled and leaves them to it.
    code = "for i in range(20000): print('line', i)"
    done = subprocess.run(
        [PY, script(tmp_path, MANY_FILES, "many.py"), PY, "-c", code],
        env=dict(os.environ, WHYKILLED_DIR=str(base)),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=60,
    )
    if "ValueError" in done.stderr and "hard limit" in done.stderr:
        pytest.skip("the limit on open files is too low here")
    assert (done.returncode, done.stderr) == (0, "")
    assert done.stdout.splitlines() == [f"line {i}" for i in range(20000)]
    record = load_record(list_runs(base)[-1])
    assert [ev["text"] for ev in record.all("note")] == []


INTERRUPTED_REPORT = """
import os, signal, sys
from whykilled import cli, report

render = report.render

def interrupted(*args, **kwargs):
    os.kill(os.getpid(), signal.SIGINT)
    return render(*args, **kwargs)

report.render = interrupted
sys.exit(cli.main(["run", "--", "sh", "-c", "kill -TERM $$"]))
"""


def test_a_second_ctrl_c_does_not_cut_the_report_off(base, tmp_path):
    # The first one ended the job, and impatient people press it again.
    done = subprocess.run(
        [PY, script(tmp_path, INTERRUPTED_REPORT, "impatient.py")],
        env=dict(os.environ, WHYKILLED_DIR=str(base)),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=60,
        start_new_session=True,
    )
    assert done.returncode == 128 + signal.SIGTERM
    assert "Traceback" not in done.stderr
    assert "Cause: ended by SIGTERM" in done.stderr and "Record: " in done.stderr


LATE_SIGNALS = """
import atexit, os, signal, sys
from whykilled import cli

SIGNALS = signal.SIGTERM, signal.SIGHUP, signal.SIGINT, signal.SIGUSR1

def late():
    for sig in SIGNALS:
        os.kill(os.getpid(), sig)
    print("after the run")

if sys.argv[1] == "program":  # as the command `whykilled` calls it
    atexit.register(late)
    sys.argv[1:2] = []
    sys.exit(cli.main())
before = list(map(signal.getsignal, SIGNALS))
code = cli.main(sys.argv[2:])
print(code, "as before" if list(map(signal.getsignal, SIGNALS)) == before else "changed")
"""


def test_a_signal_that_comes_after_the_run_leaves_the_exit_code_alone(base, tmp_path):
    # systemd stops a unit after an OOM kill in it, and now and then its SIGTERM came when
    # the report was out already: `whykilled run` ended with 143 where the job had 137.
    late = [PY, script(tmp_path, LATE_SIGNALS, "late_signals.py")]
    run = ["run", "--quiet", "--", "sh", "-c", "kill -KILL $$"]
    given = {
        "env": dict(os.environ, WHYKILLED_DIR=str(base)),
        "stdin": subprocess.DEVNULL,
        "capture_output": True,
        "text": True,
        "timeout": 60,
        "start_new_session": True,
    }
    done = subprocess.run([*late, "program", *run], **given)
    assert done.returncode == 137 and done.stdout == "after the run\n", done.stderr
    # A program that calls main() goes on after the run, and gets its own handlers back.
    done = subprocess.run([*late, "inside", *run], **given)
    assert done.stdout == "137 as before\n", done.stderr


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
import os, signal, sys, time

QUIET = ("SIGTTOU", "SIGTTIN", "SIGTSTP", "SIGINT", "SIGQUIT")
for name in QUIET:
    signal.signal(getattr(signal, name), signal.SIG_IGN)
pid = os.fork()
if pid == 0:
    # The shell and the job both put the job into a group of its own, whichever comes first.
    # On macOS the call of one can fail while that of the other is under way.
    while os.getpgrp() != os.getpid():
        try:
            os.setpgid(0, 0)
        except PermissionError:
            time.sleep(0.001)
    os.tcsetpgrp(0, os.getpid())
    for name in QUIET:
        signal.signal(getattr(signal, name), signal.SIG_DFL)
    os.execvp(sys.argv[1], sys.argv[1:])
try:
    os.setpgid(pid, pid)
except OSError:
    pass  # the job did it first, or is at it
while os.getpgid(pid) != pid:
    time.sleep(0.001)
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

    def line(self, prefix: str, timeout: float = 60.0) -> str:
        """The rest of the first line that starts with `prefix`, once it is complete. The
        terminal can hand over a line in pieces, and ends it with "\r\n"."""
        self.wait(prefix, timeout)
        deadline = time.monotonic() + timeout
        while "\n" not in self.text.split(prefix, 1)[1] and time.monotonic() < deadline:
            if not self._read(0.2):
                break
        rest = self.text.split(prefix, 1)[1]
        assert "\n" in rest, self.text[-3000:]
        return rest.split("\n", 1)[0].strip()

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
import os, signal, sys
signal.signal(signal.SIGTSTP, signal.SIG_DFL)
signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTSTP})
print("pid", os.getpid(), flush=True)
line = sys.stdin.readline()  # reading the terminal needs the foreground
print("read", line.strip(), flush=True)
"""


STARTED_WITH = {
    "nothing": "pass",
    "SIGTSTP blocked": "signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTSTP})",
    "SIGTSTP ignored": "signal.signal(signal.SIGTSTP, signal.SIG_IGN)",
}


@pytest.mark.parametrize("before", STARTED_WITH)
def test_ctrl_z_stops_the_job_and_whykilled_and_fg_resumes_both(base, tmp_path, terminal, before):
    # The job has nothing blocked or ignored, whatever whykilled was started with.
    start = f"import os, signal, sys; {STARTED_WITH[before]}; os.execv(sys.argv[1], sys.argv[1:])"
    term = terminal(PY, "-c", start, *cli("run", "--", PY, script(tmp_path, TYPED)))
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


GOES_ON = """
import os, signal, sys, time

signal.signal(signal.SIGTSTP, signal.SIG_DFL)
signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTSTP})
print("pid", os.getpid(), flush=True)
while not os.path.exists(sys.argv[1]):
    time.sleep(0.02)
print("went on", flush=True)
"""


@pytest.mark.parametrize("before", STARTED_WITH)
def test_ctrl_z_stops_whykilled_in_a_pipeline_as_well(base, tmp_path, terminal, before):
    # The shell waits until every process of the pipeline has stopped.
    start = "import os, signal, sys; os.dup2(os.pipe()[0], 0)"  # `something | whykilled run ...`
    start += f"; {STARTED_WITH[before]}; os.execv(sys.argv[1], sys.argv[1:])"
    job = [PY, script(tmp_path, GOES_ON), str(tmp_path / "go")]
    term = terminal(PY, "-c", start, *cli("run", "--", *job))
    supervisor = int(term.line("shell: job "))
    command = int(term.line("pid "))
    term.pids += [supervisor, command]
    assert os.getpgid(command) == supervisor
    # One that the command got alone is none of whykilled's business.
    os.kill(command, signal.SIGTSTP)
    wait_for(lambda: stopped(command))
    time.sleep(0.5)
    assert not stopped(supervisor)
    os.kill(command, signal.SIGCONT)
    wait_for(lambda: not stopped(command))
    term.type(b"\x1a")
    assert term.line("shell: stopped by ") == "SIGTSTP"
    assert stopped(supervisor) and stopped(command)
    term.type(b"fg\n")
    wait_for(lambda: not stopped(supervisor) and not stopped(command))
    (tmp_path / "go").touch()
    term.wait("went on")
    assert term.finish() == "0"


# A shell that starts whykilled in the background and ends, while its terminal lives on.
LEAVES_IT = """
import os, sys, time

leave, over, *argv = sys.argv[1:]
shell = os.fork()
if shell == 0:
    shell = os.getpid()
    job = os.fork()
    if job == 0:
        os.setpgid(0, 0)
        while leave == "first" and os.getppid() == shell:
            time.sleep(0.01)
        os.execv(argv[0], argv)
    while leave != "first" and not os.path.exists(leave):
        time.sleep(0.02)
    os._exit(0)
os.waitpid(shell, 0)
print("the shell has ended", flush=True)
while not os.path.exists(over):
    time.sleep(0.02)
"""

ASKS = """
import errno, os, sys, time

print("pid", os.getpid(), os.getppid(), flush=True)
over = time.monotonic() + 120  # in a test that fails nothing else may end it
while not os.path.exists(sys.argv[1]) and time.monotonic() < over:
    time.sleep(0.02)
try:
    answer = os.read(0, 100)
except OSError as exc:
    answer = errno.errorcode[exc.errno]
print("answer", answer, flush=True)
"""


def test_a_job_left_in_the_background_gets_an_error_for_input(base, tmp_path, terminal):
    # As without whykilled. A job that a shell could continue would be stopped.
    ask, over = tmp_path / "ask", tmp_path / "over"
    ask.touch()
    job = cli("run", "--", PY, script(tmp_path, ASKS), str(ask))
    term = terminal(PY, "-c", LEAVES_IT, "first", str(over), *job)
    term.pids += [int(pid) for pid in term.line("pid ").split()]
    assert term.line("answer ") == "EIO"
    over.touch()
    assert term.finish() == "0"
    wait_for(lambda: load_record(list_runs(base)[-1]).exit is not None)
    run = load_record(list_runs(base)[-1])
    assert run.meta["job_group"] == "shared" and not run.all("stop")


def test_a_job_whose_shell_has_gone_does_not_ask_for_input_without_a_pause(
    base, tmp_path, terminal
):
    # whykilled continued it at once, a thousand times in a second.
    ask, over, leave = (tmp_path / name for name in ("ask", "over", "leave"))
    job = cli("run", "--", PY, script(tmp_path, ASKS), str(ask))
    term = terminal(PY, "-c", LEAVES_IT, str(leave), str(over), *job)
    command, supervisor = (int(pid) for pid in term.line("pid ").split())
    term.pids += [command, supervisor]
    leave.touch()
    term.wait("the shell has ended")
    ask.touch()

    def stops() -> int:
        return len(load_record(list_runs(base)[-1]).all("stop"))

    wait_for(lambda: stops() >= 2)  # and it is continued now and then
    time.sleep(2.0)
    assert stops() < 12
    os.kill(supervisor, signal.SIGTERM)
    wait_for(lambda: load_record(list_runs(base)[-1]).exit is not None)
    assert load_record(list_runs(base)[-1]).exit["name"] == "SIGTERM"
    over.touch()
    assert term.finish() == "0"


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


WAITS = """
import signal, sys, time

if sys.argv[1] == "handles it":
    signal.signal(signal.SIGINT, lambda *_: sys.exit(130))
print("waiting", flush=True)
time.sleep(60)
"""


@pytest.mark.parametrize("shell", ["sh", "bash", "zsh"])
def test_ctrl_c_ends_the_loop_around_a_job(base, tmp_path, terminal, shell):
    # A shell goes on with its loop when the program left with an exit code, even with 130.
    if shutil.which(shell) is None:
        pytest.skip(f"no {shell} here")
    loop = 'for i in 1 2; do "$@"; echo "loop: round $i"; done'
    job = [PY, script(tmp_path, WAITS), "leaves it"]
    for command in (job, cli("run", "--", *job)):
        term = terminal(shell, "-c", loop, shell, *command)
        term.pids.append(int(term.line("shell: job ")))
        term.wait("waiting")
        time.sleep(0.3)
        term.type(b"\x03")
        assert term.finish() == str(-signal.SIGINT)
        assert "loop: " not in term.text
    assert "whykilled: " in term.text and "ended by SIGINT" in term.text  # the report is there


@pytest.mark.skipif(shutil.which("bash") is None, reason="no bash here")
def test_a_loop_goes_on_after_a_job_that_deals_with_ctrl_c_itself(base, tmp_path, terminal):
    # As bash has it. dash, the `sh` of Debian, ends at Ctrl-C whatever the job does.
    loop = 'for i in 1 2; do "$@"; echo "loop: $i, $?"; done'
    job = [PY, script(tmp_path, WAITS), "handles it"]
    for command in (job, cli("run", "--", *job)):
        term = terminal("bash", "-c", loop, "bash", *command)
        term.pids.append(int(term.line("shell: job ")))
        for i in (1, 2):
            term.wait("waiting" if i == 1 else "loop: 1, 130\r\nwaiting")
            time.sleep(0.3)
            term.type(b"\x03")
            term.wait(f"loop: {i}, 130")
        assert term.finish() == "0"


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


@pytest.mark.skipif(shutil.which("bash") is None, reason="no bash here")
def test_an_interactive_bash_keeps_its_job_control_with_no_capture(base, tmp_path, terminal):
    # Without that, bash takes the pseudo-terminal in between for its own.
    bash = ["env", f"HISTFILE={tmp_path / 'history'}", "bash", "--norc", "--noprofile", "-i"]
    term = terminal(*cli("run", "-q", "--no-capture", "--", *bash))
    term.pids.append(int(term.line("shell: job ")))
    term.type(b"echo b''ash=$$\n")
    shell = int(term.line("bash="))
    term.pids.append(shell)

    def in_front(what: bool) -> None:
        def found() -> bool:
            term._read(0.05)  # bash goes on when what it has written has been read
            return (term.foreground() == shell) is what

        wait_for(found, timeout=30)

    in_front(True)
    term.type(b"sh -c 'echo r\"\"eady; exec sleep 60'\n")
    term.wait("ready\r\n")  # macOS loses a Ctrl-Z that comes while a program is being started
    in_front(False)
    term.pids.append(term.foreground())
    term.type(b"\x1a")  # Ctrl-Z
    in_front(True)
    term.type(b"fg\n")
    in_front(False)
    term.type(b"\x03")  # Ctrl-C
    in_front(True)
    term.type(b"echo l''eft=$?\n")
    assert term.line("left=") == "130"
    term.type(b"exit 4\n")
    assert term.finish() == "4"


def test_on_a_terminal_the_report_follows_the_death(base, tmp_path, terminal):
    source = "import os, signal; print('working', flush=True); os.kill(os.getpid(), signal.SIGTERM)"
    term = terminal(*cli("run", "--", PY, "-c", source))
    term.pids.append(int(term.line("shell: job ")))
    assert term.finish() == str(128 + signal.SIGTERM)
    report = term.text.split("whykilled: ", 1)[1]
    assert "was killed by SIGTERM" in report
    assert "  | working" in report  # the last lines of output are in the report
    assert why_json(base)["cause"] == "sigterm"
