"""End-to-end runs of the command line: real processes, real signals, real records."""

from __future__ import annotations

import hashlib
import json
import os
import pty
import resource
import select
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from conftest import (
    LINUX,
    MIB,
    USES_UP_ITS_STACK,
    cli,
    crashes,
    external_kill,
    hook_of,
    read_line,
    run_cli,
    start_cli,
    v2_files,
    wait_for,
    why_json,
    write_tree,
)
from whykilled.probes import libc_version
from whykilled.record import list_runs, load_record
from whykilled.supervisor import HOOK_DIR

PY = sys.executable

SPIN = """
import os

def crunch():
    while True:
        sum(range(2000))

print("pid", os.getpid(), flush=True)
crunch()
"""

IGNORES_SIGTERM = """
import os, signal

def on_term(signum, frame):
    print("got SIGTERM, still saving", flush=True)

def save_checkpoint():
    while True:
        sum(range(2000))

signal.signal(signal.SIGTERM, on_term)
print("pid", os.getpid(), flush=True)
save_checkpoint()
"""

# Stands in for a job and for the kernel at once: it grows, keeps the files of a fake cgroup
# current, and at the limit counts an OOM kill there and dies by SIGKILL.
FAKE_CGROUP_OOM = """
import os, signal, sys, time

cgroup, limit = sys.argv[1], int(sys.argv[2])
STEP = 8 << 20

def put(name, text):  # in the same file, as the kernel does
    with open(os.path.join(cgroup, name), "r+") as fh:
        fh.write(text)
        fh.truncate()

def load_batch(cache):
    cache.append(b"x" * STEP)

def train():
    cache, held = [], STEP
    while True:
        load_batch(cache)
        held += STEP
        usage = min(held, limit)
        put("memory.current", f"{usage}\\n")
        put("memory.peak", f"{usage}\\n")
        put("memory.stat", f"anon {usage - (2 << 20)}\\nfile 1048576\\nkernel 1048576\\nshmem 0\\n")
        print(f"holding {held >> 20} MiB", flush=True)
        if held >= limit:
            put("memory.events", "max 9\\noom 1\\noom_kill 1\\n")
            os.kill(os.getpid(), signal.SIGKILL)
        time.sleep(0.25)

train()
"""


def script(tmp_path: Path, source: str, name: str = "job.py") -> str:
    path = tmp_path / name
    path.write_text(source)
    return str(path)


def sampled(base: Path, pid: int, inside: str) -> bool:
    """True once the latest stack sample of `pid` was taken inside the function `inside`."""
    runs = list_runs(base)
    if not runs:
        return False
    rec = load_record(runs[-1]).py.get(pid)
    if not rec or not rec.samples:
        return False
    threads = rec.samples[-1].threads.values()
    return any(frame.func == inside for frames in threads for frame in frames)


def stack_functions(report: dict) -> list[str]:
    return [frame["func"] for frame in report["stack"]["frames"]]


# ------------------------------------------------------------------- the three kill cases


def test_sigkill_is_diagnosed(base, tmp_path):
    proc = start_cli("run", "--", PY, script(tmp_path, SPIN), base=base)
    child = int(read_line(proc, "pid "))
    wait_for(lambda: sampled(base, child, "crunch"))
    os.kill(child, signal.SIGKILL)  # from outside the job, straight at the command
    _out, err = proc.communicate(timeout=60)
    assert proc.returncode == 137
    report = why_json(base)
    external_kill(report)
    assert "Likely cause: SIGKILL sent by a process" in err
    assert "was killed by SIGKILL" in report["headline"] and "(exit status 137)" in err
    assert "whykilled recorded no signal before the kill" in report["evidence"]
    assert any("who sent the SIGKILL" in item for item in report["not_observable"])
    assert report["facts"]["signal"] == "SIGKILL" and report["facts"]["exit_recorded"] is True
    assert stack_functions(report)[-1] == "crunch"
    assert report["stack"]["pid"] == child and report["stack"]["age"] < 2.0
    evidence = "\n".join(report["evidence"])
    small = "job_memory" in report["facts"]  # memory was short, and the job held little
    if sys.platform.startswith("linux"):
        # Kernel counters rule an OOM kill out. A host short of memory, or with its swap
        # nearly full, gets a more careful title, although this job holds almost none of it.
        assert any("oom_kill stayed at" in item for item in report["evidence"])
        aside = small or "host swap was" in evidence
        assert report["confidence"] == ("medium" if aside else "high")
        assert ("with no memory pressure" in report["title"]) is not aside
    else:
        # macOS has no such counter. Its pressure level decides between the two.
        careful = small or "pressure level was warning" in evidence
        assert report["confidence"] == ("low" if careful else "medium")
        assert ("with no memory pressure" in report["title"]) is not careful


def test_sigterm_then_sigkill_is_diagnosed(base, tmp_path):
    proc = start_cli("run", "--", PY, script(tmp_path, IGNORES_SIGTERM), base=base)
    child = int(read_line(proc, "pid "))
    wait_for(lambda: sampled(base, child, "save_checkpoint"))
    proc.send_signal(signal.SIGTERM)  # the stop request goes to whykilled, as a scheduler's would
    assert read_line(proc, "got SIGTERM") == ", still saving"  # forwarded, and survived
    time.sleep(1.2)
    os.kill(child, signal.SIGKILL)  # the end of the grace period
    _out, err = proc.communicate(timeout=60)
    assert proc.returncode == 137
    report = why_json(base)
    assert report["cause"] == "term-then-kill" and report["confidence"] == "high"
    assert "Likely cause: stop request, then SIGKILL after the grace period" in err
    assert report["facts"]["stop_signal"] == "SIGTERM"
    assert 1.1 <= report["facts"]["grace"] <= 10.0
    evidence = "\n".join(report["evidence"])
    assert "whykilled received SIGTERM" in evidence and "forwarded it to the command" in evidence
    assert "after SIGTERM and then was killed by SIGKILL" in evidence
    assert "save_checkpoint" in stack_functions(report)
    assert report["output"]["stdout"][-1] == "got SIGTERM, still saving"


def test_sigterm_then_sigkill_of_everything_is_diagnosed_from_the_record(base, tmp_path):
    # What `docker stop` does when whykilled is the container's first process: after the
    # grace period every process is killed, whykilled included, and only the record is left.
    proc = start_cli("run", "--", PY, script(tmp_path, IGNORES_SIGTERM), base=base)
    child = int(read_line(proc, "pid "))
    wait_for(lambda: sampled(base, child, "save_checkpoint"))
    proc.send_signal(signal.SIGTERM)
    read_line(proc, "got SIGTERM")
    time.sleep(1.2)
    os.kill(proc.pid, signal.SIGKILL)
    os.kill(child, signal.SIGKILL)
    proc.communicate(timeout=60)
    assert proc.returncode == -signal.SIGKILL
    report = why_json(base)
    assert report["cause"] == "term-then-kill" and report["confidence"] == "medium"
    assert report["facts"]["exit_recorded"] is False
    assert 1.0 <= report["facts"]["grace"] <= 10.0
    assert "the record stops" in report["headline"]
    assert "save_checkpoint" in stack_functions(report)
    # On Linux `why` reads the machine's count of OOM kills, which whykilled no longer could.
    counted = [line for line in report["evidence"] if line.startswith("/proc/vmstat oom_kill")]
    unread = [line for line in report["not_observable"] if "counters after the end" in line]
    assert (len(counted), len(unread)) == ((1, 0) if LINUX else (0, 1)), report


def test_cgroup_oom_kill_is_diagnosed_from_a_simulated_cgroup(base, tmp_path):
    # The cgroup files are fake and the job plays the kernel's part. The run in a real
    # container with a real limit is in test_docker.py.
    limit = 64 * MIB
    cgroup = tmp_path / "cgroup"
    cgroup.mkdir()
    write_tree(cgroup, v2_files(current=8 * MIB, limit=limit, peak=8 * MIB))
    done = run_cli(
        "run",
        "--interval",
        "0.1",
        "--cgroup-dir",
        str(cgroup),
        "--",
        PY,
        script(tmp_path, FAKE_CGROUP_OOM),
        str(cgroup),
        str(limit),
        base=base,
    )
    assert done.returncode == 137
    assert "Likely cause: cgroup out-of-memory kill  [confidence: high]" in done.stderr
    report = why_json(base)
    assert report["cause"] == "oom-cgroup" and report["confidence"] == "high"
    assert "memory limit of 64.0 MiB" in report["summary"]
    assert report["facts"]["limit"] == limit
    evidence = "\n".join(report["evidence"])
    assert "memory.events oom_kill rose from 0 to 1" in evidence
    assert "memory.events oom rose from 0 to 1" in evidence
    assert "memory.max is 64.0 MiB" in evidence
    assert "train" in stack_functions(report)
    assert report["output"]["stdout"][-1] == "holding 64 MiB"
    assert done.stdout.splitlines()[-1] == "holding 64 MiB"


# -------------------------------------------------------------------- other ways to end


def test_unhandled_sigterm_is_forwarded_and_reported(base, tmp_path):
    proc = start_cli("run", "--", PY, script(tmp_path, SPIN), base=base)
    read_line(proc, "pid ")
    proc.send_signal(signal.SIGTERM)
    _out, err = proc.communicate(timeout=60)
    assert proc.returncode == 128 + signal.SIGTERM
    assert "Cause: ended by SIGTERM, a request to stop" in err
    report = why_json(base)
    assert report["cause"] == "sigterm"
    assert any("forwarded it to the command" in item for item in report["evidence"])


LEAVES_WHEN_ASKED = """
import os, signal, sys, time

def leave(signum, frame):
    print("state saved", flush=True)
    sys.exit(int(sys.argv[1]))

signal.signal(signal.SIGTERM, leave)
print("pid", os.getpid(), flush=True)
while True:
    time.sleep(0.02)
"""


@pytest.mark.parametrize("code", [0, 3, 143])
def test_a_job_that_saves_its_state_and_leaves_when_asked_was_stopped(base, tmp_path, code):
    proc = start_cli("run", "--", PY, script(tmp_path, LEAVES_WHEN_ASKED), str(code), base=base)
    read_line(proc, "pid ")
    proc.send_signal(signal.SIGTERM)
    out, err = proc.communicate(timeout=60)
    assert (proc.returncode, out) == (code, "state saved\n")
    assert f"exited with code {code} after " in err and " after SIGTERM asked it to stop." in err
    assert len(err.strip().splitlines()) == 1
    report = why_json(base)
    assert report["cause"] == "stopped" and report["confidence"] == "high"
    assert report["title"] == "stopped on request (SIGTERM)"


def test_sigint_without_a_terminal_is_forwarded(base, tmp_path):
    proc = start_cli("run", "--", PY, script(tmp_path, SPIN), base=base)
    read_line(proc, "pid ")
    proc.send_signal(signal.SIGINT)
    _out, err = proc.communicate(timeout=60)
    assert proc.returncode == -signal.SIGINT  # a shell shows 130 for that
    assert "KeyboardInterrupt" in err  # the command's own traceback came through
    report = why_json(base)
    assert report["cause"] == "signal" and report["title"] == "ended by SIGINT"


SAYS_HOW_SIGINT_IS_SET = """
import os, signal, time

print("sigint", "ignored" if signal.getsignal(signal.SIGINT) == signal.SIG_IGN else "set")
print("pid", os.getpid(), flush=True)
while True:
    time.sleep(0.05)
"""


def test_a_signal_ignored_from_the_start_stays_ignored(base, tmp_path):
    # As under nohup, or in a background job of a shell script: the command inherits it.
    proc = start_cli(
        "run",
        "--",
        PY,
        script(tmp_path, SAYS_HOW_SIGINT_IS_SET),
        base=base,
        preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_IGN),
    )
    assert read_line(proc, "sigint ") == "ignored"
    read_line(proc, "pid ")
    proc.send_signal(signal.SIGINT)
    time.sleep(0.5)
    assert proc.poll() is None
    proc.send_signal(signal.SIGTERM)
    proc.communicate(timeout=60)
    assert proc.returncode == 128 + signal.SIGTERM
    received = [ev["name"] for ev in load_record(list_runs(base)[-1]).all("signal")]
    assert received == ["SIGTERM"]


def test_exit_code_passes_through_with_one_line(base):
    done = run_cli("run", "--", PY, "-c", "import sys; print('bye'); sys.exit(3)", base=base)
    assert done.returncode == 3
    assert done.stdout == "bye\n"
    lines = [line for line in done.stderr.splitlines() if line]
    assert len(lines) == 1
    assert "exited with code 3" in lines[0] and "Nothing killed it" in lines[0]
    assert why_json(base)["cause"] == "exit-code"


def test_clean_exit_adds_nothing_to_the_output(base):
    done = run_cli("run", "--", PY, "-c", "print('hi')", base=base)
    assert (done.returncode, done.stdout, done.stderr) == (0, "hi\n", "")
    report = why_json(base)
    assert report["cause"] == "ok" and report["facts"]["exit_code"] == 0


def test_command_that_cannot_be_started(base, tmp_path):
    done = run_cli("run", "--", "no-such-command-anywhere", base=base)
    assert done.returncode == 127
    assert "cannot run 'no-such-command-anywhere'" in done.stderr
    not_executable = tmp_path / "data.txt"
    not_executable.write_text("just text\n")
    done = run_cli("run", "--", str(not_executable), base=base)
    assert done.returncode == 126
    assert list_runs(base) == []  # nothing ran, so nothing is recorded


def test_usage_errors(base):
    assert run_cli("run", base=base).returncode == 2
    assert run_cli("run", "--interval", "0", "--", "true", base=base).returncode == 2
    done = run_cli("why", base=base)
    assert done.returncode == 1 and "no recorded run" in done.stderr
    assert run_cli("list", base=base).returncode == 1
    assert run_cli("why", "20990101", base=base).returncode == 1


# ------------------------------------------------------------------------------ output


def test_stdout_and_stderr_stay_separate_and_their_last_lines_are_kept(base):
    code = "import sys; print('to out'); print('to err', file=sys.stderr); sys.exit(1)"
    done = run_cli("run", "--", PY, "-c", code, base=base)
    assert done.stdout == "to out\n"
    assert done.stderr.startswith("to err\n")
    text = run_cli("why", base=base).stdout
    assert "Last stderr" in text and "  | to err" in text
    assert "Last stdout" in text and "  | to out" in text
    meta = load_record(list_runs(base)[-1]).meta
    assert meta["capture"] == {"stdout": "pipe", "stderr": "pipe"}


def test_one_shared_destination_keeps_the_order_of_both_streams(base):
    code = (
        "import sys\n"
        "for i in range(3):\n"
        "    print('out', i, flush=True)\n"
        "    print('err', i, file=sys.stderr, flush=True)\n"
        "sys.exit(1)\n"
    )
    env = dict(os.environ, WHYKILLED_DIR=str(base))
    done = subprocess.run(
        cli("run", "-q", "--", PY, "-c", code),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=60,
    )
    expected = ["out 0", "err 0", "out 1", "err 1", "out 2", "err 2"]
    assert done.stdout.splitlines() == expected
    assert why_json(base)["output"] == {"output": expected}


def test_piped_python_output_is_not_lost_in_a_buffer_when_killed(base, tmp_path):
    source = "import os, time\nprint('last words')\nprint('pid', os.getpid())\ntime.sleep(60)\n"
    proc = start_cli("run", "--", PY, script(tmp_path, source), base=base)
    child = int(read_line(proc, "pid "))  # arrives although the job never flushes
    os.kill(child, signal.SIGKILL)
    out, _err = proc.communicate(timeout=60)
    assert proc.returncode == 137
    assert why_json(base)["output"]["stdout"][0] == "last words"
    meta = load_record(list_runs(base)[-1]).meta
    assert meta["line_buffer"] is True


def test_a_pipe_between_two_programs_of_the_job_is_left_as_it_is(base, tmp_path):
    # `grep -q` leaves at the first match. A program that writes line by line meets a broken pipe
    # then and fails, although it works without whykilled.
    steps = "import time\nfor i in range(20):\n    print('step', i); time.sleep(0.01)\n"
    job = f"{{ {PY} {script(tmp_path, steps)} && echo it went well >&2; }} | grep -q 'step 2'"
    done = run_cli("run", "-q", "--", "sh", "-c", job, base=base)
    assert (done.returncode, done.stdout, done.stderr) == (0, "", "it went well\n")


def test_keep_buffering_leaves_python_buffering_alone(base, tmp_path):
    source = "import os, sys, time\nprint('lost words')\nos.write(2, b'ready\\n')\ntime.sleep(60)\n"
    proc = start_cli("run", "--keep-buffering", "--", PY, script(tmp_path, source), base=base)
    assert proc.stderr.readline() == "ready\n"
    run = list_runs(base)[-1]
    child = load_record(run).child_pid
    os.kill(child, signal.SIGKILL)
    out, _err = proc.communicate(timeout=60)
    assert out == ""  # it was still in the job's own buffer, as it would be without whykilled
    assert "stdout" not in why_json(base)["output"]


def test_a_lot_of_output_passes_through_and_the_record_stays_small(base):
    code = "for i in range(30000):\n    print('line %06d ' % i + 'x' * 40)\n"
    done = run_cli("run", "--", PY, "-c", code, base=base)
    lines = done.stdout.splitlines()
    assert len(lines) == 30000 and lines[-1].startswith("line 029999")
    run = list_runs(base)[-1]
    sizes = [os.path.getsize(run / f"output.{i}.jsonl") for i in (0, 1)]
    assert max(sizes) < 80 * 1024
    assert why_json(base)["output"]["stdout"][-1].startswith("line 029999")


@pytest.mark.parametrize("encoding", ["utf-8", "latin-1", "ascii"])
def test_output_that_the_terminal_cannot_show_is_escaped(base, encoding):
    text = "50%|\u2588\u2588  | caf\u00e9"
    run_cli("run", "--", "sh", "-c", "printf '%s\\n' \"$0\"; exit 3", text, base=base)
    shown = text.encode(encoding, "backslashreplace").decode(encoding)
    for ask in ("why", "list"):
        env = dict(os.environ, WHYKILLED_DIR=str(base), PYTHONIOENCODING=encoding)
        done = subprocess.run(cli(ask), env=env, capture_output=True, encoding=encoding)
        assert (done.returncode, done.stderr) == (0, "")
        assert shown in done.stdout


@pytest.mark.parametrize("ask", [("why",), ("why", "--json"), ("list",)])
def test_an_answer_that_cannot_be_written_ends_without_a_traceback(base, ask):
    run_cli("run", "--", "sh", "-c", "exit 3", base=base)
    env = dict(os.environ, WHYKILLED_DIR=str(base))

    def answer(stdout, **kwargs):
        return subprocess.run(
            cli(*ask), env=env, stdout=stdout, stderr=subprocess.PIPE, text=True, **kwargs
        )

    done = answer(None, preexec_fn=lambda: os.close(1))  # `>&-`
    assert (done.returncode, done.stderr) == (0, "")

    reader, writer = os.pipe()
    os.close(reader)  # nobody reads any more: `| true`
    done = answer(writer)
    os.close(writer)
    assert (done.returncode, done.stderr) == (0, "")

    if os.path.exists("/dev/full"):
        with open("/dev/full", "w") as full:
            done = answer(full)
        assert done.returncode == 1
        assert done.stderr == "whykilled: cannot write the answer: No space left on device\n"


def test_a_reader_that_goes_away_does_not_hang_the_run(base):
    code = "import time\nwhile True:\n    print('x' * 1000, flush=True)\n    time.sleep(0.001)\n"
    proc = start_cli("run", "-q", "--", PY, "-c", code, base=base)
    assert proc.stdout.readline()
    proc.stdout.close()  # like `whykilled run ... | head -1`
    assert proc.wait(timeout=60) != 0
    proc.stderr.close()


def test_no_capture_and_quiet(base):
    code = "import sys; print('seen'); sys.exit(4)"
    done = run_cli("run", "--no-capture", "-q", "--", PY, "-c", code, base=base)
    assert (done.returncode, done.stdout, done.stderr) == (4, "seen\n", "")
    text = run_cli("why", base=base).stdout
    assert "not recorded: the run used --no-capture" in text
    assert "the command's output: it ran with --no-capture" not in text  # no kill, no such list


def read_terminal(master: int, proc: subprocess.Popen) -> bytes:
    """Everything written to the terminal until `proc` has exited.

    The caller keeps the slave side open, so that the terminal keeps what is queued even when
    this process is slow to read (see the next tests), and so the master never reports an end.
    """
    seen = b""
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        done = proc.poll() is not None
        while select.select([master], [], [], 0 if done else 0.1)[0]:
            seen += os.read(master, 65536)
        if done:
            return seen
    raise AssertionError(f"still running after 60 s; seen so far: {seen!r}")


def test_output_through_a_pseudo_terminal(base):
    code = "import sys; print(sys.stdout.isatty(), sys.stderr.isatty()); print('second line')"
    master, slave = pty.openpty()
    env = dict(os.environ, WHYKILLED_DIR=str(base))
    proc = subprocess.Popen(
        cli("run", "--", PY, "-c", code + "; sys.exit(5)"),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=slave,
        stderr=slave,
    )
    seen = read_terminal(master, proc)
    os.close(slave)
    os.close(master)
    assert proc.wait(timeout=60) == 5
    # The job saw a terminal on both streams, and each newline became one CR LF, not two.
    assert seen.startswith(b"True True\r\nsecond line\r\n")
    assert b"\r\r\n" not in seen
    rec = load_record(list_runs(base)[-1])
    assert rec.meta["capture"] == {"stdout": "pty", "stderr": "pty"}
    assert rec.meta["line_buffer"] is False
    assert [line.text for line in rec.output["t"]] == ["True True", "second line"]


def test_output_through_a_pseudo_terminal_survives_a_slow_supervisor(base):
    # When the last descriptor of a pseudo-terminal's slave side closes, macOS waits about
    # 0.6 s for a reader and then throws away what is still queued. A job that prints and
    # exits while whykilled cannot run, as on a machine under heavy load, must not lose
    # its lines. Linux keeps them either way.
    code = (
        "import os, signal; os.kill(os.getppid(), signal.SIGSTOP); "
        "print('first line'); print('last line')"
    )
    master, slave = pty.openpty()
    env = dict(os.environ, WHYKILLED_DIR=str(base))
    proc = subprocess.Popen(
        cli("run", "--", PY, "-c", code),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=slave,
        stderr=slave,
    )
    _pid, status = os.waitpid(proc.pid, os.WUNTRACED)
    assert os.WIFSTOPPED(status)
    time.sleep(1.5)  # the job prints and exits meanwhile
    os.kill(proc.pid, signal.SIGCONT)
    seen = read_terminal(master, proc)
    os.close(slave)
    os.close(master)
    assert proc.wait(timeout=60) == 0
    assert seen == b"first line\r\nlast line\r\n"
    rec = load_record(list_runs(base)[-1])
    assert [line.text for line in rec.output["t"]] == ["first line", "last line"]
    assert rec.exit["code"] == 0


# ----------------------------------------------------------------------- the environment


LOCALES = [
    {},
    {"LANG": "C"},
    {"LC_CTYPE": "C"},
    {"LC_CTYPE": "POSIX", "LANG": "en_US.UTF-8"},
    {"LC_CTYPE": "C.UTF-8"},
    {"LC_ALL": "C"},
    {"LANG": "en_US.UTF-8", "LC_CTYPE": "de_DE.UTF-8"},
]


@pytest.mark.parametrize("locale", LOCALES, ids=lambda v: " ".join(map("=".join, v.items())))
def test_the_job_gets_the_environment_that_whykilled_was_started_with(base, locale):
    # Python sets LC_CTYPE in its own environment when the locale is C. A job that got it
    # read its input as another encoding than it does without whykilled.
    given = {k: v for k, v in os.environ.items() if k != "LANG" and not k.startswith("LC_")}
    given = {**given, **locale, "WHYKILLED_DIR": str(base), "ODD": "a=b \udcff\nc", "EMPTY": ""}
    given.pop("PYTHONPATH", None)
    dump = "import os, sys; sys.stdout.buffer.write(open('/proc/self/environ', 'rb').read())"
    job = ["env"] if sys.platform == "darwin" else [PY, "-I", "-S", "-c", dump]
    for more in (), ("--stack-interval", "0", "--no-faulthandler", "--keep-buffering"):
        done = subprocess.run(cli("run", *more, "--", *job), env=given, stdout=subprocess.PIPE)
        assert done.returncode == 0
        got = done.stdout.split(b"\n" if sys.platform == "darwin" else b"\0")
        want = [os.fsencode(f"{k}={v}") for k, v in given.items()]
        if sys.platform == "darwin":
            want = b"\n".join(want).split(b"\n")
        added = {item.split(b"=")[0].decode() for item in got if item and item not in want}
        assert added == (set() if more else {"PYTHONPATH", *HOOK_VARIABLES})
        assert not [item for item in want if item not in got]


HOOK_VARIABLES = (
    "WHYKILLED_RUN_DIR",
    "WHYKILLED_RUN_FOLDER",
    "WHYKILLED_STACK_INTERVAL",
    "WHYKILLED_FAULTHANDLER",
    "WHYKILLED_LINEBUF",
)


def test_the_job_environment_carries_the_hook_and_keeps_pythonpath(base, tmp_path):
    code = (
        "import hashlib, os; path = os.environ['PYTHONPATH']; print(path); "
        "print(os.environ['WHYKILLED_RUN_DIR']); "
        "hook = path.split(os.pathsep)[0] + '/sitecustomize.py'; "
        "print(hashlib.sha256(open(hook, 'rb').read()).hexdigest())"
    )
    env = {"PYTHONPATH": str(tmp_path), "HOME": str(tmp_path)}
    done = run_cli("run", "--", PY, "-c", code, base=base, env=env)
    path, run_dir, digest = done.stdout.splitlines()
    assert Path(run_dir) == list_runs(base)[-1]
    assert path == os.pathsep.join([hook_of(Path(run_dir)), str(tmp_path)])
    installed = (Path(HOOK_DIR) / "sitecustomize.py").read_bytes()
    assert digest == hashlib.sha256(installed).hexdigest()


STARTS_A_SERVICE = """
import subprocess, sys
# Like a script that starts a server in the background and ends. The server starts a Python
# process now and then.
service = "read line; " + '"$0" "$1" < /dev/null;' * 3
subprocess.Popen(["sh", "-c", service, sys.executable, sys.argv[1]])
"""

SAYS_WHETHER_IT_IS_SAMPLED = """
import sys, time
time.sleep(0.5)  # time for five samples
hook = sys.modules.get("_whykilled_hook")
print("sampled", hook is not None and "sampler" in hook._STATE, flush=True)
"""


@pytest.mark.parametrize("mode", [0o700, 0o777], ids=["own folder", "shared folder"])
def test_processes_that_start_after_the_end_leave_nothing_in_the_record(base, tmp_path, mode):
    os.chmod(base, mode)  # which decides where the hook is loaded from
    later = script(tmp_path, SAYS_WHETHER_IT_IS_SAMPLED, "later.py")
    proc = subprocess.Popen(
        cli("run", "--", PY, script(tmp_path, STARTS_A_SERVICE), later),
        env=dict(os.environ, WHYKILLED_DIR=str(base)),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.wait(timeout=60) == 0
    run = list_runs(base)[-1]
    before = sorted(path.name for path in run.iterdir())
    assert "whykilled-hook" not in before
    out, err = proc.communicate("go on\n", timeout=60)  # whykilled has ended, the service not
    assert out.splitlines() == ["sampled False"] * 3, err  # and its output still arrives
    assert sorted(path.name for path in run.iterdir()) == before


WORKER = """
import os, time

def work():
    # Busy until the sampler has written three samples of this process, however slow the
    # machine is.
    mine = os.path.join(os.environ["WHYKILLED_RUN_DIR"], "py-%d.0" % os.getpid())
    deadline = time.time() + 60
    while time.time() < deadline:
        with open(mine, "rb") as fh:
            lines = fh.read().splitlines()
        if sum(line[:2] in (b"S ", b"= ") for line in lines) >= 3:
            return

work()
"""


def test_python_subprocesses_are_sampled_too(base, tmp_path):
    worker = script(tmp_path, WORKER, "worker.py")
    parent = f"import subprocess, sys; sys.exit(subprocess.call([sys.executable, {worker!r}]) + 7)"
    done = run_cli("run", "--", PY, "-c", parent, base=base, timeout=120)
    assert done.returncode == 7
    rec = load_record(list_runs(base)[-1])
    assert len(rec.py) == 2
    (child,) = (py for py in rec.py.values() if py.pid != rec.child_pid)
    assert child.ppid == rec.child_pid and child.argv[-1] == worker
    # A sample that was taken as the process shut down has no thread in Python code.
    stacks = [
        [frame.func for frame in next(iter(s.threads.values()))] for s in child.samples if s.threads
    ]
    assert ["work", "<module>"] in stacks, stacks
    text = run_cli("why", "--all", base=base).stdout
    # A macOS framework build names its interpreter `Python`.
    assert f"pid {child.pid} `python" in text.lower() and "worker.py" in text
    brief = run_cli("why", base=base).stdout
    assert "+ 1 more Python processes left a stack record" in brief


def pythons_of_other_versions() -> list[tuple[str, str]]:
    """(version, path) of each `python3.N` on PATH whose version is not the one running here."""
    found: dict[str, str] = {}
    ours = "{}.{}".format(*sys.version_info[:2])
    for minor in range(8, 20):
        path = shutil.which(f"python3.{minor}")
        if path is None:
            continue
        try:
            done = subprocess.run(
                [path, "-c", "import sys; print('%d.%d.%d' % sys.version_info[:3])"],
                capture_output=True,
                text=True,
                timeout=30,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        version = done.stdout.strip()
        if done.returncode == 0 and version and not version.startswith(ours + "."):
            found.setdefault(version, path)
    return sorted(found.items())


OTHER_PYTHONS = pythons_of_other_versions()


@pytest.mark.parametrize(
    "version, python", OTHER_PYTHONS or [(None, None)], ids=[v for v, _ in OTHER_PYTHONS] or None
)
def test_a_job_on_another_python_is_sampled(base, tmp_path, version, python):
    if python is None:
        pytest.skip("no python3.N of another version on PATH")
    proc = start_cli("run", "--", python, script(tmp_path, SPIN), base=base)
    child = int(read_line(proc, "pid "))
    wait_for(lambda: sampled(base, child, "crunch"))
    os.kill(child, signal.SIGKILL)
    proc.communicate(timeout=60)
    assert proc.returncode == 137
    assert load_record(list_runs(base)[-1]).py[child].py == version
    assert why_json(base)["stack"]["pid"] == child


FREE_THREADED = [path for n in range(13, 20) if (path := shutil.which(f"python3.{n}t"))]


@pytest.mark.skipif(not FREE_THREADED, reason="no free-threaded python3.Nt on PATH")
def test_a_job_without_the_gil_runs_and_the_report_says_why_it_has_no_stack(base):
    code = "import sys; print(sys._is_gil_enabled()); sys.exit(3)"
    done = run_cli("run", "--", FREE_THREADED[-1], "-c", code, base=base)
    assert (done.returncode, done.stdout) == (3, "False\n"), done.stderr
    report = why_json(base)
    assert report["stack"] is None and "runs without the GIL" in report["no_stack_because"]


def test_stack_sampling_can_be_turned_off(base):
    done = run_cli(
        "run", "--stack-interval", "0", "--", PY, "-c", "import sys; sys.exit(2)", base=base
    )
    assert done.returncode == 2
    run = list_runs(base)[-1]
    assert not list(run.glob("py-*"))
    assert "stack sampling was off for this run" in run_cli("why", base=base).stdout


def test_a_command_that_is_not_python_gets_everything_but_a_stack(base):
    done = run_cli("run", "--", "sh", "-c", "echo from sh; kill -9 $$", base=base)
    assert done.returncode == 137 and done.stdout == "from sh\n"
    assert "no Python process loaded the hook" in done.stderr
    place = load_record(list_runs(base)[-1]).meta["hook"]
    assert Path(place).name in ("_hook", "whykilled-hook")
    assert f"PYTHONPATH from {place}." in " ".join(done.stderr.split())
    report = why_json(base)
    external_kill(report)
    assert report["stack"] is None


def test_a_wrapper_that_reports_137_for_its_child(base):
    done = run_cli("run", "--", "sh", "-c", "sh -c 'kill -9 $$'; exit $?", base=base)
    assert done.returncode == 137
    report = why_json(base)
    external_kill(report)
    assert report["facts"]["exit_code"] == 137 and report["facts"]["signal"] is None
    assert any("exit code 137 is 128 + 9" in item for item in report["evidence"])


# ------------------------------------------------------------- limits on a process (Linux)


@pytest.mark.skipif(not LINUX, reason="only Linux ends a process at its hard CPU limit")
@pytest.mark.parametrize("wrapped", [False, True], ids=["the command", "a child of it"])
def test_a_job_that_reaches_its_cpu_time_limit(base, tmp_path, wrapped):
    job = f"{PY} {script(tmp_path, SPIN)}"
    command = f"ulimit -t 1; {job}; exit $?" if wrapped else f"ulimit -t 1; exec {job}"
    done = run_cli("run", "--", "sh", "-c", command, base=base)
    assert done.returncode == 137, done.stderr
    assert "Likely cause: CPU time limit of the process (RLIMIT_CPU)" in done.stderr
    report = why_json(base)
    assert report["cause"] == "cpu-limit", report
    assert report["confidence"] == ("medium" if wrapped else "high")
    assert report["facts"]["cpu_limit"] == 1 and 0.88 <= report["facts"]["cpu_time"] < 6
    assert "the hard CPU time limit (RLIMIT_CPU) was 1.00 s per process" in report["evidence"]


@pytest.mark.skipif(not LINUX, reason="macOS does not enforce `ulimit -v`")
def test_a_memory_error_under_an_address_space_limit(base):
    command = f"ulimit -v 2000000; exec {PY} -c 'bytearray(8 << 30)'"
    done = run_cli("run", "--", "sh", "-c", command, base=base)
    assert done.returncode == 1 and "MemoryError" in done.stderr
    report = why_json(base)
    assert report["cause"] == "exit-code"
    evidence = "\n".join(report["evidence"])
    assert "a Python MemoryError: an allocation failed inside the process" in evidence
    assert "the command could use at most 1.9 GiB of address space (`ulimit -v`)" in evidence
    told = "whykilled's sampler thread takes about {} MiB of that"
    stack = resource.getrlimit(resource.RLIMIT_STACK)[0]
    taken = 64 + (2 if stack == resource.RLIM_INFINITY else stack >> 20)
    if libc_version() is None:  # musl, where it takes little
        assert "sampler thread" not in evidence
    else:
        assert told.format(taken) in evidence


@pytest.mark.skipif(not LINUX, reason="macOS has a second stack that is large enough")
def test_a_job_that_uses_up_its_stack(base, tmp_path):
    done = run_cli("run", "--", PY, script(tmp_path, USES_UP_ITS_STACK), base=base)
    assert done.returncode == 128 + signal.SIGSEGV, done.stderr
    report = why_json(base)
    assert report["cause"] == "crash" and report["crash_tracebacks"] == {}
    told = "faulthandler wrote no Python stack of the crash into the record"
    assert told in report["evidence"] and "used up its stack" in report["summary"]


@crashes
def test_a_crash_of_a_program_that_python_has_become(base):
    become = "import os; os.execv('/bin/sh', ['sh', '-c', 'kill -SEGV $$'])"
    done = run_cli("run", "--", PY, "-c", become, base=base)
    assert done.returncode == 128 + signal.SIGSEGV, done.stderr
    report = why_json(base)
    assert report["cause"] == "crash" and report["crash_tracebacks"] == {}
    assert "or another program if os.exec() had put one in its place." in report["summary"]


# ------------------------------------------------------------------------ why and list


def test_why_while_the_job_is_running(base, tmp_path):
    proc = start_cli("run", "--", PY, script(tmp_path, SPIN), base=base)
    try:
        child = int(read_line(proc, "pid "))
        wait_for(lambda: sampled(base, child, "crunch"))
        report = why_json(base)
        assert report["cause"] == "running" and "is still running" in report["headline"]
        assert stack_functions(report)[-1] == "crunch" and report["facts"]["ended"] is None
        text = run_cli("why", base=base).stdout
        assert " s ago" in text and "the end" not in text
    finally:
        proc.kill()
        os.kill(child, signal.SIGKILL)
        proc.communicate(timeout=60)


def test_why_and_list_for_a_run_in_another_container(base, tmp_path):
    proc = start_cli("run", "--", PY, script(tmp_path, SPIN), base=base)
    child = None
    try:
        child = int(read_line(proc, "pid "))
        wait_for(lambda: sampled(base, child, "crunch"))
        (run,) = list_runs(base)
        meta = json.loads((run / "meta.json").read_text())
        (run / "meta.json").write_text(json.dumps({**meta, "pid_ns": "pid:[4026539999]"}))
        report = why_json(base)
        assert report["cause"] == "running", report["summary"]
        assert report["facts"]["place"] == "another container"
        assert "was still running" in report["headline"]
        assert run_cli("list", base=base).stdout.splitlines()[1].split()[5] == "running?"
    finally:
        proc.kill()
        if child is not None:
            os.kill(child, signal.SIGKILL)
        proc.communicate(timeout=60)
    # Asked right after the kill, when the last entry is no older than that of a live run:
    # `why` waits until the next one should have come.
    started = time.monotonic()
    done = run_cli("why", "--json", base=base)
    assert json.loads(done.stdout)["cause"] == "vanished"
    assert "waiting a moment" in done.stderr and time.monotonic() - started > 3
    assert run_cli("list", base=base).stdout.splitlines()[1].split()[5] == "vanished"


def test_list_keep_and_prefix_lookup(base):
    for code in (0, 3, 5):
        run_cli("run", "--keep", "2", "--", PY, "-c", f"import sys; sys.exit({code})", base=base)
    runs = list_runs(base)
    assert len(runs) == 2  # --keep 2 dropped the oldest
    listing = run_cli("list", base=base).stdout.splitlines()
    assert listing[0].split() == ["RUN", "STARTED", "LENGTH", "ENDED", "AS", "COMMAND"]
    assert [line.split()[0] for line in listing[1:]] == [run.name for run in runs]
    assert listing[1].split()[5] == "exit-code" and PY[:20] in listing[1]
    older = why_json(base, runs[0].name[:22])
    assert older["run"] == runs[0].name and older["facts"]["exit_code"] == 3
    assert why_json(base)["facts"]["exit_code"] == 5
    by_path = run_cli("why", str(runs[0]), "--json", base=base)
    assert json.loads(by_path.stdout)["facts"]["exit_code"] == 3
    several = run_cli("why", "2", base=base)
    assert several.returncode == 1 and several.stdout == ""
    ids = ", ".join(run.name for run in runs)
    assert several.stderr == f"whykilled: 2 runs match '2', so give more of the id: {ids}\n"


def test_json_report_shape(base):
    run_cli("run", "--", PY, "-c", "import sys; print('x'); sys.exit(1)", base=base)
    report = why_json(base)
    assert set(report) == {
        "run",
        "record",
        "command",
        "started",
        "cause",
        "title",
        "confidence",
        "headline",
        "summary",
        "evidence",
        "not_observable",
        "check_next",
        "facts",
        "stack",
        "no_stack_because",
        "crash_tracebacks",
        "output",
    }
    assert report["command"][1:] == ["-c", "import sys; print('x'); sys.exit(1)"]
    assert set(report["facts"]) >= {"started", "ended", "duration", "exit_code", "signal"}


ON_ANOTHER_SYSTEM = """
import os, sys

for name in ("fcntl", "resource", "termios"):  # Python has none of them on Windows
    sys.modules[name] = None
from whykilled import cli

os.name = "nt"
sys.exit(cli.main(sys.argv[1:]))
"""


def test_a_system_that_it_does_not_run_on_is_told_so():
    done = subprocess.run(
        [PY, "-c", ON_ANOTHER_SYSTEM, "run", "--", "train"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert (done.returncode, done.stdout) == (2, ""), done
    assert done.stderr == "whykilled runs on Linux and macOS only.\n"


def test_version_and_module_entry_point():
    done = subprocess.run(cli("--version"), capture_output=True, text=True, timeout=60)
    assert done.returncode == 0 and done.stdout.startswith("whykilled ")
