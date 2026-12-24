"""Parts of the supervisor that a whole run cannot pin down."""

from __future__ import annotations

import errno
import itertools
import mmap
import os
import signal
import sys
import time

import pytest

from whykilled import supervisor
from whykilled.classify import lost_output
from whykilled.process import end_process, spawn
from whykilled.record import RunWriter, load_record
from whykilled.sink import Sink
from whykilled.supervisor import SPARE, Options, Supervisor, _Source


def fill(fd: int, data: bytes) -> bytes:
    """Write as much of `data` as the pipe takes without a reader; return what went in."""
    os.set_blocking(fd, False)
    sent = 0
    try:
        while sent < len(data):
            sent += os.write(fd, data[sent : sent + 4096])
    except BlockingIOError:
        pass
    return data[:sent]


def supervisor_with_pipe(tmp_path):
    sup = Supervisor(Options(argv=["true"]))
    sup.writer = RunWriter(tmp_path)
    read_end, write_end = os.pipe()
    dest = os.open(tmp_path / "copied", os.O_WRONLY | os.O_CREAT, 0o600)
    sup.sources[read_end] = _Source(read_end, Sink(dest), "o")
    return sup, write_end, dest


def test_output_left_in_the_pipe_is_copied_even_when_the_clock_has_run_out(tmp_path, monkeypatch):
    sup, write_end, dest = supervisor_with_pipe(tmp_path)
    lines = b"".join(b"line %05d\n" % i for i in range(20000))
    written = fill(write_end, lines)
    os.close(write_end)  # the command has died
    assert len(written) >= 4096
    # A machine so busy that every look at the clock is ten seconds after the last one.
    clock = iter(range(0, 10**6, 10))
    monkeypatch.setattr(supervisor.time, "monotonic", lambda: float(next(clock)))
    sup._drain_output()
    sup.writer.close()
    os.close(dest)
    assert (tmp_path / "copied").read_bytes() == written
    assert sup.sources == {}  # read to the end and closed
    last = written.decode().splitlines()[-2]  # the last complete line
    assert last in [line.text for line in load_record(tmp_path).output["o"][-2:]]


def test_a_process_that_keeps_the_pipe_open_does_not_hold_the_supervisor(tmp_path):
    sup, write_end, dest = supervisor_with_pipe(tmp_path)
    os.write(write_end, b"last words\n")
    # write_end stays open, as it does in a background process that the command left behind.
    sup._drain_output(grace=0.01, limit=0.5)
    sup.writer.close()
    assert (tmp_path / "copied").read_bytes() == b"last words\n"
    assert len(sup.sources) == 1  # still open, and the supervisor moved on
    for fd in (write_end, dest, *sup.sources):
        os.close(fd)


def run_in_new_group(code: str) -> tuple[int, str]:
    """spawn() a Python that runs `code` in a group of its own; return its exit code and output."""
    read_end, write_end = os.pipe()
    try:
        pid = spawn(
            [sys.executable, "-c", code], dict(os.environ), stdout=write_end, new_group=True
        )
    finally:
        os.close(write_end)
    with os.fdopen(read_end) as out:
        printed = out.read()
    _, status = os.waitpid(pid, 0)
    return os.waitstatus_to_exitcode(status), printed


def test_a_group_the_parent_made_first_does_not_stop_the_command(monkeypatch):
    # The child's setpgid(0, 0) and the parent's setpgid(pid, pid) race to make the group.
    # On macOS the call that comes second can fail with EPERM (once in 2000 spawns, four at
    # a time), and whykilled then said "cannot run ...: Operation not permitted".
    real = os.setpgid

    def second(pid: int, pgid: int) -> None:
        real(pid, pgid)
        if pid == 0:  # the child's own call: the group is there, but this call lost
            raise PermissionError(errno.EPERM, os.strerror(errno.EPERM))

    monkeypatch.setattr(os, "setpgid", second)  # the forked child has it too
    code, printed = run_in_new_group("import os; print(os.getpgrp() == os.getpid())")
    assert (code, printed) == (0, "True\n")


def test_the_command_does_not_get_the_block_of_a_signal_that_whykilled_holds_back():
    code = "import signal; print(sorted(map(int, signal.pthread_sigmask(signal.SIG_BLOCK, ()))))"
    both = {signal.SIGUSR1, signal.SIGUSR2}
    usual = signal.pthread_sigmask(signal.SIG_BLOCK, both)
    read_fd, write_fd = os.pipe()
    try:
        pid = spawn(
            [sys.executable, "-c", code], dict(os.environ), stdout=write_fd, held={signal.SIGUSR1}
        )
        still = signal.pthread_sigmask(signal.SIG_BLOCK, ())
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, usual)
        os.close(write_fd)
    with os.fdopen(read_fd) as lines:
        assert lines.read() == f"[{int(signal.SIGUSR2)}]\n"  # this one was blocked before
    assert os.waitpid(pid, 0)[1] == 0 and still >= both


def test_a_timer_goes_to_the_command():
    # exec() keeps a timer, and fork() does not pass it on.
    code = "import signal; print(signal.getitimer(signal.ITIMER_REAL)[0])"
    for timer, low, high in ((None, 0.0, 0.0), ((3600.0, 0.0), 3000.0, 3600.0)):
        out_r, out_w = os.pipe()
        more = {} if timer is None else {"timer": timer}
        pid = spawn([sys.executable, "-c", code], dict(os.environ), stdout=out_w, **more)
        os.close(out_w)
        with os.fdopen(out_r) as out:
            assert low <= float(out.read()) <= high
        assert os.waitpid(pid, 0)[1] == 0
    pid = spawn(["sleep", "60"], dict(os.environ), timer=(0.05, 0.0))
    assert os.WTERMSIG(os.waitpid(pid, 0)[1]) == signal.SIGALRM


def test_a_group_that_cannot_be_made_still_stops_the_command(monkeypatch):
    def refused(pid: int, pgid: int) -> None:
        raise PermissionError(errno.EPERM, os.strerror(errno.EPERM))

    monkeypatch.setattr(os, "setpgid", refused)
    with pytest.raises(PermissionError):
        run_in_new_group("pass")


def test_a_write_that_fails_once_loses_that_piece_and_no_more(tmp_path, monkeypatch):
    sup, write_end, dest = supervisor_with_pipe(tmp_path)
    (src,) = sup.sources.values()
    real = src.sink.write
    errors = [OSError(errno.ENOSPC, "No space left on device")]

    def write(data: memoryview) -> int:
        if errors:  # the disk is full, and then somebody makes room
            raise errors.pop()
        return real(data)

    monkeypatch.setattr(src.sink, "write", write)
    os.write(write_end, b"first\n")
    sup._copy(0)
    os.write(write_end, b"second\n")
    os.close(write_end)
    sup._drain_output()
    sup._record_losses()
    sup.writer.close()
    os.close(dest)
    assert (tmp_path / "copied").read_bytes() == b"second\n"
    rec = load_record(tmp_path)
    assert [line.text for line in rec.output["o"]] == ["first", "second"]
    assert lost_output(rec) == [
        "6 B of the command's stdout could not be written: No space left on device"
    ]


def test_a_helper_that_no_signal_ends_is_left_behind(monkeypatch):
    # Like an nvidia-smi that hangs in its driver. whykilled waited for it for ever.
    pid = spawn([sys.executable, "-c", "import time; time.sleep(60)"], dict(os.environ))
    with monkeypatch.context() as patch:
        patch.setattr(os, "kill", lambda pid, sig: None)
        started = time.monotonic()
        assert end_process(pid, signal.SIGTERM, signal.SIGKILL, patience=0.05) is False
        assert time.monotonic() - started < 10
    assert end_process(pid, signal.SIGKILL, patience=30) is True


# ------------------------------------------------------- who a signal is passed on to

COMMAND = 4321


class Answers:
    """Stands in for the witnesses: `answer` is who the signal was sent to."""

    def __init__(self, answer: str | None, renamed: bool = True) -> None:
        self.answer, self.renamed = answer, renamed

    def scope(self, sig: int) -> str | None:
        return self.answer


def passing_on(tmp_path, monkeypatch, witnesses, own_group, early=False, tty=False):
    """Let a supervisor receive SIGTERM. Return what it sent, and its two entries about it."""
    sent: list[tuple[str, int, int]] = []
    monkeypatch.setattr(os, "kill", lambda pid, sig: sent.append(("pid", pid, sig)))
    monkeypatch.setattr(os, "killpg", lambda pgid, sig: sent.append(("group", pgid, sig)))
    now = [100.0]
    monkeypatch.setattr(supervisor.time, "monotonic", lambda: now[0])
    sup = Supervisor(Options(argv=["true"]))
    sup.writer = RunWriter(tmp_path)
    sup.witnesses, sup.own_group = witnesses, own_group
    monkeypatch.setattr(sup, "_from_terminal", lambda sig: tty)
    sup.child_pid = None if early else COMMAND
    sup._on_signal(signal.SIGTERM, None)
    sup.child_pid = COMMAND
    sup._handle_signals()
    assert sent == []  # recorded, and kept until a slow sender has reached the witnesses too
    now[0] += supervisor.SETTLE
    sup._handle_signals()
    assert sup.arrived == []
    sup.writer.close()
    rec = load_record(tmp_path)
    (arrived,), (passed,) = rec.all("signal"), rec.all("passed")
    assert arrived["n"] == passed["n"] and arrived["name"] == "SIGTERM"
    return [(how, pid) for how, pid, _sig in sent], passed


@pytest.fixture
def receiver(tmp_path, monkeypatch):
    """A supervisor that takes the signals of this process, and what it has passed on."""
    ours: list[int] = []
    usual = {
        sig: signal.signal(sig, lambda signum, frame: ours.append(signum))
        for sig in (signal.SIGTERM, signal.SIGUSR1)
    }
    sup = Supervisor(Options(argv=["true"]))
    sup.writer, sup.child_pid = RunWriter(tmp_path), COMMAND
    sent: list[int] = []
    monkeypatch.setattr(sup, "_send", lambda sig, group: sent.append(sig) or True)
    sup._install_signals()
    try:
        yield sup, sent
    finally:
        sup._restore_signals()
        blocked = signal.pthread_sigmask(signal.SIG_BLOCK, ())
        for sig, handler in usual.items():
            signal.signal(sig, handler)
        sup.writer.close()
    assert not blocked and not ours  # one that still waited is not for the program around us


@pytest.fixture
def clock(monkeypatch):
    """The time as the supervisor reads it. Only the test moves it on."""
    now = [100.0]
    monkeypatch.setattr(supervisor.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(supervisor.time, "time", lambda: now[0])
    return now


def test_signals_of_one_kind_are_all_noted_while_the_loop_is_busy(receiver, clock):
    # The kernel kept one of those that came until the loop had asked the witnesses.
    sup, sent = receiver
    four = [signal.SIGTERM, signal.SIGTERM, signal.SIGUSR1, signal.SIGTERM]
    for sig in four:
        signal.raise_signal(sig)
    assert [arrival.sig for arrival in sup.arrived] == four and not sup.held
    clock[0] += supervisor.SETTLE
    sup._handle_signals()
    assert sent == four and not sup.arrived and not sup.held


def follow(sup, monkeypatch, count):
    """The next `count` signals each come while the one before is noted."""
    note, left = sup._note_signal, iter(range(count))

    def and_the_next_one_is_there(sig: int) -> None:
        note(sig)
        if next(left, None) is not None:
            signal.raise_signal(sig)

    monkeypatch.setattr(sup, "_note_signal", and_the_next_one_is_there)


def test_a_signal_that_comes_during_the_handler_waits_until_the_loop_fetches_it(
    receiver, clock, monkeypatch
):
    sup, sent = receiver
    follow(sup, monkeypatch, 1)
    signal.raise_signal(signal.SIGTERM)
    assert len(sup.arrived) == 1 and sup.held == {signal.SIGTERM}
    signal.raise_signal(signal.SIGUSR1)
    three = [signal.SIGTERM, signal.SIGUSR1, signal.SIGTERM]
    sup._handle_signals()
    assert [arrival.sig for arrival in sup.arrived] == three and not sup.held
    signal.raise_signal(signal.SIGTERM)
    clock[0] += supervisor.SETTLE
    sup._handle_signals()
    assert sent == [*three, signal.SIGTERM] and not sup.arrived and not sup.held


@pytest.mark.parametrize("apart, wait", [(0.1, 0.01), (0.008, 0.004), (0.003, 0.0), (0.0, 0.0)])
def test_late_signals_of_one_kind_keep_a_distance(receiver, clock, apart, wait):
    # In one go, the command would get them as one signal.
    sup, sent = receiver
    for sig in (signal.SIGUSR1, signal.SIGUSR1, signal.SIGUSR1, signal.SIGTERM):
        signal.raise_signal(sig)
        clock[0] += apart
    clock[0] += 1.0  # the loop was busy
    turns = []
    while sup.arrived:
        clock[0] = max(clock[0], sup.arrived[0].due)
        sup._handle_signals()
        turns.append(len(sent))
    assert turns == ([1, 2, 4] if wait else [4])
    assert sent == [*3 * [signal.SIGUSR1], signal.SIGTERM]
    assert clock[0] == pytest.approx(101.0 + 4 * apart + 2 * wait)


def test_many_signals_of_one_kind_are_all_passed_on(receiver):
    # As a program sends them that tells another one of its events in this way.
    sup, sent = receiver
    for _ in range(80):
        signal.raise_signal(signal.SIGUSR1)
        sup._handle_signals()
    while sup.arrived:
        sup._handle_signals()
    assert sent == [signal.SIGUSR1] * 80 and not sup.held


def test_only_some_signals_of_one_kind_wait_to_be_passed_on(receiver, clock, monkeypatch):
    # `while kill $pid; do :; done` sends more than whykilled can pass on.
    sup, sent = receiver
    follow(sup, monkeypatch, 10_000)
    signal.raise_signal(signal.SIGTERM)
    some = [signal.SIGTERM] * supervisor.WAITING
    for turn in range(3):
        sup._handle_signals()
        assert sent == turn * some
        assert [arrival.sig for arrival in sup.arrived] == some and sup.held == {signal.SIGTERM}
        clock[0] += supervisor.SETTLE
    sup.status = 0  # the command has ended
    sup._handle_signals()
    assert sent == 2 * some


def test_signals_that_come_while_others_are_passed_on_wait_for_the_next_turn(tmp_path, monkeypatch):
    # whykilled went on for as long as they came, and did not see that the command had ended.
    sup = Supervisor(Options(argv=["true"]))
    sup.writer, sup.child_pid = RunWriter(tmp_path), COMMAND
    sent: list[int] = []

    def kill(pid: int, sig: int) -> None:
        sent.append(pid)
        assert len(sent) <= 3, "it does not come to an end"
        sup._on_signal(signal.SIGTERM, None)

    monkeypatch.setattr(os, "kill", kill)
    clock = itertools.count(100.0)
    monkeypatch.setattr(supervisor.time, "monotonic", lambda: next(clock))
    for _ in range(3):
        sup._on_signal(signal.SIGTERM, None)
    sup._handle_signals()
    assert sent == [COMMAND] * 3 and len(sup.arrived) == 3
    sup.writer.close()


TO_COMMAND, TO_GROUP = ("pid", COMMAND), ("group", COMMAND)


@pytest.mark.parametrize(
    "scope, early, sent, to",
    [
        ("process", False, [TO_COMMAND], "command"),
        ("group", False, [TO_GROUP], "group"),
        ("all", False, [], "nobody"),
        (None, False, [TO_COMMAND], "command"),
        # Nothing that came before the command was started can have reached it.
        ("process", True, [TO_COMMAND], "command"),
        ("group", True, [TO_GROUP], "group"),
        ("all", True, [TO_GROUP], "group"),
    ],
)
def test_a_command_in_a_group_of_its_own(tmp_path, monkeypatch, scope, early, sent, to):
    result, passed = passing_on(tmp_path, monkeypatch, Answers(scope), True, early)
    assert (result, passed["to"], passed["scope"]) == (sent, to, scope)


@pytest.mark.parametrize(
    "scope, early, tty, sent, to",
    [
        ("process", False, False, [TO_COMMAND], "command"),
        ("group", False, False, [], "nobody"),
        ("group", False, True, [], "nobody"),
        ("all", False, False, [], "nobody"),
        ("group", True, True, [TO_COMMAND], "command"),
        # No witness to ask: it goes by who holds the terminal.
        (None, False, False, [TO_COMMAND], "command"),
        (None, False, True, [], "nobody"),
    ],
)
def test_a_command_in_the_group_of_whykilled(tmp_path, monkeypatch, scope, early, tty, sent, to):
    result, passed = passing_on(tmp_path, monkeypatch, Answers(scope), False, early, tty)
    assert (result, passed["to"], passed["tty"]) == (sent, to, tty and to == "nobody")


def test_a_witness_that_still_has_the_name_whykilled_proves_nothing(tmp_path, monkeypatch):
    # `pkill whykilled` may have reached the witness by its name. The command gets the signal
    # then, perhaps a second time, and never not at all.
    result, _ = passing_on(tmp_path, monkeypatch, Answers("all", renamed=False), True)
    assert result == [TO_GROUP]


class Pending:
    """Stands in for the witnesses as they are: signals of one kind that come before they are
    asked are only one, and an answer takes it away."""

    renamed = True

    def __init__(self) -> None:
        self.waiting = False

    def scope(self, sig: int) -> str:
        waiting, self.waiting = self.waiting, False
        return "group" if waiting else "process"


def test_a_burst_of_signals_to_the_group_is_answered_as_one(tmp_path, monkeypatch):
    sent: list[tuple[int, int]] = []
    monkeypatch.setattr(os, "kill", lambda pid, sig: sent.append((pid, sig)))
    now = [100.0]
    monkeypatch.setattr(supervisor.time, "monotonic", lambda: now[0])
    sup = Supervisor(Options(argv=["true"]))
    sup.writer = RunWriter(tmp_path)
    sup.witnesses, sup.own_group, sup.child_pid = Pending(), False, COMMAND
    monkeypatch.setattr(sup, "_from_terminal", lambda sig: True)

    def receive(sig: int, at: float, group: bool) -> None:
        while sup.arrived and sup.arrived[0].due <= at:
            now[0] = sup.arrived[0].due
            sup._handle_signals()
        now[0] = at
        sup.witnesses.waiting = sup.witnesses.waiting or group
        sup._on_signal(sig, None)

    for at in (100.00, 100.02, 100.04, 100.06, 100.08):  # Ctrl-C, held down
        receive(signal.SIGINT, at, group=True)
    receive(signal.SIGINT, 101.0, group=False)  # and one to whykilled alone, much later
    now[0] = 102.0
    sup._handle_signals()
    assert sent == [(COMMAND, signal.SIGINT)]
    sup.writer.close()
    passed = [(ev["n"], ev["scope"], ev["to"]) for ev in load_record(tmp_path).all("passed")]
    assert passed == [*((n, "group", "nobody") for n in range(1, 6)), (6, "process", "command")]


def test_an_answer_holds_for_all_that_came_while_the_witness_was_asked(
    receiver, clock, monkeypatch
):
    # The witness keeps one of them, and has none for the next question.
    sup, _ = receiver
    sup.witnesses, sup.own_group = Pending(), True
    groups: list[bool] = []
    monkeypatch.setattr(sup, "_send", lambda sig, group: groups.append(group) or True)
    ask = sup.witnesses.scope

    def two_more_come(sig: int) -> str:
        sup.witnesses.scope = ask
        sup.witnesses.waiting = True
        follow(sup, monkeypatch, 1)
        signal.raise_signal(sig)
        assert sup.held  # the second one came during the handler for the first
        return ask(sig)

    sup.witnesses.scope = two_more_come
    signal.raise_signal(signal.SIGTERM)
    while sup.arrived:
        clock[0] += supervisor.SETTLE
        sup._handle_signals()
    assert groups == [True] * 3


def test_without_witnesses_the_command_gets_the_signal(tmp_path, monkeypatch):
    result, passed = passing_on(tmp_path, monkeypatch, None, True)
    assert (result, passed["scope"]) == ([TO_COMMAND], None)


def anonymous_memory() -> int:
    """Bytes of memory of this process that are in use and belong to no file."""
    with open("/proc/self/smaps_rollup") as fh:
        return sum(int(line.split()[1]) << 10 for line in fh if line.startswith("Anonymous:"))


def test_a_stop_signal_gives_back_the_memory_that_was_set_aside():
    # systemd stops a unit when the kernel kills one of its processes for memory. whykilled
    # must not ask for more just then, or the kernel kills it as well: before this, that was
    # the end of 1 in 5 records of a job in a systemd scope.
    sup = Supervisor(Options(argv=["true"]))
    counted = os.path.exists("/proc/self/smaps_rollup")
    handler = signal.getsignal(signal.SIGURG)
    before = anonymous_memory() if counted else 0
    sup._set_aside()
    assert not sup.arrived and signal.getsignal(signal.SIGURG) == handler  # after the rehearsal
    if counted:
        assert anonymous_memory() - before >= SPARE
    assert set(sup.spare[:: mmap.PAGESIZE]) == {1}
    sup._on_signal(signal.SIGUSR1, None)  # no request to stop
    assert set(sup.spare[:: mmap.PAGESIZE]) == {1}
    sup._on_signal(signal.SIGTERM, None)
    if counted:
        assert anonymous_memory() - before < SPARE / 2
        assert set(sup.spare[:: mmap.PAGESIZE]) == {0}
    sup._on_signal(signal.SIGTERM, None)  # and a second one finds nothing to give back
    assert [arrival.sig for arrival in sup.arrived] == [signal.SIGUSR1, *2 * [signal.SIGTERM]]


def test_samples_that_take_much_time_come_less_often():
    sup = Supervisor(Options(argv=["true"], interval=0.5))
    assert sup._next_interval() == 0.5
    sup.last = {"cg": {"cur": 95, "max": 100}}
    assert sup._next_interval() == 0.1  # close to the limit
    sup.sampling = 0.001
    assert sup._next_interval() == 0.1
    # Hundreds of processes: 0.03 s of CPU time for one sample. That is 5% of a CPU at most.
    sup.sampling = 0.03
    assert sup._next_interval() == pytest.approx(0.6)
    # While the kernel looks for memory that it can free, a sample can take seconds of CPU time.
    sup.sampling = 1.5
    assert sup._next_interval() == 1.0


def test_the_memory_is_set_aside_without_a_rehearsal_beside_a_handler_of_c_code(monkeypatch):
    # In a program that runs whykilled in itself, beside a library written in Go for example.
    sup = Supervisor(Options(argv=["true"]))
    monkeypatch.setattr(signal, "getsignal", lambda sig: None)
    monkeypatch.setattr(signal, "signal", lambda *args: pytest.fail("the handler was replaced"))
    sup._set_aside()
    assert set(sup.spare[:: mmap.PAGESIZE]) == {1}
