"""Parts of the supervisor that a whole run cannot pin down."""

from __future__ import annotations

import errno
import os
import sys

import pytest

from whykilled import supervisor
from whykilled.record import RunWriter, load_record
from whykilled.supervisor import Options, Supervisor, _Source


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
    sup.sources[read_end] = _Source(read_end, dest, "o")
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
        pid = supervisor.spawn(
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


def test_a_group_that_cannot_be_made_still_stops_the_command(monkeypatch):
    def refused(pid: int, pgid: int) -> None:
        raise PermissionError(errno.EPERM, os.strerror(errno.EPERM))

    monkeypatch.setattr(os, "setpgid", refused)
    with pytest.raises(PermissionError):
        run_in_new_group("pass")
