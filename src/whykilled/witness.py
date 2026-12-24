"""Find out who a signal was sent to: whykilled alone, its process group, or every process.

`docker stop`, Kubernetes and `kill PID` signal one process. A shell's `kill %1`,
`timeout` and a terminal that goes away signal a process group. systemd signals every
process of a service, one after the other, and some job runners do that with every process
below the one they started. The command's own child processes get the signal in the last
two cases and not in the first, and a job can depend on it: one that saves its state when
SIGTERM arrives may need its worker processes for that. So whykilled has to pass a signal
on to whoever would have got it without whykilled, but the kernel does not tell a process
how a signal was addressed.

whykilled therefore starts witnesses, idle copies of itself that block every signal. A
signal sent to a witness stays pending there until whykilled asks for it. One witness is
in whykilled's own process group. When the command has a process group of its own, a second
one is alone in a third group, where only a sender that goes from process to process
reaches it.

A witness has a title of its own. `pkill -f whykilled` then reaches whykilled and no
witness, as it should: it is not a signal to whykilled's process group.

On macOS the witnesses have a second task. When whykilled is killed, they kill the command,
which the kernel does on Linux.
"""

from __future__ import annotations

import contextlib
import os
import signal
import socket
import struct
import time
from collections.abc import Iterable

from .probes import process_start
from .process import end_process, retitle

ANSWER = 2.0  # seconds to wait for an answer: the witness may have been swapped out
GUARD = 0  # asks a witness to guard a process; any other number is a signal
GUARDED = struct.Struct("=iq")  # its pid, and when it started: a later one can get that pid


def _stand_by(sock: socket.socket, signals: Iterable[int], apart: bool, title: str) -> None:
    """The life of a witness: answer, for a signal number, whether that signal has come."""

    def answer(what: bool) -> None:
        # whykilled may have gone by now. The witness still reads what it was told last.
        with contextlib.suppress(OSError):
            sock.sendall(bytes([what]))

    if apart:
        os.setpgid(0, 0)
    for sig in signals:
        signal.signal(sig, signal.SIG_DFL)  # an ignored signal is thrown away, not kept
    null = os.open(os.devnull, os.O_RDWR)
    for fd in (0, 1, 2):
        os.dup2(null, fd)
    answer(retitle([title], name="signal-witness"))
    guarded = None
    with contextlib.suppress(OSError):  # the end of whykilled can show as an error
        while asked := sock.recv(1):
            if asked[0] == GUARD:
                guarded = GUARDED.unpack(sock.recv(GUARDED.size, socket.MSG_WAITALL))
                continue
            came = asked[0] in signal.sigpending()
            if came:
                signal.sigwait({asked[0]})  # takes it: the next one can be told from it
            answer(came)
    if guarded is not None and process_start(guarded[0]) == guarded[1]:
        os.kill(guarded[0], signal.SIGKILL)


class Witness:
    def __init__(self, signals: Iterable[int], apart: bool, earlier: Witness | None = None) -> None:
        """Start a witness, with `apart` in a process group of its own. May raise OSError."""
        self.pid: int | None = None
        self.silent = False  # it gave no answer in time
        self.renamed: bool | None = None  # it says so before its first answer
        self.sock, theirs = socket.socketpair()
        title = f"(signal witness of {os.getpid()})"
        mask = signal.pthread_sigmask(signal.SIG_BLOCK, signal.valid_signals())
        try:
            pid = os.fork()
            if pid == 0:
                try:
                    self.sock.close()
                    if earlier is not None:
                        earlier.sock.close()  # else that one would not see whykilled go
                    _stand_by(theirs, signals, apart, title)
                finally:
                    os._exit(0)
        except OSError:
            self.sock.close()
            raise
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, mask)
            theirs.close()
        self.pid = pid

    def _read(self, deadline: float) -> bool:
        self.sock.settimeout(max(0.001, deadline - time.monotonic()))
        answer = self.sock.recv(1)
        if not answer:
            raise ConnectionError("the witness has gone")
        return answer != b"\0"

    def ask(self, sig: int) -> None:
        """Ask whether `sig` has come since this was last asked."""
        if self.pid is not None and not self.silent:
            with contextlib.suppress(OSError):  # answer() finds that the witness has gone
                self.sock.sendall(bytes([sig]))

    def answer(self, deadline: float) -> bool | None:
        """The answer to ask(), or None when there is none."""
        if self.pid is None or self.silent:
            return None
        try:
            if self.renamed is None:
                self.renamed = self._read(deadline)
            return self._read(deadline)
        except TimeoutError:
            # A late answer would be taken for the next one, so it is not asked again. It
            # stays there, because it may guard the command.
            self.silent = True
            return None
        except OSError:
            self.close()
            return None

    def guard(self, pid: int, started: int) -> None:
        """Have this process killed with SIGKILL if whykilled ends without close()."""
        with contextlib.suppress(OSError):
            self.sock.sendall(bytes([GUARD]) + GUARDED.pack(pid, started))

    def close(self) -> None:
        if self.pid is not None:  # before its socket, or it would take that for our end
            end_process(self.pid, signal.SIGKILL)
            self.pid = None
        self.sock.close()


class Witnesses:
    """The witness in whykilled's process group and, with `apart`, the one outside it."""

    def __init__(self, signals: Iterable[int], apart: bool) -> None:
        wanted = tuple(signals)
        self.near = Witness(wanted, apart=False)
        self.far: Witness | None = None
        if apart:
            try:
                self.far = Witness(wanted, apart=True, earlier=self.near)
            except OSError:
                self.near.close()
                raise

    def scope(self, sig: int) -> str | None:
        """Who `sig`, which whykilled has received, was sent to: "process" for whykilled
        alone, "group", "all", or None when there is no witness to tell."""
        deadline = time.monotonic() + ANSWER
        self.near.ask(sig)
        if self.far is not None:  # before the first one answers: each has to wait for its turn
            self.far.ask(sig)
        near = self.near.answer(deadline)
        far = self.far.answer(deadline) if self.far is not None else False
        if far:
            return "all"
        return None if near is None else "group" if near else "process"

    @property
    def renamed(self) -> bool:
        """Can a signal sent to everything called whykilled not have reached a witness? One
        that was killed before it could tell does not count."""
        return all(w.renamed is not False for w in (self.near, self.far) if w is not None)

    def guard(self, pid: int) -> None:
        """Both do it: a SIGKILL to whykilled's process group takes the near one along."""
        started = process_start(pid)
        if started is None:
            return  # it has ended already
        for witness in (self.near, self.far):
            if witness is not None:
                witness.guard(pid, started)

    def collected(self, pid: int) -> None:
        """The caller has collected this child process, which may have been a witness."""
        for witness in (self.near, self.far):
            if witness is not None and witness.pid == pid:
                witness.pid = None
                witness.sock.close()

    def close(self) -> None:
        self.near.close()
        if self.far is not None:
            self.far.close()
