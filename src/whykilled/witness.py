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
"""

from __future__ import annotations

import os
import signal
import socket
import sys
import time
from collections.abc import Iterable

from .process import end_process

ANSWER = 2.0  # seconds to wait for an answer: the witness may have been swapped out
PR_SET_NAME = 15


def _rename(title: bytes) -> bool:
    """Show `title` as the command line of this process. False if that did not work.

    `pkill -f whykilled` then reaches whykilled and no witness, as it should: it is not a
    signal to whykilled's process group. `ps` shows what the process is for.
    """
    try:
        import ctypes

        libc = ctypes.CDLL(None)
        if sys.platform == "darwin":
            libc._NSGetArgc.restype = ctypes.POINTER(ctypes.c_int)
            libc._NSGetArgv.restype = ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))
            words = libc._NSGetArgv().contents[: libc._NSGetArgc().contents.value]
            start = end = words[0]
            for word in words:
                if word != end:
                    return False  # the arguments are not one block of memory
                end += len(ctypes.string_at(word)) + 1
        else:
            with open("/proc/self/stat", "rb") as fh:
                fields = fh.read().rpartition(b")")[2].split()
            start, end = int(fields[45]), int(fields[46])  # arg_start, arg_end
        size = end - start
        if start <= 0 or size <= 1:
            return False
        ctypes.memmove(start, title[: size - 1].ljust(size, b"\0"), size)
        if sys.platform == "darwin":
            return True
        libc.prctl(PR_SET_NAME, b"signal-witness", 0, 0, 0)
        with open("/proc/self/cmdline", "rb") as fh:
            return fh.read().startswith(title[: size - 1])
    except Exception:  # whatever this system does not have: whykilled then knows less
        return False


def _stand_by(sock: socket.socket, signals: Iterable[int], apart: bool, title: bytes) -> None:
    """The life of a witness: answer, for a signal number, whether that signal has come."""
    if apart:
        os.setpgid(0, 0)
    for sig in signals:
        signal.signal(sig, signal.SIG_DFL)  # an ignored signal is thrown away, not kept
    null = os.open(os.devnull, os.O_RDWR)
    for fd in (0, 1, 2):
        os.dup2(null, fd)
    sock.sendall(bytes([_rename(title)]))
    while True:
        asked = sock.recv(1)
        if not asked:
            return  # whykilled has gone
        came = asked[0] in signal.sigpending()
        if came:
            signal.sigwait({asked[0]})  # takes it, so that the next one can be told from it
        sock.sendall(bytes([came]))


class Witness:
    def __init__(self, signals: Iterable[int], apart: bool) -> None:
        """Start a witness, with `apart` in a process group of its own. May raise OSError."""
        self.pid: int | None = None
        self.renamed: bool | None = None  # it says so before its first answer
        self.sock, theirs = socket.socketpair()
        title = f"(signal witness of {os.getpid()})".encode()
        mask = signal.pthread_sigmask(signal.SIG_BLOCK, signal.valid_signals())
        try:
            pid = os.fork()
            if pid == 0:
                try:
                    self.sock.close()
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

    def saw(self, sig: int, deadline: float) -> bool | None:
        """Has `sig` come since this was last asked? None when there is no answer."""
        if self.pid is None:
            return None
        try:
            self.sock.sendall(bytes([sig]))
            if self.renamed is None:
                self.renamed = self._read(deadline)
            return self._read(deadline)
        except OSError:  # a timeout is one too: a late answer would be taken for the next
            self.close()
            return None

    def close(self) -> None:
        self.sock.close()
        if self.pid is not None:
            end_process(self.pid, signal.SIGKILL)
            self.pid = None


class Witnesses:
    """The witness in whykilled's process group and, with `apart`, the one outside it."""

    def __init__(self, signals: Iterable[int], apart: bool) -> None:
        wanted = tuple(signals)
        self.near = Witness(wanted, apart=False)
        self.far: Witness | None = None
        if apart:
            try:
                self.far = Witness(wanted, apart=True)
            except OSError:
                self.near.close()
                raise

    def scope(self, sig: int) -> str | None:
        """Who `sig`, which whykilled has received, was sent to: "process" for whykilled
        alone, "group", "all", or None when there is no witness to tell."""
        deadline = time.monotonic() + ANSWER
        near = self.near.saw(sig, deadline)
        far = self.far.saw(sig, deadline) if self.far is not None else False
        if far:
            return "all"
        return None if near is None else "group" if near else "process"

    @property
    def renamed(self) -> bool:
        """Can a signal sent to everything called whykilled not have reached a witness?"""
        return all(w.renamed for w in (self.near, self.far) if w is not None)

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
