"""Write to whykilled's stdout and stderr without ever waiting for whoever reads them.

A reader may stop taking output: a pager that shows its first page, a terminal behind a
broken connection, a program that waits for whykilled to end before it reads. whykilled
still has to pass signals on and sample memory then, so it must not block in a write.

The usual way is O_NONBLOCK. That flag belongs to the open file, which whykilled shares
with the process that started it and often with others, and they would get errors they do
not expect. So the flag is left alone, and one of these is used:

- a second, non-blocking way to the same pipe or terminal, opened by name. Linux has that
  for both, macOS for terminals.
- MSG_DONTWAIT, for sockets on Linux. macOS waits in send() all the same.
- no more bytes at a time than there is room for when select() says that the pipe or the
  socket is writable: PIPE_BUF for a pipe, and the low-water mark for a socket.
"""

from __future__ import annotations

import errno
import math
import os
import select
import socket
import stat
import sys
from collections.abc import Iterable

NOBODY = (errno.EPIPE, errno.ECONNRESET, errno.ENOTCONN, errno.ESHUTDOWN, errno.ENXIO)
MAC_PIPE = 65536  # bytes a pipe holds on macOS once it has grown
LINUX = sys.platform.startswith("linux")


def wait_ready(
    reads: Iterable[int], writes: Iterable[int], timeout: float | None
) -> tuple[list[int], list[int]]:
    """Wait until one of these descriptors can be read or written, as select() does.

    select() takes no descriptor above 1023, and a program that has more files open than
    that can leave such numbers to whykilled. poll() takes them all, but on macOS it does
    not work with terminals. There a process may have 256 files open by default.
    """
    if not LINUX:
        return select.select(list(reads), list(writes), [], timeout)[:2]
    poll = select.poll()
    wanted = dict.fromkeys(writes, select.POLLOUT)
    for fd in reads:
        wanted[fd] = wanted.get(fd, 0) | select.POLLIN
    for fd, events in wanted.items():
        poll.register(fd, events)
    found = poll.poll(None if timeout is None else math.ceil(max(0.0, timeout) * 1000))
    # An error or a hangup counts as ready: the read or the write then says what it is.
    trouble = select.POLLERR | select.POLLHUP | select.POLLNVAL
    return (
        [fd for fd, got in found if wanted[fd] & select.POLLIN and got & (select.POLLIN | trouble)],
        [
            fd
            for fd, got in found
            if wanted[fd] & select.POLLOUT and got & (select.POLLOUT | trouble)
        ],
    )


def is_pipe(fd: int) -> bool:
    """Is this a pipe or a socket, which some shells use as pipes?"""
    try:
        mode = os.fstat(fd).st_mode
    except OSError:
        return False
    return stat.S_ISFIFO(mode) or stat.S_ISSOCK(mode)


def _open_again(fd: int, tty: bool) -> int | None:
    """A non-blocking descriptor for the same pipe or terminal, if there is a way to it."""
    again = None
    try:
        if sys.platform.startswith("linux"):
            name = f"/proc/self/fd/{fd}"
        elif tty:
            name = os.ttyname(fd)
        else:
            return None
        again = os.open(name, os.O_WRONLY | os.O_NONBLOCK | os.O_NOCTTY)
        first, second = os.fstat(fd), os.fstat(again)
        if (first.st_rdev if tty else first.st_ino) == (second.st_rdev if tty else second.st_ino):
            return again
    except OSError:
        pass  # not allowed, as after `su`, or there is no /proc
    if again is not None:
        os.close(again)
    return None


def _piece(data: memoryview, size: int = select.PIPE_BUF) -> memoryview:
    """What goes out with one write: whole lines, and no more than `size` bytes. Those of a
    pipe are never mixed then with what another process writes to the same one."""
    if len(data) <= size:
        return data
    end = bytes(data[:size]).rfind(b"\n") + 1
    return data[: end or size]


class Sink:
    def __init__(self, fd: int) -> None:
        self.fd = fd  # what is written to, and what select() has to watch
        self.kind = "file"
        self.last = False  # the command has ended and this is the rest of its output
        self._sock: socket.socket | None = None
        self._size = select.PIPE_BUF  # bytes that fit when select() says there is room
        self._opened = False
        if os.isatty(fd):
            self.kind = "tty"
        elif is_pipe(fd):
            self.kind = "pipe"
            if stat.S_ISSOCK(os.fstat(fd).st_mode):
                self.kind = "socket"
                self._sock = socket.socket(fileno=os.dup(fd))
                self.fd = self._sock.fileno()
                self._size = max(1, self._sock.getsockopt(socket.SOL_SOCKET, socket.SO_SNDLOWAT))
                return
        if self.kind != "file":
            again = _open_again(fd, self.kind == "tty")
            if again is not None:
                self.fd, self._opened = again, True

    def _room(self, count: int) -> bool:
        try:
            if wait_ready((), (self.fd,), 0)[1]:
                return True
        except ValueError:
            return True  # a descriptor that select() cannot handle: write and wait
        # On macOS a pipe takes 16 KiB at first and grows to 64 KiB when that is needed, but
        # select() goes by the smaller size. A program that reads only after whykilled has
        # ended would wait for ever if that were the last word about the rest of the output.
        return (
            self.last
            and sys.platform == "darwin"
            and self.kind == "pipe"
            and os.fstat(self.fd).st_size + count <= MAC_PIPE
        )

    def write(self, data: memoryview) -> int:
        """Write the beginning of `data`. Return how many bytes went out, 0 when there is no
        room now. Raises OSError as os.write() does."""
        try:
            if self._sock is not None and LINUX:
                return self._sock.send(data, socket.MSG_DONTWAIT)
            if self.kind == "file":
                return os.write(self.fd, data)
            if self.kind != "tty" or not self._opened:
                data = _piece(data, self._size)
            if not self._opened and not self._room(len(data)):
                return 0
            return os.write(self.fd, data)
        except BlockingIOError:
            return 0

    def abandoned(self, exc: OSError) -> bool:
        """Does this error of a write mean that nobody will read the stream any more?"""
        return exc.errno in NOBODY or (self.kind == "tty" and exc.errno == errno.EIO)

    def close(self) -> None:
        """Give back what this opened. The descriptor it was made for stays open."""
        if self._sock is not None:
            self._sock.close()
        elif self._opened:
            try:
                os.close(self.fd)
            except OSError:
                pass
