"""Start the command and whykilled's helper processes, and end the helpers again.

Also: change what `ps`, `pgrep` and `pkill` see as the command line of a process.
"""

from __future__ import annotations

import contextlib
import errno
import os
import resource
import shutil
import signal
import sys
import time
from collections.abc import Collection, Mapping, Sequence

PR_SET_PDEATHSIG = 1


def prctl():
    """Linux prctl(), or None. Used to kill the command when whykilled is killed."""
    if not sys.platform.startswith("linux"):
        return None
    try:
        import ctypes

        func = ctypes.CDLL(None, use_errno=True).prctl
    except (ImportError, OSError, AttributeError):
        return None
    func.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
    func.restype = ctypes.c_int
    return func


def _fit(words: Sequence[str], room: int) -> bytes:
    """The words as the kernel keeps a command line, in `room` bytes. The last one is left
    out when it does not fit."""
    parts = [os.fsencode(word) for word in words]
    if len(parts) > 1 and len(b"\0".join(parts)) >= room:
        parts.pop()
    return b"\0".join(parts)[: room - 1].ljust(room, b"\0")


def _retitle_linux(words: Sequence[str], name: str) -> bool:
    with open("/proc/self/cmdline", "rb") as fh:
        block = fh.read()
    with open("/proc/self/stat", "rb") as fh:
        start = int(fh.read().rpartition(b")")[2].split()[45])  # arg_start
    new = _fit(words, len(block))
    # A write to a wrong address is an error here, and not a crash.
    memory = os.open("/proc/self/mem", os.O_RDWR)
    try:
        if not block or os.pread(memory, len(block), start) != block:
            return False
        os.pwrite(memory, new, start)
    finally:
        os.close(memory)
    with contextlib.suppress(OSError), open("/proc/self/comm", "w") as fh:
        fh.write(name)
    with open("/proc/self/cmdline", "rb") as fh:
        return fh.read().rstrip(b"\0") == new.rstrip(b"\0")


def _fit_mac(words: Sequence[str], count: int, room: int) -> bytes | None:
    """The words as `count` arguments in `room` bytes, or None when there is no room at all.

    macOS keeps the number of arguments that a process was started with. `pgrep -f` and
    `pkill -f` read until they have found that many that are not empty, and that would take
    them on into the environment. So the arguments that are left over become a space each.

    When there is little room, the last word is left out, and then the text is cut. What the
    process shows now has the command in it, so a signal to the command would reach it too.
    """
    for given in (words, words[:-1]):
        parts = [os.fsencode(word) or b" " for word in given]
        if not parts:
            break
        if len(parts) > count:
            parts[count - 1 :] = [b" ".join(parts[count - 1 :])]
        parts += [b" "] * (count - len(parts))
        block = b"".join(part + b"\0" for part in parts)
        if len(block) <= room:
            return block.ljust(room, b"\0")
    left = room - 2 * (count - 1) - 1
    if left < 1:
        return None
    return os.fsencode(" ".join(words))[:left].ljust(left) + b"\0" + b" \0" * (count - 1)


def _retitle_mac(words: Sequence[str]) -> bool:
    import ctypes

    libc = ctypes.CDLL(None)
    libc._NSGetArgc.restype = ctypes.POINTER(ctypes.c_int)
    libc._NSGetArgv.restype = ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))
    count = libc._NSGetArgc().contents.value
    block, start, end = b"", 0, 0
    for word in libc._NSGetArgv().contents[:count]:
        if start and word != end:
            return False  # the arguments are not one block of memory
        start = start or word
        block += ctypes.string_at(word) + b"\0"
        end = start + len(block)
    new = _fit_mac(words, count, len(block)) if block else None
    if new is None:
        return False
    ctypes.memmove(start, new, len(block))
    return True


def _started_with_mac() -> bytes:
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    name = (ctypes.c_int * 3)(1, 49, os.getpid())  # CTL_KERN, KERN_PROCARGS2
    size = ctypes.c_size_t(os.sysconf("SC_ARG_MAX"))
    room = ctypes.create_string_buffer(size.value)
    if libc.sysctl(name, 3, room, ctypes.byref(size), None, ctypes.c_size_t(0)):
        raise OSError(ctypes.get_errno(), "sysctl")
    # The number of arguments, the program's path, NULs, the arguments, the environment.
    count = int.from_bytes(room.raw[:4], sys.byteorder)
    rest = room.raw[4 : size.value].partition(b"\0")[2].lstrip(b"\0")
    return rest.split(b"\0", count)[-1].partition(b"\0\0")[0]


def started_with(name: str) -> str | None:
    """The value of an environment variable when this process was started, or None when it
    was not set then. Raise OSError when this system does not tell."""
    if sys.platform.startswith("linux"):
        with open("/proc/self/environ", "rb") as fh:
            block = fh.read()
    elif sys.platform == "darwin":
        block = _started_with_mac()
    else:
        raise OSError(errno.ENOTSUP, os.strerror(errno.ENOTSUP))
    prefix = os.fsencode(name) + b"="
    for item in block.split(b"\0"):
        if item.startswith(prefix):
            return os.fsdecode(item[len(prefix) :])
    return None


def retitle(words: Sequence[str], name: str = "whykilled") -> bool:
    """Make these words the command line that other programs see for this process. Linux
    also gets `name` as the process name. False if it did not work.

    `pkill -f` goes by the command line and reaches every process that has the pattern in it.
    """
    try:
        if sys.platform.startswith("linux"):
            return _retitle_linux(words, name)
        return sys.platform == "darwin" and _retitle_mac(words)
    except Exception:  # whatever this system does not have: the command line stays
        return False


def signal_name(sig: int) -> str:
    try:
        return signal.Signals(sig).name
    except ValueError:
        return f"signal {sig}"


def default_signals() -> None:
    for name in ("SIGPIPE", "SIGXFZ", "SIGXFSZ"):
        if hasattr(signal, name):  # Python ignores these; a new program should not
            signal.signal(getattr(signal, name), signal.SIG_DFL)


def execute(argv: list[str], env: Mapping[str, str]) -> None:
    """Replace this process with the command. Raise OSError when that is not possible.

    As with execvp(), and so with `env` or `nohup`, /bin/sh runs a script that does not
    start with a `#!` line.
    """
    try:
        os.execvpe(argv[0], argv, env)
    except OSError as exc:
        if exc.errno != errno.ENOEXEC:
            raise
        path: str | None = argv[0]
        if not os.path.dirname(argv[0]):
            path = shutil.which(argv[0], path=env.get("PATH", os.defpath))
        if path is None:
            raise
        with open(path, "rb") as script:
            if b"\0" in script.read(256):
                raise exc from None  # not a script: a program for another kind of machine
        os.execve("/bin/sh", ["/bin/sh", path, *argv[1:]], env)


def spawn(
    argv: list[str],
    env: dict[str, str],
    stdout: int | None = None,
    stderr: int | None = None,
    stdin_null: bool = False,
    reset: tuple[int, ...] = (),
    new_group: bool = False,
    foreground: int | None = None,
    die_with_parent: bool = False,
    timer: tuple[float, float] = (0.0, 0.0),
    cpu_limit: tuple[int, int] | None = None,
    held: Collection[int] = (),
) -> int:
    """fork and exec `argv`. Return the pid, or raise OSError if it cannot be started.

    `new_group` puts the program in a process group of its own, and `foreground`, a
    terminal descriptor, makes that group the terminal's foreground. `die_with_parent`
    has the kernel send the program SIGKILL when this process dies (Linux only). `timer` is
    for signal.setitimer(): fork() does not pass a timer on, and exec() does. `cpu_limit` is the
    RLIMIT_CPU that the program gets, and `held` are signals that it gets unblocked: this
    process has changed both for itself alone.
    """
    err_r, err_w = os.pipe()
    set_option = prctl() if die_with_parent else None
    parent = os.getpid()
    mask = signal.pthread_sigmask(signal.SIG_BLOCK, signal.valid_signals())
    try:
        pid = os.fork()
        if pid == 0:
            try:
                if new_group:
                    try:
                        os.setpgid(0, 0)
                    except OSError:
                        # The parent makes the group too, as shells do. On macOS the call
                        # that comes second can fail with EPERM after the other made it.
                        if os.getpgrp() != os.getpid():
                            os.setpgid(0, 0)
                    if foreground is not None:  # in both processes, as shells do
                        try:
                            os.tcsetpgrp(foreground, os.getpid())
                        except OSError:
                            pass
                if set_option is not None:
                    set_option(PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0)
                    if os.getppid() != parent:  # the parent died before that took effect
                        os._exit(128 + signal.SIGKILL)
                for sig in reset:
                    signal.signal(sig, signal.SIG_DFL)
                default_signals()
                if stdin_null:
                    os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
                if stdout is not None:
                    os.dup2(stdout, 1)
                if stderr is not None:
                    os.dup2(stderr, 2)
                if timer[0]:
                    signal.setitimer(signal.ITIMER_REAL, *timer)
                if cpu_limit is not None:
                    resource.setrlimit(resource.RLIMIT_CPU, cpu_limit)
                signal.pthread_sigmask(signal.SIG_SETMASK, mask.difference(held))
                execute(argv, env)
            except BaseException as exc:
                number = exc.errno if isinstance(exc, OSError) and exc.errno else errno.ENOEXEC
                try:
                    os.write(err_w, str(number).encode())
                except OSError:
                    pass
            finally:
                os._exit(127)
        if new_group:
            try:
                os.setpgid(pid, pid)  # also here, so that the group exists before the exec
            except OSError:
                pass  # the child already ran exec, or died
            if foreground is not None:
                try:
                    os.tcsetpgrp(foreground, pid)
                except OSError:
                    pass
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, mask)
    os.close(err_w)
    data = b""
    try:
        while True:
            chunk = os.read(err_r, 64)
            if not chunk:
                break
            data += chunk
    finally:
        os.close(err_r)
    if data:
        try:
            os.waitpid(pid, 0)
        except OSError:
            pass
        number = int(data)
        raise OSError(number, os.strerror(number), argv[0])
    return pid


def end_process(pid: int, *signals: int, patience: float = 1.0) -> bool:
    """Send a child process these signals, one after the other, until it has ended.

    Each gets `patience` seconds to work. False when the child is still there after the
    last: a process that hangs in a device driver does not end before the driver returns,
    whatever it is sent, and whykilled does not wait for that.
    """
    for sig in signals:
        try:
            os.kill(pid, sig)
        except OSError:
            pass
        deadline = time.monotonic() + patience
        pause = 0.0005
        while True:
            try:
                if os.waitpid(pid, os.WNOHANG)[0] == pid:
                    return True
            except ChildProcessError:
                return True  # already collected
            if time.monotonic() >= deadline:
                break
            time.sleep(pause)
            pause = min(2 * pause, 0.05)
    return False
