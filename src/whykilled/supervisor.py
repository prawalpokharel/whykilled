"""Run a command and keep the record that explains its death.

The supervisor is a single-threaded loop around select(). It starts the command,
copies its output through while keeping the last part, samples memory, records
every signal it receives and forwards, and reads the kernel's counters once more
right after the command has died.

Process groups and signals. The command runs in a process group of its own. A signal
sent to whykilled, or to whykilled's group, reaches whykilled alone, and whykilled
passes it on to the command's group once. When whykilled holds the foreground of its
terminal it hands the terminal to the command's group, so Ctrl-C, Ctrl-\\ and reading
from the terminal reach the command directly, as they would without whykilled, and a
Ctrl-Z that stops the command stops whykilled too, so the shell gets the terminal back.

One case keeps the command in whykilled's own group: a whykilled that has a terminal
but was not started as a job of its own, as when a script or a program waits for it.
Ctrl-C then reaches the script as well, as it would without whykilled; whykilled does
not pass on what the terminal sent, but a signal sent to that whole group from
elsewhere reaches the command twice: directly, and through whykilled.

On Linux the command is killed when whykilled is (PR_SET_PDEATHSIG), so it does not run
on without a record. macOS has no such setting, and there the command runs on.
"""

from __future__ import annotations

import errno
import fcntl
import os
import platform
import re
import select
import shutil
import signal
import socket
import sys
import termios
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import __version__
from .probes import Probe, nvidia_smi_command, parse_nvidia_line
from .record import (
    FORMAT_VERSION,
    RunWriter,
    base_dir,
    clean_text,
    fallback_dir,
    new_run_dir,
    pid_alive,
    private_dir,
    prune_runs,
)

HOOK_DIR = str(Path(__file__).resolve().parent / "_hook")
HOOK_NAME = "whykilled-hook"  # the hook's copy in each run directory, and on PYTHONPATH
FORWARDED = ("SIGTERM", "SIGINT", "SIGHUP", "SIGQUIT", "SIGUSR1", "SIGUSR2")
JOB_CONTROL_STOPS = (signal.SIGTSTP, signal.SIGTTIN, signal.SIGTTOU)
KEEP_DEAD_PROCESSES = 32  # stack files of exited Python processes kept per run
PR_SET_PDEATHSIG = 1
REPORT_LINES = 5  # output lines in the report printed at the end of a run
TERMINAL_CHECK = 0.5  # seconds between looks at the terminal's size and foreground group


def _prctl():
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


def signal_name(sig: int) -> str:
    try:
        return signal.Signals(sig).name
    except ValueError:
        return f"signal {sig}"


@dataclass
class Options:
    argv: list[str]
    dir: str | None = None
    interval: float = 0.5
    stack_interval: float = 0.1
    capture: bool = True
    line_buffer: bool = True
    faulthandler: bool = True
    gpu: bool = True
    cgroup_dir: str | None = None
    quiet: bool = False
    keep: int = 20


@dataclass
class _Source:
    """One output stream of the command that the supervisor copies through."""

    fd: int
    dest: int | None
    tag: str  # "o" stdout, "e" stderr, "t" both on one terminal or file


@dataclass
class _Gpu:
    pid: int | None = None
    fd: int = -1
    buf: bytes = b""
    rows: dict[int, list] = field(default_factory=dict)
    error: str | None = None  # the first line nvidia-smi wrote that is not a reading
    stopping: bool = False  # whykilled is stopping it
    reported: bool = False  # a "gpu" event already says why there are no readings


def _default_signals() -> None:
    for name in ("SIGPIPE", "SIGXFZ", "SIGXFSZ"):
        if hasattr(signal, name):  # Python ignores these; a new program should not
            signal.signal(getattr(signal, name), signal.SIG_DFL)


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
) -> int:
    """fork and exec `argv`. Return the pid, or raise OSError if it cannot be started.

    `new_group` puts the program in a process group of its own, and `foreground`, a
    terminal descriptor, makes that group the terminal's foreground. `die_with_parent`
    has the kernel send the program SIGKILL when this process dies (Linux only).
    """
    err_r, err_w = os.pipe()
    prctl = _prctl() if die_with_parent else None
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
                if prctl is not None:
                    prctl(PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0)
                    if os.getppid() != parent:  # the parent died before that took effect
                        os._exit(128 + signal.SIGKILL)
                for sig in reset:
                    signal.signal(sig, signal.SIG_DFL)
                _default_signals()
                if stdin_null:
                    os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
                if stdout is not None:
                    os.dup2(stdout, 1)
                if stderr is not None:
                    os.dup2(stderr, 2)
                signal.pthread_sigmask(signal.SIG_SETMASK, mask)
                os.execvpe(argv[0], argv, env)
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


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        try:
            view = view[os.write(fd, view) :]
        except BlockingIOError:
            select.select([], [fd], [], 1.0)


def _winsize(fd: int) -> bytes | None:
    try:
        return fcntl.ioctl(fd, termios.TIOCGWINSZ, b"\0" * 8)
    except OSError:
        return None


def _set_winsize(fd: int, size: bytes | None) -> None:
    if size is None:
        return
    try:
        fcntl.ioctl(fd, termios.TIOCSWINSZ, size)
    except OSError:
        pass


def install_hook(run_dir: Path) -> str | None:
    """Copy the hook into the run directory. Return the directory for PYTHONPATH.

    The copy keeps the time stamp of the source, so the bytecode compiled when whykilled
    was installed stays valid for it, and is copied along: the job does not compile the
    hook again on every run. Bytecode that an interpreter of another version writes next
    to the copy belongs to the record and goes when the run is pruned.
    """
    source = os.path.join(HOOK_DIR, "sitecustomize.py")
    if not os.path.isfile(source):
        return None
    target = run_dir / HOOK_NAME
    target.mkdir(mode=0o700)
    shutil.copy2(source, target / "sitecustomize.py")
    try:
        compiled = sorted(Path(HOOK_DIR, "__pycache__").glob("sitecustomize.*.pyc"))
        if compiled:
            (target / "__pycache__").mkdir(mode=0o700)
            for pyc in compiled:
                shutil.copy2(pyc, target / "__pycache__" / pyc.name)
    except OSError:
        pass  # the job compiles the hook itself
    return str(target)


def _is_hook_entry(entry: str) -> bool:
    return entry == HOOK_DIR or os.path.basename(os.path.normpath(entry)) == HOOK_NAME


def child_env(
    opts: Options, run_dir: Path, line_buffer: bool, hook_dir: str | None
) -> dict[str, str]:
    """The command's environment: ours, plus what makes Python processes load the hook."""
    env = dict(os.environ)
    if opts.stack_interval <= 0 and not opts.faulthandler and not line_buffer:
        return env
    if hook_dir is None:
        return env
    existing = env.get("PYTHONPATH")
    # Drop the hook of a whykilled that runs this one, so the job records here only.
    parts = [p for p in existing.split(os.pathsep) if not _is_hook_entry(p)] if existing else []
    env["PYTHONPATH"] = os.pathsep.join([hook_dir, *parts])
    env["WHYKILLED_RUN_DIR"] = str(run_dir)
    env["WHYKILLED_STACK_INTERVAL"] = repr(max(0.0, float(opts.stack_interval)))
    env["WHYKILLED_FAULTHANDLER"] = "1" if opts.faulthandler else "0"
    env["WHYKILLED_LINEBUF"] = "1" if line_buffer else "0"
    return env


class Supervisor:
    def __init__(self, opts: Options) -> None:
        self.opts = opts
        self.run_dir: Path | None = None
        self.writer: RunWriter | None = None
        self.hook_dir: str | None = None
        self.probe: Probe | None = None
        self.child_pid: int | None = None
        self.status: int | None = None
        self.exit_t: float | None = None
        self.sources: dict[int, _Source] = {}
        self.pty: tuple[int, int] | None = None  # (master, the real terminal)
        self.pty_slave: int | None = None  # kept open until the job's output has been copied
        self.winsize: bytes | None = None  # the terminal size last given to the pty
        self.ctty: int | None = None  # whykilled's controlling terminal, opened as /dev/tty
        self.own_group = True  # the command runs in a process group of its own
        self.handover = False  # and gets the terminal whenever whykilled holds it
        self.gpu_tool: str | None = None
        self.started: float | None = None
        self.gpu = _Gpu()
        self.handled: list[int] = []
        self.previous: dict[int, object] = {}
        self.wake_r = self.wake_w = -1
        self.old_wakeup = -1
        self.noted: set[str] = set()
        self.kmsg_lines = 0
        self.last: dict = {}

    # ------------------------------------------------------------------------- setup

    def _note(self, text: str) -> None:
        if text not in self.noted and self.writer is not None:
            self.noted.add(text)
            self.writer.event("note", text=text)

    def _setup_capture(self) -> tuple[int | None, int | None, list[int], dict[str, str]]:
        modes = {"stdout": "inherit", "stderr": "inherit"}
        if not self.opts.capture:
            return None, None, [], modes
        child: dict[int, int | None] = {1: None, 2: None}
        close_after: list[int] = []
        out_tty, err_tty = os.isatty(1), os.isatty(2)
        if out_tty or err_tty:
            real = 1 if out_tty else 2
            try:
                master, slave = os.openpty()
                # Pass bytes through untouched; the real terminal does the newline handling.
                attrs = termios.tcgetattr(real)
                attrs[1] &= ~termios.OPOST
                termios.tcsetattr(slave, termios.TCSANOW, attrs)
                self.winsize = _winsize(real)
                _set_winsize(slave, self.winsize)
            except (OSError, termios.error) as exc:
                self._note(f"no pseudo-terminal ({exc}); the command sees a pipe")
            else:
                tag = "t" if out_tty and err_tty else ("o" if out_tty else "e")
                self.sources[master] = _Source(master, real, tag)
                self.pty = (master, real)
                # Keep a descriptor of the slave side here. When the last one closes, macOS
                # waits about 0.6 s for a reader and then throws away what is still queued,
                # so a supervisor that is slow to read would lose the job's last lines.
                self.pty_slave = slave
                if out_tty:
                    child[1], modes["stdout"] = slave, "pty"
                if err_tty:
                    child[2], modes["stderr"] = slave, "pty"
        same_file = False
        if child[1] is None and child[2] is None:
            try:
                same_file = os.path.sameopenfile(1, 2)
            except OSError:
                same_file = False
        if same_file:
            # Both go to one file or pipe: one pipe keeps their lines in the order written.
            read_end, write_end = os.pipe()
            self.sources[read_end] = _Source(read_end, 1, "t")
            close_after.append(write_end)
            child[1] = child[2] = write_end
            modes["stdout"] = modes["stderr"] = "pipe"
        for fd, tag, name in ((1, "o", "stdout"), (2, "e", "stderr")):
            if child[fd] is None:
                read_end, write_end = os.pipe()
                self.sources[read_end] = _Source(read_end, fd, tag)
                close_after.append(write_end)
                child[fd], modes[name] = write_end, "pipe"
        return child[1], child[2], close_after, modes

    def _install_signals(self) -> None:
        for name in FORWARDED:
            sig = getattr(signal, name)
            if signal.getsignal(sig) == signal.SIG_IGN:
                continue  # ignored when we were started (nohup, a background job): keep it so
            self.previous[sig] = signal.signal(sig, self._on_signal)
            self.handled.append(sig)
        self.previous[signal.SIGCHLD] = signal.signal(signal.SIGCHLD, self._on_wake)
        self.handled.append(signal.SIGCHLD)
        if self.pty is not None:
            self.previous[signal.SIGWINCH] = signal.signal(signal.SIGWINCH, self._on_winch)
            self.handled.append(signal.SIGWINCH)
        if self.handover:
            # Write to the terminal and hand it back and forth while in the background,
            # without being stopped for it. SIGCONT: the shell may have given it back.
            for sig, handler in ((signal.SIGTTOU, signal.SIG_IGN), (signal.SIGCONT, self._on_wake)):
                if signal.getsignal(sig) != signal.SIG_IGN:
                    self.previous[sig] = signal.signal(sig, handler)
                    self.handled.append(sig)
        self.wake_r, self.wake_w = os.pipe()
        os.set_blocking(self.wake_r, False)
        os.set_blocking(self.wake_w, False)
        self.old_wakeup = signal.set_wakeup_fd(self.wake_w, warn_on_full_buffer=False)

    def _restore_signals(self) -> None:
        try:
            signal.set_wakeup_fd(self.old_wakeup)
        except (ValueError, OSError):
            pass
        for sig, handler in self.previous.items():
            try:
                signal.signal(sig, handler)  # type: ignore[arg-type]
            except (ValueError, OSError, TypeError):
                pass
        for fd in (self.wake_r, self.wake_w):
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
        self.wake_r = self.wake_w = -1

    # ----------------------------------------------------------------------- signals

    def _on_wake(self, signum: int, frame: object) -> None:
        """SIGCHLD: nothing to do here, the wakeup descriptor ends the select() call."""

    def _on_winch(self, signum: int, frame: object) -> None:
        self._check_winsize()

    def _check_winsize(self) -> None:
        """Give the command's pseudo-terminal the real terminal's size when it changed.

        When the command holds the terminal, the terminal's SIGWINCH goes to it and not to
        whykilled, so the loop also looks every TERMINAL_CHECK seconds.
        """
        if self.pty is None:
            return
        size = _winsize(self.pty[1])
        if size is None or size == self.winsize:
            return
        self.winsize = size
        _set_winsize(self.pty[0], size)
        if self.child_pid is not None and self.status is None:
            self._send(signal.SIGWINCH)  # after the change, so the command reads the new size

    def _send(self, signum: int) -> bool:
        """Send a signal to the command: to its process group when it has one of its own."""
        pid = self.child_pid
        if pid is None:
            return False
        try:
            if self.own_group:
                try:
                    os.killpg(pid, signum)
                    return True
                except ProcessLookupError:
                    pass  # it moved to another group: reach the command at least
            os.kill(pid, signum)
            return True
        except OSError:
            return False

    def _from_terminal(self, signum: int) -> bool:
        """With the command in our group: did the terminal send this to both of us?"""
        if self.own_group or self.ctty is None:
            return False
        try:
            foreground = os.tcgetpgrp(self.ctty)
        except OSError:
            return signum == signal.SIGHUP  # the terminal went away and hung up the group
        if foreground != os.getpgrp():
            return False
        return signum in (signal.SIGINT, signal.SIGQUIT)

    def _on_signal(self, signum: int, frame: object) -> None:
        now = time.time()
        forwarded = False
        via_tty = False
        running = self.child_pid is not None and self.status is None
        if running:
            via_tty = self._from_terminal(signum)
            if not via_tty:
                forwarded = self._send(signum)
        if self.writer is not None:
            self.writer.event(
                "signal",
                t=now,
                sig=int(signum),
                name=signal_name(signum),
                forwarded=forwarded,
                tty=via_tty,
                running=running,
            )

    # ---------------------------------------------------------------------- terminal

    def _open_terminal(self) -> None:
        """Find whykilled's controlling terminal and decide which process group the command
        gets (see the module docstring)."""
        try:
            self.ctty = os.open("/dev/tty", os.O_RDWR | os.O_NOCTTY)
        except OSError:
            self.ctty = None
        leader = os.getpgrp() == os.getpid()  # a shell started whykilled as a job
        self.own_group = leader or self.ctty is None
        self.handover = self.own_group and self.ctty is not None

    def _foreground(self) -> int | None:
        if self.ctty is None:
            return None
        try:
            return os.tcgetpgrp(self.ctty)
        except OSError:
            return None

    def _give_terminal(self, pgrp: int) -> None:
        if self.ctty is None:
            return
        old = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTTOU})
        try:
            os.tcsetpgrp(self.ctty, pgrp)
        except OSError:
            pass
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, old)

    def _sync_terminal(self, cont: bool = False) -> None:
        """Pass the terminal on to the command whenever the shell has given it to whykilled."""
        if not self.handover or self.child_pid is None or self.status is not None:
            return
        if self._foreground() == os.getpgrp():
            self._give_terminal(self.child_pid)
            cont = True  # as a shell does with `fg`: a job may have stopped for input
        if cont:
            try:
                os.killpg(self.child_pid, signal.SIGCONT)
            except OSError:
                pass

    def _job_stopped(self, sig: int) -> None:
        """The command stopped. After a terminal stop (Ctrl-Z, or reading the terminal from
        the background), stop whykilled as well, so the shell sees its job stop."""
        assert self.writer is not None
        self.writer.event("stop", sig=sig, name=signal_name(sig))
        if not self.handover or sig not in JOB_CONTROL_STOPS:
            return  # a SIGSTOP: whoever sent it will continue the command
        if self._foreground() == self.child_pid:
            self._give_terminal(os.getpgrp())
        ignored = sig == signal.SIGTTOU and signal.getsignal(sig) == signal.SIG_IGN
        if ignored:
            signal.signal(sig, signal.SIG_DFL)
        try:
            os.kill(0, sig)  # our group, as the terminal would have done
        except OSError:
            pass
        finally:
            if ignored:
                signal.signal(sig, signal.SIG_IGN)
        # Running again: continued by the shell, or at once when the stop was not allowed.
        self.writer.event("cont")
        self._sync_terminal(cont=True)

    def _reclaim_terminal(self) -> None:
        """Take the terminal back from the command's group once the command has ended."""
        if self.handover and self.child_pid is not None and self._foreground() == self.child_pid:
            self._give_terminal(os.getpgrp())

    # --------------------------------------------------------------------------- GPU

    def _start_gpu(self) -> str | None:
        if not self.opts.gpu:
            return None
        command = nvidia_smi_command(max(1.0, self.opts.interval))
        if command is None:
            return None
        read_end, write_end = os.pipe()
        try:
            # Its error messages come through the same pipe, so a failure can be reported.
            self.gpu.pid = spawn(
                command,
                dict(os.environ),
                stdout=write_end,
                stderr=write_end,
                stdin_null=True,
                new_group=True,
                die_with_parent=True,
            )
        except OSError as exc:
            os.close(read_end)
            self._gpu_failed(f"nvidia-smi could not be started: {exc.strerror or exc}")
            return command[0]
        finally:
            os.close(write_end)
        self.gpu.fd = read_end
        return command[0]

    def _gpu_failed(self, text: str) -> None:
        if not self.gpu.reported and self.writer is not None:
            self.gpu.reported = True
            self.writer.event("gpu", error=text)

    def _gpu_line(self, raw: bytes) -> None:
        text = raw.decode("ascii", "replace").strip()
        row = parse_nvidia_line(text)
        if row is not None:
            self.gpu.rows[row[0]] = row
        elif text and self.gpu.error is None:
            self.gpu.error = clean_text(text)[:300]

    def _pump_gpu(self) -> None:
        try:
            data = os.read(self.gpu.fd, 65536)
        except OSError:
            data = b""
        if not data:
            if self.gpu.buf:
                self._gpu_line(self.gpu.buf)
                self.gpu.buf = b""
            os.close(self.gpu.fd)
            self.gpu.fd = -1
            return
        *lines, self.gpu.buf = (self.gpu.buf + data).split(b"\n")
        for raw in lines:
            self._gpu_line(raw)

    def _gpu_ended(self, status: int) -> None:
        """nvidia-smi exited by itself: record why GPU memory is not observed from then on."""
        self.gpu.pid = None
        if self.gpu.stopping:
            return
        while self.gpu.fd >= 0:  # what it printed last; its end of the pipe is closed now
            self._pump_gpu()
        if os.WIFEXITED(status):
            how = f"exited with code {os.WEXITSTATUS(status)}"
        else:
            how = f"was killed by {signal_name(os.WTERMSIG(status))}"
        error = f": {self.gpu.error}" if self.gpu.error else ""
        self._gpu_failed(f"nvidia-smi {how}{error}")

    def _gpu_at_end(self, ran_for: float) -> None:
        """nvidia-smi kept running but never gave a reading."""
        if self.gpu_tool is None or self.gpu.rows or self.gpu.reported:
            return
        if self.gpu.error:
            self._gpu_failed(f"nvidia-smi gave no readings: {self.gpu.error}")
        elif ran_for > 10.0:
            self._gpu_failed("nvidia-smi gave no readings")

    def _stop_gpu(self) -> None:
        self.gpu.stopping = True
        if self.gpu.fd >= 0:
            os.close(self.gpu.fd)
            self.gpu.fd = -1
        if self.gpu.pid is not None:
            try:
                os.kill(self.gpu.pid, signal.SIGTERM)
                os.waitpid(self.gpu.pid, 0)
            except OSError:
                pass
            self.gpu.pid = None

    # -------------------------------------------------------------------------- loop

    def _close_source(self, src: _Source) -> None:
        self.sources.pop(src.fd, None)
        try:
            os.close(src.fd)
        except OSError:
            pass

    def _pump(self, src: _Source) -> int:
        """Copy one read of output through and into the record. Returns the bytes read."""
        try:
            data = os.read(src.fd, 65536)
        except OSError:
            data = b""  # EIO: nothing holds the other side of the pseudo-terminal any more
        if not data:
            self._close_source(src)
            return 0
        now = time.time()
        if src.dest is not None:
            try:
                _write_all(src.dest, data)
            except OSError:
                # Nobody reads our output any more. Stop reading as well, so the command
                # gets the same broken pipe it would have got without the supervisor.
                self._close_source(src)
                return 0
        assert self.writer is not None
        self.writer.out(src.tag, data, now)
        return len(data)

    def _wait_io(self, timeout: float) -> None:
        fds = [self.wake_r, *self.sources]
        if self.gpu.fd >= 0:
            fds.append(self.gpu.fd)
        try:
            ready, _, _ = select.select(fds, [], [], max(0.0, timeout))
        except (OSError, ValueError):
            time.sleep(min(timeout, 0.05))
            return
        for fd in ready:
            if fd == self.wake_r:
                try:
                    os.read(fd, 4096)
                except OSError:
                    pass
            elif fd == self.gpu.fd:
                self._pump_gpu()
            elif fd in self.sources:
                self._pump(self.sources[fd])

    def _reap(self) -> None:
        while True:
            try:
                pid, status = os.waitpid(-1, os.WNOHANG | os.WUNTRACED)
            except OSError:
                return
            if pid == 0:
                return
            if os.WIFSTOPPED(status):
                if pid == self.child_pid and self.status is None:
                    self._job_stopped(os.WSTOPSIG(status))
                continue
            if pid == self.child_pid and self.status is None:
                self.status = status
                self.exit_t = time.time()
            elif pid == self.gpu.pid:
                self._gpu_ended(status)

    def _kernel_log(self) -> None:
        assert self.probe is not None and self.writer is not None
        log = self.probe.kernel_log
        if log is None or not log.readable:
            return
        for line in log.read_new():
            if self.kmsg_lines < 40:
                self.kmsg_lines += 1
                self.writer.event("kmsg", line=line)

    def _sample(self) -> None:
        assert self.probe is not None and self.writer is not None and self.child_pid is not None
        sample: dict = {"t": round(time.time(), 3)}
        try:
            sample.update(self.probe.sample(self.child_pid))
        except Exception as exc:  # a reader bug must not stop the job
            self._note(f"sampling failed: {exc!r}")
        if self.gpu.rows:
            sample["gpu"] = [self.gpu.rows[i] for i in sorted(self.gpu.rows)]
        self.writer.sample(sample)
        self.last = sample
        self._kernel_log()

    def _next_interval(self) -> float:
        """Sample faster while memory is close to a limit, when the end may be near."""
        interval = self.opts.interval
        cg = self.last.get("cg") or {}
        host = self.last.get("host") or {}
        near = False
        if cg.get("max") and cg.get("cur") is not None:
            near = cg["cur"] >= 0.9 * cg["max"]
        if not near and host.get("total") and host.get("avail") is not None:
            near = host["avail"] <= 0.1 * host["total"]
        return min(interval, max(0.05, interval / 5)) if near else interval

    def _gc(self) -> None:
        """Drop stack files of Python processes that exited long ago, keeping the newest."""
        assert self.run_dir is not None
        groups: dict[int, list[str]] = {}
        try:
            names = os.listdir(self.run_dir)
        except OSError:
            return
        for name in names:
            match = re.fullmatch(r"(?:py|fault)-(\d+)\.\w+", name)
            if match:
                groups.setdefault(int(match.group(1)), []).append(name)
        now = time.time()
        dead = []
        for pid, files in groups.items():
            if pid == self.child_pid or pid_alive(pid):
                continue
            try:
                newest = max(os.path.getmtime(self.run_dir / f) for f in files)
            except OSError:
                continue
            if now - newest > 10:
                dead.append((newest, pid, files))
        dead.sort(reverse=True)
        for _mtime, _pid, files in dead[KEEP_DEAD_PROCESSES:]:
            for name in files:
                try:
                    os.unlink(self.run_dir / name)
                except OSError:
                    pass

    def _loop(self) -> None:
        next_sample = time.monotonic()
        next_gc = next_sample + 15.0
        errors = 0
        watch_terminal = self.pty is not None or self.handover
        while self.status is None:
            try:
                timeout = min(next_sample, next_gc) - time.monotonic()
                if watch_terminal:
                    timeout = min(timeout, TERMINAL_CHECK)
                self._wait_io(timeout)
                self._reap()
                if self.status is not None:
                    break
                if watch_terminal:
                    self._sync_terminal()
                    self._check_winsize()
                now = time.monotonic()
                if now >= next_sample:
                    self._sample()
                    next_sample = now + self._next_interval()
                if now >= next_gc:
                    self._gc()
                    next_gc = now + 15.0
            except Exception as exc:
                errors += 1
                self._note(f"supervisor loop error: {exc!r}")
                if errors > 20:  # keep the job alive and wait for it without sampling
                    next_sample = next_gc = float("inf")
                time.sleep(0.01)

    def _drain_output(self, grace: float = 0.05, limit: float = 1.0) -> None:
        """Copy the output that is still on its way after the command has died."""
        # What the command wrote is already in the pipes. Read until they are empty, with no
        # clock involved, so that a starved machine cannot cut the last lines off. A pipe
        # holds at most 1 MiB, which bounds this when another process keeps writing.
        left = {fd: 1 << 20 for fd in self.sources}
        while True:
            try:
                ready, _, _ = select.select([fd for fd in self.sources if left[fd] > 0], [], [], 0)
            except (OSError, ValueError):
                return
            if not ready:
                break
            for fd in ready:
                if fd in self.sources:
                    left[fd] -= self._pump(self.sources[fd])
        # Then wait a moment for other processes of the job that are writing their last
        # lines. Whatever still holds a pipe open after that is not the command.
        deadline = time.monotonic() + limit
        while self.sources and time.monotonic() < deadline:
            try:
                ready, _, _ = select.select(list(self.sources), [], [], grace)
            except (OSError, ValueError):
                break
            if not ready:
                break
            for fd in ready:
                if fd in self.sources:
                    self._pump(self.sources[fd])

    def _finish(self) -> int:
        assert self.status is not None and self.writer is not None and self.probe is not None
        status = self.status
        sig = os.WTERMSIG(status) if os.WIFSIGNALED(status) else None
        code = os.WEXITSTATUS(status) if os.WIFEXITED(status) else None
        fields: dict = {"pid": self.child_pid, "signal": sig, "code": code}
        if sig is not None:
            fields["core"] = bool(os.WCOREDUMP(status))
            try:
                fields["name"] = signal.Signals(sig).name
            except ValueError:
                fields["name"] = f"signal {sig}"
        self.writer.event("exit", t=self.exit_t, **fields)
        # Read what the kernel counted about this death before anything else happens.
        try:
            final = self.probe.environment()
            final["static"] = self.probe.static()
        except Exception as exc:
            final = {}
            self._note(f"reading after the death failed: {exc!r}")
        self.writer.event("final", **final)
        self._kernel_log()
        self._drain_output()
        if self.exit_t is not None and self.started is not None:
            self._gpu_at_end(self.exit_t - self.started)
        self.writer.event("end")
        return code if code is not None else 128 + (sig or 0)

    def _hand_off_output(self) -> None:
        """Leave a process behind that copies what the job's background processes still write.

        Once the command has ended, whykilled reports and exits. A process that the command
        started in the background may hold its end of the output pipe and write later.
        Without whykilled it would have written straight to the terminal or file. So a
        forked copy of whykilled keeps reading the pipes, passes the output on and adds it
        to the record, until every writer has closed its end.
        """
        if not self.sources:
            return
        try:
            pid = os.fork()
        except OSError:
            return
        if pid:
            for src in list(self.sources.values()):
                self._close_source(src)  # the copy reads them from now on
            return
        try:
            self._drainer()
        finally:
            os._exit(0)

    def _drainer(self) -> None:
        for sig in self.handled:
            signal.signal(sig, signal.SIG_DFL)
        signal.set_wakeup_fd(-1)
        for fd in (self.wake_r, self.wake_w, self.pty_slave, self.ctty, self.gpu.fd):
            if fd is not None and fd >= 0:
                try:
                    os.close(fd)  # the pty slave above all: the reads end when it closes
                except OSError:
                    pass
        while self.sources:
            try:
                ready, _, _ = select.select(list(self.sources), [], [])
            except InterruptedError:
                continue
            except (OSError, ValueError):
                return
            for fd in ready:
                if fd in self.sources:
                    self._pump(self.sources[fd])
        if self.writer is not None:
            self.writer.close()

    # --------------------------------------------------------------------------- run

    def _make_run(self, base: Path) -> None:
        prune_runs(base, max(1, self.opts.keep) - 1)
        run_dir = new_run_dir(base)
        writer = None
        try:
            writer = RunWriter(run_dir)
            # A first meta.json at once: it marks the directory as whykilled's own.
            first = {"format": FORMAT_VERSION, "whykilled": __version__, "id": run_dir.name}
            writer.write_meta({**first, "argv": list(self.opts.argv)}, strict=True)
            hook_dir = install_hook(run_dir)
        except OSError:
            if writer is not None:
                writer.close()
            shutil.rmtree(run_dir, ignore_errors=True)
            raise
        self.run_dir, self.writer, self.hook_dir = run_dir, writer, hook_dir

    def _open_record(self) -> bool:
        """Create the run directory: in the usual place, else in the temporary directory."""
        base = base_dir(self.opts.dir)
        try:
            self._make_run(base)
            return True
        except OSError as exc:
            first = exc.strerror or str(exc)
        fallback = fallback_dir()
        try:
            private_dir(fallback)
            self._make_run(fallback)
        except OSError as exc:
            print(
                f"whykilled: cannot write a record under {base} ({first}) or under {fallback} "
                f"({exc.strerror or exc}). Running the command without a record.",
                file=sys.stderr,
            )
            return False
        print(
            f"whykilled: cannot write a record under {base} ({first}). "
            f"Writing it under {fallback}.",
            file=sys.stderr,
        )
        return True

    def _exec_without_record(self) -> int:
        """Run the command in place of whykilled, with nothing recorded."""
        argv = self.opts.argv
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.flush()
            except (OSError, ValueError):
                pass
        _default_signals()
        try:
            os.execvp(argv[0], argv)
        except OSError as exc:
            print(f"whykilled: cannot run {argv[0]!r}: {exc.strerror or exc}", file=sys.stderr)
            return 127 if exc.errno == errno.ENOENT else 126
        return 126  # not reached: exec does not return

    def run(self) -> int:
        opts = self.opts
        if not self._open_record():
            return self._exec_without_record()
        assert self.run_dir is not None and self.writer is not None
        started = self.started = time.time()
        self.probe = Probe(cgroup_dir=opts.cgroup_dir)
        for note in self.probe.notes:
            self._note(note)
        self._open_terminal()
        out_fd, err_fd, close_after, modes = self._setup_capture()
        line_buffer = opts.line_buffer and modes["stdout"] == "pipe"
        env = child_env(opts, self.run_dir, line_buffer, self.hook_dir)
        stacks = "WHYKILLED_RUN_DIR" in env and opts.stack_interval > 0
        gpu_tool = self.gpu_tool = self._start_gpu()
        log = self.probe.kernel_log
        meta = {
            "format": FORMAT_VERSION,
            "whykilled": __version__,
            "id": self.run_dir.name,
            "argv": list(opts.argv),
            "cwd": os.getcwd(),
            "started": round(started, 3),
            "host": socket.gethostname(),
            "platform": sys.platform,
            "kernel": platform.release(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "supervisor_pid": os.getpid(),
            "pid1": os.getpid() == 1,
            "interval": opts.interval,
            "stack_interval": opts.stack_interval if stacks else 0,
            "capture": modes,
            "line_buffer": line_buffer,
            "faulthandler": bool(opts.faulthandler and "WHYKILLED_RUN_DIR" in env),
            "mem_kind": self.probe.mem_kind,
            "cgroup": self.probe.cgroup.describe() if self.probe.cgroup else None,
            "kernel_log": None if log is None else ("readable" if log.readable else log.error),
            "gpu_tool": gpu_tool,
            "no_gpu": not opts.gpu,
            "job_group": "own" if self.own_group else "shared",
            "pdeathsig": _prctl() is not None,
        }
        self.writer.write_meta(meta)
        try:
            baseline = self.probe.environment()
            baseline["static"] = self.probe.static()
        except Exception as exc:
            baseline = {}
            self._note(f"baseline reading failed: {exc!r}")
        self.writer.event("baseline", **baseline)
        self._install_signals()
        try:
            try:
                ours = self.handover and self._foreground() == os.getpgrp()
                self.child_pid = spawn(
                    opts.argv,
                    env,
                    stdout=out_fd,
                    stderr=err_fd,
                    reset=tuple(self.handled),
                    new_group=self.own_group,
                    foreground=self.ctty if ours else None,
                    die_with_parent=True,
                )
            except OSError as exc:
                reason = exc.strerror or str(exc)
                print(f"whykilled: cannot run {opts.argv[0]!r}: {reason}", file=sys.stderr)
                self.writer.close()
                shutil.rmtree(self.run_dir, ignore_errors=True)
                return 127 if exc.errno == errno.ENOENT else 126
            finally:
                for fd in close_after:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
            self.writer.event("spawn", pid=self.child_pid)
            self._loop()
            self._reclaim_terminal()
            code = self._finish()
            self._hand_off_output()
        finally:
            self._reclaim_terminal()
            self._stop_gpu()
            self._restore_signals()
            for src in list(self.sources.values()):
                self._close_source(src)
            for fd in (self.pty_slave, self.ctty):
                if fd is not None:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
            self.pty_slave = self.ctty = None
            self.probe.close()
        self.writer.close()
        if not opts.quiet:
            self._report()
        return code

    def _report(self) -> None:
        from .classify import classify
        from .record import load_record
        from .report import one_line, render

        assert self.run_dir is not None
        try:
            record = load_record(self.run_dir)
            diagnosis = classify(record)
            if diagnosis.cause == "ok":
                return
            if diagnosis.cause == "exit-code":
                text = one_line(record, diagnosis)
            else:
                text = render(record, diagnosis, footer=True, lines=REPORT_LINES)
            sys.stderr.write("\n" + text.rstrip("\n") + "\n")
            sys.stderr.flush()
        except Exception as exc:  # the job's exit code matters more than our report
            try:
                print(f"whykilled: could not write the report: {exc!r}", file=sys.stderr)
            except Exception:
                pass  # stderr is gone too, as after a hangup
