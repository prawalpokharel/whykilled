"""Run a command and keep the record that explains its death.

The supervisor is a single-threaded loop around select(). It starts the command,
copies its output through while keeping the last part, samples memory, records
every signal it receives and passes on, and reads the kernel's counters once more
right after the command has died. Nothing in the loop waits for another process: a
reader that takes no output, or an nvidia-smi that hangs, stops neither the samples
nor a signal.

Process groups and signals. The command leads a process group of its own when it would do
so without whykilled, which is when whykilled leads one: a shell makes a group for every
job of an interactive session, and a container starts its first process that way. A signal
that only whykilled got then goes to the command alone, and one that whykilled's whole
group got goes to the command's whole group, so every process of the job gets what it
would have got without whykilled. witness.py says how the two are told apart. When
whykilled holds the foreground of its terminal it hands the terminal to the command's
group, so Ctrl-C, Ctrl-\\ and reading from the terminal reach the command directly, and a
Ctrl-Z that stops the command stops whykilled too, so the shell gets the terminal back.

Otherwise the command stays in whykilled's own group, as when a script or a program waits
for whykilled. It may then make a session of its own, which the leader of a group cannot.
`whykilled run -- job | less` at a terminal is treated the same, because the other programs
of the pipeline are in whykilled's group and may need the terminal. So is a job that its shell
has left behind in the background: to read the terminal is an error there. A signal to the
group, such as Ctrl-C, reaches the command directly, as it would without whykilled, and
whykilled passes on only what was sent to whykilled alone.

When whykilled is killed, the command is killed as well, so it does not run on without a
record. The kernel does that on Linux (PR_SET_PDEATHSIG), and a witness on macOS.
"""

from __future__ import annotations

import _signal
import contextlib
import errno
import fcntl
import mmap
import os
import platform
import re
import resource
import shutil
import signal
import sys
import termios
import time
from collections.abc import Collection
from dataclasses import dataclass, field
from pathlib import Path

from . import __version__
from .probes import (
    KEPT,
    Probe,
    absolute_path,
    exit_readings,
    libc_version,
    nvidia_smi_command,
    parse_nvidia_line,
    pid_space,
    process_start,
)
from .process import (
    default_signals,
    end_process,
    execute,
    prctl,
    retitle,
    signal_name,
    spawn,
    started_with,
)
from .record import (
    FORMAT_VERSION,
    HOOK_NAME,
    READ_MOST,
    RunWriter,
    base_dir,
    clean_text,
    closed_to_others,
    fallback_dir,
    new_run_dir,
    open_regular,
    pid_alive,
    private_dir,
    prune_runs,
    remove_hook,
    shortened,
)
from .sink import Sink, is_pipe, wait_ready
from .witness import Witnesses

HOOK_DIR = str(Path(__file__).resolve().parent / "_hook")
# What whykilled passes on: the signals that people, timers, batch systems and container
# runtimes send to a job.
FORWARDED = (
    *("SIGTERM", "SIGINT", "SIGHUP", "SIGQUIT", "SIGUSR1", "SIGUSR2"),
    *("SIGALRM", "SIGXCPU"),  # `alarm` in the program that ran whykilled, a limit on CPU time
)
STOP_REQUESTS = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGQUIT)
SCOPES = (None, "process", "group", "all")  # whom a signal was sent to, from few to many
JOB_CONTROL_STOPS = (signal.SIGTSTP, signal.SIGTTIN, signal.SIGTTOU)
KEEP_DEAD_PROCESSES = 32  # stack files of exited Python processes kept per run
REPORT_LINES = 5  # output lines in the report printed at the end of a run
TERMINAL_CHECK = 0.5  # seconds between looks at the terminal's size and foreground group
SETTLE = 0.05  # seconds in which a sender that goes from process to process is done
# How many signals of one kind can wait to be passed on, which gives 2000 in a second. The kernel
# keeps one more, and drops the others that `while kill $pid; do :; done` sends.
WAITING = 100
APART = 0.01  # seconds at most that late signals keep between them
STALL = 2.0  # seconds a reader may take nothing before a stopped job stops waiting for it
PIPE_MAX = 1 << 20  # bytes: the most that a pipe holds
OUTPUT_LOST = 125  # exit code when all went well but for output that could not be written
# More than whykilled ever has open beside stdin, stdout, stderr and the files of a Probe.
FILES = 22
# Bytes of memory that are given back when a stop signal comes, before anything else. systemd
# sends one to all processes of a unit when the kernel has killed one of them for memory. The
# memory of that process is not free yet, and when whykilled asks for some at that moment, the
# kernel may kill it as well.
SPARE = 1 << 20
REHEARSAL = signal.SIGURG  # what nobody sends to whykilled, and does nothing by default
GIVE_BACK = (*STOP_REQUESTS, REHEARSAL)
# The most that whykilled takes of one CPU to look at the job. A sample of hundreds of
# processes takes some hundredths of a second, so the next one then comes later, but after
# twice the usual time at the latest: a sample also takes long while memory runs short, and
# then the next one matters most.
SAMPLING_SHARE = 0.05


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
    title: list[str] = field(default_factory=list)  # for `ps`, without the command
    leaving: bool = False  # the process ends right after the run


@dataclass
class _Source:
    """One output stream of the command that the supervisor copies through."""

    fd: int
    sink: Sink
    tag: str  # "o" stdout, "e" stderr, "t" both on one terminal or file
    waiting: memoryview | None = None  # read, and not yet taken by the reader
    copied: int = 0  # bytes read so far
    ended: bool = False  # nothing more will come
    retry: float = 0.0  # no attempt to write before this time (monotonic)


@dataclass
class _Arrival:
    """A signal that whykilled received."""

    sig: int
    t: float  # wall clock
    due: float  # when to pass it on (monotonic)
    early: bool  # it came before the command was started, so the command cannot have it
    number: int = 0  # ties its entries in the record together, and is 0 before the first one
    scope: str | None = None  # whom it was sent to, as far as that is known (see witness.py)
    told: bool = False  # nothing more about that can come from the witnesses


@dataclass
class _Gpu:
    pid: int | None = None
    fd: int = -1
    buf: bytes = b""
    rows: dict[int, list] = field(default_factory=dict)
    error: str | None = None  # the first line nvidia-smi wrote that is not a reading
    stopping: bool = False  # whykilled is stopping it
    reported: bool = False  # a "gpu" event already says why there are no readings


NOT_IN_PLACE = (
    "\nwhykilled: the folder of the record was moved, replaced or deleted during the run\n"
)


def _warn(text: str) -> None:
    """Print a message to stderr, if whykilled has one."""
    if sys.stderr is not None:
        print(f"whykilled: {text}", file=sys.stderr)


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


def install_hook(run_dir: Path, folder: int) -> str | None:
    """Copy the hook into the run directory, which is open as `folder`. Return the directory for
    PYTHONPATH, or None if there is none that it could hold.

    The copy keeps the time stamp of the source, so the bytecode compiled when whykilled
    was installed stays valid for it, and is copied along: the job does not compile the
    hook again on every run. Bytecode that an interpreter of another version writes next
    to the copy belongs to the record and goes when the run is pruned.

    Every Python process of the job runs what is in that directory. Where another user could
    put something else in the place of the copy, the job gets the hook from where whykilled is
    installed: who can write there runs code with whykilled already. On macOS it always does.
    Access control lists, and disks without owners, let others write there where owner and mode
    do not show it.
    """
    source = os.path.join(HOOK_DIR, "sitecustomize.py")
    # Python drops link/.. from a path in PYTHONPATH, which then can lead to another folder.
    target = absolute_path(run_dir) / HOOK_NAME
    if not os.path.isfile(source) or os.pathsep in str(target):
        return None
    os.mkdir(HOOK_NAME, 0o700, dir_fd=folder)
    safe = sys.platform != "darwin" and closed_to_others(target)
    if not safe or not os.path.samestat(os.stat(target.parent), os.fstat(folder)):
        return None if os.pathsep in HOOK_DIR else HOOK_DIR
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
    """Is this folder of PYTHONPATH from a whykilled, perhaps from one installed elsewhere?"""
    return os.path.normpath(entry).endswith((f"/{HOOK_NAME}", "/whykilled/_hook"))


# What Python makes of LC_CTYPE in its own environment when the locale is C (PEP 538).
COERCED = ("C.UTF-8", "C.utf8", "UTF-8")


def file_ids(fds: list[int]) -> str:
    """What tells these open files from all others, as for a process of the job that has a pipe as
    its stdout."""
    found = [os.fstat(fd) for fd in fds]
    return " ".join(f"{file.st_dev}:{file.st_ino}" for file in found)


def child_env(
    opts: Options, run_dir: Path, folder: int, pipes: str, hook_dir: str | None
) -> dict[str, str]:
    """The command's environment: the one that whykilled was started with, plus what makes
    Python processes load the hook. `folder`: the descriptor of run_dir. `pipes`: those in which
    Python is to write line by line."""
    env = dict(os.environ)
    if env.get("LC_CTYPE") in COERCED:
        with contextlib.suppress(OSError):
            first = started_with("LC_CTYPE")
            del env["LC_CTYPE"]
            if first is not None:
                env["LC_CTYPE"] = first
    if opts.stack_interval <= 0 and not opts.faulthandler and not pipes:
        return env
    if hook_dir is None:
        return env
    existing = env.get("PYTHONPATH")
    # Drop the hook of a whykilled that runs this one, so the job records here only.
    parts = [p for p in existing.split(os.pathsep) if not _is_hook_entry(p)] if existing else []
    env["PYTHONPATH"] = os.pathsep.join([hook_dir, *parts])
    env["WHYKILLED_RUN_DIR"] = str(run_dir)
    made = os.fstat(folder)
    env["WHYKILLED_RUN_FOLDER"] = f"{made.st_dev}:{made.st_ino}:{made.st_uid}"
    env["WHYKILLED_STACK_INTERVAL"] = repr(max(0.0, float(opts.stack_interval)))
    env["WHYKILLED_FAULTHANDLER"] = "1" if opts.faulthandler else "0"
    env["WHYKILLED_LINEBUF"] = pipes
    return env


def _orphaned() -> bool:
    """Has whykilled's process group nobody left in its session who could continue it? Then the
    kernel does not stop it for the terminal: Ctrl-Z does nothing, and reading it is an error."""
    try:
        parent = os.getppid()
        return parent == 0 or os.getsid(parent) != os.getsid(0)
    except OSError:
        return True


class Supervisor:
    def __init__(self, opts: Options) -> None:
        self.opts = opts
        self.run_dir: Path | None = None
        self.identity: dict = {}  # the part of meta.json that is known before anything else
        self.writer: RunWriter | None = None
        self.hook_dir: str | None = None
        self.probe: Probe | None = None
        self.child_pid: int | None = None
        self.status: int | None = None
        self.exit_t: float | None = None
        self.spent: dict = {}  # CPU time of the command, and limits that could end it
        self.closed: set[int] = set()  # standard descriptors whykilled was started without
        self.sources: dict[int, _Source] = {}
        self.moved = 0.0  # when output was last passed on (monotonic)
        self.lost: dict[str, list] = {}  # by stream: bytes that could not be written, and why
        self.pty: tuple[int, int] | None = None  # (master, the real terminal)
        self.pty_slave: int | None = None  # kept open until the job's output has been copied
        self.winsize: bytes | None = None  # the terminal size last given to the pty
        self.ctty: int | None = None  # whykilled's controlling terminal, opened as /dev/tty
        self.own_group = True  # the command runs in a process group of its own
        self.handover = False  # and gets the terminal whenever whykilled holds it
        self.pause = 0.0  # seconds that a stopped job waits to be continued, see _job_stopped()
        self.again: float | None = None  # and when that is over (monotonic)
        self.witnesses: Witnesses | None = None
        self.arrived: list[_Arrival] = []  # signals still to be recorded or passed on
        self.received = 0  # signals that are in the record
        self.held: set[int] = set()  # blocked for now, see _on_signal()
        self.unblocked: set[int] = set()  # see _install_signals()
        self.stop_asked = False
        self.spare: mmap.mmap | None = None  # see SPARE
        self.interrupted = False  # the command was ended by SIGINT, as after Ctrl-C
        self.gpu_tool: str | None = None
        self.started: float | None = None
        self.gpu = _Gpu()
        self.handled: list[int] = []
        self.previous: dict[int, object] = {}
        self.wake_r = self.wake_w = -1
        self.old_wakeup = -1
        self.noted: set[str] = set()
        self.last: dict = {}
        self.sampling = 0.0  # seconds of CPU time that the last sample took

    # ------------------------------------------------------------------------- setup

    def _note(self, text: str) -> None:
        if text not in self.noted and self.writer is not None:
            self.noted.add(text)
            self.writer.event("note", text=text)

    def _occupy_closed(self) -> None:
        """Put /dev/null where whykilled was started without stdin, stdout or stderr (`>&-`).

        The next file that whykilled opened would get the free number otherwise, and what is
        meant for stdout would end up in that file. The command still starts without them,
        because these descriptors are not passed on to it.

        A library of this process may have been first. libffi, for one, can keep a file open
        from the moment that ctypes is imported. Such a file closes when a program is
        started, which nothing that was passed on to whykilled can do.
        """
        for fd in (0, 1, 2):
            try:
                if not os.get_inheritable(fd):
                    self.closed.add(fd)
            except OSError:
                null = os.open(os.devnull, os.O_RDWR)
                if null != fd:
                    os.dup2(null, fd, inheritable=False)
                    os.close(null)
                self.closed.add(fd)

    def _setup_capture(self) -> tuple[int | None, int | None, list[int], dict[str, str]]:
        modes = {
            name: "closed" if fd in self.closed else "inherit"
            for fd, name in ((1, "stdout"), (2, "stderr"))
        }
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
                self.sources[master] = _Source(master, Sink(real), tag)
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
        if child[1] is None and child[2] is None and not self.closed & {1, 2}:
            try:
                same_file = os.path.sameopenfile(1, 2)
            except OSError:
                same_file = False
        if same_file:
            # Both go to one file or pipe: one pipe keeps their lines in the order written.
            read_end, write_end = os.pipe()
            self.sources[read_end] = _Source(read_end, Sink(1), "t")
            close_after.append(write_end)
            child[1] = child[2] = write_end
            modes["stdout"] = modes["stderr"] = "pipe"
        for fd, tag, name in ((1, "o", "stdout"), (2, "e", "stderr")):
            if child[fd] is None and fd not in self.closed:
                read_end, write_end = os.pipe()
                self.sources[read_end] = _Source(read_end, Sink(fd), tag)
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
        # Whoever started whykilled can have blocked some of them. The command gets it like that,
        # and may unblock what it wants to have. Here such a signal would wait for good.
        blocked = signal.pthread_sigmask(signal.SIG_UNBLOCK, self.previous)
        self.unblocked = {int(sig) for sig in blocked if sig in self.previous}

    def _restore_signals(self) -> None:
        """Undo _install_signals. When the process ends now, it ignores signals until then:
        the command has ended, and its exit code is what counts. systemd's SIGTERM after an
        OOM kill can come this late."""
        try:
            signal.set_wakeup_fd(self.old_wakeup)
        except (ValueError, OSError):
            pass
        late = {getattr(signal, name) for name in FORWARDED} if self.opts.leaving else set()
        for sig, handler in self.previous.items():
            if sig in late:
                handler = signal.SIG_IGN
            try:
                if sig in self.held:
                    signal.signal(sig, signal.SIG_IGN)  # drops the one that the kernel kept
                signal.signal(sig, handler)  # type: ignore[arg-type]
            except (ValueError, OSError, TypeError):
                pass
        self._release(tuple(self.held))
        signal.pthread_sigmask(signal.SIG_BLOCK, self.unblocked)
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
            # After the change, so that the command reads the new size.
            self._send(signal.SIGWINCH, group=True)

    def _send(self, signum: int, group: bool) -> bool:
        """Send a signal to the command, or to the process group that it has to itself."""
        pid = self.child_pid
        if pid is None:
            return False
        if group and self.own_group:
            try:
                os.killpg(pid, signum)
                return True
            except OSError:
                pass  # it moved to another group: reach the command at least
        try:
            os.kill(pid, signum)
            return True
        except OSError:
            return False

    def _from_terminal(self, signum: int) -> bool:
        """With the command in our group: did the terminal send this to both of us?

        An assumption from who holds the terminal, for when no witness can tell.
        """
        if self.own_group or self.ctty is None:
            return False
        try:
            foreground = os.tcgetpgrp(self.ctty)
        except OSError:
            return signum == signal.SIGHUP  # the terminal went away and hung up the group
        if foreground != os.getpgrp():
            return False
        return signum in (signal.SIGINT, signal.SIGQUIT)

    def _set_aside(self) -> None:
        """Take the memory that is given back when a stop signal comes.

        It is given back once to try it. That takes memory by itself the first time: the
        pages that are written to on the way are still shared with the witnesses, which are
        forks, and the pipe of the wakeup descriptor has no page yet.
        """
        try:
            self.spare = mmap.mmap(-1, SPARE, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        except OSError:
            return
        before = signal.getsignal(REHEARSAL)
        if before is not None:  # None: C code set one, and Python could not put it back
            signal.signal(REHEARSAL, self._on_signal)
            signal.raise_signal(REHEARSAL)
            signal.signal(REHEARSAL, before)
        for at in range(0, SPARE, mmap.PAGESIZE):
            self.spare[at] = 1  # it does not count before it has been written to

    def _on_signal(self, signum: int, frame: object) -> None:
        """Only take note of the signal. The wakeup descriptor ends select(), and the loop
        deals with it, also with one that came before the command was started.

        Signals can come faster than a process can run a handler for each, and it does nothing
        else then. So this kind of signal is blocked in here, and stays blocked when the next one
        is there by the end. The loop fetches that one and those that come after it, and unblocks
        the kind when there are none. At other times the next one has its own handler at once: the
        loop can be busy for longer than a moment, and the kernel keeps only one of a kind.

        To block it is the first step, and one without Python code of the signal module: with
        another step in front of it, whykilled stood still for seconds before the next pause of
        the sender was long enough for both.

        A kind that was blocked before is left like that. It is while whykilled forks, and the
        child must not get it unblocked: the next signal of this kind would end a witness.
        """
        blocked = _signal.pthread_sigmask(_signal.SIG_BLOCK, (signum,))
        if self.spare is not None and signum in GIVE_BACK:
            # The mapping stays: to take it away can take memory, and this never does.
            self.spare.madvise(mmap.MADV_DONTNEED)
            if signum == REHEARSAL:
                _signal.pthread_sigmask(_signal.SIG_UNBLOCK, (signum,))
                return
        if signum in blocked:
            self._note_signal(signum)
            return
        self.held.add(signum)
        self._note_signal(signum)
        if signum not in _signal.sigpending() and self._room_for(signum) > 0:
            self._release((signum,))

    def _room_for(self, signum: int) -> int:
        """How many more signals of this kind can wait to be passed on?"""
        return WAITING - sum(arrival.sig == signum for arrival in self.arrived)

    def _note_signal(self, signum: int) -> None:
        self.arrived.append(
            _Arrival(
                int(signum),
                time.time(),
                time.monotonic() + SETTLE,
                early=self.child_pid is None,
            )
        )

    def _fetch_signals(self) -> None:
        """Afterwards each kind that is still blocked has some that wait to be passed on, and the
        loop comes back for them."""
        for sig in tuple(self.held):
            for _ in range(self._room_for(sig)):
                if sig not in signal.sigpending():
                    self._release((sig,))
                    break
                signal.sigwait((sig,))  # takes it
                self._note_signal(sig)

    def _release(self, signals: Collection[int]) -> None:
        self.held.difference_update(signals)  # first: the handler can run in the next line
        _signal.pthread_sigmask(_signal.SIG_UNBLOCK, signals)

    def _handle_signals(self) -> None:
        """Record the signals that have arrived, and pass them on.

        The record gets a signal at once. It is passed on a moment later, when a sender that
        signals one process after the other has reached the witnesses as well.
        """
        assert self.writer is not None
        self._fetch_signals()
        for arrival in self.arrived:
            if arrival.number:
                continue
            self.received += 1  # and not in the handler: one of another kind can interrupt that
            arrival.number = self.received
            self.writer.event(
                "signal",
                t=arrival.t,
                n=arrival.number,
                sig=arrival.sig,
                name=signal_name(arrival.sig),
                running=self.child_pid is not None and self.status is None,
            )
            if arrival.sig in STOP_REQUESTS:
                self.stop_asked = True
                self.writer.insist()
                if self.status is None and self.probe is not None:
                    # Did an OOM kill come first? systemd asks a unit to stop for that.
                    self.writer.event("counted", n=arrival.number, kills=self.probe.oom_counts())
        if self.status is not None:
            self.arrived.clear()  # there is nobody left to pass them on to
        for _ in range(len(self.arrived)):  # and not those that come meanwhile
            first = self.arrived[0]
            if not first.number or first.due > time.monotonic():
                break
            self.arrived.pop(0)
            self._pass_on(first)
            self._keep_apart(first)
        self._fetch_signals()

    def _keep_apart(self, passed: _Arrival) -> None:
        """Let the command take this signal before it gets the next one, and the next of its kind.

        When the loop was busy, several are due at once. The kernel would make one of those of one
        kind, and the command would get the others in the order of their numbers. So they keep
        half of the distance that they came in, which still makes up for the delay.
        """
        same = next((other for other in self.arrived if other.sig == passed.sig), passed)
        for following in (*self.arrived[:1], same):
            apart = min((following.t - passed.t) / 2, APART)
            if apart >= 0.002:  # the loop waits for whole milliseconds on Linux
                following.due = max(following.due, time.monotonic() + apart)

    def _scope(self, arrival: _Arrival) -> str | None:
        """Whom a signal was sent to.

        Signals of one kind that come in quick succession, as `timeout` sends them, are only
        one at a witness that has not been asked in between. So an answer holds for each of
        them that has come by now, and a later answer can only widen it.

        For one that was due when the witnesses were asked, it is the last word: its sender was
        done by then. On a busy machine an answer takes longer than the pause between two signals
        can be, and with a question for each, a SIGTERM behind them came seconds late.
        """
        if arrival.told:
            return arrival.scope
        asked = time.monotonic()
        answer = None if self.witnesses is None else self.witnesses.scope(arrival.sig)
        self._fetch_signals()  # one that came while a witness was asked is in the answer
        for other in (arrival, *self.arrived):
            if other.sig == arrival.sig:
                other.told = other.told or other.due <= asked
                other.scope = max(other.scope, answer, key=SCOPES.index)
        return arrival.scope

    def _pass_on(self, arrival: _Arrival) -> None:
        """Send a signal to those processes of the job that would have got it without us."""
        assert self.writer is not None
        sig, scope, certain = arrival.sig, self._scope(arrival), False
        if self.witnesses is not None:
            # Who got the signal directly. Only certain when the command was there at the
            # time, and when a sender that looks for the name `whykilled` finds no witness.
            certain = scope is not None and self.witnesses.renamed and not arrival.early
        if self.own_group:
            reached = certain and scope == "all"
        elif certain:
            reached = scope in ("group", "all")
        else:
            reached = scope != "process" and not arrival.early and self._from_terminal(sig)
        group = scope in ("group", "all")
        if reached:
            to = "nobody"  # the command has it already
        elif self._send(sig, group):
            to = "group" if group and self.own_group else "command"
        else:
            to = "failed"
        self.writer.event(
            "passed",
            n=arrival.number,
            scope=scope,
            to=to,
            tty=reached and not self.own_group and self._from_terminal(sig),
        )

    def _start_witnesses(self) -> None:
        signals = [*(getattr(signal, name) for name in FORWARDED), *JOB_CONTROL_STOPS]
        try:
            self.witnesses = Witnesses(signals, apart=self.own_group)
        except OSError as exc:
            self._note(
                f"no witness process could be started ({exc.strerror or exc}): every signal "
                "goes to the command alone"
            )

    def _dismiss_witnesses(self) -> None:
        if self.witnesses is not None:
            self.witnesses.close()
            self.witnesses = None

    # ---------------------------------------------------------------------- terminal

    def _open_terminal(self) -> None:
        """Find whykilled's controlling terminal and decide which process group the command
        gets (see the module docstring)."""
        try:
            self.ctty = os.open("/dev/tty", os.O_RDWR | os.O_NOCTTY)
        except OSError:
            self.ctty = None
        leader = os.getpgrp() == os.getpid()  # a shell started whykilled as a job
        pipeline = any(is_pipe(fd) for fd in (0, 1, 2))  # with other programs, perhaps
        # A job that its shell has left in the background: to read the terminal is an error for
        # it. The command has to be in the same group for that, or it would be stopped.
        left = self.ctty is not None and self._foreground() != os.getpgrp() and _orphaned()
        self.own_group = leader and (self.ctty is None or not (pipeline or left))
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
        if self.again is not None and (cont or time.monotonic() >= self.again):
            assert self.writer is not None
            self.writer.event("cont")
            self.again, cont = None, True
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
        if sig not in JOB_CONTROL_STOPS:
            return  # a SIGSTOP: whoever sent it will continue the command
        # whykilled ignores SIGTTOU, and it can have been started with each of them ignored or
        # blocked. The command may have changed that for itself.
        ignored = signal.getsignal(sig) == signal.SIG_IGN
        if not self.handover:
            # In one group with the command, the terminal stops whykilled as well otherwise.
            deaf = ignored or sig in signal.pthread_sigmask(signal.SIG_BLOCK, ())
            if self.own_group or not deaf or not self._group_got(sig):
                return
        elif self._foreground() == self.child_pid:
            self._give_terminal(os.getpgrp())
        if ignored:
            signal.signal(sig, signal.SIG_DFL)
        mask = signal.pthread_sigmask(signal.SIG_BLOCK, {sig})
        try:
            # Our group, as the terminal would have done. The others in a pipeline have it.
            os.kill(0 if self.handover else os.getpid(), sig)
            signal.pthread_sigmask(signal.SIG_UNBLOCK, {sig})  # and here whykilled stops
        except OSError:
            pass
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, mask)
            if ignored:
                signal.signal(sig, signal.SIG_IGN)
        if self.handover and sig != signal.SIGTSTP and _orphaned():
            # whykilled was not stopped: no shell is there any more to continue it. The command
            # wants the terminal, which it will not get, and would ask again at once.
            self.pause = min(5.0, 2 * self.pause or 0.1)
            self.again = time.monotonic() + self.pause
            return
        # Running again: continued by the shell, or at once when the stop was not allowed.
        self.writer.event("cont")
        self._sync_terminal(cont=True)

    def _group_got(self, sig: int) -> bool:
        """Was this signal, which has stopped the command, sent to whykilled's whole group?"""
        time.sleep(SETTLE)  # the witness may be the last one to get it
        return self.witnesses is not None and self.witnesses.scope(sig) == "group"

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
            self._close_gpu()
            return
        *lines, self.gpu.buf = (self.gpu.buf + data).split(b"\n")
        for raw in lines:
            self._gpu_line(raw)

    def _close_gpu(self) -> None:
        if self.gpu.buf:
            self._gpu_line(self.gpu.buf)
            self.gpu.buf = b""
        if self.gpu.fd >= 0:
            os.close(self.gpu.fd)
            self.gpu.fd = -1

    def _gpu_ended(self, status: int) -> None:
        """nvidia-smi exited by itself: record why GPU memory is not observed from then on."""
        self.gpu.pid = None
        if self.gpu.stopping:
            return
        # What it printed last is in the pipe. Not until the end of the pipe: a process that
        # it started may keep that open.
        while self.gpu.fd >= 0 and wait_ready((self.gpu.fd,), (), 0)[0]:
            self._pump_gpu()
        self._close_gpu()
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
        else:  # it can take seconds to start
            self._gpu_failed("the command ended before nvidia-smi gave a reading")

    def _stop_gpu(self) -> None:
        self.gpu.stopping = True
        if self.gpu.fd >= 0:
            os.close(self.gpu.fd)
            self.gpu.fd = -1
        if self.gpu.pid is not None:
            end_process(self.gpu.pid, signal.SIGTERM, signal.SIGKILL)
            self.gpu.pid = None

    # ------------------------------------------------------------------------ output

    def _close_source(self, src: _Source) -> None:
        self.sources.pop(src.fd, None)
        src.sink.close()
        try:
            os.close(src.fd)
        except OSError:
            pass

    def _lose(self, src: _Source, count: int, exc: OSError) -> None:
        """Output could not be written, as when the disk is full. The command would have got
        the error itself. It goes on here, and the record and the report say what is lost."""
        assert self.writer is not None
        error = exc.strerror or str(exc)
        if src.tag not in self.lost:
            self.lost[src.tag] = [0, error]
            self.writer.event("lost", stream=src.tag, error=error)
        self.lost[src.tag][0] += count

    def _record_losses(self) -> None:
        assert self.writer is not None
        for stream, (count, error) in self.lost.items():
            self.writer.event("lost", stream=stream, bytes=count, error=error)

    def _push(self, src: _Source) -> bool:
        """Pass on what is waiting, as far as the reader takes it. Did it take anything?"""
        moved = False
        while src.waiting:
            try:
                count = src.sink.write(src.waiting)
            except OSError as exc:
                if src.sink.abandoned(exc):
                    # Nobody reads our output any more. Stop reading as well, so the command
                    # gets the same broken pipe it would have got without the supervisor.
                    self._close_source(src)
                    return True
                self._lose(src, len(src.waiting), exc)
                count = len(src.waiting)
            if not count:
                return moved
            src.waiting = src.waiting[count:]
            moved = True
            self.moved = time.monotonic()
        src.waiting = None
        if src.ended:
            self._close_source(src)
        return moved

    def _pump(self, src: _Source) -> int:
        """Take one read of output into the record, and pass it on. Returns the bytes read."""
        try:
            data = os.read(src.fd, 65536)
        except OSError:
            data = b""  # EIO: nothing holds the other side of the pseudo-terminal any more
        if not data:
            src.ended = True
            if src.waiting is None:
                self._close_source(src)
            return 0
        assert self.writer is not None
        self.writer.out(src.tag, data, time.time())
        src.copied += len(data)
        src.waiting = memoryview(data)
        self._push(src)
        return len(data)

    def _copy(
        self, timeout: float | None, others: Collection[int] = (), skip: Collection[int] = ()
    ) -> tuple[list[int], bool]:
        """Wait until there is output to read, room to write it, or something on `others`.

        A stream whose last piece is still waiting for its reader is not read, so a command
        that prints faster than its output is read has to wait, as it would without us.
        Returns which of `others` are ready, and whether any output moved.
        """
        now = time.monotonic()
        reads = list(others)
        writes: dict[int, _Source] = {}
        for src in self.sources.values():
            if src.waiting is None:
                if src.fd not in skip:
                    reads.append(src.fd)
            elif src.retry <= now:
                writes[src.sink.fd] = src
            else:
                timeout = src.retry - now if timeout is None else min(timeout, src.retry - now)
        wait = None if timeout is None else max(0.0, timeout)
        ready, room = wait_ready(reads, writes, wait)
        moved = False
        for fd in room:
            if self._push(writes[fd]):
                moved = True
            else:  # select() promised room, and there was none: do not ask again at once
                writes[fd].retry = time.monotonic() + 0.02
        for fd in ready:
            if fd in self.sources and self._pump(self.sources[fd]):
                moved = True
        return [fd for fd in ready if fd in others], moved

    def _hurry(self) -> bool:
        """Was the job killed or asked to stop? Its reader does not keep it waiting then."""
        killed = self.status is not None and os.WIFSIGNALED(self.status)
        return killed or self.stop_asked or any(a.sig in STOP_REQUESTS for a in self.arrived)

    def _drain_output(self, grace: float = 0.05, limit: float = 1.0) -> None:
        """Copy the output that is still on its way after the command has died."""
        # What the command wrote is already in the pipes. Read until they are empty, with no
        # clock involved, so that a starved machine cannot cut the last lines off. PIPE_MAX
        # bounds this when another process keeps writing.
        stop = {}
        for fd, src in self.sources.items():
            src.sink.last = True
            stop[fd] = src.copied + PIPE_MAX
        self.moved = time.monotonic()
        while True:
            done = [fd for fd, src in self.sources.items() if src.copied >= stop[fd]]
            # Try also where select() would find no room (see Sink._room).
            moved = [self._push(src) for src in list(self.sources.values()) if src.waiting]
            try:
                if self._copy(0, skip=done)[1] or any(moved):
                    continue
                if not any(src.waiting for src in self.sources.values()):
                    break
                # The reader does not take more at the moment. A command that writes to it
                # directly would be waiting as well, so wait, for as long as it takes. But a
                # job that was killed or asked to stop would be gone.
                self._handle_signals()
                if self._hurry() and time.monotonic() - self.moved >= STALL:
                    return
                self._wait_io(0.25, skip=done)
            except (OSError, ValueError):
                return
        # Then wait a moment for other processes of the job that are writing their last
        # lines. Whatever still holds a pipe open after that is not the command.
        deadline = time.monotonic() + limit
        while self.sources and time.monotonic() < deadline:
            try:
                if not self._copy(grace)[1]:
                    break
            except (OSError, ValueError):
                break

    def _hand_off_output(self) -> None:
        """Leave a process behind that copies what is still to come of the job's output.

        Once the command has ended, whykilled reports and exits. A process that the command
        started in the background may hold its end of the output pipe and write later.
        Without whykilled it would have written straight to the terminal or file. So a
        forked copy of whykilled keeps reading the pipes, passes the output on and adds it
        to the record, until every writer has closed its end. It also delivers what the
        reader of a killed job has not taken yet.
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
        self._release(tuple(self.held))
        signal.set_wakeup_fd(-1)
        for fd in (self.wake_r, self.wake_w, self.pty_slave, self.ctty, self.gpu.fd):
            if fd is not None and fd >= 0:
                try:
                    os.close(fd)  # the pty slave above all: the reads end when it closes
                except OSError:
                    pass
        while self.sources:
            try:
                self._copy(None)
            except InterruptedError:
                continue
            except (OSError, ValueError):
                return
        if self.writer is not None:
            self._record_losses()
            self.writer.close()

    # -------------------------------------------------------------------------- loop

    def _wait_io(self, timeout: float, skip: Collection[int] = ()) -> None:
        others = [self.wake_r]
        if self.gpu.fd >= 0:
            others.append(self.gpu.fd)
        try:
            ready, _ = self._copy(timeout, others, skip)
        except (OSError, ValueError):
            time.sleep(min(max(0.0, timeout), 0.05))
            return
        if self.wake_r in ready:
            try:
                os.read(self.wake_r, 4096)
            except OSError:
                pass
        if self.gpu.fd in ready:
            self._pump_gpu()

    def _wait_any(self) -> tuple[int, int, resource.struct_rusage] | None:
        """Collect a child process that has ended, or that has stopped. None if there is none."""
        pid = -1
        try:
            if sys.platform.startswith("linux"):
                # Look who it is first: until it is collected, /proc has more about it.
                options = os.WEXITED | os.WSTOPPED | os.WNOHANG | os.WNOWAIT
                info = os.waitid(os.P_ALL, 0, options)
                if info is None:
                    return None
                pid = info.si_pid
                if pid == self.child_pid and info.si_code != os.CLD_STOPPED:
                    self.spent = exit_readings(pid)
                    if self.probe is not None:
                        self.spent.update(self.probe.whereabouts_at_the_end(pid))
            pid, status, usage = os.wait4(pid, os.WNOHANG | os.WUNTRACED)
        except OSError:
            return None
        return (pid, status, usage) if pid else None

    def _reap(self) -> None:
        while (collected := self._wait_any()) is not None:
            pid, status, usage = collected
            if os.WIFSTOPPED(status):
                if pid == self.child_pid and self.status is None:
                    self._job_stopped(os.WSTOPSIG(status))
                continue
            if pid == self.child_pid and self.status is None:
                self.status = status
                self.exit_t = time.time()
                self.spent["cpu_all"] = round(usage.ru_utime + usage.ru_stime, 3)
            elif pid == self.gpu.pid:
                self._gpu_ended(status)
            elif self.witnesses is not None:
                self.witnesses.collected(pid)

    def _kernel_log(self) -> None:
        assert self.probe is not None and self.writer is not None
        log = self.probe.kernel_log
        if log is None or not log.readable:
            return
        for _, line in log.read_new():
            self.writer.event("kmsg", line=line)

    def _sample(self) -> None:
        assert self.probe is not None and self.writer is not None and self.child_pid is not None
        began, spent = time.time(), time.process_time()
        sample: dict = {"t": round(began, 3)}
        try:
            sample.update(self.probe.sample(self.child_pid))
        except Exception as exc:  # a reader bug must not stop the job
            self._note(f"sampling failed: {exc!r}")
        took = time.time() - began
        if took >= 0.02:  # a machine that is short of memory can make this slow
            sample["took"] = round(took, 3)
        if self.gpu.rows:
            sample["gpu"] = [self.gpu.rows[i] for i in sorted(self.gpu.rows)]
        self.writer.sample(sample)
        self.last = sample
        self._kernel_log()
        self.sampling = time.process_time() - spent

    def _next_interval(self) -> float:
        """Sample faster while memory is close to a limit, when the end may be near, and
        slower when samples take much CPU time."""
        interval = self.opts.interval
        cg = self.last.get("cg") or {}
        host = self.last.get("host") or {}
        near = False
        if cg.get("max") and cg.get("cur") is not None:
            near = cg["cur"] >= 0.9 * cg["max"]
        if not near and host.get("total") and host.get("avail") is not None:
            near = host["avail"] <= 0.1 * host["total"]
        soon = min(interval, max(0.05, interval / 5)) if near else interval
        return max(soon, min(self.sampling / SAMPLING_SHARE, 2 * interval))

    def _holds_stacks(self, files: list[str]) -> bool:
        """Do the files of a Python process tell more than that it was started?"""
        assert self.writer is not None
        for name in files:
            with open(open_regular(name, folder=self.writer.folder), "rb") as fh:
                if name.startswith("py-"):
                    fh.readline(READ_MOST)  # who the process was
                if fh.read(1) not in (b"", b"X"):  # X: when it exited
                    return True
        return False

    def _gc(self) -> None:
        """Drop files of Python processes that have ended, keeping the newest of them.

        A job can start Python processes by the thousand. Those that ended before their
        first sample go sooner, and do not count among the ones to keep.
        """
        assert self.writer is not None
        folder = self.writer.folder
        groups: dict[int, list[str]] = {}
        try:
            names = os.listdir(folder)
        except OSError:
            return
        for name in names:
            match = re.fullmatch(r"(?:py|fault)-(\d+)\.\w+", name)
            if match:
                groups.setdefault(int(match.group(1)), []).append(name)
        now = time.time()
        useful: list[tuple[float, list[str]]] = []
        empty: list[tuple[float, list[str]]] = []
        for pid, files in groups.items():
            if pid == self.child_pid or pid_alive(pid):
                continue
            try:
                newest = max(os.stat(name, dir_fd=folder).st_mtime for name in files)
                group, age = (useful, 10.0) if self._holds_stacks(files) else (empty, 2.0)
            except OSError:
                continue
            if now - newest > age:
                group.append((newest, files))
        for group in (useful, empty):
            group.sort(reverse=True)
            for _mtime, files in group[KEEP_DEAD_PROCESSES:]:
                for name in files:
                    with contextlib.suppress(OSError):
                        os.unlink(name, dir_fd=folder)

    def _loop(self) -> None:
        next_sample = time.monotonic()
        next_gc = next_sample + 15.0
        errors = 0
        watch_terminal = self.pty is not None or self.handover
        while self.status is None:
            try:
                self._handle_signals()  # first: one may have come before the command started
                due = min([next_sample, next_gc, *(a.due for a in self.arrived[:1])])
                timeout = min(due - time.monotonic(), TERMINAL_CHECK if watch_terminal else 60.0)
                self._wait_io(timeout)
                self._handle_signals()  # before the exit status: these came first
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

    def _finish(self) -> int:
        assert self.status is not None and self.writer is not None and self.probe is not None
        status = self.status
        sig = os.WTERMSIG(status) if os.WIFSIGNALED(status) else None
        code = os.WEXITSTATUS(status) if os.WIFEXITED(status) else None
        self.interrupted = sig == signal.SIGINT
        fields: dict = {"pid": self.child_pid, "signal": sig, "code": code, **self.spent}
        if sig is not None:
            fields["core"] = bool(os.WCOREDUMP(status))
            fields["name"] = signal_name(sig)
        self.writer.event("exit", t=self.exit_t, **fields)
        # Read what the kernel counted about this death before anything else happens.
        try:
            final = self.probe.environment()
            final["static"] = self.probe.static()
        except Exception as exc:
            final = {}
            self._note(f"reading after the death failed: {exc!r}")
        if self.writer.full:
            final["full"] = self.writer.full
        self.writer.use_reserve()
        self.writer.event("final", **final)
        self._kernel_log()
        self._dismiss_witnesses()
        self._drain_output()
        self._handle_signals()
        self._record_losses()
        if self.exit_t is not None and self.started is not None:
            self._gpu_at_end(self.exit_t - self.started)
        self._gc()
        # A process that runs on is no longer part of the run. The hook in it looks for this.
        with contextlib.suppress(OSError):
            remove_hook(self.writer.folder)
        self.writer.event("end", crashed=self._crashed())
        if code == 0 and self.lost:
            return OUTPUT_LOST  # the command might have noticed, and failed for it
        return code if code is not None else 128 + (sig or 0)

    def _crashed(self) -> list[int]:
        """The Python processes of the job that left a crash traceback."""
        assert self.writer is not None
        folder = self.writer.folder
        found = []
        try:
            names = os.listdir(folder)
        except OSError:
            return []
        for name in names:
            match = re.fullmatch(r"fault-(\d+)\.txt", name)
            with contextlib.suppress(OSError):
                if match and os.stat(name, dir_fd=folder).st_size:
                    found.append(int(match.group(1)))
        return sorted(found)

    # --------------------------------------------------------------------------- run

    def _make_run(self, base: Path) -> None:
        keep = max(1, self.opts.keep)
        with contextlib.suppress(Exception):  # no old record keeps the command from starting
            prune_runs(base, keep - 1)
        run_dir = new_run_dir(base)
        writer = RunWriter(run_dir)
        try:
            # A first meta.json at once: it marks the directory as whykilled's own, and as
            # one that is in use.
            self.identity = {
                "format": FORMAT_VERSION,
                "whykilled": __version__,
                "id": run_dir.name,
                "dir": str(base),
                "argv": shortened(self.opts.argv),
                "supervisor_pid": os.getpid(),
                "supervisor_start": process_start(os.getpid()),
                **pid_space(),
            }
            writer.write_meta(self.identity, strict=True)
            hook_dir = install_hook(run_dir, writer.folder)
        except OSError:
            writer.discard()
            raise
        self.run_dir, self.writer, self.hook_dir = run_dir, writer, hook_dir
        owner = os.fstat(writer.folder).st_uid
        if owner != os.geteuid():  # as that of root's files on a network share can be
            with contextlib.suppress(Exception):
                prune_runs(base, keep, owner)

    def _open_record(self) -> bool:
        """Create the run directory: in the usual place, else in the temporary directory."""
        fallback = fallback_dir()
        where = str(self.opts.dir or "the usual folder")
        try:
            base = base_dir(self.opts.dir)
            where = str(base)
            if base == fallback:
                private_dir(base)
            self._make_run(base)
            return True
        except OSError as exc:
            first = exc.strerror or str(exc)
        try:
            private_dir(fallback)
            self._make_run(fallback)
        except OSError as exc:
            _warn(
                f"cannot write a record under {where} ({first}) or under {fallback} "
                f"({exc.strerror or exc}). Running the command without a record."
            )
            return False
        _warn(f"cannot write a record under {where} ({first}). Writing it under {fallback}.")
        return True

    def _files_left(self) -> int:
        """How many files can whykilled have open, beside the FILES that it needs? -1 when it
        cannot have those. `ulimit -n` can be very low."""
        held: list[int] = []
        problem = ""
        try:
            for _ in range(FILES + KEPT):
                held.append(os.dup(2))
        except OSError as exc:
            problem = exc.strerror or str(exc)
        for fd in held:
            os.close(fd)
        if len(held) >= FILES:
            return len(held) - FILES
        _warn(
            f"cannot write a record with only {len(held)} more files open ({problem}; see "
            "`ulimit -n`). Running the command without a record."
        )
        return -1

    def _exec_without_record(self) -> int:
        """Run the command in place of whykilled, with nothing recorded."""
        argv = self.opts.argv
        for stream in (sys.stdout, sys.stderr):
            try:
                if stream is not None:
                    stream.flush()
            except (OSError, ValueError):
                pass
        default_signals()
        try:
            execute(argv, os.environ)
        except OSError as exc:
            _warn(f"cannot run {argv[0]!r}: {exc.strerror or exc}")
            return 127 if exc.errno == errno.ENOENT else 126
        return 126  # not reached: exec does not return

    def run(self) -> int:
        opts = self.opts
        self._occupy_closed()
        files = self._files_left()
        if files < 0 or not self._open_record():
            return self._exec_without_record()
        assert self.run_dir is not None and self.writer is not None
        for_python = absolute_path(self.run_dir)
        colon = os.pathsep in str(for_python)
        if colon and (opts.stack_interval > 0 or opts.faulthandler):
            _warn(
                f"no Python stacks for this run: the path of its record, {for_python}, has a "
                "colon in it, and PYTHONPATH cannot hold such a path. --dir chooses another one."
            )
        started = self.started = time.time()
        self._open_terminal()
        self._start_witnesses()  # early: a fork copies less, and holds no pipe open
        self.probe = Probe(cgroup_dir=opts.cgroup_dir, keep=files)
        for note in self.probe.notes:
            self._note(note)
        out_fd, err_fd, close_after, modes = self._setup_capture()
        pipes = file_ids(close_after) if opts.line_buffer else ""
        env = child_env(opts, self.run_dir, self.writer.folder, pipes, self.hook_dir)
        stacks = "WHYKILLED_RUN_DIR" in env and opts.stack_interval > 0
        gpu_tool = self.gpu_tool = self._start_gpu()
        log = self.probe.kernel_log
        guarded = prctl() is None and self.witnesses is not None
        try:
            cwd = os.getcwd()
        except OSError:
            cwd = None  # it was deleted, and the command can start there all the same
        meta = {
            **self.identity,
            "cwd": cwd,
            "started": round(started, 3),
            "platform": sys.platform,
            "kernel": platform.release(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "libc": libc_version(),
            "pid1": os.getpid() == 1,
            "interval": opts.interval,
            "stack_interval": opts.stack_interval if stacks else 0,
            "capture": modes,
            "line_buffer": bool(pipes),
            "faulthandler": bool(opts.faulthandler and "WHYKILLED_RUN_DIR" in env),
            "no_hook": "colon" if colon else None,
            "hook": self.hook_dir,
            "mem_kind": self.probe.mem_kind,
            "cgroup": self.probe.cgroup.describe() if self.probe.cgroup else None,
            "kernel_log": None if log is None else ("readable" if log.readable else log.error),
            "gpu_tool": gpu_tool,
            "no_gpu": not opts.gpu,
            "job_group": "own" if self.own_group else "shared",
            "pdeathsig": prctl() is not None,
            "guarded": guarded,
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
        # exec() keeps a timer, so `alarm` in the program that ran whykilled is a time limit for
        # the command. It goes to the command, which can stop it, or set it again.
        timer = signal.setitimer(signal.ITIMER_REAL, 0) if opts.leaving else (0.0, 0.0)
        if timer[0]:
            self.writer.event("timer", left=round(timer[0], 3))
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
                    timer=timer,
                    held=self.held,
                    unblocked=self.unblocked,
                )
            except OSError as exc:
                _warn(f"cannot run {opts.argv[0]!r}: {exc.strerror or exc}")
                self.writer.discard()
                return 127 if exc.errno == errno.ENOENT else 126
            finally:
                for fd in close_after:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
            soft, hard = resource.getrlimit(resource.RLIMIT_CPU)
            if opts.leaving and soft != hard:
                # A limit on CPU time counts for each process. At the soft one the kernel would send
                # whykilled a SIGXCPU for its own use, and the command would get that passed on.
                with contextlib.suppress(OSError, ValueError):
                    resource.setrlimit(resource.RLIMIT_CPU, (hard, hard))
            self.writer.event("spawn", pid=self.child_pid, start=process_start(self.child_pid))
            if opts.title:
                # `pkill -f train.py` then finds the command and not whykilled too, which
                # would pass the signal on, and the command would get it twice.
                retitle([*opts.title, f"(pid {self.child_pid})"])
            if guarded and self.witnesses is not None:
                self.witnesses.guard(self.child_pid)
            if self.probe.cgroup is not None:
                self._set_aside()
            self._loop()
            self._reclaim_terminal()
            code = self._finish()
            self._hand_off_output()
            self._stop_gpu()
            # Before the signal handlers go: a second Ctrl-C does not cut the report off.
            self._report(code)
        finally:
            self.spare = None
            self._reclaim_terminal()
            self._stop_gpu()
            self._dismiss_witnesses()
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
        return code

    def _report(self, code: int) -> None:
        """Say how the run ended, if there is something to say. With --quiet there is only
        when output was lost."""
        if self.opts.quiet and not self.lost:
            return
        from .classify import classify, lost_output
        from .record import load_record
        from .report import one_line, render

        assert self.run_dir is not None
        try:
            record = load_record(self.run_dir, self.writer.folder, every=False)
            diagnosis = classify(record)
            if self.opts.quiet or diagnosis.cause in ("ok", "stopped", "exit-code"):
                text = "" if self.opts.quiet else one_line(record, diagnosis)
                text += "".join(f"whykilled: {line}\n" for line in lost_output(record))
                if code == OUTPUT_LOST and self.lost:
                    text += (
                        "whykilled: the command exited with code 0; whykilled exits with "
                        f"{code} because of the lost output\n"
                    )
            else:
                text = render(record, diagnosis, footer=True, lines=REPORT_LINES)
            if text and not self._in_place():
                text = text.rstrip("\n") + NOT_IN_PLACE
            if text:
                self._tell("\n" + text.rstrip("\n") + "\n")
        except Exception as exc:  # the job's exit code matters more than our report
            try:
                _warn(f"could not write the report: {exc!r}")
            except Exception:
                pass  # stderr is gone too, as after a hangup

    def _in_place(self) -> bool:
        """Does the path of the record still lead to the folder that whykilled made?"""
        assert self.run_dir is not None
        try:
            there = os.stat(self.run_dir, follow_symlinks=False)
        except OSError:
            return False
        return os.path.samestat(there, os.fstat(self.writer.folder))

    def _tell(self, text: str) -> None:
        """Write the report to stderr. When the job was killed or asked to stop, a reader
        that takes nothing does not keep whykilled waiting."""
        if sys.stderr is None or 2 in self.closed:
            return
        sys.stderr.flush()
        data = memoryview(text.encode(sys.stderr.encoding or "utf-8", "backslashreplace"))
        sink = Sink(2)
        sink.last = True
        moved = time.monotonic()
        try:
            while data:
                count = sink.write(data)
                if count:
                    data, moved = data[count:], time.monotonic()
                elif self._hurry() and time.monotonic() - moved >= STALL:
                    return
                else:
                    wait_ready((), (sink.fd,), 0.25)
                    time.sleep(0.005)  # for a select() that finds room where there is none
        finally:
            sink.close()
