"""whykilled in-process hook: a stack sampler for Python processes.

`whykilled run` copies this file into the run's record directory and puts that copy
first on PYTHONPATH, so every Python interpreter started under it imports this module
as `sitecustomize`, and any bytecode cache it writes goes into the record, not into
the installed package. The module then

  1. takes its own directory off sys.path and imports the `sitecustomize` that
     would have loaded without it, so an existing one keeps working;
  2. starts one thread that appends the current Python stacks to a small two-file ring
     (py-<pid>.0 and py-<pid>.1) in WHYKILLED_RUN_DIR;
  3. points faulthandler at fault-<pid>.txt and makes stdout line-buffered,
     when the supervisor asks for either.

The job has to behave as it does without this module. So the thread

  - is not known to the threading module: a program that joins every thread in
    threading.enumerate() does not wait for it;
  - blocks signals: the kernel hands a signal for the process to any thread that does not
    block it, so a program that blocks SIGTERM, to collect it with sigwait(), would be
    killed by it through this thread;
  - is stopped around every os.fork(), so a program that forks while it has one thread
    still forks with one thread. os.fork and the few functions like it are wrapped for that.
    At-fork hooks would not do: what a signal handler of the program raises while such a
    hook runs, like the KeyboardInterrupt of a Ctrl-C, is printed and dropped by the
    interpreter;
  - has ended before the interpreter finalizes at a normal exit;
  - takes no stacks where sys._current_frames() is not safe: without the GIL and, before
    Python 3.15, while the process has more than one interpreter.

Every Python process of the job pays for what this module imports, so it uses only modules
that are built into the interpreter. It keeps to syntax that Python 3.7 accepts, runs in
the main interpreter only and does nothing when WHYKILLED_RUN_DIR is unset.

A process that the job leaves running in the background can outlive the run. whykilled
deletes this copy of the module at the end of the run, so the processes started after that
do without it, and the thread in an older one ends when it finds the copy gone.

Record format, one record per line:

  H {json}                   header of a segment (pid, argv, seq, ...)
  C [id, file, func, first]  a code object seen for the first time in this segment
  T [thread id, name]        a thread name
  S <time> <tid>=<id>:<line>,<id>:<line>,... <tid>=...
                             one sample, innermost frame first, main thread first;
                             a trailing "+" means outer frames were cut off
  = <time>                   a sample identical to the previous one
  L <seconds>                the next sample was taken this much later than it was due,
                             because the interpreter lock or the CPU was not available
  N <time> <reason>          no samples from here on: "no-gil" or "interpreters" (see
                             above), or "closed" (see _Sampler.recover)
  X <time>                   the interpreter reached its normal exit

A full disk can cut a line short. It gets a zero byte at its end before anything else is
written: a line with one is not a whole line. No other line has any.
"""

import _signal
import _thread
import _weakref
import os
import sys
import time
from _functools import partial
from itertools import filterfalse, starmap

RUN_CHECK = 5.0  # seconds between looks whether the run has ended
HIGH_FD = 250  # bash uses 255, and macOS allows no number above that by default
REOPEN = 1.0  # seconds after which a program that closed our files is done with that
_STATE = {}

# Taken now, because a program may replace them later, as gevent's monkey patching does.
_allocate_lock = _thread.allocate_lock
_get_ident = _thread.get_ident
_get_native_id = getattr(_thread, "get_native_id", lambda: None)
_start_new_thread = _thread.start_new_thread
_start_joinable_thread = getattr(_thread, "start_joinable_thread", None)  # Python 3.13
_ThreadHandle = getattr(_thread, "_ThreadHandle", None)  # 3.13
_set_sentinel = getattr(_thread, "_set_sentinel", None)  # before 3.13
_sleep = time.sleep


def _debug(message):
    if os.environ.get("WHYKILLED_DEBUG"):
        try:
            os.write(2, ("whykilled hook: %s\n" % (message,)).encode("utf-8", "replace"))
        except OSError:
            pass


def _chain(hook_dir):
    """Import the sitecustomize that this module shadowed, if there is one."""
    me = sys.modules.get("sitecustomize")
    if me is None or getattr(me, "__file__", None) != __file__:
        return
    sys.path[:] = [
        p for p in sys.path if not (isinstance(p, str) and os.path.abspath(p) == hook_dir)
    ]
    del sys.modules["sitecustomize"]
    try:
        import sitecustomize  # noqa: F401
    except ImportError as exc:
        if getattr(exc, "name", None) != "sitecustomize":
            raise
    finally:
        sys.modules.setdefault("sitecustomize", me)


def _open(path, more=0):
    """Open a file of the record for appending. Returns (descriptor, device, inode).

    The descriptor gets a high number, which no file of the program gets. A program can
    close all descriptors, as daemonising code does, and open files of its own. Those take
    the lowest free numbers, perhaps just when the sampler is about to write to what was
    its own file a moment ago. A program can also run without stdout, for example (`>&-`),
    and what it prints all the same, to the number 1, must not end up in the record.
    """
    low = fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | more, 0o644)
    st = None
    try:
        # Not of the descriptor: by now `low` can be a file of the program, if that runs.
        st = os.stat(path)
        for number in range(_highest(), low, -1):
            try:
                os.fstat(number)
            except OSError as exc:
                if _from_program(exc):  # a handler's, which says nothing about the number
                    raise
                fd = number  # it is free
                os.dup2(low, fd, False)
                break
        if fd != low:
            _close([(low, st.st_dev, st.st_ino)])
            if not _owned(fd, st.st_dev, st.st_ino):
                os.close(fd)
    except BaseException as exc:
        # A signal handler of the program raised, say. What was opened here is not left open.
        try:
            if st is not None:
                _close([(fd, st.st_dev, st.st_ino), (low, st.st_dev, st.st_ino)])
            elif _from_program(exc) or not isinstance(exc, Exception):
                # Handlers run in the main thread, where this module opens files only as the
                # program starts and in a child just after fork(): `low` is still ours.
                os.close(low)
        except Exception:
            pass  # what the program gets is what was raised first
        raise
    return fd, st.st_dev, st.st_ino


def _highest():
    """The highest number to use. A process may have fewer files open than that."""
    try:
        most = os.sysconf("SC_OPEN_MAX")
    except (OSError, ValueError) as exc:
        if _from_program(exc):
            raise
        most = 0
    return min(most - 1, HIGH_FD) if most > 0 else HIGH_FD


def _owned(fd, dev, ino):
    """True when `fd` still refers to the file this module opened."""
    if fd < 0:
        return False
    try:
        st = os.fstat(fd)
    except OSError as exc:
        if _from_program(exc):
            raise
        return False
    return st.st_ino == ino and st.st_dev == dev


def _close(files):
    """Close those of these files, as _open() returned them, that are still ours."""
    for file in files:
        if _owned(*file):
            os.close(file[0])


def _json(value):
    """What json.dumps() gives for the types used here. Importing json would add
    milliseconds to the start of every Python process of the job."""
    if value is None:
        return "null"
    if isinstance(value, dict):
        return "{" + ", ".join([_json(k) + ": " + _json(value[k]) for k in value]) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join([_json(item) for item in value]) + "]"
    if not isinstance(value, str):
        return repr(value)  # an int or a float
    if value.isascii() and value.isprintable() and '"' not in value and "\\" not in value:
        return '"' + value + '"'
    out = []
    for char in value:
        code = ord(char)
        if 32 <= code < 127 and char not in '"\\':
            out.append(char)
        elif code < 0x10000:
            out.append("\\u%04x" % code)
        else:  # a surrogate pair
            code -= 0x10000
            out.append("\\u%04x\\u%04x" % (0xD800 + (code >> 10), 0xDC00 + (code & 0x3FF)))
    return '"' + "".join(out) + '"'


def _every_signal():
    """All signals but those that a fault in the thread itself raises."""
    valid = getattr(_signal, "valid_signals", None)
    faults = ("SIGSEGV", "SIGBUS", "SIGFPE", "SIGILL", "SIGABRT", "SIGTRAP", "SIGSYS")
    return set(valid() if valid else range(1, _signal.NSIG)).difference(
        getattr(_signal, name, 0) for name in faults
    )


def _crowded():
    """Has the process more than one interpreter?

    Before Python 3.15, sys._current_frames() makes frame objects for the threads of all of
    them. An interpreter with an allocator of its own (Python 3.12) then frees what it did
    not allocate, and the process aborts. A program makes interpreters with one of these
    two modules, and some import it without making one.
    """
    for name in ("_interpreters", "_xxsubinterpreters"):
        module = sys.modules.get(name)
        if module is not None:
            return len(module.list_all()) > 1
    return False


def _passed(lock, timeout):
    """Wait until `lock` is free, and leave it free. False if it is not after `timeout` seconds.

    C code takes it and gives it back in one go. Between two lines of Python a signal handler
    of the program can raise, and the lock would stay locked for good.
    """
    take = partial(lock.acquire, True, timeout)
    return all(map(next, (iter(take, None), iter(lock.release, None))))  # no second item: True


class _Thread(object):
    """A thread that takes no signals, and that can be joined although the threading module
    does not know it."""

    def __init__(self, target):
        self.target = target  # called with a function that waits until the thread has to stop
        self.native_id = None
        self.started = []  # gets an item when there is a thread
        self.begun = _allocate_lock()  # held until the thread runs
        self.begun.acquire()
        self.stop = _allocate_lock()  # held until it has to stop
        self.stop.acquire()
        self.asked = False  # to stop
        self.alive = None  # before Python 3.13: held until the interpreter has dropped the thread
        self.handle = _ThreadHandle() if _ThreadHandle is not None else None  # since then

    def start(self):
        if self.handle is not None:
            begin = map(partial(_start_joinable_thread, handle=self.handle), (self._main,))
        else:
            begin = map(_start_new_thread, (self._main,), ((),))
        # In one go as well: either there is a thread and it is known, or there is none.
        self.started.extend(begin)

    def _main(self):
        _signal.pthread_sigmask(_signal.SIG_BLOCK, _every_signal())
        self.native_id = _get_native_id()
        if self.handle is None:
            self.alive = _set_sentinel()
            self.alive.acquire()
        asked = self.asked  # by a thread that forked just before there was this one
        self.begun.release()
        if not asked:
            self.target(self.stop.acquire)

    def wait_begun(self, timeout):
        """Wait until the thread runs. False if it does not after `timeout` seconds."""
        return _passed(self.begun, timeout)

    def ask_stop(self):
        self.asked = True
        try:
            self.stop.release()
        except RuntimeError:
            pass  # it was asked before

    def join(self, timeout):
        """Wait until the thread has ended. False if it has not after `timeout` seconds."""
        if not self.started:
            return True  # if it starts yet, it does nothing: it has been asked to stop
        if not self.wait_begun(timeout):
            return False
        if self.handle is not None:
            self.handle.join(timeout)
            if not self.handle.is_done():
                return False
        elif not _passed(self.alive, timeout):
            return False
        _wait_gone(self.native_id, max(timeout, 1.0))
        return True


class _Sampler(object):
    def __init__(self, run_dir, interval, seg_bytes, max_depth, max_threads, forked_from=None):
        self.run_dir = run_dir
        self.interval = interval
        self.seg_bytes = seg_bytes
        self.max_depth = max_depth
        self.max_threads = max_threads
        self.forked_from = forked_from
        # Made in a child: what is left to do before it samples there (see _start_in_child).
        self.steps_left = 3 if forked_from is not None else 0
        self.pid = os.getpid()
        self.born = round(time.time(), 3)  # tells it from one before an os.execv()
        self.files = ()  # both files of the ring, as _open() returns them
        self.file = None  # the one that is written to now
        self.lost = None  # when it turned out that the program has closed them
        self.reopened = False  # after that
        self.seq = 0
        self.nbytes = 0
        self.torn = False  # the last line in the file lacks its end
        # The end of the last segment start, from the command line on, as JSON text, and
        # what it was made from.
        self.rest = (None, "")
        self.errors = 0
        self.forget()
        # These three change in single steps only, because threads of the program that fork
        # at the same time work on them, and a signal handler can raise between two steps.
        self.threads = {}  # the sampler's thread, as a key, until it is known to have ended
        self.forking = {}  # the threads of the program that are in a fork right now
        self.starter = {}  # the one of them that starts the sampler's thread after that
        self.begun = None
        self.due = None  # when to take the next sample: one thread hands it on to the next
        self.ident = None
        self.main = _get_ident()  # made in the main thread, or in the only one after a fork
        self.finished = False
        gil = getattr(sys, "_is_gil_enabled", None)
        self.blind = gil is not None and not gil()

    def open_files(self, more=os.O_TRUNC):
        """Open both files of the ring, and begin a segment.

        They stay open, so nothing is opened in the midst of the program's work: a new file
        has a low number for a moment (see _open). Here the program has not begun, or it has
        only just forked.
        """
        self.files = ()
        for which in (0, 1):
            path = os.path.join(self.run_dir, "py-%d.%d" % (self.pid, which))
            self.files += (_open(path, more),)
        try:
            self.next_segment()
        except OSError as exc:  # no room on the disk, so far
            if _from_program(exc):
                raise
            _debug("segment failed: %r" % (exc,))

    def forget(self):
        """Nothing that the file says counts any more. What comes next has to say it anew."""
        self.codes = {}
        self.names = {}
        self.next_id = 0
        self.last_body = None
        self.noted = None

    def next_segment(self):
        """Go on in the other file.

        When the disk has no room for the start of that, begin() tries it again before the
        next line is made. The file is emptied each time, so a start that found room for a
        part of itself takes none of the room that the program frees.
        """
        again = self.file is self.files[self.seq & 1]  # its start found no room
        self.file = self.files[self.seq & 1]
        if not _owned(*self.file):
            self.lost = time.monotonic()
            return
        failed = self.torn or again  # a write after the last whole line found no room
        os.ftruncate(self.file[0], 0)
        self.forget()
        self.torn = failed  # so the start begins with the mark of that: it came before
        head = {
            "v": 1,
            "pid": self.pid,
            "ppid": os.getppid(),
            "seq": self.seq,
            "born": self.born,
            "t": round(time.time(), 3),
            "interval": self.interval,
        }
        if self.forked_from is not None:
            head["forked_from"] = self.forked_from
        argv = [str(a) for a in getattr(sys, "orig_argv", getattr(sys, "argv", None)) or []]
        if self.rest[0] != (argv, sys.executable):
            # Made again only when the program has changed them. A long command line takes
            # milliseconds, and a start that found no room is tried again at each sample.
            rest = {
                "argv": argv,
                "exe": sys.executable,
                "py": "%d.%d.%d" % tuple(sys.version_info[:3]),
            }
            self.rest = ((argv, sys.executable), _json(rest)[1:])
        text = "H " + _json(head)[:-1] + ", " + self.rest[1] + "\n"
        data = text.encode("ascii", "backslashreplace")
        self.append(data)
        # The start does not count. One with a long command line, as xargs makes them, would
        # leave no room in the segment, and the start of the next one would come at each line.
        self.nbytes = 0
        self.seq += 1

    def begin(self):
        """Try the start of this file again if it found no room. That comes before a line is
        made for the file, which then has a later time and refers to what is noted for it."""
        if self.lost is None and len(self.files) == 2 and self.file is self.files[self.seq & 1]:
            self.next_segment()

    def append(self, data):
        """Write whole lines. The disk may have room for a part of them only, or for none."""
        if self.torn:
            data = b"\0\n" + data
        self.torn = True
        done = os.write(self.file[0], data)
        self.nbytes += done
        if done < len(data):
            raise OSError("no room for a whole line")
        self.torn = False

    def write(self, text):
        if self.lost is not None:
            return
        data = text.encode("ascii", "backslashreplace")
        if not _owned(*self.file):
            self.lost = time.monotonic()
            return
        self.append(data)
        if self.nbytes > self.seg_bytes:
            self.next_segment()

    def recover(self):
        """The program has closed our files. Open them again. False if there are none now.

        Daemonising code closes every descriptor and opens files of its own right after that.
        Nothing is opened while it may be at it. When it happens a second time, the files are
        opened only to say that there are no more samples.
        """
        if time.monotonic() < self.lost + REOPEN:
            return False
        again = self.reopened
        if again:
            self.finished = True
        self.reopened = True
        self.lost = None
        _close(self.files)
        try:
            self.open_files(more=0)  # the last segment stays: it has the latest stacks so far
            if again:
                self.note("closed")
        finally:
            if again:
                _close(self.files)
                _fault_end()
        if again:
            return False
        _fault_setup(self.run_dir)
        return self.lost is None

    def note(self, reason):
        """Record once that no samples are taken from here on."""
        if self.noted != reason:
            self.begin()
            self.write("N %.3f %s\n" % (time.time(), reason))
            self.noted = reason  # after the write, which may start a new segment

    def sample(self, lag=0.0):
        self.begin()
        now = time.time()
        if sys.version_info < (3, 15) and _crowded():
            self.note("interpreters")
            return
        frames = sys._current_frames()
        self.noted = None
        me = self.ident
        main = self.main
        order = []
        if main in frames and main != me:
            order.append(main)
        for tid in frames:
            if tid != main and tid != me:
                if len(order) >= self.max_threads:
                    break
                order.append(tid)
        codes = self.codes
        names = self.names
        active = getattr(sys.modules.get("threading"), "_active", {})
        max_depth = self.max_depth
        out = []
        parts = []
        mine = globals()
        for tid in order:
            frame = frames[tid]
            while frame is not None and frame.f_globals is mine:
                frame = frame.f_back  # it waits in this module, for a fork or at the exit
            if frame is None:
                continue
            thread = active.get(tid)
            name = "MainThread" if tid == main else "?"
            if thread is not None:
                name = thread.name
            if names.get(tid) != name:
                names[tid] = name
                out.append("T " + _json([tid, name]) + "\n")
            segs = []
            depth = 0
            while frame is not None and depth < max_depth:
                code = frame.f_code
                ent = codes.get(id(code))
                if ent is None or ent[0] is not code:
                    cid = self.next_id
                    self.next_id = cid + 1
                    # Holding the code object keeps its id() from being reused.
                    ent = codes[id(code)] = (code, str(cid))
                    where = [cid, code.co_filename, code.co_name, code.co_firstlineno]
                    out.append("C " + _json(where) + "\n")
                segs.append(ent[1] + ":" + str(frame.f_lineno or 0))
                frame = frame.f_back
                depth += 1
            if frame is not None:
                segs.append("+")
            parts.append(str(tid) + "=" + ",".join(segs))
        frame = None
        frames = None
        body = " ".join(parts)
        if lag >= 0.05:
            out.insert(0, "L %.3f\n" % lag)
        if body == self.last_body and len(out) <= (lag >= 0.05):
            out.append("= %.3f\n" % now)
            self.write("".join(out))
        else:
            self.last_body = body
            out.append("S %.3f %s\n" % (now, body))
            self.write("".join(out))

    def run(self, stopped):
        """Take a sample whenever one is due, until asked to stop.

        A program that forks more often than samples are due stops this thread before each
        of them. So a sample that is due is taken first, and then the thread stops.
        """
        self.ident = _get_ident()
        interval = self.interval
        clock = time.monotonic
        due = max(self.due, self.begun)  # not late before this thread was started
        wait = due - clock()
        look = clock() + RUN_CHECK
        while True:
            if (wait > 0 and stopped(True, wait)) or self.finished:
                return
            now = clock()
            if now >= look:
                look = now + RUN_CHECK
                try:
                    over = _run_over()
                except Exception:  # of a function of the program in place of os.stat
                    over = False
                if over:
                    self.finished = True
                    return
            lag = now - due
            # Set before the sample: while that writes, native code may take the lock.
            due = self.due = now + interval
            try:
                if self.lost is None or self.recover():
                    self.sample(lag)
                self.errors = 0
            except Exception as exc:  # the sampler must never disturb the program
                self.forget()
                self.errors += 1
                if self.errors == 1:
                    _debug("sample failed: %r" % (exc,))
                if self.errors >= 50 and not isinstance(exc, OSError):
                    return  # else the disk is full, and can have room again
            wait = interval

    def start(self):
        if self.blind:
            self.note("no-gil")
            return
        self.begun = time.monotonic()  # the thread itself may have to wait for the lock
        if self.due is None:
            self.due = self.begun + self.interval
        thread = _Thread(self.run)
        self.threads[thread] = None
        try:
            thread.start()
        finally:
            if not thread.started:  # no more threads allowed, or a signal handler raised
                self.threads.pop(thread, None)
        # It blocks its signals first of all. From then on none meant for the program can
        # go to it. And faulthandler shows no stack of any thread (Python 3.14) if the
        # program crashes while there is one that does not run yet.
        thread.wait_begun(1.0)

    def pause(self, patience=1.0):
        self.forking[_get_ident()] = True
        for thread in tuple(self.threads):
            thread.ask_stop()
            if thread.join(patience):
                self.threads.pop(thread, None)
            # else it is stuck, and resume() must not start a second one beside it

    def resume(self):
        me = _get_ident()
        self.forking.pop(me, None)
        for thread in tuple(self.threads):
            if not thread.asked:
                # It is new already. Another thread of the program that forked has started it,
                # or this one did when a signal handler raised.
                thread.wait_begun(1.0)
                return
            if not thread.join(0.5):
                _debug("sampler did not stop for a fork; stack samples end here")
                return
            self.threads.pop(thread, None)
        if self.blind:
            return  # there never is a thread
        while not (self.threads or self.finished or self.forking):
            # Two threads that have just forked can both get here. One of them goes on, and
            # looks again afterwards: the other may have forked once more in the meantime.
            if self.starter.setdefault(0, me) != me:
                return
            try:
                if not self.threads:
                    self.start()
            finally:
                self.starter.pop(0, None)

    def mark_exit(self):
        """Stop the thread for good, wait for it to end, then note the normal exit.

        The thread must not wake up while the interpreter finalizes: a daemon thread that
        takes the interpreter lock again just as its thread state is freed can crash the
        process (Python 3.12 on macOS, SIGSEGV in take_gil after `python -c pass`).
        """
        over = self.finished
        self.finished = True
        for thread in tuple(self.threads):
            try:
                thread.ask_stop()
                # A sample takes microseconds, and a stuck one may not hold up the exit.
                thread.join(1.0)
            except BaseException:  # Ctrl-C while waiting: not this module's to report
                pass
        if over:
            return
        try:
            self.begin()
            self.write("X %.3f\n" % time.time())
        except Exception:
            pass


def _wait_gone(tid, patience=1.0):
    """Wait until the kernel has dropped the OS thread `tid`, which the interpreter is done with.

    Since Python 3.12 a fork warns when the kernel counts more than one thread, and it
    counts one that has been joined for a moment longer: for microseconds as a rule, and for
    0.2 s and more on a machine with far more to run than processors.
    """
    if sys.version_info < (3, 12):
        return
    if os.path.isdir("/proc/self/task"):
        task = "/proc/self/task/%s" % (tid,)
        deadline = time.monotonic() + patience  # it only has to be scheduled once more
        while tid and os.path.exists(task) and time.monotonic() < deadline:
            _sleep(0.0001)
    elif sys.version_info < (3, 13):
        _sleep(0.002)  # no /proc to look at, and join() does not wait for the OS thread


def _run_over():
    """Has the run ended that this process was started in? whykilled then deletes the folder
    of this module's copy."""
    try:
        os.stat(_STATE["home"])
    except OSError as exc:
        if _from_program(exc):
            raise
        # Gone, or no permission to look, as after os.setuid().
        return isinstance(exc, FileNotFoundError)
    return False


# The functions of os that this module calls in the midst of the program's work. A program
# can put functions of its own in their place, as eventlet and pyfakefs do.
_OS_CALLS = (
    "getpid",
    "open",
    "stat",
    "fstat",
    "dup2",
    "close",
    "write",
    "ftruncate",
    "getppid",
    "sysconf",
)


def _code_of(function):
    """The code that a call of `function` runs first, if that is Python code."""
    for _ in range(4):  # a method in a partial, say
        code = getattr(function, "__code__", None)
        if code is not None or not callable(function):
            return code
        if isinstance(function, partial):
            function = function.func
        else:  # a method, or an object of a class with a __call__ method
            method = getattr(type(function), "__call__", None)  # noqa: B004 (not a test)
            function = getattr(function, "__func__", None) or method
    return None


def _from_program(exc):
    """Was it raised by a signal handler of the program that ran in the midst of this
    module's code? Such an exception is the program's, and must get there.

    It comes from a frame of the program then. But this module also calls functions of
    the program, those in place of ones of os, and what they raise is this module's,
    unless a handler of the program ran in them.
    """
    trace = exc.__traceback__
    while trace is not None and trace.tb_frame.f_globals is globals():
        trace = trace.tb_next
    if trace is None:
        return False  # raised here, or by C code that was called from here
    if trace.tb_frame.f_code not in set(_code_of(getattr(os, name, None)) for name in _OS_CALLS):
        return True
    handlers = set()
    valid = getattr(_signal, "valid_signals", None)
    for signum in valid() if valid else range(1, _signal.NSIG):
        try:
            handlers.add(_code_of(_signal.getsignal(signum)))
        except (OSError, ValueError):
            pass
    trace = trace.tb_next  # one that ran in there; the code of a decorator can be both
    while trace is not None:
        if trace.tb_frame.f_code in handlers:
            return True
        trace = trace.tb_next
    return False


def _resume(sampler):
    """Start the sampler after a fork."""
    try:
        sampler.resume()
    except Exception as exc:
        if _from_program(exc):
            raise
        _debug("could not restart after fork: %r" % (exc,))


def _start_in_child(old):
    """Sample the child that `old`, the sampler of the parent, was copied into.

    A signal handler of the program can raise in here, and then this runs once more. Each
    step is marked as done in one go, so the second run goes on where the first one stopped.
    """
    try:
        new = _STATE.get("sampler")
        if new is None or new.pid != os.getpid():
            if old is None:
                return
            _STATE["sampler"] = None  # the old one writes to the record of the parent
            _close(old.files)
            if _run_over():
                _fault_end()
                return
            new = _Sampler(
                old.run_dir,
                old.interval,
                old.seg_bytes,
                old.max_depth,
                old.max_threads,
                forked_from=old.pid,
            )
            _STATE["sampler"] = new
        if new.steps_left == 3:
            _close(new.files)  # those that a first run had opened
            # The files are emptied, so nothing that a first run wrote, or failed to, is left.
            new.file, new.seq, new.torn = None, 0, False
            new.open_files()
            new.steps_left = 2
        if new.steps_left == 2:
            if not new.threads:
                new.start()
            new.steps_left = 1
        if new.steps_left == 1:
            _fault_setup(new.run_dir, forked=True)
            new.steps_left = 0
    except Exception as exc:
        if _from_program(exc):
            raise
        _debug("could not start in forked child: %r" % (exc,))
        new = _STATE.get("sampler")
        if new is not None and new.pid == os.getpid() and new.steps_left == 3:
            _STATE["sampler"] = None  # it has no files to write to: as if there were none
            try:
                _close(new.files)
            except OSError as error:
                if _from_program(error):
                    raise


_CALL = (lambda real, args, kwargs: real(*args, **kwargs)).__code__


def _call_from(caller, real, args, kwargs):
    """Call `real` as if the line that `caller` is at did so itself.

    Python 3.12 and later warn about a fork in a process with several threads, and say
    where it was called. Whether the warning is shown depends on that place as well.
    """
    if caller is None or sys.version_info < (3, 12):
        return real(*args, **kwargs)
    place = caller.f_code
    code = _CALL.replace(
        co_filename=place.co_filename, co_name=place.co_name, co_firstlineno=caller.f_lineno
    )
    return type(_call_from)(code, caller.f_globals)(real, args, kwargs)


def _forked(sampler):
    """A wrapped function has come back, in the parent or in the child. Doing this twice does
    no harm."""
    _WRAPPED.pop(_get_ident(), None)
    if os.getpid() == sampler.pid:
        _resume(sampler)
    else:
        _WRAPPED.clear()  # the other threads are not in this process
        _start_in_child(sampler)


def _wrap_fork(real, only_with_callable=False, patience=1.0):
    """A function that forks, with the sampler stopped before and started after.

    A fork from a process with one thread is the safe kind, and Python 3.12 and later warn
    about the other kind. The sampler must not change which kind the program's fork is.
    The same goes for os.unshare and os.setns, which refuse some of their work in a process
    with several threads. `patience` is how many seconds the thread may take to be gone.

    A signal handler of the program can raise in here at any time. That comes out of the
    fork call, as it does without this module when the signal arrives during the call. The
    sampler is started all the same.
    """

    def fork(*args, **kwargs):
        try:
            caller = sys._getframe(1)
        except ValueError:
            caller = None  # called by C code, with no Python function below
        sampler = _STATE.get("sampler")
        if only_with_callable and not any(map(callable, args)):
            return real(*args, **kwargs)
        if sampler is None:
            return _call_from(caller, real, args, kwargs)
        try:
            sampler.pause(patience)
            _WRAPPED[_get_ident()] = None
            return _call_from(caller, real, args, kwargs)
        finally:
            try:
                _forked(sampler)
            except BaseException:  # a handler raised before that was done
                _forked(sampler)
                raise

    for name in ("__module__", "__name__", "__qualname__", "__doc__"):
        try:
            setattr(fork, name, getattr(real, name))
        except (AttributeError, TypeError):
            pass
    fork.__wrapped__ = real
    return fork


def _wrap_fork_exec(module):
    """Wrap the function that subprocess forks with. Only for a preexec_fn does it run Python
    code in the new process, and only then does Python look at the number of threads."""
    if not hasattr(module.fork_exec, "__wrapped__"):
        wrapped = _wrap_fork(module.fork_exec, only_with_callable=True)
        user = sys.modules.get("subprocess")
        if getattr(user, "_fork_exec", None) is module.fork_exec:
            user._fork_exec = wrapped
        module.fork_exec = wrapped


def _wrap_fork_exec_when_used():
    """Importing _posixsubprocess here would add a millisecond to the start of every Python
    process, and many never use it. So a stand-in takes its place until something does."""
    name = "_posixsubprocess"
    if name in sys.modules:
        _wrap_fork_exec(sys.modules[name])
        return
    stand_in = type(sys)(name)
    del stand_in.__spec__  # it is None, which importlib.util.find_spec() takes for an error

    def load(attribute):
        if attribute == "__spec__":
            for finder in sys.meta_path:
                spec = finder.find_spec(name, None)
                if spec is not None:
                    stand_in.__spec__ = spec
                    return spec
        if attribute != "fork_exec":  # the one thing in there
            # Nothing is loaded for a program that asks every module for something: that
            # would change sys.modules while the program is going through it.
            raise AttributeError("module %r has no attribute %r" % (name, attribute))
        if sys.modules.get(name) is stand_in:
            del sys.modules[name]
        module = __import__(name)
        _wrap_fork_exec(module)
        return getattr(module, attribute)

    stand_in.__getattr__ = load
    sys.modules[name] = stand_in


def _anew(make, *args):
    """An iterable whose every iterator is a new make(*args), with no Python code involved."""
    return type("_Anew", (), {"__iter__": staticmethod(partial(make, *args))})()


# At-fork hooks are for the forks that other C code makes. In a thread that is in a wrapped
# function, not even the first instruction of one may run: a signal that arrived during the
# fork would be handled there, and what its handler raises would be dropped. So each hook is
# a min() over _C_FORK, which calls a function for every item. There is one item, the id of
# the thread, or none when the thread is in a wrapped function.
_WRAPPED = {}  # the threads that are in one, as keys
_C_FORK = _anew(filterfalse, _WRAPPED.__contains__, _anew(starmap, _get_ident, ((),)))


def _before_c_fork(_):
    """Python 3.12 and later only: the others do not warn about the sampler's thread."""
    sampler = _STATE.get("sampler")
    if sampler is not None:
        sampler.pause()


def _after_c_fork_parent(_):
    sampler = _STATE.get("sampler")
    if sampler is not None:
        _resume(sampler)


def _after_c_fork_child(_):
    _WRAPPED.clear()  # threads that were in a wrapped fork are not in this process
    _start_in_child(_STATE.get("sampler"))


def _at_exit():
    sampler = _STATE.get("sampler")
    if sampler is not None and sampler.pid == os.getpid():
        sampler.mark_exit()


class _FaultFile(object):
    """What faulthandler gets as its file. It keeps this object for as long as it writes
    there. When the program calls faulthandler.enable() or disable() itself, the object goes,
    and a weak reference to it shows that the setting is the program's now."""

    def __init__(self, fd):
        self.fd = fd

    def fileno(self):
        return self.fd


def _fault_setup(run_dir, forked=False):
    """Send faulthandler's crash tracebacks to fault-<pid>.txt, unless the program set it up."""
    if not _STATE.get("fault_wanted"):
        return
    try:
        import faulthandler

        stream, file = _STATE.get("fault") or (None, None)
        if stream is None:
            taken = faulthandler.is_enabled()
        else:
            taken = stream() is None
            if not (taken or forked) and _owned(*file):
                return
        if taken:
            _STATE["fault_wanted"] = False  # it stays as the program wants it
            _fault_end()
            return
        if stream is not None:
            # Ours, but closed by the program or inherited through fork: point it elsewhere.
            _fault_end()
        file = _open(os.path.join(run_dir, "fault-%d.txt" % os.getpid()))
        stream = _FaultFile(file[0])
        _STATE["fault"] = (_weakref.ref(stream), file)
        faulthandler.enable(file=stream, all_threads=True)
    except Exception as exc:
        if _from_program(exc):
            raise
        _debug("faulthandler not set up: %r" % (exc,))


def _fault_end():
    """No crash traceback goes to the record from now on."""
    stream, file = _STATE.pop("fault", None) or (None, None)
    if stream is None:
        return
    if stream() is not None:
        import faulthandler

        faulthandler.disable()
    _close([file])


def _line_buffer():
    stream = getattr(sys, "stdout", None)
    try:
        if stream is not None and not stream.line_buffering:
            stream.reconfigure(line_buffering=True)
    except Exception as exc:
        _debug("stdout left as it was: %r" % (exc,))


def _number(name, default, lowest):
    try:
        value = float(os.environ.get(name, default))
    except ValueError:
        value = float(default)
    return max(value, lowest) if value < 1e9 else float(default)


def _main_interpreter():
    """Is this the first interpreter of the process? Those that a program adds import this
    module as well, and they have the same pid, so they would overwrite its record."""
    check = getattr(_thread, "_is_main_interpreter", None)
    if check is not None:
        return check()
    try:
        old = _signal.set_wakeup_fd(-1)  # refused in any other interpreter
    except ValueError:
        return False
    if old != -1:
        _signal.set_wakeup_fd(old)
    return True


def _start(run_dir):
    if _STATE.get("started"):
        return
    _STATE["started"] = True
    env = os.environ
    if env.get("WHYKILLED_LINEBUF") == "1":
        _line_buffer()
    if not _main_interpreter():
        return
    _STATE["home"] = os.path.dirname(os.path.abspath(__file__))
    _STATE["fault_wanted"] = env.get("WHYKILLED_FAULTHANDLER") == "1"
    _fault_setup(run_dir)
    interval = _number("WHYKILLED_STACK_INTERVAL", "0.1", 0.0)
    if interval <= 0 or not hasattr(sys, "_current_frames"):
        return
    import atexit

    sampler = _Sampler(
        run_dir,
        max(interval, 0.001),
        int(_number("WHYKILLED_STACK_BYTES", "65536", 4096)),
        int(_number("WHYKILLED_STACK_DEPTH", "100", 1)),
        int(_number("WHYKILLED_STACK_THREADS", "64", 1)),
    )
    sampler.open_files()
    _STATE["sampler"] = sampler
    sampler.start()
    atexit.register(_at_exit)
    if hasattr(os, "register_at_fork"):
        hooks = {"after_in_child": _after_c_fork_child}
        if sys.version_info >= (3, 12):
            hooks.update(before=_before_c_fork, after_in_parent=_after_c_fork_parent)
            _wrap_fork_exec_when_used()
        os.register_at_fork(
            **{when: partial(min, _C_FORK, key=hooks[when], default=None) for when in hooks}
        )
        # Beside a thread that is still there, the first two warn and the others fail.
        for name, patience in (("fork", 1.0), ("forkpty", 1.0), ("unshare", 10.0), ("setns", 10.0)):
            if hasattr(os, name):
                setattr(os, name, _wrap_fork(getattr(os, name), patience=patience))


def _boot():
    hook_dir = os.path.dirname(os.path.abspath(__file__))
    # Keep this module alive under a private name once the real sitecustomize replaces it.
    sys.modules.setdefault("_whykilled_hook", sys.modules.get(__name__))
    try:
        _chain(hook_dir)
    finally:
        run_dir = os.environ.get("WHYKILLED_RUN_DIR")
        if run_dir:
            try:
                _start(run_dir)
            except Exception as exc:
                _debug("not started: %r" % (exc,))


_boot()
