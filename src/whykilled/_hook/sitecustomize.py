"""whykilled in-process hook: a stack sampler for Python processes.

`whykilled run` copies this file into the run's record directory and puts that copy
first on PYTHONPATH, so every Python interpreter started under it imports this module
as `sitecustomize`, and any bytecode cache it writes goes into the record, not into
the installed package. On macOS, and where another user could put something else in the
place of the copy, it is the installed file that goes there. The module then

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
  - runs no Python code beside a profiler on Python 3.12 and later. cProfile gets the function
    calls of every thread there, and its numbers were wrong (see _wrap_use_tool_id);
  - runs no finalizers of the program. No garbage collection happens in it (see _FAR), and
    what it looks at, like a stack, it lets go before another thread can run (see _stacks).
    Otherwise some objects of a program with one thread would end in another one. Tk aborts
    the process for that, and sqlite3 refuses to save what is left to save;
  - takes no stacks where sys._current_frames() is not safe: without the GIL and, before
    Python 3.15, while the process has more than one interpreter (see _frames).

Every Python process of the job pays for what this module imports, so it uses only modules
that are built into the interpreter. It keeps to syntax that Python 3.7 accepts, runs in
the main interpreter only and does nothing when WHYKILLED_RUN_DIR is unset.

A process that the job leaves running in the background can outlive the run. At the end of
the run whykilled deletes the folder in the record that the copy of this module is in, or
would be in. A process started after that does without the module, or the module does nothing
in it, and the thread in an older one ends when it finds the folder gone.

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
  N <time> <reason>          no samples from here on: "no-gil", "interpreters" or "profiler"
                             (see above), or "closed" (see _Sampler.recover)
  X <time>                   the interpreter reached its normal exit

A full disk can cut a line short. It gets a zero byte at its end before anything else is
written: a line with one is not a whole line. No other line has any.
"""

import _imp
import _signal
import _thread
import _weakref
import gc
import os
import sys
import time
from _functools import partial
from _operator import attrgetter, itemgetter, methodcaller, not_
from itertools import accumulate, chain, compress, count, filterfalse, repeat, starmap, takewhile

SIGN = "whykilled-hook"  # the folder in the record that is there until the run ends
RUN_CHECK = 5.0  # seconds between looks whether the run has ended
PROFILE_CHECK = 0.1  # and whether a profile has
HIGH_FD = 250  # bash uses 255, and macOS allows no number above that by default
NO_FD = 2147483646  # no file ever has this number, and faulthandler takes it for one
UNKNOWN = float("-inf")  # it stays that, whatever is added
REOPEN = 1.0  # seconds after which a program that closed our files is done with that
ARGV_MOST = 256 << 10  # characters of a command line in the record,
NAME_MOST = 4096  # and of the name of a thread, a file or a function
PROFILER = "profiler"
_STATE = {}

# Taken now, because a program may replace them later, as gevent's monkey patching does.
_allocate_lock = _thread.allocate_lock
_get_ident = _thread.get_ident
_get_native_id = getattr(_thread, "get_native_id", lambda: None)
_start_new_thread = _thread.start_new_thread
_start_joinable_thread = getattr(_thread, "start_joinable_thread", None)  # Python 3.13
_ThreadHandle = getattr(_thread, "_ThreadHandle", None)  # 3.13
_set_sentinel = getattr(_thread, "_set_sentinel", None)  # before 3.13
_get_tool = getattr(getattr(sys, "monitoring", None), "get_tool", None)  # 3.12


class _real(object):
    """More of what this module calls, as it is before the program runs.

    Programs put functions of their own in the place of these, as eventlet, pyfakefs and
    freezegun do, for their own calls. The last two also do that to the names which a module
    has for them, but not to those in a class.
    """

    access = os.access
    close = os.close
    dup2 = os.dup2
    fstat = os.fstat
    ftruncate = os.ftruncate
    get_blocking = os.get_blocking
    getpid = os.getpid
    getppid = os.getppid
    lseek = os.lseek
    open = os.open
    read = os.read
    set_blocking = os.set_blocking
    stat = os.stat
    sysconf = os.sysconf
    write = os.write
    sleep = time.sleep
    monotonic = time.monotonic
    time = time.time
    current_frames = getattr(sys, "_current_frames", None)
    isenabled = gc.isenabled
    disable = gc.disable
    enable = gc.enable
    get_threshold = getattr(gc, "get_threshold", None)  # PyPy has none
    set_threshold = getattr(gc, "set_threshold", None)


_ONCE = ((),)  # starmap(function, _ONCE) calls it once, with no arguments
_FIRST = itemgetter(0)
_PLACE = attrgetter("f_code", "f_lineno")
_LIST_ALL = methodcaller("list_all")

# A garbage collection starts in the thread that makes one object too many, or in Python 3.12
# in the one that runs next, and there it calls the finalizers of what it finds. None may
# start in the sampler's thread. So while that is at work, this is how many objects are too
# many. gc.disable() would not do: programs ask gc.isenabled(), to put back later what they
# found, and one that asked at the wrong moment would leave its collector off for good.
_FAR = 20000003
_RAISED = (_FAR, _FAR, _FAR) if sys.version_info[:2] == (3, 12) else (_FAR,)
# Which limits of the program are raised to that: not 0, which turns the collector off, and none
# that is higher. A multiple comes from a program that has read the raised one (see _raised).
_LOW = (range(1, _FAR).__contains__, range(_FAR, 1 << 31, _FAR).__contains__)
_THRESHOLDS = [_real.get_threshold() if _real.get_threshold else None]  # the program's


def _debug(message):
    if os.environ.get("WHYKILLED_DEBUG"):
        try:
            _real.write(2, ("whykilled hook: %s\n" % (message,)).encode("utf-8", "replace"))
        except OSError:
            pass


def _chain(hook_dir):
    """Import the sitecustomize that this module shadowed, if there is one."""
    me = sys.modules.get("sitecustomize")
    if me is None or vars(me) is not globals():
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
    """Make a file of the record, open for appending. Returns (descriptor, device, inode).

    It is opened in the folder that whykilled made. Another user who can write around that one
    may have moved it away, and put a link to any folder of this user in its place.

    The descriptor gets a high number, which no file of the program gets. A program can
    close all descriptors, as daemonising code does, and open files of its own. Those take
    the lowest free numbers, perhaps just when the sampler is about to write to what was
    its own file a moment ago. A program can also run without stdout, for example (`>&-`),
    and what it prints all the same, to the number 1, must not end up in the record.
    """
    path, name = os.path.split(path)
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW | more
    # What the files are is asked by name. By the time that a descriptor could tell, it can be
    # one of the program, if that runs.
    there = _real.stat(path, follow_symlinks=False)
    if not _made_by_whykilled(there):
        raise OSError("%s is not the folder that whykilled made" % (path,))
    folder = _real.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    low = fd = st = None
    try:
        if not _owned(folder, there.st_dev, there.st_ino):
            raise OSError("%s was closed, or replaced" % (path,))
        low = fd = _real.open(name, flags, 0o644, dir_fd=folder)
        st = _real.stat(name, dir_fd=folder, follow_symlinks=False)
        _close([(folder, there.st_dev, there.st_ino)])
        fd = _high(low, st.st_dev, st.st_ino)
        if fd != low:
            _real.dup2(low, fd, False)
            _close([(low, st.st_dev, st.st_ino)])
            if not _owned(fd, st.st_dev, st.st_ino):
                _real.close(fd)
    except BaseException as exc:
        # A signal handler of the program raised, say. What was opened here is not left open.
        try:
            _close([(folder, there.st_dev, there.st_ino)])
            if st is not None:
                _close([(fd, st.st_dev, st.st_ino), (low, st.st_dev, st.st_ino)])
            elif low is not None and (_from_program(exc) or not isinstance(exc, Exception)):
                # Handlers run in the main thread, where this module opens files only as the
                # program starts and in a child just after fork(): `low` is still ours.
                _real.close(low)
        except Exception:
            pass  # what the program gets is what was raised first
        raise
    return fd, st.st_dev, st.st_ino


def _open_again(path, dev, ino):
    """The same in the sampler's thread, for a file that the program has closed.

    The program runs on meanwhile. When it closes every descriptor once more, a file of its own
    can get the number that the one from here has for a moment. No look by fstat() is good for
    long enough then: it lets the program run before it returns. So the file is opened with a mark
    that hardly any other has. O_NONBLOCK means nothing for a regular file.
    """
    there = _real.stat(path, follow_symlinks=False)
    if (there.st_dev, there.st_ino) != (dev, ino):
        raise OSError("%s is not the file that it was" % (path,))
    low = _real.open(path, os.O_WRONLY | os.O_APPEND | os.O_NOFOLLOW | os.O_NONBLOCK)
    fd = _high(low, dev, ino)
    if fd != low:
        copied = _if_marked(low, _real.dup2, low, fd, False)
        if _owned(low, dev, ino):
            _if_marked(low, _real.close, low)
        if copied:
            if _owned(fd, dev, ino):
                _real.set_blocking(fd, True)
            else:
                _real.close(fd)
    return fd, dev, ino


def _if_marked(fd, function, *args):
    """Call the function if this descriptor has the mark of _open_again(). Returns a list with the
    answer, or an empty one.

    get_blocking() keeps the interpreter lock, and all of this is one go of C code. So the program
    does not run between the look and the call.
    """
    marked = map(not_, map(_real.get_blocking, (fd,)))
    try:
        return list(starmap(function, compress((args,), marked)))
    except OSError:  # the program has closed it
        return []


def _high(low, dev, ino):
    """The number that a file which has just been opened as `low` is to get. When there is none
    that is free, it is `low`."""
    for number in range(_highest(), low, -1):
        try:
            used = _real.fstat(number)
        except OSError as exc:
            if _from_program(exc):  # a handler's, which says nothing about the number
                raise
            return number
        if (used.st_dev, used.st_ino) == (dev, ino):
            return number  # a program that embeds Python has ended an interpreter, which left it
    return low


def _made_by_whykilled(there):
    """Is this the folder that whykilled made for the run? On another machine that shares it the
    device can have another number, and in another user namespace its owner. No other user can
    make a folder that belongs to this one."""
    made = _STATE.get("made")
    if made is None:
        return True
    device, inode, owner = made
    return inode == there.st_ino and (device == there.st_dev or owner == there.st_uid)


def _highest():
    """The highest number to use. A process may have fewer files open than that."""
    try:
        most = _real.sysconf("SC_OPEN_MAX")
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
        st = _real.fstat(fd)
    except OSError as exc:
        if _from_program(exc):
            raise
        return False
    return st.st_ino == ino and st.st_dev == dev


def _close(files):
    """Close those of these files, as _open() returned them, that are still ours."""
    for file in files:
        if _owned(*file):
            _real.close(file[0])


def _start_ticks():
    """Linux: when this process started, in clock ticks since the machine did. That tells it
    from a later one with the same pid, whatever happens to the clock."""
    if sys.platform != "linux":
        return None
    fd = None
    try:
        fd = _real.open("/proc/self/stat", os.O_RDONLY)
        return int(_real.read(fd, 4096).rpartition(b")")[2].split()[19])  # field 22
    except (OSError, ValueError, IndexError) as exc:
        if _from_program(exc):
            raise
        return None
    finally:
        if fd is not None:
            _real.close(fd)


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


def _shortened(argv):
    """A command line as it goes into the record: "..." stands for the end of a very long one. A
    file of the record that is too long is not read."""
    left = ARGV_MOST
    for number, text in enumerate(argv):
        left -= len(text) + 1
        if left < 0:
            return argv[:number] + ["..."]
    return argv


def _every_signal():
    """All signals but those that a fault in the thread itself raises."""
    valid = getattr(_signal, "valid_signals", None)
    faults = ("SIGSEGV", "SIGBUS", "SIGFPE", "SIGILL", "SIGABRT", "SIGTRAP", "SIGSYS")
    return set(valid() if valid else range(1, _signal.NSIG)).difference(
        getattr(_signal, name, 0) for name in faults
    )


_SIGNALS = _every_signal()


def _frames():
    """An iterator. It calls sys._current_frames() and gives the result, or gives nothing if
    the process has more than one interpreter.

    Before Python 3.15, that function makes frame objects for the threads of all of them. An
    interpreter with an allocator of its own (Python 3.12) then frees what it did not
    allocate, and the process aborts. A program makes interpreters with one of these two
    modules, and some import the first without making one.

    To be run through in one go: a program can make its first interpreter as soon as it gets
    the lock. In Python 3.12 not even counting them is safe, because one of them can end in
    another thread meanwhile. So there the module alone is enough to give nothing.

    An audit hook of the program is called for sys._current_frames(). One that is written in
    Python can let another thread have the lock, just between the two steps.
    """
    once = _ONCE
    if sys.version_info < (3, 15):
        names = ("_interpreters", "_xxsubinterpreters")
        more = filter(None, map(sys.modules.get, names))
        if sys.version_info[:2] != (3, 12):
            more = map((1).__lt__, map(len, map(_LIST_ALL, more)))
        once = compress(_ONCE, map(not_, map(any, (more,))))
    return starmap(_real.current_frames, once)


def _change(thresholds):
    """An iterator. Running through it sets these thresholds, the one item, if there still are
    the raised ones. A program may have set its own since: another thread can do that between
    any two lines of Python."""
    raised = map(_FAR.__eq__, map(_FIRST, starmap(_real.get_threshold, _ONCE)))
    return starmap(_real.set_threshold, compress(thresholds, raised))


def _lower():
    """An iterator. Running through it gives the program the threshold back that is raised."""
    return iter(()) if _THRESHOLDS[0] is None else _change(_THRESHOLDS)


def _raise(found):
    """An iterator. Running through it raises the threshold, and adds the old ones to `found`."""
    if _THRESHOLDS[0] is None:
        return iter(())
    enabled = []
    low = chain(map(_LOW[0], map(_FIRST, found)), map(_LOW[1], map(_FIRST, found)))  # one at most
    return chain(
        map(enabled.append, starmap(_real.isenabled, _ONCE)),
        starmap(_real.disable, _ONCE),  # because the next step makes an object
        map(found.append, starmap(_real.get_threshold, _ONCE)),
        starmap(_real.set_threshold, compress((_RAISED, _RAISED), low)),
        starmap(_real.enable, compress(_ONCE, enabled)),
    )


def _raised(found):
    """The rest of that, in lines of Python, which may start a collection only after it."""
    if not found:
        return
    known = _THRESHOLDS[0]
    if found[0] != known and (_LOW[0](found[0][0]) or _LOW[1](found[0][0])):
        # A program can also have read the raised one, and set that or a multiple of it later.
        # In between it may have turned the collector off, so a 0 is not taken for its limit.
        _THRESHOLDS[0] = known = tuple(
            [
                old * (now // _FAR) if now and now % _FAR == 0 else now
                for old, now in zip(known, found[0])  # noqa: B905 (for Python 3.7)
            ]
        )
    if len(_RAISED) > 1:
        # Python 3.12 has just dropped the collection that another thread had made due. It
        # looks at all three for that. From here on the first is enough, and what a program
        # reads is as close to the truth as it can be.
        any(_change([(_FAR,) + known[1:]]))


def _meanwhile(*calls):
    """Run through these iterators in the sampler's thread. Returns a list of what each gave.

    They call C functions that wait, read or write, and other threads run while those do. The
    program gets its threshold back for that time. C code does all of this in one go: a
    collection could start in this thread at any line of Python in between.
    """
    found, results = [], [[] for _ in calls]
    taken = list(map(map, [result.append for result in results], calls))
    after = _raise(found)
    try:
        any(chain(_lower(), chain.from_iterable(taken), after))  # each step gives None
    except BaseException:
        any(after)
        raise
    finally:
        _raised(found)
    return results


def _stacks(idents, depth):
    """The stacks of these threads, two or more, each as a list of (code object, line number)
    with the innermost first and no more than `depth` of them. KeyError if one has ended, and
    no stacks at all where _frames() gives nothing.

    While this thread refers to the frame of a function that returns, the local variables of
    that function stay, and they would go in this thread when it lets the frame go. So C code
    takes the frames, goes through them and drops them, all while list() runs.
    """
    taken = map(itemgetter(*idents), _frames())
    first = map(repeat, chain.from_iterable(taken), repeat(1))
    # For each of them: the frame, getattr(frame, "f_back") and so on, up to the None.
    steps = map(chain, first, map(repeat, repeat("f_back"), repeat(depth - 1)))
    frames = map(takewhile, repeat(bool), map(accumulate, steps, repeat(getattr)))
    return list(map(list, map(map, repeat(_PLACE), frames)))


def _passed(lock, timeout):
    """Wait until `lock` is free, and leave it free. False if it is not after `timeout` seconds.

    C code takes it and gives it back in one go. Between two lines of Python a signal handler
    of the program can raise, and the lock would stay locked for good.
    """
    take = partial(lock.acquire, True, timeout)
    return all(map(next, (iter(take, None), iter(lock.release, None))))  # no second item: True


class _Thread(object):
    """A thread that takes no signals, and that can be joined although the threading module
    does not know it.

    With `rests` it rests while a profiler runs (see _wrap_use_tool_id), and it can begin and end
    during that. So all but _main() is C code, which no profiler gets to see.
    """

    def __init__(self, target, rests=True):
        # Called with a function that waits until the thread has to stop, and whether it rested.
        self.target = target
        self.rests = rests
        self.native_id = None
        self.started = []  # gets an item when there is a thread
        self.begun = _allocate_lock()  # held until the thread runs
        self.begun.acquire()
        self.stop = _allocate_lock()  # held until it has to stop
        self.stop.acquire()
        self.asked = False  # to stop
        self.resting = [True]  # empty once it may run Python code
        self.looks = count()  # its next number: how often it has waited for a profile's end
        self.mask = None  # the signals that were blocked before
        # How many seconds a caller waits for the end. On a machine with far more to run than
        # processors a new thread took 2 s before it ran at all.
        self.patience = 10.0
        self.alive = None  # before Python 3.13: held until the interpreter has dropped the thread
        self.handle = _ThreadHandle() if _ThreadHandle is not None else None  # since then

    def start(self):
        # The thread runs through all this in C code, and any() goes on while nothing is true.
        found = []
        work = chain(_raise(found), starmap(self._main, ((found,),)), _lower())
        # By a thread that forked just before there was this one, or during the rest.
        asked = map(getattr, (self,), ("asked",))
        whole = chain(
            self._begin(),
            self._rest(),
            starmap(self.resting.clear, _ONCE),
            chain.from_iterable(compress((work,), map(not_, asked))),
        )
        if self.handle is not None:
            begin = map(partial(_start_joinable_thread, handle=self.handle), (partial(any, whole),))
        else:
            begin = map(_start_new_thread, (any,), ((whole,),))
        # In one go as well: either there is a thread and it is known, or there is none.
        self.started.extend(begin)

    def _begin(self):
        """An iterator. Running through it blocks the signals, and says that the thread runs."""
        calls = [starmap(_signal.pthread_sigmask, ((_signal.SIG_BLOCK, _SIGNALS),))]
        calls.append(starmap(_get_native_id, _ONCE))
        locks = ()
        if self.handle is None:
            calls.append(starmap(_set_sentinel, _ONCE))
            locks = map(getattr, (self,), ("alive",))
        found = []
        return chain(
            _raise(found),  # these make objects
            map(setattr, repeat(self), ("mask", "native_id", "alive"), chain.from_iterable(calls)),
            map(not_, map(methodcaller("acquire"), locks)),
            _change(found),
            starmap(self.begun.release, _ONCE),
        )

    def _rest(self):
        """An iterator. Running through it waits while there is a profiler, and until the thread
        has to stop at most. It makes no object, because the program has its collector as it is."""
        if _get_tool is None or not self.rests:
            return iter(())
        taken = iter(partial(_get_tool, 2), None)
        waits = starmap(self.stop.acquire, repeat((True, PROFILE_CHECK)))
        return map(not_, zip(taken, takewhile(not_, waits), self.looks))  # noqa: B905

    def _main(self, found):
        try:
            _raised(found)
            self.target(self.stop.acquire, next(self.looks) > 0)
        except BaseException as exc:  # what comes after this in the thread has to happen
            _debug("the thread failed: %r" % (exc,))

    def wait_begun(self, timeout):
        """Wait until the thread runs. False if it does not after `timeout` seconds."""
        return _passed(self.begun, timeout)

    def ask_stop(self):
        self.asked = True
        try:
            self.stop.release()
        except RuntimeError:
            pass  # it was asked before

    def ends(self):
        """Wait until the thread has ended. False if it is stuck, as when the disk hangs. Nobody
        waits that long for it again then."""
        if self.join(self.patience):
            return True
        self.patience = 0.5
        return False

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
        self.pid = _real.getpid()
        self.born = round(_real.time(), 3)  # tells it from one before an os.execv()
        self.start_ticks = _start_ticks()
        self.files = ()  # both files of the ring, as _open() returns them
        self.known = ()  # the device and the inode of each
        self.file = None  # the one that is written to now
        self.lost = None  # when it turned out that the program has closed them
        self.reopened = False  # after that
        self.seq = 0
        self.nbytes = 0  # written to it since the start of the segment
        self.size = 0  # and with that, or UNKNOWN when it is not what the position says
        self.torn = False  # the last line in the file lacks its end
        # The end of the last segment start, from the command line on, as JSON text, and
        # what it was made from.
        self.rest = (None, "")
        self.errors = 0
        self.forget()
        # These three change in single steps only, because threads of the program that fork
        # at the same time work on them, and a signal handler can raise between two steps.
        self.threads = {}  # the sampler's thread, as a key, until it is known to have ended
        # What there may be no such thread beside, as keys: the threads of the program that are in
        # a fork right now, and PROFILER for as long as one begins.
        self.holds = {}
        self.starter = {}  # the one of them that starts the sampler's thread after that
        self.ended = None  # the id that the kernel had for the last such thread
        self.begun = None
        self.due = None  # when to take the next sample: one thread hands it on to the next
        self.ident = None
        self.main = _get_ident()  # made in the main thread, or in the only one after a fork
        self.finished = False
        gil = getattr(sys, "_is_gil_enabled", None)
        self.blind = gil is not None and not gil()

    def open_files(self, again=False):
        """Open both files of the ring, and begin a segment. `again`: see recover().

        They stay open, so nothing is opened in the midst of the program's work: a new file
        has a low number for a moment (see _open). Here the program has not begun, or it has
        only just forked.
        """
        self.files = ()
        for which in (0, 1):
            path = os.path.join(self.run_dir, "py-%d.%d" % (self.pid, which))
            if again:
                self.files += (_open_again(path, *self.known[which]),)
            else:
                self.files += (_open(path, os.O_TRUNC),)
        self.known = tuple(file[1:] for file in self.files)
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
            self.lost = _real.monotonic()
            return
        failed = self.torn or again  # a write after the last whole line found no room
        _real.ftruncate(self.file[0], 0)
        self.size = 0
        self.forget()
        self.torn = failed  # so the start begins with the mark of that: it came before
        head = {
            "v": 1,
            "pid": self.pid,
            "ppid": _real.getppid(),
            "seq": self.seq,
            "born": self.born,
            "start": self.start_ticks,
            "t": round(_real.time(), 3),
            "interval": self.interval,
        }
        if self.forked_from is not None:
            head["forked_from"] = self.forked_from
        argv = [str(a) for a in getattr(sys, "orig_argv", getattr(sys, "argv", None)) or []]
        if self.rest[0] != (argv, sys.executable):
            # Made again only when the program has changed them. A long command line takes
            # milliseconds, and a start that found no room is tried again at each sample.
            rest = {
                "argv": _shortened(argv),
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
        """Go on in the other file when this one is full, and try its start again when that
        found no room. This comes before a line is made for the file, which then has a later
        time and refers to what is noted for it."""
        if self.lost is not None or len(self.files) < 2:
            return
        if self.nbytes > self.seg_bytes or self.file is self.files[self.seq & 1]:
            self.next_segment()

    def append(self, data):
        """Write whole lines. The disk may have room for a part of them only, or for none."""
        if self.torn:
            data = b"\0\n" + data
        self.torn = True
        self.appended(data, _real.write(self.file[0], data))

    def appended(self, data, done):
        self.nbytes += done
        self.size += done
        self.torn = done < len(data)
        if self.torn:
            raise OSError("no room for a whole line")

    def write(self, data):
        if self.lost is None:
            if not _owned(*self.file):
                self.lost = _real.monotonic()
                return
            self.append(data)

    def write_and_wait(self, data, stopped, wait):
        """In the sampler's thread: write the lines of a sample, if there are any, and wait
        until the next one is due. Returns what `stopped` says.

        The program has its collector as it is during both, and one go for the two costs less.
        No object may be made before _raise() has run, and fstat() makes one. So what shows
        that the file is still ours is that its position is the end of what was written. An
        error makes objects as well. That is why it goes another way after one.
        """
        fd = self.file[0]
        waits = starmap(stopped, ((True, wait),) if wait > 0 else ())
        if data and (self.torn or self.size < 0):
            self.write(data)
            data = b""
        ours = map(self.size.__eq__, starmap(_real.lseek, ((fd, 0, os.SEEK_CUR),)))
        writes = starmap(_real.write, compress(((fd, data),), ours) if data else ())
        try:
            done, asked = _meanwhile(writes, waits)
        except OSError:
            if _owned(*self.file):
                self.torn = True
                raise
            done, asked = [], []  # the program has closed it
        asked = any(asked)
        try:
            if done:
                self.appended(data, done[0])
            elif data:
                self.write(data)  # which looks whose file it is
                self.size = UNKNOWN
        except OSError:
            if not asked:
                raise
        return asked

    def recover(self):
        """The program has closed our files. Open them again. False if there are none now.

        Daemonising code closes every descriptor and opens files of its own right after that.
        Nothing is opened while it may be at it. When it happens a second time, the files are
        opened only to say that there are no more samples.
        """
        if _real.monotonic() < self.lost + REOPEN:
            return False
        again = self.reopened
        if again:
            self.finished = True
        self.reopened = True
        self.lost = None
        _close(self.files)
        if not self.nbytes and self.file is not self.files[self.seq & 1]:
            # This segment has only its start. It begins once more, in the same file, because the
            # latest stacks are in the other one.
            self.seq -= 1
        try:
            self.open_files(again=True)  # the last segment stays: it has the latest stacks
            if again:
                self.note("closed")
        finally:
            if again:
                _close(self.files)
                _fault_end()
        if again:
            return False
        _fault_setup(self.run_dir, again=True)
        return self.lost is None

    def note(self, reason):
        """Record once that no samples are taken from here on."""
        if self.noted != reason:
            self.begin()
            self.write(b"N %.3f %s\n" % (_real.time(), reason.encode("ascii")))
            self.noted = reason

    def note_profiler(self):
        """Once no thread takes samples because of a profiler. A full disk is not the program's
        concern."""
        if self.finished or not self.rests():
            return
        try:
            self.note(PROFILER)
        except Exception as exc:
            if _from_program(exc):
                raise
            _debug("no note about the profiler: %r" % (exc,))

    def rests(self):
        """Is there no thread, or none that has begun to take samples?"""
        return all([thread.resting for thread in tuple(self.threads)])

    def look(self):
        """The ids of the threads to show, the main thread first, and their stacks. Or None
        while it is not safe to look."""
        me = self.ident
        main = self.main
        while True:
            idents = list(chain.from_iterable(_frames()))
            if not idents:
                return None
            order = [main] if main in idents and main != me else []
            order += [tid for tid in idents if tid != main and tid != me]
            del order[self.max_threads :]
            if not order:
                return order, []
            try:
                # Some more than are shown, for those of this module that are left out.
                stacks = _stacks([me] + order, self.max_depth + 20)
                return (order, stacks[1:]) if stacks else None
            except KeyError:
                pass  # one of them has just ended

    def sample(self, lag=0.0):
        """The lines for the stacks as they are now."""
        self.begin()
        now = _real.time()
        seen = self.look()
        if seen is None:
            self.note("interpreters")
            return b""
        order, stacks = seen
        self.noted = None
        main = self.main
        codes = self.codes
        names = self.names
        active = getattr(sys.modules.get("threading"), "_active", {})
        # In one go: this thread may not be the last to refer to a thread object either.
        titles = list(map(getattr, map(active.get, order), repeat("_name"), repeat(None)))
        max_depth = self.max_depth
        out = []
        parts = []
        for tid, stack, name in zip(order, stacks, titles):  # noqa: B905
            start = 0
            while start < len(stack) and stack[start][0].co_filename == _NAME:
                start += 1  # it waits in this module, for a fork or at the exit
            if start == len(stack):
                continue
            if type(name) is not str:  # none, or what a program has put there
                name = "MainThread" if tid == main else "?"
            if names.get(tid) != name:
                names[tid] = name
                out.append("T " + _json([tid, name[:NAME_MOST]]) + "\n")
            segs = []
            for code, line in stack[start : start + max_depth]:
                ent = codes.get(id(code))
                if ent is None or ent[0] is not code:
                    cid = self.next_id
                    self.next_id = cid + 1
                    # Holding the code object keeps its id() from being reused.
                    ent = codes[id(code)] = (code, str(cid))
                    file, func = code.co_filename[:NAME_MOST], code.co_name[:NAME_MOST]
                    out.append("C " + _json([cid, file, func, code.co_firstlineno]) + "\n")
                segs.append(ent[1] + ":" + str(line or 0))
            if len(stack) > start + max_depth:
                segs.append("+")
            parts.append(str(tid) + "=" + ",".join(segs))
        body = " ".join(parts)
        if lag >= 0.05:
            out.insert(0, "L %.3f\n" % lag)
        if body == self.last_body and len(out) <= (lag >= 0.05):
            out.append("= %.3f\n" % now)
        else:
            self.last_body = body
            out.append("S %.3f %s\n" % (now, body))
        return "".join(out).encode("ascii", "backslashreplace")

    def run(self, stopped, rested):
        """Take a sample whenever one is due, until asked to stop.

        A program that forks more often than samples are due stops this thread before each
        of them. So a sample that is due is taken first, and then the thread stops.
        """
        self.ident = _get_ident()
        interval = self.interval
        clock = _real.monotonic
        # Not late before this thread was started, and not because of a profiler.
        due = max(self.due, clock() if rested else self.begun)
        wait = due - clock()
        look = clock() + RUN_CHECK
        data = b""  # the lines of the last sample
        while True:
            try:
                asked = self.write_and_wait(data, stopped, wait)
                if data:
                    self.errors = 0
                data, wait = b"", interval
                if asked or self.finished:
                    return
                now = clock()
                if now >= look:
                    look = now + RUN_CHECK
                    # access() makes no object, as stat() does, but it does not say why it failed.
                    there = _meanwhile(starmap(_real.access, ((_STATE["sign"], os.F_OK),)))
                    if there == [[False]] and _run_over():
                        self.finished = True
                        return
                lag = now - due
                # Counted from here: native code may take the lock while the sample is written.
                due = self.due = now + interval
                if self.lost is None or self.recover():
                    data = self.sample(lag)
            except Exception as exc:  # the sampler must never disturb the program
                data, wait = b"", interval
                self.forget()
                self.errors += 1
                if self.errors == 1:
                    _debug("sample failed: %r" % (exc,))
                if self.errors >= 50 and not isinstance(exc, OSError):
                    return  # else the disk is full, and can have room again

    def start(self):
        if self.blind:
            self.note("no-gil")
            return
        if _get_tool is not None and _get_tool(2) is not None:
            self.note_profiler()  # the thread rests first
        self.begun = _real.monotonic()  # the thread itself may have to wait for the lock
        if self.due is None:
            self.due = self.begun + self.interval
        thread = _Thread(self.run)
        self.threads[thread] = None
        if self.holds:  # since resume() has looked
            self.threads.pop(thread, None)
            return
        try:
            thread.start()
        except RuntimeError as exc:
            # At a limit, as with `ulimit -u`. The interpreter itself refuses it at its shutdown.
            if str(exc) == "can't start new thread" and not _from_program(exc):
                self.note("no-thread")
            raise
        finally:
            if not thread.started:  # for that reason, or because a signal handler raised
                self.threads.pop(thread, None)
        # It blocks its signals first of all. From then on none meant for the program can
        # go to it. And faulthandler shows no stack of any thread (Python 3.14) if the
        # program crashes while there is one that does not run yet.
        thread.wait_begun(1.0)

    def pause(self, hold=None):
        self.holds[hold or _get_ident()] = True
        for thread in tuple(self.threads):
            thread.ask_stop()
            if thread.ends():
                self.ended = thread.native_id
                self.threads.pop(thread, None)
            # else it is stuck, and resume() must not start a second one beside it
        if hold is None:  # for a fork
            _wait_gone(self.ended)
            self.ended = None

    def resume(self, hold=None):
        me = _get_ident()
        self.holds.pop(hold or me, None)
        for thread in tuple(self.threads):
            if not thread.asked:
                # It is new already. Another thread of the program that forked has started it,
                # or this one did when a signal handler raised.
                thread.wait_begun(1.0)
                return
            if not thread.ends():
                _debug("sampler did not stop for a fork; stack samples end here")
                return
            self.threads.pop(thread, None)
        if self.blind:
            return  # there never is a thread
        while not (self.threads or self.finished or self.holds):
            # Two threads that have just forked can both get here. One of them goes on, and
            # looks again afterwards: the other may have forked once more in the meantime.
            if self.starter.setdefault(0, me) != me:
                return
            try:
                if not self.threads:
                    self.start()
            finally:
                self.starter.pop(0, None)

    def make_way(self):
        """A profiler has the number 2, and starts when this is done. Have the thread rest until
        nobody has that number. One that rests stays so, but one that takes samples has to end,
        because its functions would return beside the profiler."""
        if self.blind:
            return
        if not (self.threads and self.rests()):
            self.pause(hold=PROFILER)
            _resume(self, PROFILER)
        self.note_profiler()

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
                thread.ends()  # a sample takes microseconds
            except BaseException:  # Ctrl-C while waiting: not this module's to report
                pass
        if over:
            return
        try:
            self.begin()
            self.write(b"X %.3f\n" % _real.time())
        except Exception:
            pass


def _wait_gone(tid, patience=10.0):
    """Wait until the kernel has dropped the OS thread `tid`, which the interpreter is done with.

    Since Python 3.12 a fork warns when the kernel counts more than one thread, and it
    counts one that has been joined for a moment longer: for microseconds as a rule, and for
    a second or more on a machine with far more to run than processors. Nothing but that
    can keep the thread, so this has more patience than join().
    """
    if tid is None or sys.version_info < (3, 12):
        return
    if _real.access("/proc/self/task", os.F_OK):
        task = "/proc/self/task/%s" % (tid,)
        deadline = _real.monotonic() + patience  # it only has to be scheduled once more
        while _real.access(task, os.F_OK) and _real.monotonic() < deadline:
            _real.sleep(0.0001)
    elif sys.version_info < (3, 13):
        _real.sleep(0.002)  # no /proc to look at, and join() does not wait for the OS thread


def _run_over():
    """Has the run ended that this process was started in?"""
    try:
        _real.stat(_STATE["sign"])
    except OSError as exc:
        if _from_program(exc):
            raise
        # Gone, or no permission to look, as after os.setuid().
        return isinstance(exc, FileNotFoundError)
    return False


def _from_program(exc):
    """Was it raised by a signal handler of the program that ran in the midst of this
    module's code? Such an exception is the program's, and must get there."""
    trace = exc.__traceback__
    while trace is not None and trace.tb_frame.f_globals is globals():
        trace = trace.tb_next
    return trace is not None  # else it was raised here, or by C code that was called from here


def _first_start(sampler):
    """Start the sampler in a process that it is new in. The rest of this module works for the
    process even if it gets no thread, and after a fork another one may."""
    try:
        sampler.start()
    except RuntimeError as exc:
        if _from_program(exc):
            raise
        _debug("no thread for the sampler: %r" % (exc,))


def _resume(sampler, hold=None):
    """Start the sampler after a fork or a profile."""
    try:
        sampler.resume(hold)
    except Exception as exc:
        if _from_program(exc):
            raise
        _debug("could not start again: %r" % (exc,))


def _start_in_child(old):
    """Sample the child that `old`, the sampler of the parent, was copied into.

    A signal handler of the program can raise in here, and then this runs once more. Each
    step is marked as done in one go, so the second run goes on where the first one stopped.
    """
    any(_lower())  # the thread of the parent may have been at work
    try:
        new = _STATE.get("sampler")
        if new is None or new.pid != _real.getpid():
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
                _first_start(new)
            new.steps_left = 1
        if new.steps_left == 1:
            _fault_setup(new.run_dir, forked=True)
            new.steps_left = 0
    except Exception as exc:
        if _from_program(exc):
            raise
        _debug("could not start in forked child: %r" % (exc,))
        new = _STATE.get("sampler")
        if new is not None and new.pid == _real.getpid() and new.steps_left == 3:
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
    if _real.getpid() == sampler.pid:
        _resume(sampler)
    else:
        _WRAPPED.clear()  # the other threads are not in this process
        _start_in_child(sampler)


def _looks_like(wrapper, real):
    for name in ("__module__", "__name__", "__qualname__", "__doc__"):
        try:
            setattr(wrapper, name, getattr(real, name))
        except (AttributeError, TypeError):
            pass
    wrapper.__wrapped__ = real
    return wrapper


def _wrap_fork(real, only_with_callable=False):
    """A function that forks, with the sampler stopped before and started after.

    A fork from a process with one thread is the safe kind, and Python 3.12 and later warn
    about the other kind. The sampler must not change which kind the program's fork is.
    The same goes for os.unshare and os.setns, which refuse some of their work in a process
    with several threads.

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
            sampler.pause()
            _WRAPPED[_get_ident()] = None
            return _call_from(caller, real, args, kwargs)
        finally:
            try:
                _forked(sampler)
            except BaseException:  # a handler raised before that was done
                _forked(sampler)
                raise

    return _looks_like(fork, real)


def _wrap_use_tool_id(tools):
    """Python 3.12 and later: have the sampler's thread rest while a profiler runs. `tools` is
    sys.monitoring.

    cProfile gets the function calls of all threads, and takes them for those of one. When a
    function of the sampler returned, it took the one that the program was in to be over. A
    profiler claims the number 2 before it begins, and gives it back at its end. That end is
    left as it is, and the thread looks for it. Python code in there, as of a wrapper, would let
    a signal handler of the program raise before the profiler has stopped, or another thread
    start one.

    A handler can raise in here too. Then the profiler does not start, and what was raised comes
    out of the call that starts it. But cProfile of Python 3.12 and 3.13 makes a ValueError of
    that.
    """
    use, free = tools.use_tool_id, tools.free_tool_id

    def use_tool_id(*args):
        sampler = _STATE.get("sampler")
        if sampler is None or args[:1] != (2,):
            return use(*args)
        claimed = []
        try:
            claimed.extend(starmap(use, (args,)))
            sampler.make_way()
        except BaseException:  # another profiler has the number, or a handler raised
            if claimed:
                free(2)
                try:
                    _resume(sampler, PROFILER)
                except BaseException:  # a handler raised before that was done
                    _resume(sampler, PROFILER)
                    raise
            raise

    tools.use_tool_id = _looks_like(use_tool_id, use)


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
    if sampler is not None and sampler.pid == _real.getpid():
        sampler.mark_exit()


class _FaultFile(object):
    """What faulthandler gets as its file. It keeps this object for as long as it writes
    there. When the program calls faulthandler.enable() or disable() itself, the object goes,
    and a weak reference to it shows that the setting is the program's now."""

    def __init__(self, fd):
        self.fd = fd

    def fileno(self):
        return self.fd


def _fault_enable(stream):
    """faulthandler.enable(), which on Linux must not be called by the main thread first.

    The thread that calls it first gets a small second stack for signal handlers, so that a crash
    can be noted when its own stack is full. From then on Python's handlers of all other signals
    run there too, and it has room for about five of them. When more kinds of signals are due at
    the same moment, as after a while without a processor, the kernel ends the process with
    SIGSEGV, or on arm64 they overwrite other memory. The main thread takes the signals of the
    program. So a thread that takes none gets that stack, and ends. The price is that nothing is
    noted when the stack of the main thread is full. Before Python 3.10 its handlers did not run on
    a second stack.
    """
    import faulthandler

    enable = partial(faulthandler.enable, file=stream, all_threads=True)
    linux = sys.platform.startswith("linux")
    if _STATE.get("fault_stack") or not linux or sys.version_info < (3, 10):
        enable()
        return
    thread = _Thread(lambda stopped, rested: enable(), rests=False)
    try:
        thread.start()
    except RuntimeError as exc:  # no more threads are allowed, as under `ulimit -u`
        if _from_program(exc):
            raise
        enable()  # a crash is likelier there than so many signals at one moment
    else:
        while not thread.ends():
            pass
        _wait_gone(thread.native_id)
    _STATE["fault_stack"] = faulthandler.is_enabled()


def _fault_setup(run_dir, forked=False, again=False):
    """Send faulthandler's crash tracebacks to fault-<pid>.txt, unless the program set it up.
    `forked`: in a child of the program. `again`: in the sampler's thread, see recover()."""
    if not _STATE.get("fault_wanted"):
        return
    try:
        import faulthandler

        stream, file = _STATE.get("fault") or (None, None)
        if stream is None:
            if again:
                return  # there was none
            taken = faulthandler.is_enabled()
        else:
            taken = stream() is None
            if not (taken or forked) and _owned(*file):
                return
        if taken:
            _STATE["fault_wanted"] = False  # it stays as the program wants it
            _fault_end()
            return
        # There is none yet, or it is closed by the program, or inherited through a fork. When
        # it is enabled already, enable() only changes the file. A disable() before that would
        # put back what SIGABRT and the like did at the start of the program, which may have
        # set a handler of its own since.
        old, path = file, os.path.join(run_dir, "fault-%d.txt" % _real.getpid())
        file = _open_again(path, *old[1:]) if again else _open(path)
        stream = _FaultFile(file[0])
        _STATE["fault"] = (_weakref.ref(stream), file)
        _fault_enable(stream)
        if old not in (None, file):  # the same if this was interrupted after _open() before
            _close([old])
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

        # disable() would undo more than that, see _fault_setup().
        faulthandler.enable(file=_FaultFile(NO_FD), all_threads=True)
    _close([file])


def _line_buffer(pipes):
    """Make stdout line-buffered where it leads to whykilled, so that a kill does not lose the
    last lines. `pipes` has the device and the inode of each pipe that whykilled reads.

    A file is left as it is, and so is a pipe to another program of the job. That program may
    stop reading early, as `grep -q` does. A program that writes line by line then meets a
    broken pipe where one that writes everything as it ends does not."""
    stream = getattr(sys, "stdout", None)
    try:
        if stream is None or stream.line_buffering:
            return
        found = _real.fstat(stream.fileno())
        if "%d:%d" % (found.st_dev, found.st_ino) in pipes:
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
    _STATE["sign"] = os.path.join(run_dir, SIGN)
    if _run_over():
        return
    env = os.environ
    made = env.get("WHYKILLED_RUN_FOLDER")  # its device, inode and owner
    _STATE["made"] = [int(number) for number in made.split(":")] if made else None
    pipes = env.get("WHYKILLED_LINEBUF", "").split()
    if pipes:
        _line_buffer(pipes)
    if not _main_interpreter():
        return
    _STATE["fault_wanted"] = env.get("WHYKILLED_FAULTHANDLER") == "1"
    _fault_setup(run_dir)
    interval = _number("WHYKILLED_STACK_INTERVAL", "0.1", 0.0)
    if interval <= 0 or _real.current_frames is None:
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
    _first_start(sampler)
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
        for name in ("fork", "forkpty", "unshare", "setns"):
            if hasattr(os, name):
                setattr(os, name, _wrap_fork(getattr(os, name)))
    if _get_tool is not None:
        _wrap_use_tool_id(sys.monitoring)


def _boot(hook_dir):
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


# Its functions run in the program now and then, around a fork. For a tool like coverage.py
# they would be a part of the program, in a file that it finds deleted later. Such tools leave
# out what is in no file, and they know that by a name like this one, as "<string>" is.
_NAME = "<whykilled hook>"
_HOME = os.path.dirname(os.path.abspath(__file__))
del __file__
_imp._fix_co_filename(sys._getframe().f_code, _NAME)
_boot(_HOME)
