"""whykilled in-process hook: a stack sampler for Python processes.

`whykilled run` copies this file into the run's record directory and puts that copy
first on PYTHONPATH, so every Python interpreter started under it imports this module
as `sitecustomize`, and any bytecode cache it writes goes into the record, not into
the installed package. The module then

  1. takes its own directory off sys.path and imports the `sitecustomize` that
     would have loaded without it, so an existing one keeps working;
  2. starts one daemon thread that appends the current Python stacks to a small
     two-file ring (py-<pid>.0 and py-<pid>.1) in WHYKILLED_RUN_DIR;
  3. points faulthandler at fault-<pid>.txt and makes stdout line-buffered,
     when the supervisor asks for either.

The thread is stopped around every os.fork(), so a program that forks while it has
one thread still forks with one thread. On Python 3.13, os.fork and os.forkpty are
wrapped so that the thread starts again after the fork call has returned. At a normal
exit the thread is stopped and has ended before the interpreter finalizes.

It uses the standard library only, keeps to syntax that Python 3.7 accepts and
does nothing when WHYKILLED_RUN_DIR is unset.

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
  X <time>                   the interpreter reached its normal exit
"""

import os
import sys

_STATE = {}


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


def _owned(fd, dev, ino):
    """True when `fd` still refers to the file this module opened."""
    if fd < 0:
        return False
    try:
        st = os.fstat(fd)
    except OSError:
        return False
    return st.st_ino == ino and st.st_dev == dev


class _Sampler(object):
    def __init__(self, run_dir, interval, seg_bytes, max_depth, max_threads, forked_from=None):
        self.run_dir = run_dir
        self.interval = interval
        self.seg_bytes = seg_bytes
        self.max_depth = max_depth
        self.max_threads = max_threads
        self.forked_from = forked_from
        self.pid = os.getpid()
        self.fd = -1
        self.dev = -1
        self.ino = -1
        self.seq = 0
        self.nbytes = 0
        self.codes = {}
        self.names = {}
        self.next_id = 0
        self.last_body = None
        self.errors = 0
        self.thread = None
        self.stop = None
        self.ident = None
        self.finished = False

    def open_segment(self, close_old=True):
        path = os.path.join(self.run_dir, "py-%d.%d" % (self.pid, self.seq & 1))
        flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_APPEND
        fd = os.open(path, flags, 0o644)
        st = os.fstat(fd)
        old = self.fd
        if close_old and _owned(old, self.dev, self.ino):
            try:
                os.close(old)
            except OSError:
                pass
        self.fd, self.dev, self.ino = fd, st.st_dev, st.st_ino
        self.codes = {}
        self.names = {}
        self.next_id = 0
        self.last_body = None
        head = {
            "v": 1,
            "pid": self.pid,
            "ppid": os.getppid(),
            "seq": self.seq,
            "t": round(time.time(), 3),
            "interval": self.interval,
            "argv": list(getattr(sys, "orig_argv", None) or getattr(sys, "argv", None) or []),
            "exe": sys.executable,
            "py": "%d.%d.%d" % tuple(sys.version_info[:3]),
        }
        if self.forked_from is not None:
            head["forked_from"] = self.forked_from
        data = ("H " + json.dumps(head) + "\n").encode("ascii", "backslashreplace")
        os.write(fd, data)
        self.nbytes = len(data)
        self.seq += 1

    def write(self, text):
        data = text.encode("ascii", "backslashreplace")
        if not _owned(self.fd, self.dev, self.ino):
            # The program closed our descriptor (os.closerange, daemonising code) and the
            # number may now belong to one of its own files. Never write to it: start a
            # fresh segment, and drop this sample because its code ids are gone.
            self.fd = -1
            self.open_segment(close_old=False)
            _fault_setup(self.run_dir)
            return
        os.write(self.fd, data)
        self.nbytes += len(data)
        if self.nbytes > self.seg_bytes:
            self.open_segment()

    def sample(self, lag=0.0):
        now = time.time()
        frames = sys._current_frames()
        me = self.ident
        main = threading.main_thread().ident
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
        active = getattr(threading, "_active", {})
        max_depth = self.max_depth
        dumps = json.dumps
        out = []
        parts = []
        for tid in order:
            frame = frames[tid]
            thread = active.get(tid)
            name = thread.name if thread is not None else "?"
            if names.get(tid) != name:
                names[tid] = name
                out.append("T " + dumps([tid, name]) + "\n")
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
                    out.append(
                        "C "
                        + dumps([cid, code.co_filename, code.co_name, code.co_firstlineno])
                        + "\n"
                    )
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

    def run(self):
        self.ident = threading.get_ident()
        wait = self.stop.wait
        interval = self.interval
        clock = time.monotonic
        due = clock() + interval
        while not wait(interval):
            now = clock()
            lag = now - due
            due = now + interval
            try:
                self.sample(lag)
                self.errors = 0
            except Exception as exc:  # the sampler must never disturb the program
                self.errors += 1
                if self.errors == 1:
                    _debug("sample failed: %r" % (exc,))
                if self.errors >= 50:
                    return

    def start(self):
        self.stop = threading.Event()
        thread = threading.Thread(target=self.run, name="whykilled-sampler")
        thread.daemon = True
        self.thread = thread
        thread.start()

    def pause(self):
        thread = self.thread
        if thread is None:
            return
        self.stop.set()
        thread.join(1.0)
        if thread.is_alive():
            return  # stuck somewhere: resume() must not start a second sampler beside it
        self.thread = None
        _wait_gone(thread)

    def resume(self):
        thread = self.thread
        if thread is not None:
            thread.join(0.5)
            if thread.is_alive():
                _debug("sampler did not stop for a fork; stack samples end here")
                return
            self.thread = None
        if not self.finished:
            self.start()

    def mark_exit(self):
        """Stop the thread for good, wait for it to end, then note the normal exit.

        The thread must not wake up while the interpreter finalizes: a daemon thread that
        takes the interpreter lock again just as its thread state is freed can crash the
        process (Python 3.12 on macOS, SIGSEGV in take_gil after `python -c pass`).
        """
        if self.finished:
            return
        self.finished = True
        thread = self.thread
        if self.stop is not None:
            self.stop.set()
        if thread is not None and thread is not threading.current_thread():
            try:
                thread.join(1.0)  # a sample takes microseconds; a stuck one may not hold up exit
            except BaseException:  # Ctrl-C while waiting: not this module's to report
                pass
        try:
            self.write("X %.3f\n" % time.time())
        except Exception:
            pass


def _wait_gone(thread):
    """Wait until the OS thread behind a joined Thread has really ended.

    Before Python 3.13, join() returns once the thread has released its interpreter
    state, a moment before the OS thread ends. Python 3.12 counts OS threads when it
    forks and warns when there is more than one, so a fork right after join() could
    still count this thread.
    """
    if sys.version_info[:2] != (3, 12):
        return
    tid = getattr(thread, "native_id", None)
    task = "/proc/self/task/%s" % (tid,)
    if tid and os.path.isdir("/proc/self/task"):
        deadline = time.monotonic() + 0.1
        while os.path.exists(task) and time.monotonic() < deadline:
            time.sleep(0.0001)
    else:
        time.sleep(0.002)  # no /proc to look at: a thread ends within microseconds


def _before_fork():
    sampler = _STATE.get("sampler")
    if sampler is not None:
        # A fork from a single-threaded process is the safe kind, and Python 3.12+ warns
        # about the other kind. Stop the thread so this module does not change which
        # kind the program's fork is.
        sampler.pause()


def _after_fork_parent():
    if _IN_FORK:
        return  # _wrap_fork restarts the sampler once the fork call has returned
    sampler = _STATE.get("sampler")
    if sampler is not None:
        try:
            sampler.resume()
        except Exception as exc:
            _debug("could not restart after fork: %r" % (exc,))


_IN_FORK = []  # one entry for each fork running through _wrap_fork


def _wrap_fork(real):
    """os.fork or os.forkpty, with the sampler restarted after the call returns.

    Python 3.13 counts threads for its fork warning after the at-fork hooks have run,
    so a sampler restarted in the after_in_parent hook would make every fork warn.
    """

    def fork(*args, **kwargs):
        _IN_FORK.append(True)
        try:
            result = real(*args, **kwargs)
        except BaseException:
            _IN_FORK.pop()
            _after_fork_parent()
            raise
        _IN_FORK.pop()
        pid = result[0] if isinstance(result, tuple) else result
        if pid != 0:
            _after_fork_parent()
        return result

    for name in ("__module__", "__name__", "__qualname__", "__doc__"):
        try:
            setattr(fork, name, getattr(real, name))
        except (AttributeError, TypeError):
            pass
    fork.__wrapped__ = real
    return fork


def _after_fork_child():
    old = _STATE.get("sampler")
    if old is None:
        return
    try:
        if _owned(old.fd, old.dev, old.ino):
            os.close(old.fd)
        new = _Sampler(
            old.run_dir,
            old.interval,
            old.seg_bytes,
            old.max_depth,
            old.max_threads,
            forked_from=old.pid,
        )
        _STATE["sampler"] = new
        new.open_segment()
        new.start()
        _fault_setup(old.run_dir, forked=True)
    except Exception as exc:
        _STATE["sampler"] = None
        _debug("could not start in forked child: %r" % (exc,))


def _at_exit():
    sampler = _STATE.get("sampler")
    if sampler is not None and sampler.pid == os.getpid():
        sampler.mark_exit()


def _fault_setup(run_dir, forked=False):
    """Send faulthandler's crash tracebacks to fault-<pid>.txt, unless the program set it up."""
    if not _STATE.get("fault_wanted"):
        return
    try:
        import faulthandler

        old = _STATE.get("fault")
        if old is not None:
            if not forked and _owned(old[0], old[1], old[2]):
                return
            # Ours, but closed by the program or inherited through fork: point it elsewhere.
            faulthandler.disable()
            if forked and _owned(old[0], old[1], old[2]):
                os.close(old[0])
        elif faulthandler.is_enabled():
            return
        path = os.path.join(run_dir, "fault-%d.txt" % os.getpid())
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        st = os.fstat(fd)
        faulthandler.enable(file=fd, all_threads=True)
        _STATE["fault"] = (fd, st.st_dev, st.st_ino)
    except Exception as exc:
        _debug("faulthandler not set up: %r" % (exc,))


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
    return max(value, lowest)


def _start(run_dir):
    global json, threading, time

    if _STATE.get("started"):
        return
    _STATE["started"] = True
    env = os.environ
    if env.get("WHYKILLED_LINEBUF") == "1":
        _line_buffer()
    _STATE["fault_wanted"] = env.get("WHYKILLED_FAULTHANDLER") == "1"
    _fault_setup(run_dir)
    interval = _number("WHYKILLED_STACK_INTERVAL", "0.1", 0.0)
    if interval <= 0 or not hasattr(sys, "_current_frames"):
        return
    import atexit
    import json
    import threading
    import time

    sampler = _Sampler(
        run_dir,
        max(interval, 0.001),
        int(_number("WHYKILLED_STACK_BYTES", "65536", 4096)),
        int(_number("WHYKILLED_STACK_DEPTH", "100", 1)),
        int(_number("WHYKILLED_STACK_THREADS", "64", 1)),
    )
    sampler.open_segment()
    _STATE["sampler"] = sampler
    sampler.start()
    atexit.register(_at_exit)
    if hasattr(os, "register_at_fork"):
        os.register_at_fork(
            before=_before_fork,
            after_in_parent=_after_fork_parent,
            after_in_child=_after_fork_child,
        )
        if sys.version_info[:2] == (3, 13):
            for name in ("fork", "forkpty"):
                if hasattr(os, name):
                    setattr(os, name, _wrap_fork(getattr(os, name)))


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
