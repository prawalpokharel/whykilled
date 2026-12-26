# whykilled in detail

The [README] has the overview. This page has the rest: where the records are, how signals,
terminals and output are handled, what is recorded, how the report decides, more limits, and
what it costs.

## Records

A record is a folder in `whykilled-runs`, under `~/.local/state/whykilled`, or under
`$XDG_STATE_HOME/whykilled` where that is set. `--dir` or `WHYKILLED_DIR` moves them. The last
20 runs of each user are kept, and more where a link leads to them (see below). whykilled lists
only the folders it made: each has a run id for a name and a `meta.json` that whykilled wrote.
In an old one it deletes the files that it made there, by their names, and the `.DS_Store` of the
Finder, and then the folder when nothing else is in it. When several machines share the folder, an
unfinished run of another machine is kept until nothing has been written to it for a day.

When the folder cannot be written, as on a read-only root, the record goes to
`whykilled-<uid>` under `$TMPDIR`, or `/tmp`, and whykilled says so. When that fails too, or
when fewer than 25 files can be open at once (`ulimit -n`), the command runs without a
record.

Only root and the user who started a run can read its record. A container that runs as root
leaves records in a shared folder that other users of the host cannot read, and
`whykilled why` names them.

Other users who can write to the folder of the records, or to one on the way there, can move a
record away or put one of their own in its place. A volume that containers share can be such a
folder. whykilled then loads no code from there, overwrites no files, and deletes none but those
named above. It writes the record into no folder that has anything in it, or that others can get
into. When the folder of the run was moved, replaced or deleted during the run, the report at the
end says so.

Another user can also have put a link there. So where a link leads to the records, whykilled
counts and deletes only runs that were recorded under the same path. whykilled 0.1.0 did not
record the path, so its runs behind a link stay until you delete them.

whykilled makes `whykilled-runs` so that only its owner can write to it. Inside a folder that is
shared in the Finder, those who can write to that one can write to it too. When another user names
the same folder, the record goes to the temporary one, as above. When several users are to keep
their runs in one place, make it for them beforehand with `mkdir -m 1777 whykilled-runs`, in a
folder that only you can write to. Then only you and root can move or delete the runs of others.

A record can name any file as the source of the job. So a report shows source lines only from a
record that nobody but the user who asks, or root, can have written.

What is said here about other users needs a disk that keeps owners and modes. One with exFAT
does not.

The report at the end of a run shows the last 5 lines of output, `whykilled why` shows 15,
and `whykilled why --lines N` shows N.

`whykilled why` also works while a job runs, and shows its latest state. The processes of a
job in another container, or on another machine that shares the folder, cannot be looked up.
Such a run counts as running as long as its record grows, and `whykilled list` marks it
`running?`. It counts as over after 5 seconds without a new entry in another container, and
after 90 seconds on another machine, or later with a long `--interval`.

A record stays small: at most 2400 memory samples (older ones are thinned out), the last
few hundred signals and stops of the command, two 64 KiB segments of output, and two of stacks
for each Python process, which each begin with its command line. Of a very long command line,
the first 262,144 characters are kept. Of the processes that have ended, the last 32 that left
a stack are kept, and all those that ended in the last 10 seconds.

A job can fill the disk that its record is on. whykilled then keeps the latest entries in
memory, up to 16 KiB for each log, and writes them after the end of the command into 64 KiB
that it had set aside. A stop request goes into a part of that room at once, because a kill
can follow it. Stacks that find no room are lost, and the stack record marks the place. The
report says when the disk last had no room for whykilled's samples. It puts an old last stack
down to the disk when such a mark comes after it, or, if nothing of the stack record comes
after it, when whykilled had no room at that time either.

## Kills that take whykilled too

`docker kill` ends every process of a container at once. So does an out-of-memory kill when
`memory.oom.group` is 1 for the container's cgroup, and the kubelet sets that on cgroup v2
unless [singleProcessOOMKill] is on. There is no report then, and the record has no exit
entry. When it is on a volume, `whykilled why` reads it later.

For a container that Kubernetes starts again after a failure, a volume of the pod is enough.
The one in [examples/pod.yaml] runs `whykilled why` before the job, so the log of each attempt
begins with the report about the one before. Its image has to be on the node already, and the
file says how to put it there. This pod ran out of memory:

```console
$ kubectl apply -f examples/pod.yaml
pod/leak created
$ kubectl get pod leak
NAME   READY   STATUS    RESTARTS     AGE
leak   1/1     Running   1 (6s ago)   18s
$ kubectl logs leak --previous --tail 3
holding 230 MiB
holding 232 MiB
holding 234 MiB
$ kubectl logs leak
whykilled: waiting a moment to see whether this run still writes to its record
whykilled: `python leak.py 2`: the record stops after 11.9 s with no exit entry

Likely cause: cgroup out-of-memory kill  [confidence: medium]
  The cgroup was at its memory limit when the record stops. A group OOM kill that took every
  process, whykilled included, fits this.

Evidence
  - the record stops at 08:21:48.954 with no exit entry: whykilled was stopped, so the end itself
    was not observed
  - whykilled has the kernel kill the command when whykilled dies (PR_SET_PDEATHSIG), so the command
    ended with it, even if only whykilled was killed. A command that runs as another user, as with
    `sudo`, is the exception: it may have run on
  - at the last sample the cgroup's memory outside the page cache was at 100% of its limit
  - /proc/vmstat oom_kill has risen from 0 to 5 since the last sample: the kernel's OOM killer has
    acted on this machine in the 5.23 s up to now
  - memory.oom.group is 1: on an OOM the kernel kills every process of this cgroup together, which
    stops whykilled too
```

For a record that just stops, `whykilled why` goes by the last memory samples, and by what the
kernel has counted and logged since. The second takes the same machine, not restarted in
between:

- When the machine's count of out-of-memory kills has not moved, the kernel did not kill the job
  for memory, and the report says so. It says so too when the kernel log puts all of these kills
  down to other processes, or to a time more than a minute after the record stops.
- When the job was at its limit, or growing so fast that it would have been there before the
  next sample, the report calls it an out-of-memory kill. The confidence is medium when there
  was one on the machine within a minute, or when `memory.oom.group` is 1, and low otherwise.
- A job that takes the rest of its memory in one go leaves no sign of that in the samples. When
  `memory.oom.group` is 1 and there was such a kill within a minute, the report calls that an
  out-of-memory kill too, with medium confidence. Otherwise it says that everything was stopped
  at once, and that an out-of-memory kill is possible as well.
- The kernel log names the process that was killed. Where it can be read, and the job was not in
  a container, the confidence is high.

`kubectl describe pod` and `docker inspect` show `OOMKilled` after such a kill. Docker misses
some of them: on three GitHub machines it said `false` after 6 of 360
([recorded/docker_oomkilled.log]).

In a systemd service the kernel kills one process, and systemd then sends SIGTERM to the others
(`OOMPolicy=stop`, the default). Since version 253 it does the same in a scope. When the killed
process was a child of the command, the end of the job looks like a stop request. So whykilled
reads the counters when such a request comes. If the first out-of-memory kill of the run came
right before it, the report gives that as the cause, with medium confidence, and says that a
stop request followed.

whykilled needs some memory to deal with the SIGTERM. The memory of the killed process may not be
free yet, and then the kernel may kill whykilled as well. So whykilled keeps 1 MiB ready, and
gives it back when a stop signal comes. [recorded/systemd_scope.log] has 1350 runs with a limit of
100 MiB. The kernel killed whykilled as well in 3 of the 900 on Ubuntu 24.04 and 26.04, and in
none of the 450 on Ubuntu 22.04, whose systemd 249 sends no SIGTERM in a scope. That was most
frequent where the kernel had killed the command itself, on 26.04: 2 of 150. The report named the
out-of-memory kill every time.

With `whykilled run -- systemd-run --scope ...` the command moves to such a scope, and whykilled
stays outside. The report still names an out-of-memory kill there, by the kernel log or the
machine's counter, but it has neither the memory nor the limit of that scope. Start whykilled
inside, as `systemd-run --scope ... whykilled run -- python train.py`, and it has both.

## Signals and the terminal

whykilled passes SIGTERM, SIGINT, SIGHUP, SIGQUIT, SIGUSR1, SIGUSR2, SIGALRM and SIGXCPU on,
so that each process of the job gets the signals it would get without whykilled:

- A signal to whykilled alone, as `docker stop` sends it, goes to the command alone.
- A signal to whykilled's process group goes to the command's process group.
- A sender that signals every process, one after the other, has reached the command
  already, and whykilled passes nothing on.

The kernel does not say how a signal was addressed. whykilled finds out with one or two idle
copies of itself that wait for the same signals. `ps` shows them as
`(signal witness of PID)`.

The kernel makes one signal of those of one kind that wait for a process at the same time. So on a
machine with far more to run than processors, some of them can reach the command as one, and all
of them come a little later. [scripts/limits.py] sent signals to jobs on three GitHub machines
([recorded/limits.log]). With 40 busy processes on 4 processors, the command missed none of 1440
signals that came 53 ms apart, 26 of 2400 that came 22 ms apart, and 465 of 3600 that came 12 ms
apart. Without whykilled it missed none of these 7440. A SIGTERM behind them came at most 0.10 s
late.

When these machines had nothing else to do, it missed none of 3000 signals that came 2.1 ms apart,
and 2 of 3000 that came 1.1 ms apart. Without whykilled it missed none.

When they come faster than whykilled can take them, as from `while kill PID; do :; done`, the
kernel drops the rest, and whykilled still ends when the command does. While a C program sent
SIGTERM without any pause to a job of 0.3 s, whykilled ended after 0.51 s at most. With two such
programs at once it took up to 9.9 s, and more than 10 s in 22 of 120 runs.

Other signals, such as SIGWINCH, are not passed on when they are sent to whykilled. (The
command still gets a SIGWINCH when the window changes its size.) A container whose image has one
of them as its stop signal needs another one: `docker run --stop-signal SIGTERM`.

When a program had blocked signals before it started whykilled, the command starts with the same
ones blocked, as it would without whykilled.

A timer that was set before whykilled started goes on to the command. So a time limit such as
`perl -e 'alarm 60; exec @ARGV' whykilled run -- job` ends the job as it does without whykilled.
A limit on CPU time (`ulimit -t`) counts for each process by itself. The command gets it as it was,
and whykilled takes its own soft limit up to the hard one. On Linux the kernel kills a process that
reaches the hard one, and when that is whykilled, the command dies with it.

At a terminal the command is a job of its own in the foreground, so Ctrl-C goes straight to
it, and Ctrl-Z stops the command and whykilled together until `fg` continues both. In a
script, with or without a terminal, and in a pipeline such as `whykilled run -- job | less`,
the command stays in the process group of the script or pipeline. Ctrl-C then reaches all of
them, as it would without whykilled, and the command may call `os.setsid()`.

A background job that reads the terminal is stopped until its shell brings it to the front. When
the shell has ended, that read is an error without whykilled. With whykilled it is one if the
shell had ended before whykilled started. If it ended later, the job stands still at the read,
and whykilled lets it try again after a pause that grows to 5 seconds.

When SIGINT ended the command, whykilled ends by SIGINT too. A shell then leaves the loop or
the script around them, as it would without whykilled. A signal that comes after the command has
ended does not change the exit code.

While the command runs, `ps` shows whykilled as `whykilled run ... (pid N)`, without the
command line of the job. So `pkill -f train.py` finds the job alone.

When whykilled itself is killed, the command is killed too, and does not run on without a
record. On Linux the kernel does that (`PR_SET_PDEATHSIG`), and on macOS the idle copies do.
Processes that the command started run on. So does a command that became another user, as
with `sudo` (tried on Linux). `whykilled why` says so when it finds one of them.

## Output

A reader that takes no more output, such as a pager on its first page, makes the job wait,
as it would without whykilled. It delays neither a signal nor the end of a job that was
killed or asked to stop: after about 2 seconds whykilled exits and leaves a process behind
that delivers the rest. Output that other processes of the job write after the command has
ended still passes through.

When output cannot be written, because the disk is full for example, whykilled drops it and
the job goes on. It says at the end how much was lost and why, also with `--quiet`, and an
exit code of 0 becomes 125. Without whykilled the job would get the error itself.

When stdout is a terminal, whykilled puts a pseudo-terminal in between. Pagers such as `less` and
`more` read their keys from there, and get none. A program that uses curses gets a key only after
Return. Both need `--no-capture`. A program that sets the terminal up through its stdin, such as
vim or `read -n1` in bash, does not. An interactive bash needs `--no-capture` too. It takes the
pseudo-terminal for its own and has no job control: on macOS Ctrl-C does not reach what runs in
it, and on Linux Ctrl-Z stops that and nothing continues it. With `--no-capture` there are no
output lines in the report.

Recording ends with the command. Python processes that it leaves in the background are sampled
for about 5 seconds more at most, and those that start later are not sampled. This is different
when whykilled itself was killed. Python processes of the job that run on are then sampled until
they end, and so are those that they start. By that `whykilled why` knows that the job ran on.
They stop about 5 seconds after the record is deleted.

## What is recorded

Everything is written while the job runs, so the record is complete up to the last sample
when SIGKILL arrives, whether it hits the job or whykilled itself.

- **Memory**, every 0.5 s, and every 0.1 s when it is nearly used up. Samples that take much CPU
  time, as with very many processes, come up to twice as far apart. Each has the resident memory
  of the job's process tree, in at most 1024 processes, and the report says when there were
  more; the cgroup's usage, peak, limit, swap, pressure and event counters (`memory.events` on
  cgroup v2, `memory.failcnt` and `memory.oom_control` on v1); host `MemAvailable`, swap and the
  `oom_kill` counter of `/proc/vmstat`; and how full `/dev/shm` is. The counters are read
  once more right after the job has ended.
- **Python stacks**, every 0.1 s: a daemon thread inside each Python process of the job
  writes the stacks of its threads, up to 64 threads and 100 frames deep. It gets there
  through `PYTHONPATH` and a `sitecustomize` module, so the job's code does not change.
  Subprocesses and forked children are sampled too.
- **Signals** that whykilled passes on: when each came, who it was sent to, who whykilled passed
  it on to and, for a stop request, how many out-of-memory kills there had been by then.
- **Limits**: the CPU time that the command used, and its limits on CPU time, address space
  and stack (Linux).
- **Output**: the most recent lines of stdout and stderr.
- **Crashes**: `faulthandler` writes the Python stack of a segfault into the record. When
  the program turns `faulthandler` on or off itself, its own setting counts, also after a
  fork. On Linux there is no such stack when the main thread had used up its stack (see More
  limits).
- **Kernel log** lines about OOM kills, where `/dev/kmsg` can be read, which mostly takes
  root. They are not used for a job in a container, because the log names processes by their
  ids on the host, and in the container they have other ids. For a record that just stops,
  `whykilled why` looks into the log once more.
- **GPU memory** through `nvidia-smi`, where that is installed. It has not been tried with a
  real GPU yet. When `nvidia-smi` fails or gives no reading, the report says so.

## How the cause is decided

The table in the [README] lists the causes. These rules stand behind it.

**Out-of-memory kills.** An `oom_kill` counter covers every process of the cgroup. When the
command's stack was sampled after the counter rose, or when it still held its memory then,
the kernel had killed another process. So it had when the kernel log has a line for each kill,
and none about the command. The report then names that kill as something that happened before
the end. It does not when the command had been sent SIGKILL by then, which the record notes: a
process that is killed can take long to end. When only the machine's counter rose then,
whykilled looks up whether the command was still in the job's cgroup. If it was, the kernel had
killed a process of another cgroup.

A script can start its work in a container and pass on the exit code 137 of that. So when a
process of another cgroup was killed for memory less than 5 seconds before such an end, the
report calls that the cause, with low confidence. For a client such as `docker` or `kubectl` it
does so up to 30 seconds before. After 5 to 30 seconds with any other command, the report names
the cause that it would name without that kill, but with less confidence, and tells about the kill.

The limit that was hit can be on a parent of the job's cgroup. The report names a parent that
is visible and whose own counter rose at that time. Outside of containers all are visible. When
none has reached its limit there, the machine itself ran out of memory, or the part of it that
the job was bound to, as with `numactl`.

**Kills by a process.** The kernel tells neither a process nor its parent who sent a SIGKILL.
A program can also send it to itself or to its own processes, so the report counts the job
among the possible senders.

**Memory watchdogs.** They go for the processes that hold the most memory, like the kernel's
OOM killer, and some for those that hold the most swap. So a SIGKILL while memory was short is
put down to a watchdog only when the job was a likely choice for one: when it held at least half
of the memory in use on the host, when its cgroup was at a limit of its own or stalled on memory
below one, when the host's swap was nearly full and the job held at least 5% of that swap, or
when the job's share is not known. Otherwise the report says that memory was short, gives the
job's share of it, and says that a process sent it, with medium confidence at most. The two
titles that end in "no memory pressure" lose that ending when memory was short or nearly so. A
host swap that is nearly full while the job holds less than 5% of it lowers the confidence to
medium.

**Records that just stop.** The rules for kills by the kernel's OOM killer are above, under
"Kills that take whykilled too". When memory was short in any other way, the confidence is low,
because a kill for memory fits as well as a SIGKILL to the whole container. When the machine had
almost no memory left, the report calls it a host out-of-memory kill, unless the job held less
than half of the memory in use. The confidence in that is medium when there was such a kill on the
machine within a minute, and low otherwise. When a record ends in the midst of a line, as a full
disk leaves it, a cause that rests on its last entries gets low confidence, because whykilled may
have run on for longer than the record shows. A stop signal less than a second before the end does
not count as a stop request when the signs point to an out-of-memory kill, because systemd sends
one then.

whykilled itself can stand still on a machine that is short of memory. When the command's stacks
go on for more than 3 seconds after whykilled's last entry, the report says that a stop request
may be missing, and the confidence is low. When those of another process of the job go on for more
than 5 seconds, or for longer where whykilled's samples had come late before, the report says that
whykilled was stopped and the job ran on. Its confidence is medium up to a minute, because
whykilled may only have stood still for that long, and high after that. On macOS the report says
the same of the command when its own stacks go on for more than a minute.

**Stop requests.** Stop requests less than 60 seconds apart count as one attempt to stop the
job. An attempt counts as the first step of a stop and a kill only when its last request came
less than 15 minutes before the SIGKILL. The confidence drops when more than 2 minutes passed
between its first request and the SIGKILL, and when the attempt used only SIGHUP or SIGQUIT,
which some programs take for something else.

**Commands that left after a stop request.** A program can also answer a signal, as many
servers read their settings again on SIGHUP, and fail later by itself. So the report looks at
the end:

- The confidence is high when the exit code is 128 plus the signal's number, or when the
  command left within 2 seconds of SIGTERM or SIGINT and the output shows no error.
- It is high too when an error in the output names the signal, as `KeyboardInterrupt` or
  `signal: terminated` do, and no other error came more than 2 seconds after it. When that
  error came more than 2 seconds before the end, and SIGTERM or SIGINT did not come again in
  the last 2 seconds, the confidence is medium, because a program can report such an error
  and go on.
- An error is recognised by how Python, Go, Rust and Java begin to report one: a traceback,
  `panic:`, `fatal error:`, a thread that panicked, or `Exception in thread`. When such an
  error does not name the signal, the report calls the end an ordinary error exit and says
  when the request came. Within 2 seconds of SIGTERM or SIGINT it stays a stop, with medium
  confidence.
- An exit with an error code more than 2 seconds after SIGHUP or SIGQUIT is an ordinary error
  exit as well, unless an error names the signal. Shell scripts, Perl and Node.js report
  errors in ways that are not recognised, and many programs read their settings again on
  SIGHUP.
- All other exits within 2 minutes of the request count as a stop, with medium confidence, or
  low when the exit code shows an error and the output was not recorded.

**Crashes and error exits.**

- A crash is put down to a failed allocation when the output shows one, as Python and C++
  report it, to a full JavaScript heap when Node.js says so, and to shared memory when
  `/dev/shm` was full or the output says so.
- An ordinary error exit is put down to an OOM kill only when the counter rose less than 10
  seconds before it, or when the last output reports a worker that was killed.
- An exit code such as 143, which stands for a signal (128 + 15), gets medium confidence,
  because a program can choose that code itself.

Text that comes from the record, such as the command, thread names and output, is shown with
terminal control sequences removed or escaped, and so are source lines. The same goes for the
marks that change the direction of text. A source line is cut after 200 characters, and there is
none from a file of more than 2 MiB. Of a record, whykilled reads only regular files, up to a
size that it never reaches itself. A record that cannot be read gives a one-line error.

When hundreds of Python processes have left their stacks, not all are read, and the report says
how many are left out. Those of the command come first, then those of processes that the kernel
log names, then those of processes that the command started, or that no Python process did, and
then the rest. Of these last two kinds, the latest come first. When the command is no Python
process, the report leads with the first one that was sampled. So the first ones are read too,
until there is one with a sample. To find the runs, whykilled reads the `meta.json` of each. Of
those of other users that are larger than 64 KiB, it reads the latest 32 MiB.

## More limits

- Python threads that are busy at the same time keep the interpreter lock from the sampler,
  and so does one thread that gives the lock up for very short times all the time, as with
  many small system calls. The last stack can then be older, and the second table under
  Overhead shows by how much.
- `faulthandler` gives the thread that first turns it on a small second stack, and since Python
  3.10 all signal handlers run there. When many kinds of signals came at the same moment, that
  stack was too small on Linux, and the process crashed. So on Linux, with Python 3.10 and newer,
  whykilled lets another thread turn `faulthandler` on, unless no more threads are allowed. The
  price is that nothing can write the Python stack when the main thread has used up its own
  stack, as in a very deep recursion. That holds for a program that turns `faulthandler` on by
  itself too, as pytest does. When a Python process ends with a segfault and there is no Python
  stack of that, the report names this as a possible reason. With `--no-faulthandler` the
  program's own works as it does without whykilled.
- At a limit on processes and threads, as with `ulimit -u`, the sampler may get no thread. There
  are no stacks then, and the report says why.
- The kernel needs time to end a process with much memory: about 1.1 seconds for 14.5 GiB
  in [recorded/host_oom.log]. The last stack is older by that. After an OOM kill the report
  says for how much of the time the command had been sent SIGKILL already. A process that leaves
  a core dump ends only after the kernel has written it, and the report says that too when the
  last stack is old.
- No stacks are taken where reading them is not safe: on a Python without the GIL and,
  before Python 3.15, while the process has more than one interpreter. On Python 3.12 it is not
  even safe to count the interpreters, so there none are taken once the module that makes them
  is loaded. The report says so.
- Since Python 3.12 cProfile gets the function calls of every thread, and those of the sampler
  would make its numbers wrong. So the sampler rests while a profile runs, and for up to a tenth
  of a second after it, and the report says that this is why there are no stacks. A profile that
  starts while the sampler does not rest has to wait for that. The median of 20 such starts was
  0.36 to 0.51 ms on three GitHub machines ([recorded/limits.log]), and 0.04 to 0.06 ms without
  whykilled. It takes longer on a machine that has more to run than processors. A program that
  always starts its next profile within a tenth of a second gets no stacks at all. The profile of
  a program that forks also lists the functions that whykilled puts around `os.fork()`. On Python
  3.12 and 3.13, what a signal handler raises just as a profile starts comes out as a
  `ValueError`.
- Since Python 3.12 `threading.setprofile_all_threads()` and `threading.settrace_all_threads()`
  reach the sampler's thread too. Their function then also gets the calls of the sampler, which
  have the file name `<whykilled hook>`.
- The sampler is one more thread in every Python process of the job. It takes no signals,
  `threading.enumerate()` does not list it, and it stops for every `os.fork()`. When it hangs,
  because the disk of the record does not answer, one fork waits 10 seconds for it, and the later
  ones a second. A dump of all threads, as `faulthandler.dump_traceback()` writes it, does show
  it. `--stack-interval 0` runs the job without it.
- An audit hook of the program (`sys.addaudithook()`) also runs in the sampler's thread, and can
  let other threads run in the midst of a sample. Before Python 3.15 the process can crash when
  one of them makes another interpreter at that moment.
- The sampler keeps the garbage collector out of its own thread, so that finalizers run in
  the threads of the program. For that it raises the collector's threshold while it takes a
  stack. A thread that calls `gc.get_threshold()` just then can see a number above 20 million.
  In rare cases a finalizer still runs in the sampler's thread: when a thread calls
  `gc.set_threshold()` just then, when the disk of the record is full, or when an audit hook
  of the program is slow. The callback of a weak reference to a code object can run there too.
- On Linux the sampler takes address space in every Python process, 80 MiB in the recorded
  runs: 64 MiB for the heap that glibc reserves for a thread, and the rest for the stack of
  the thread, which is as large as `ulimit -s` says. With musl, as on Alpine, it is much
  less. Little of it is memory in use, but `ulimit -v` counts all of it. When a job had a
  small limit of that kind, the report says so. With `--stack-interval 0` the thread that
  turns `faulthandler` on still needs that room for a moment, and `--no-faulthandler` leaves
  it out as well.
- Times in the record are clock times. A library that changes the clock of its process, as
  time-machine does, changes the times of the stacks too.
- The hook loads through `PYTHONPATH`, which cannot hold a folder with a colon in its path.
  When the record is in such a folder, whykilled says at the start that there will be no
  stacks.
- Every Python process of the job has three more files open. They get the numbers 250, 249
  and 248 where those are free, so that the program's own files get the same numbers as
  without whykilled. When a program closes every descriptor, as daemonising code does, its
  stacks are missing for about a second. After the second time no more are taken, and the
  report says so. A crash in that second can write its traceback into a file of the program,
  if the program has opened about 250 files by then.
- A Python started with `-I` or `-E` ignores `PYTHONPATH`, and one started with `-S` loads no
  `sitecustomize`. So they are not sampled, and the report says that no Python process loaded the
  hook.
- The folder in `PYTHONPATH` is a copy of the hook in the record when nobody but you and root can
  put something else in its place. Otherwise, and on macOS always, it is the one where whykilled is
  installed. Others can do that when a folder or a link on the way there is theirs, and when the
  group or others may write to a folder on the way. A folder with the sticky bit, as `/tmp` has it,
  is safe when no link in it is on the way. With a umask of 002, folders such as `~/.local/state`
  can be open to the group, and `chmod g-w` closes them. A file system that the path to the home
  folder does not go through counts as open to others.
- A Python of another version than the one that whykilled is installed for compiles the hook in
  that folder when it first starts, or at each start where it may not write there. A job that
  starts a container has stacks only when it finds this folder and that of the record there at the
  same paths. When no Python process loaded the hook, the report names the folder.
- Signals that go straight to the command and that it catches or ignores are not
  recorded.
- A signal that was ignored when whykilled started, as under `nohup` or in a background
  job of a shell script, stays ignored for whykilled and for the command. SIGPIPE and SIGXFSZ
  are the exception. Python ignores both when it starts, so whykilled cannot see what they
  were before, and the command gets their default.
- whykilled looks up its own cgroup before it starts the command, and again when the command may
  have moved to another one. Where containers come and go all the time, the kernel can hold up that
  look. On one overloaded machine with many containers, commands started many seconds late. That was
  seen while whykilled was tested, and there is no recording of it.
- When the job reaches the memory limit of its cgroup, the kernel may kill whykilled as well,
  because the memory of the job is not free at once. "Kills that take whykilled too" says how
  often that was seen. There is no report then. The record is on disk, and `whykilled why`
  reads it afterwards.
- whykilled is one thread that copies the job's output and takes the memory samples in turn. A job
  that prints a great deal pays for the copy, as the numbers below show. A pipe gets at most 4096
  bytes with one write on Linux and 512 on macOS, so that lines of several programs do not mix,
  and so that whykilled never waits for the reader. For a command that writes a dump or an archive
  into a pipe, `--no-capture` leaves the copy out. On three GitHub machines
  ([recorded/limits.log]) 200 MB took 0.17 to 0.20 s with it, and 1.03 to 3.41 s without.

## Overhead

[scripts/overhead.py] measures what whykilled costs a Python job. It reads CPU time inside
the job, so the sampler thread is counted, and it pairs every measurement with a baseline
taken right next to it. GitHub Actions ran it three times on Linux and three times on macOS
with the code of this version, each time on a virtual machine that did nothing else. The
first table gives the lowest and the highest result of these runs. The outputs also have a
95% interval for each comparison: [recorded/overhead-linux-1.txt],
[recorded/overhead-linux-2.txt], [recorded/overhead-linux-3.txt],
[recorded/overhead-macos-1.txt], [recorded/overhead-macos-2.txt] and
[recorded/overhead-macos-3.txt].

| | Linux | macOS |
| --- | --- | --- |
| machines | GitHub Actions runners, 4 CPUs, AMD EPYC 9V45 or INTEL XEON PLATINUM 8573C or Intel Xeon 6975P-C, Python 3.12.16 | GitHub Actions runners, 3 CPUs, Apple M1 (Virtual), Python 3.12.10 |
| load average at the start, at the end | 0.2 to 0.5, 0.9 to 1.2 | 1.3 to 1.4, 2.0 to 2.1 |
| one stack sample, built and written, 22 frames deep | 20.2 to 33.6 µs | 22.4 to 24.2 µs |
| the same, 100 frames deep | 39.5 to 70.2 µs | 47.4 to 49.1 µs |
| one stack sample inside a CPU-bound job, everything included | 72 to 219 µs | 39 to 377 µs |
| that at the default 10 samples per second | 0.07 to 0.22% of one core | 0.04 to 0.38% of one core |
| CPU time of whole runs under `whykilled run`, against plain `python` | +0.2 to +0.5% | −1.7 to +0.3% |
| the same comparison between two runs of plain `python` | −0.2 to 0.0% | −2.4 to +0.5% |
| CPU per printed line, all processes: plain `python` | 1.2 to 1.9 µs | 1.3 to 1.4 µs |
| the same under `whykilled run` | 5.0 to 7.6 µs | 4.9 to 5.0 µs |
| the same under `whykilled run --keep-buffering` | 1.6 to 2.5 µs | 2.0 to 2.1 µs |
| one `os.fork()`: plain, beside the sampler | 0.4 ms, 1.2 to 1.7 ms | 0.5 to 0.6 ms, 15.4 to 16.3 ms |
| start-up of `python -c pass`: plain, under `whykilled run` | 8 to 10 ms, 72 to 98 ms | 18 to 21 ms, 109 to 128 ms |
| one memory sample of the supervisor, CPU | 184 to 263 µs | 43 to 45 µs |
| memory of the supervisor | 18.6 to 18.8 MiB resident | 12.8 to 13.7 MiB physical footprint |
| memory of its witness processes, one or two | 2.4 MiB private | 4.1 to 4.4 MiB physical footprint |
| address space of an idle Python process: plain, beside the sampler | 17 MiB, 97 MiB | not measured |

**Stack samples.** A sample takes 20 to 34 µs to build and write. Inside a CPU-bound job it
costs more, because the sampler has to take the interpreter lock from the job's main thread:
72 to 219 µs on Linux and 39 to 377 µs on macOS. On macOS the interval includes 0 in two of
the three runs. That was measured with the sampler switched on and off between 0.25 s slices
of one job, at a stack every 0.001 s, and scaled to the default rate. `--stack-interval 0.5`
takes a fifth as many samples.

The CPU time of whole runs of 0.4 s changed by +0.2 to +0.5% on Linux and by −1.7 to +0.3%
on macOS under `whykilled run`. The interval includes 0 in five of the six runs.

**Output.** A job that prints a line per step pays more: the job's stdout becomes
line-buffered, and whykilled copies every line. `--keep-buffering` removes most of that cost
and risks losing the last lines in a buffer when the job is killed.

**Forks.** The sampler thread stops before each `os.fork()` and starts again after it. A
fork took 0.8 to 1.4 ms longer on Linux for that, and 15 to 16 ms longer on macOS, so a
program that forks many times a second is slowed down.

**Waiting for the interpreter lock.** The sampler waits for the lock like any other thread.
The next table shows how that goes beside threads that are busy all the time. Each of the
runs did this ten times. "Usual" is the median of the ten, and "worst" is the worst of all
of them:

| the job in 5 s | stacks, of 50 due | longest time without one: usual, worst | work done, against runs without the sampler |
| --- | --- | --- | --- |
| Linux, 1 busy thread | 45 | 0.1 s, 0.1 s | −0.6 to −0.2% |
| Linux, 2 busy threads | 7 to 37 | 0.4 to 1.2 s, 2.5 s | −0.8 to −0.1% |
| Linux, 3 busy threads | 5 to 29 | 0.4 to 1.6 s, 2.6 s | −9.2 to −0.1% |
| Linux, 1 busy thread, a system call every 55 to 107 µs | 2 to 6 | 1.6 to 3.1 s, 4.5 s | −9.7 to −2.5% |
| Linux, 1 busy thread, a system call every 6 to 9 µs | 49 | 0.1 s, 0.3 s | −0.5 to +0.1% |
| macOS, 1 busy thread | 19 to 20 | 0.3 to 0.4 s, 0.4 s | −6.2 to −1.4% |
| macOS, 2 busy threads | 20 | 0.4 s, 0.4 s | −1.8 to +0.1% |
| macOS, 3 busy threads | 16 to 17 | 0.4 to 0.5 s, 0.6 s | −2.0 to 0.0% |
| macOS, 1 busy thread, a system call every 89 to 93 µs | 19 to 23 | 0.3 to 0.5 s, 0.7 s | −3.1 to −1.1% |
| macOS, 1 busy thread, a system call every 9 to 10 µs | 25 to 26 | 0.3 s, 0.3 s | −4.6 to −1.1% |

Two or three busy threads hand the lock to each other, and the sampler waits longer for its
turn. On Linux a thread that makes a short system call every 55 to 107 µs gives the lock up
for so short a time that the sampler wakes up too late, again and again. The sampler then
got 2 to 6 of 50 stacks, in the worst run none for 4.5 s, and the job got less done.
`--stack-interval 0` runs a job without the sampler.

These are the runs one by one, with the system call every 55 to 107 µs:

| the run | stacks, of 50 due | work done |
| --- | --- | --- |
| Linux, AMD EPYC 9V45: [recorded/overhead-linux-1.txt] | 6 | −9.65% [−11.96%, −5.96%] |
| Linux, Intel Xeon 6975P-C: [recorded/overhead-linux-2.txt] | 2 | −2.51% [−2.84%, −2.25%] |
| Linux, INTEL XEON PLATINUM 8573C: [recorded/overhead-linux-3.txt] | 2 | −8.76% [−9.96%, −7.06%] |
| macOS, Apple M1 (Virtual): [recorded/overhead-macos-1.txt] | 22 | −1.06% [−4.32%, −0.09%] |
| macOS, Apple M1 (Virtual): [recorded/overhead-macos-2.txt] | 23 | −1.08% [−2.64%, +3.63%] |
| macOS, Apple M1 (Virtual): [recorded/overhead-macos-3.txt] | 19 | −3.09% [−5.28%, +1.25%] |

[README]: https://github.com/prawalpokharel/whykilled/blob/main/README.md
[examples/pod.yaml]: https://github.com/prawalpokharel/whykilled/blob/main/examples/pod.yaml
[scripts/limits.py]: https://github.com/prawalpokharel/whykilled/blob/main/scripts/limits.py
[scripts/overhead.py]: https://github.com/prawalpokharel/whykilled/blob/main/scripts/overhead.py
[recorded/docker_oomkilled.log]: https://github.com/prawalpokharel/whykilled/blob/main/recorded/docker_oomkilled.log
[recorded/host_oom.log]: https://github.com/prawalpokharel/whykilled/blob/main/recorded/host_oom.log
[recorded/limits.log]: https://github.com/prawalpokharel/whykilled/blob/main/recorded/limits.log
[recorded/systemd_scope.log]: https://github.com/prawalpokharel/whykilled/blob/main/recorded/systemd_scope.log
[recorded/overhead-linux-1.txt]: https://github.com/prawalpokharel/whykilled/blob/main/recorded/overhead-linux-1.txt
[recorded/overhead-linux-2.txt]: https://github.com/prawalpokharel/whykilled/blob/main/recorded/overhead-linux-2.txt
[recorded/overhead-linux-3.txt]: https://github.com/prawalpokharel/whykilled/blob/main/recorded/overhead-linux-3.txt
[recorded/overhead-macos-1.txt]: https://github.com/prawalpokharel/whykilled/blob/main/recorded/overhead-macos-1.txt
[recorded/overhead-macos-2.txt]: https://github.com/prawalpokharel/whykilled/blob/main/recorded/overhead-macos-2.txt
[recorded/overhead-macos-3.txt]: https://github.com/prawalpokharel/whykilled/blob/main/recorded/overhead-macos-3.txt
[singleProcessOOMKill]: https://kubernetes.io/docs/reference/config-api/kubelet-config.v1beta1/
