# whykilled in detail

The [README] has the overview. This page has the rest: where the records are, how signals,
terminals and output are handled, what is recorded, how the report decides, more limits, and
what it costs.

## Records

A record is a folder in `whykilled-runs`, under `~/.local/state/whykilled`. `--dir` or
`WHYKILLED_DIR` moves them. The last 20 runs are kept. whykilled lists and deletes only the
folders it made: each has a run id for a name and a `meta.json` that whykilled wrote. When
several machines share the folder, an unfinished run of another machine is kept until
nothing has been written to it for a day.

When the folder cannot be written, as on a read-only root, the record goes to
`whykilled-<uid>` under `$TMPDIR`, or `/tmp`, and whykilled says so. When that fails too, or
when fewer than 24 files can be open at once (`ulimit -n`), the command runs without a
record.

Only root and the user who started a run can read its record. A container that runs as root
leaves records in a shared folder that other users of the host cannot read, and
`whykilled why` names them.

The report at the end of a run shows the last 5 lines of output, `whykilled why` shows 15,
and `whykilled why --lines N` shows N.

`whykilled why` also works while a job runs, and shows its latest state. The processes of a
job in another container, or on another machine that shares the folder, cannot be looked up.
Such a run counts as running as long as its record grows, and `whykilled list` marks it
`running?`. It counts as over after 5 seconds without a new entry in another container, and
after 90 seconds on another machine, or later with a long `--interval`.

A record stays small: at most 2400 memory samples (older ones are thinned out), the last
few hundred signals, two 64 KiB segments of output, and two of stacks for each Python
process, which each begin with its command line. Of the processes that have ended, the last
32 that left a stack are kept, and all those that ended in the last 10 seconds.

A job can fill the disk that its record is on. whykilled then keeps the latest entries in
memory, up to 16 KiB for each log, and writes them after the end of the command into 64 KiB
that it had set aside. A stop request goes into a part of that room at once, because a kill
can follow it. Stacks that find no room are lost, and the stack record marks the place. The
report says when the disk last had no room for whykilled's samples. It puts an old last stack
down to the disk when such a mark comes after it, or, if nothing of the stack record comes
after it, when whykilled had no room at that time either.

## Signals and the terminal

whykilled passes SIGTERM, SIGINT, SIGHUP, SIGQUIT, SIGUSR1 and SIGUSR2 on, so that each
process of the job gets the signals it would get without whykilled:

- A signal to whykilled alone, as `docker stop` sends it, goes to the command alone.
- A signal to whykilled's process group goes to the command's process group.
- A sender that signals every process, one after the other, has reached the command
  already, and whykilled passes nothing on.

The kernel does not say how a signal was addressed. whykilled finds out with one or two idle
copies of itself that wait for the same signals. `ps` shows them as
`(signal witness of PID)`.

On a busy machine, signals of one kind that follow each other within about a tenth of a
second may reach the command as one. The kernel itself merges signals of one kind that wait
at the same time.

At a terminal the command is a job of its own in the foreground, so Ctrl-C goes straight to
it, and Ctrl-Z stops the command and whykilled together until `fg` continues both. In a
script, with or without a terminal, and in a pipeline such as `whykilled run -- job | less`,
the command stays in the process group of the script or pipeline. Ctrl-C then reaches all of
them, as it would without whykilled, and the command may call `os.setsid()`.

When SIGINT ended the command, whykilled ends by SIGINT too. A shell then leaves the loop or
the script around them, as it would without whykilled.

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

When stdout is a terminal, whykilled puts a pseudo-terminal in between, and programs that
read single keys need `--no-capture`. With it there are no output lines in the report.

Recording ends with the command. Processes that it leaves in the background are not sampled
after that, and Python processes that start later do not load the sampler.

## What is recorded

Everything is written while the job runs, so the record is complete up to the last sample
when SIGKILL arrives, whether it hits the job or whykilled itself.

- **Memory**, every 0.5 s: resident memory of the job's process tree; the cgroup's usage,
  peak, limit, swap, pressure and event counters (`memory.events` on cgroup v2,
  `memory.failcnt` and `memory.oom_control` on v1); host `MemAvailable`, swap and the
  `oom_kill` counter of `/proc/vmstat`; and how full `/dev/shm` is. The counters are read
  once more right after the job has ended.
- **Python stacks**, every 0.1 s: a daemon thread inside each Python process of the job
  writes the stacks of its threads, up to 64 threads and 100 frames deep. It gets there
  through `PYTHONPATH` and a `sitecustomize` module, so the job's code does not change.
  Subprocesses and forked children are sampled too.
- **Signals** that reach whykilled: when each came, who it was sent to, and who whykilled
  passed it on to.
- **Limits**: the CPU time that the command used, and its limits on CPU time and address
  space (Linux).
- **Output**: the most recent lines of stdout and stderr.
- **Crashes**: `faulthandler` writes the Python stack of a segfault into the record. When
  the program turns `faulthandler` on or off itself, its own setting counts, also after a
  fork.
- **GPU memory** through `nvidia-smi`, and OOM lines of the **kernel log**, where they
  are available. Neither has been tried on a real system yet. When `nvidia-smi` fails,
  the report lists its message under what could not be observed.

## How the cause is decided

The table in the [README] lists the causes. These rules stand behind it.

**Out-of-memory kills.** An `oom_kill` counter covers every process of the cgroup. When the
command's stack was sampled after the counter rose, or when it still held its memory then,
the kernel had killed another process. The report then names that kill as something that
happened before the end.

**Kills by a process.** The kernel tells neither a process nor its parent who sent a SIGKILL.
A program can also send it to itself or to its own processes, so the report counts the job
among the possible senders.

**Memory watchdogs.** They go for the processes that hold the most memory, like the kernel's
OOM killer. A SIGKILL while memory was short is put down to a watchdog only when the job held
at least half of the memory in use on the host, or when its cgroup was at a limit of its own.
Otherwise the report says that memory was short, gives the job's share of it, and says that a
process sent it, with medium confidence at most. The two titles that end in "no memory
pressure" lose that ending when memory was short or nearly so. A host swap that is nearly
full while the job holds none of it lowers the confidence to medium.

**Records that just stop.** Such a record gets low confidence when memory was short, because
a kill for memory fits it as well as a SIGKILL to the whole container. It is called a host
out-of-memory kill only when the job held at least half of the memory in use. When such a
record ends in the midst of a line, as a full disk leaves it, a cause that rests on its last
entries gets low confidence, because whykilled may have run on for longer than the record
shows.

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

- A crash is put down to a failed allocation when the output shows one, and to shared
  memory when `/dev/shm` was full or the output says so.
- An ordinary error exit is put down to an OOM kill only when the counter rose less than 10
  seconds before it, or when the last output reports a worker that was killed.
- An exit code such as 143, which stands for a signal (128 + 15), gets medium confidence,
  because a program can choose that code itself.

Text that comes from the record, such as the command, thread names and output, is shown
with terminal control sequences removed or escaped. A record that cannot be read gives a
one-line error.

## More limits

- Python threads that are busy at the same time keep the interpreter lock from the sampler,
  and so does one thread that gives the lock up for very short times all the time, as with
  many small system calls. The last stack can then be older, and the second table under
  Overhead shows by how much.
- No stacks are taken where reading them is not safe: on a Python without the GIL and,
  before Python 3.15, while the process has more than one interpreter. The report says so.
- The sampler is one more thread in every Python process of the job. It takes no signals,
  `threading.enumerate()` does not list it, and it stops for every `os.fork()`. A dump of all
  threads, as `faulthandler.dump_traceback()` writes it, does show it. `--stack-interval 0`
  runs the job without it.
- Every Python process of the job has three more files open. They get the numbers 250, 249
  and 248 where those are free, so that the program's own files get the same numbers as
  without whykilled. When a program closes every descriptor, as daemonising code does, its
  stacks are missing for about a second. After the second time no more are taken, and the
  report says so. A crash in that second can write its traceback into a file of the program,
  if the program has opened about 250 files by then.
- A Python started with `-I`, `-E` or `-S` ignores `PYTHONPATH` and is not sampled. The
  report then says that no Python process loaded the hook.
- Signals that go straight to the command and that it catches or ignores are not
  recorded.
- A signal that was ignored when whykilled started, as under `nohup` or in a background
  job of a shell script, stays ignored for whykilled and for the command. SIGPIPE and SIGXFSZ
  are the exception. Python ignores both when it starts, so whykilled cannot see what they
  were before, and the command gets their default.
- When the job reaches the memory limit of its cgroup, the kernel's OOM killer may pick
  whykilled as well. In one of more than 50 runs of the 256 MiB example, whykilled itself got
  SIGKILL and printed no report. The record was on disk, and `whykilled why` read it
  afterwards. The kernel log of that run was gone before it could be read, so what sent the
  SIGKILL was not confirmed.
- whykilled is one thread that copies the job's output and takes the memory samples in
  turn. A job that prints a great deal pays for the copy, as the numbers below show.

## Overhead

[scripts/overhead.py] measures what whykilled costs a Python job. It reads CPU time
inside the job, so the sampler thread is counted, and it pairs every measurement with a
baseline taken right next to it. Brackets give 95% intervals. GitHub Actions ran it with the
code of this version, on virtual machines that ran nothing else. The full outputs are
[recorded/overhead-linux.txt] and [recorded/overhead-macos.txt].

| | Linux | macOS |
| --- | --- | --- |
| machine | GitHub Actions runner, 4 CPUs, AMD EPYC 9V45, Python 3.12.16 | GitHub Actions runner, 3 CPUs, Apple M1 (Virtual), Python 3.12.10 |
| load average at the start and the end | 0.4 and 1.0 | 1.4 and 2.2 |
| one stack sample, built and written, 22 frames deep | 10.0 µs | 11.9 µs |
| the same, 100 frames deep | 26.6 µs | 33.7 µs |
| one stack sample inside a CPU-bound job, everything included | 89 µs [64, 111] | 298 µs [−131, 882] |
| that at the default 10 samples per second | 0.09% of one core [0.06%, 0.11%] | 0.30% of one core [−0.13%, 0.88%] |
| CPU time of whole runs under `whykilled run`, against plain `python` | +0.15% [−0.71%, +0.84%] | +0.48% [−1.00%, +2.59%] |
| the same comparison between two runs of plain `python` | −0.96% [−3.12%, +0.02%] | +0.74% [−0.80%, +2.00%] |
| CPU per printed line, all processes: plain `python` | 1.15 µs | 1.45 µs |
| the same under `whykilled run` | 5.25 µs | 5.35 µs |
| the same under `whykilled run --keep-buffering` | 1.55 µs | 2.35 µs |
| one `os.fork()`: plain, beside the sampler | 0.38 ms, 1.15 ms | 0.56 ms, 15.53 ms |
| start-up of `python -c pass`: plain, under `whykilled run` | 7.1 ms, 61.4 ms | 20.4 ms, 132.1 ms |
| one memory sample of the supervisor, CPU | 287 µs | 45 µs |
| memory of the supervisor | 16.9 MiB resident | 12.4 MiB physical footprint |
| memory of its witness processes, one or two | 2.3 MiB private | 4.2 MiB physical footprint |

**Stack samples.** A sample takes 10 to 12 µs to build and write. Inside a CPU-bound job it
costs more, because the sampler has to take the interpreter lock from the job's main thread:
89 µs on Linux and at most 882 µs on macOS. That was measured with the sampler switched on
and off between 0.25 s slices of one job, at a stack every 0.001 s, and scaled to the
default rate. `--stack-interval 0.5` takes a fifth as many samples.

The CPU time of whole runs of 0.4 s changed by +0.15% on Linux and +0.48% on macOS under
`whykilled run`. Both intervals include 0.

**Output.** A job that prints a line per step pays more: the job's stdout becomes
line-buffered, and whykilled copies every line. `--keep-buffering` removes most of that cost
and risks losing the last lines in a buffer when the job is killed.

**Forks.** The sampler thread stops before each `os.fork()` and starts again after it. A
fork took 0.77 ms longer on Linux for that, and 15 ms longer on macOS, so a program that
forks many times a second is slowed down.

**Waiting for the interpreter lock.** The sampler waits for the lock like any other thread.
The next table shows how that goes beside threads that are busy all the time:

| the job in 5 s | stacks, of 50 due | longest time without one: median, worst of 10 runs | work done, against runs without the sampler |
| --- | --- | --- | --- |
| Linux, 1 busy thread | 44 | 0.12 s, 0.12 s | −0.35% [−3.29%, +1.52%] |
| Linux, 2 busy threads | 8 | 1.18 s, 1.29 s | +0.23% [−0.86%, +1.56%] |
| Linux, 3 busy threads | 8 | 1.18 s, 1.80 s | −4.08% [−14.72%, +0.60%] |
| Linux, 1 busy thread, a system call every 58 µs | 6 | 1.60 s, 2.00 s | −6.93% [−8.54%, −5.43%] |
| Linux, 1 busy thread, a system call every 6 µs | 49 | 0.10 s, 0.10 s | +0.95% [−1.28%, +2.97%] |
| macOS, 1 busy thread | 19 | 0.36 s, 0.40 s | +2.21% [−3.63%, +10.59%] |
| macOS, 2 busy threads | 16 | 0.46 s, 0.56 s | −0.08% [−3.58%, +4.40%] |
| macOS, 3 busy threads | 14 | 0.63 s, 0.80 s | +0.00% [−3.98%, +3.11%] |
| macOS, 1 busy thread, a system call every 99 µs | 24 | 0.31 s, 0.32 s | +0.10% [−4.45%, +2.05%] |
| macOS, 1 busy thread, a system call every 10 µs | 26 | 0.26 s, 0.27 s | +0.05% [−6.47%, +6.47%] |

Two or three busy threads hand the lock to each other, and the sampler waits longer for its
turn. A thread that makes a short system call every 58 µs or so gives the lock up for so
short a time that the sampler wakes up too late, again and again. On Linux the sampler then
got 6 of 50 stacks, and the last one could be 2.00 s old. Most of these system calls had to
wake the sampler as well, and the job got less done. With a call every 6 µs the sampler got
49 stacks, and the job lost less. `--stack-interval 0` runs a job without the sampler.

How much such a job loses depends on the machine, and on macOS the runs differ a lot from
each other: two of the four intervals there include 0. This is the first of those two loops,
with a system call every 58 to 111 µs depending on the processor, in all recorded runs. The
files with a commit in their name are from shortly before this version. How the sampler
waits for the lock has not changed since:

| the run | stacks, of 50 due | work done |
| --- | --- | --- |
| Linux, AMD EPYC 9V45: [recorded/overhead-linux.txt] | 6 | −6.93% [−8.54%, −5.43%] |
| Linux, AMD EPYC 7763: [recorded/overhead-linux-39e2e15.txt] | 8 | −5.39% [−6.94%, −2.50%] |
| Linux, Intel Xeon 6975P-C: [recorded/overhead-linux-b34b2f2.txt] | 1 | −2.41% [−2.73%, −2.17%] |
| Linux, AMD EPYC 7763: [recorded/overhead-linux-28cdef3.txt] | 4 | −5.29% [−5.94%, −4.64%] |
| macOS, Apple M1 (Virtual): [recorded/overhead-macos.txt] | 24 | +0.10% [−4.45%, +2.05%] |
| macOS, Apple M1 (Virtual): [recorded/overhead-macos-39e2e15.txt] | 15 | −7.12% [−9.55%, −4.38%] |
| macOS, Apple M1 (Virtual): [recorded/overhead-macos-b34b2f2.txt] | 20 | −2.62% [−7.78%, +0.79%] |
| macOS, Apple M1 (Virtual): [recorded/overhead-macos-28cdef3.txt] | 18 | −2.83% [−5.07%, −1.03%] |

[README]: https://github.com/prawalpokharel/whykilled/blob/main/README.md
[scripts/overhead.py]: https://github.com/prawalpokharel/whykilled/blob/main/scripts/overhead.py
[recorded/overhead-linux.txt]: https://github.com/prawalpokharel/whykilled/blob/main/recorded/overhead-linux.txt
[recorded/overhead-macos.txt]: https://github.com/prawalpokharel/whykilled/blob/main/recorded/overhead-macos.txt
[recorded/overhead-linux-39e2e15.txt]: https://github.com/prawalpokharel/whykilled/blob/main/recorded/overhead-linux-39e2e15.txt
[recorded/overhead-linux-b34b2f2.txt]: https://github.com/prawalpokharel/whykilled/blob/main/recorded/overhead-linux-b34b2f2.txt
[recorded/overhead-linux-28cdef3.txt]: https://github.com/prawalpokharel/whykilled/blob/main/recorded/overhead-linux-28cdef3.txt
[recorded/overhead-macos-39e2e15.txt]: https://github.com/prawalpokharel/whykilled/blob/main/recorded/overhead-macos-39e2e15.txt
[recorded/overhead-macos-b34b2f2.txt]: https://github.com/prawalpokharel/whykilled/blob/main/recorded/overhead-macos-b34b2f2.txt
[recorded/overhead-macos-28cdef3.txt]: https://github.com/prawalpokharel/whykilled/blob/main/recorded/overhead-macos-28cdef3.txt
