# whykilled

A job ends with `Killed`, or with exit code 137, and nothing says why. whykilled runs the
job under a small supervisor that keeps a rolling record on disk while the job runs. When
the job dies, it reads the record and prints the likely cause, the evidence for it, the
last Python stack and the last lines of output.

```bash
whykilled run -- python train.py
```

Linux is the main target. On macOS there is less to see, and the report says what is
missing.

## Example

[examples/leak.py] keeps every record it loads. Here it runs in a container that is
limited to 256 MiB:

```console
$ docker run --rm --memory=256m --memory-swap=256m whykilled-dev whykilled run -- python leak.py
holding 16 MiB
holding 32 MiB
holding 48 MiB
holding 64 MiB
holding 80 MiB
holding 96 MiB
holding 112 MiB
holding 128 MiB
holding 144 MiB
holding 160 MiB
holding 176 MiB
holding 192 MiB
holding 208 MiB
holding 224 MiB
holding 240 MiB

whykilled: `python leak.py` was killed by SIGKILL after 2.11 s (exit status 137)

Likely cause: cgroup out-of-memory kill  [confidence: high]
  The kernel's OOM killer killed the command because the cgroup reached its memory limit of 256.0
  MiB.

Evidence
  - memory.events oom_kill rose from 0 to 1; the rise showed in the reading taken right after the
    end
  - memory.events oom rose from 0 to 1: the cgroup reached its limit and reclaim could not free
    enough
  - memory.events max rose from 0 to 181: allocations ran into the limit that many times
  - memory.max is 256.0 MiB; memory.current was 252.9 MiB (99%) at the last sample, 0.06 s before
    the end; the highest value seen during this run is 256.0 MiB
  - in that sample the cgroup held 250.5 MiB anonymous memory (heap and stacks), 1.2 MiB kernel
    memory
  - swap is not available to this cgroup (memory.swap.max is 0)
  - /proc/vmstat oom_kill rose from 42 to 43 on this machine; the rise showed in the reading taken
    right after the end
  - process tree RSS was 243.9 MiB at the last sample, 0.06 s before the end; it grew from 2.1 MiB
    in the 2.04 s before that (118.8 MiB/s)
  - no signal reached whykilled before the kill

Last Python stack (most recent call last)
  pid 7, thread MainThread, sampled 0.05 s before the end
    File "/examples/leak.py", line 34, in <module>
      train(
    File "/examples/leak.py", line 26, in train
      load_batch(cache, step_mib, seconds)
    File "/examples/leak.py", line 18, in load_batch
      time.sleep(seconds / mib)  # stands in for reading one record from disk

Last stdout (last line 0.03 s before the end)
  | holding 176 MiB
  | holding 192 MiB
  | holding 208 MiB
  | holding 224 MiB
  | holding 240 MiB

Not observable
  - the kernel log: /dev/kmsg could not be read (No such file or directory)
  - signals sent straight to the command that it caught or ignored: only signals that passed through
    whykilled, or that ended the command, are recorded
  - GPU memory: nvidia-smi was not found

Check next
  - Raise the memory limit or lower the job's peak memory use.
  - To confirm from outside: `docker inspect -f '{{.State.OOMKilled}}' <container>`, `kubectl
    describe pod <pod>` (Reason: OOMKilled), or on the host `dmesg -T | grep -i 'killed process'`.

Record: /root/.local/state/whykilled/whykilled-runs/20261209-152855-368-1
`whykilled why` prints this report again; add `--lines N` for more output.
```

The exit code of that command is 137, the same as without whykilled. The stack is the last
sample that was taken before the kill, and the report says how old it is.

## Install

```bash
pip install whykilled
```

It needs Python 3.10 or newer and nothing outside the standard library. The job may use
another Python than whykilled does.

## Usage

```bash
whykilled run -- python train.py --epochs 10
```

The command runs as usual: its output passes through, and so does its exit code. When a
signal ends the command, the exit code is 128 plus the signal number, which is 137 for
SIGKILL, and the report goes to stderr. After an ordinary error exit there is one line,
and after a clean exit there is nothing.

```bash
whykilled why
```

This prints the report for the most recent run again. The report at the end of a run
shows the last 5 lines of output, `whykilled why` shows 15, and `whykilled why --lines N`
shows N. `whykilled why --all` adds every thread and every Python process,
`whykilled why --json` prints the report as JSON, and `whykilled list` lists the recorded
runs. `whykilled run --help` shows the options.

Records are kept in a `whykilled-runs` folder under `~/.local/state/whykilled`, and the
last 20 runs are kept. `--dir` or `WHYKILLED_DIR` moves them. whykilled lists and deletes
only the folders it made: each has a run id for a name and a `meta.json` that whykilled
wrote. When the records folder cannot be written, as on a read-only root, the record goes
to `whykilled-<uid>` under `$TMPDIR`, or `/tmp`, and whykilled says so. When that fails
too, the command runs without a record.

### Signals and the terminal

The command runs in a process group of its own. A signal sent to whykilled, or to
whykilled's whole process group, reaches the command once. When whykilled runs in the
foreground of a terminal, it hands the terminal to the command. Ctrl-C then goes to the
command directly, and Ctrl-Z stops the command and whykilled together, so that `fg`
continues both.

When a script that runs on a terminal starts whykilled, the command stays in the
script's process group, so Ctrl-C stops the script too, as it would without whykilled.
whykilled then passes on no SIGINT or SIGQUIT while the script is in the foreground,
because the terminal has sent them to the command already. Other signals sent to the
script's whole group, such as SIGTERM, reach the command directly, and whykilled passes
them on as well.

When whykilled itself is killed, the command goes with it on Linux. The kernel sends it
SIGKILL (`PR_SET_PDEATHSIG`), but not the processes that the command started. On macOS
the command runs on, and `whykilled why` says so. Output that processes left behind by
the command write after it has ended still passes through.

### In a container

`docker stop` and `docker kill` end whykilled together with the job when it is the first
process of the container, so nothing is left to print a report. Put the records on a
volume and ask afterwards:

```console
$ docker run -d --name job -v records:/records -e WHYKILLED_DIR=/records whykilled-dev \
      whykilled run -- python ignores_sigterm.py
$ docker stop -t 3 job
$ docker run --rm -v records:/records -e WHYKILLED_DIR=/records whykilled-dev whykilled why
whykilled: `python ignores_sigterm.py`: the record stops after 3.99 s with no exit entry

Likely cause: stop request, then SIGKILL after the grace period  [confidence: medium]
  Something asked the job to stop with SIGTERM and, about 2.95 s later, killed whykilled, and the
  command with it. This is how an orchestrator stop, a preemption or a time limit ends a job that
  does not exit in time.

Evidence
  - the record stops at 15:29:03.907 with no exit entry: whykilled was stopped, so the end itself
    was not observed
  - whykilled has the kernel kill the command when whykilled dies (PR_SET_PDEATHSIG), so the command
    ended with it, even if only whykilled was killed
  - whykilled received SIGTERM at 15:29:00.955 and forwarded it to the command
```

That is the start of the report. A job ended with `docker kill` leaves no stop request in
the record, and the report says so:

```console
$ docker rm job
$ docker run -d --name job -v records:/records -e WHYKILLED_DIR=/records whykilled-dev \
      whykilled run -- python busy.py
$ docker kill job
$ docker run --rm -v records:/records -e WHYKILLED_DIR=/records whykilled-dev whykilled why
whykilled: `python busy.py`: the record stops after 1.03 s with no exit entry

Likely cause: everything was stopped at once, with no warning  [confidence: low]
  Every process of the job, whykilled included, stopped at once, with no stop request first. Memory
  was running short in the last samples, so a kill for memory is possible. The record cannot tell
  that from a SIGKILL to the whole container or from the machine going away. So does a SIGKILL to
  whykilled alone, because the command dies with it.
$ docker run --rm -v records:/records -e WHYKILLED_DIR=/records whykilled-dev whykilled list
RUN                    STARTED              LENGTH  ENDED AS        COMMAND
20261209-152859-919-1  2026-12-09 15:28:59  3.99 s  term-then-kill  python ignores_sigterm.py
20261209-152904-830-1  2026-12-09 15:29:04  1.03 s  vanished        python busy.py
```

Other containers had filled the swap of the Docker VM and left 8 to 10% of its RAM
available during these runs. The job held under 10 MiB of that memory, so a `kill -9`
from outside is still reported as one, but the report for `docker kill` cannot rule out a
kill for memory and gives low confidence.

## What is recorded

Everything is written while the job runs, so the record is complete up to the last sample
when SIGKILL arrives, whether it hits the job or whykilled itself.

- **Memory**, every 0.5 s: resident memory of the job's process tree; the cgroup's usage,
  peak, limit, swap, pressure and event counters (`memory.events` on cgroup v2,
  `memory.failcnt` and `memory.oom_control` on v1); host `MemAvailable`, swap and the
  `oom_kill` counter of `/proc/vmstat`. The counters are read once more right after the
  job has ended.
- **Python stacks**, every 0.1 s: a daemon thread inside each Python process of the job
  writes the stacks of its threads, up to 64 threads and 100 frames deep. It gets there
  through `PYTHONPATH` and a `sitecustomize` module, so the job's code does not change.
  Subprocesses and forked children are sampled too.
- **Signals** that reach whykilled. It passes SIGTERM, SIGINT, SIGHUP, SIGQUIT, SIGUSR1
  and SIGUSR2 on to the command, as described under Signals and the terminal, and notes
  the time.
- **Output**: the most recent lines of stdout and stderr.
- **Crashes**: `faulthandler` writes the Python stack of a segfault into the record.
- **GPU memory** through `nvidia-smi`, and OOM lines of the **kernel log**, where they
  are available. Neither has been tried on a real system yet. When `nvidia-smi` fails,
  the report lists its message under what could not be observed.

A record stays small: 2400 memory samples at most (older ones are thinned out), two
64 KiB segments of output, and two 64 KiB segments of stacks for each Python process.

## What the report can say

| Reported cause | What it rests on |
| --- | --- |
| cgroup out-of-memory kill | an `oom_kill` counter rose as the job died, and the job's cgroup or a parent of it reached its memory limit |
| host out-of-memory kill | an `oom_kill` counter rose as the job died, no cgroup limit was reached, and the machine was nearly out of memory |
| out-of-memory kill (the limit that was hit is not visible from here) | an `oom_kill` counter rose as the job died, and neither a limit that was reached nor a shortage of the machine shows |
| stop request, then SIGKILL after the grace period | whykilled received a stop signal, passed it on, and SIGKILL followed within 15 minutes |
| SIGKILL sent from outside, with no memory pressure | SIGKILL with no stop request, no counter moved, and memory was not short |
| SIGKILL sent from outside while memory was running out | the same, with memory short, and the job held at least half of the memory in use or its cgroup was at its own limit: a userspace watchdog such as systemd-oomd is the likely sender |
| everything was stopped at once, with no warning and no memory pressure | the record ends with no exit entry and no stop request |
| whykilled was stopped with no warning | the same, where the command is not killed together with whykilled (macOS) and nothing shows whether it ran on |
| whykilled was stopped, but the job ran on | the record ends with no exit entry, and the command is still running, or a Python process of the job wrote stack samples after whykilled stopped |
| unknown | nothing in the record separates these cases |

Memory watchdogs and the kernel's OOM killer go for the processes that hold the most
memory. A SIGKILL while memory was short is put down to a watchdog only when the job held
at least half of the memory in use on the host, or when its cgroup was at a limit of its
own. Otherwise the report says that memory was short, gives the job's share of it, and
names a sender outside the job, with medium confidence at most. The two titles that end
in "no memory pressure" lose that ending when memory was short or nearly so. A host swap
that is nearly full while the job holds none of it lowers the confidence to medium. A
record that just stops while memory was short gets low confidence, because a kill for
memory fits it as well as a SIGKILL to the whole container. It is called a host
out-of-memory kill only when the job held at least half of the memory in use.

A stop request counts as the first step of a stop and a kill only when it came less than
15 minutes before the SIGKILL, and the confidence drops when more than 2 minutes passed
between them.

Each report gives a confidence (high, medium or low), the evidence, a list of what could
not be observed, and what to check next. A crash in native code, an unhandled SIGTERM and
an ordinary error exit are reported as what they are. Text that comes from the record,
such as the command, thread names and output, is shown with terminal control sequences
removed or escaped, and a record that cannot be read gives a one-line error.

## Limits

- The stack is a sample, not the moment of death. A native call that holds the
  interpreter lock cannot be sampled until it returns. The report then says how late the
  sample was taken, or that no sample was taken for a while.
- A Python started with `-I`, `-E` or `-S` ignores `PYTHONPATH` and is not sampled. The
  report then says that no Python process loaded the hook. A program that is not Python
  gets everything except a stack.
- Nobody can see who sent a SIGKILL. The report names the likely kind of sender from what
  happened before it.
- Signals that go straight to the command and that it catches or ignores are not
  recorded.
- A signal that was ignored when whykilled started, as under `nohup` or in a background
  job of a shell script, stays ignored for whykilled and for the command.
- On macOS the command runs on when whykilled is killed, and on Linux the processes that
  the command started do. The record then ends where whykilled stopped.
- whykilled has to run around the job itself. `whykilled run -- docker run ...` observes
  only the Docker client, and the report says that the job ran where it could not be
  observed.
- The supervisor runs in the job's cgroup and its memory counts against the limit
  (15.1 MiB resident in the Linux run under Overhead). When the job reaches that limit, the kernel's OOM killer
  may pick whykilled as well. In one of more than 50 runs of the 256 MiB example,
  whykilled itself got SIGKILL and printed no report. The record was on disk, and
  `whykilled why` read it afterwards. The kernel log of that run was gone before it
  could be read, so what sent the SIGKILL was not confirmed.
- A piped Python stdout becomes line-buffered, so that the last lines are not lost in a
  buffer when the job is killed. `--keep-buffering` turns that off.
- whykilled is one thread that copies the job's output and takes the memory samples in
  turn. A job that prints a great deal pays for the copy, as the overhead numbers show.
- When stdout is a terminal, whykilled puts a pseudo-terminal in between. Full-screen
  programs have not been tried. `--no-capture` leaves the terminal alone.

## Overhead

[scripts/overhead.py] measures what whykilled costs a Python job. It reads CPU time
inside the job, so the sampler thread is counted, and it pairs every measurement with a
baseline taken right next to it. Brackets give 95% intervals. The full outputs are
[recorded/overhead-linux.txt] and [recorded/overhead-macos.txt]. The macOS run is from
2026-12-16. The Linux run is from 2026-12-09, before two later fixes to how the sampler
thread ends at exit and to how the command's process group is made.

| | Linux container | macOS |
| --- | --- | --- |
| machine | Docker Desktop VM on an Apple M2, 8 CPUs, Python 3.12.16 | Apple M2, 4 performance and 4 efficiency cores, Python 3.12.16 |
| load average at the start and the end | 1.2 and 1.3 in the VM | 3.4 and 4.2 |
| one stack sample, built and written, 22 frames deep | 9.6 µs | 9.1 µs |
| the same, 100 frames deep | 30.5 µs | 28.4 µs |
| one stack sample inside a CPU-bound job, everything included | 258 µs [171, 382] | 267 µs [131, 503] |
| that at the default 10 samples per second | 0.26% of one core [0.17%, 0.38%] | 0.27% of one core [0.13%, 0.50%] |
| CPU time of whole runs under `whykilled run`, against plain `python` | +1.47% [−0.35%, +2.33%] | +2.39% [+1.52%, +3.84%] |
| the same comparison between two runs of plain `python` | +0.06% [−2.40%, +1.74%] | −0.72% [−1.59%, +0.62%] |
| CPU per printed line, all processes: plain `python` | 1.20 µs | 1.10 µs |
| the same under `whykilled run` | 4.30 µs | 3.55 µs |
| the same under `whykilled run --keep-buffering` | 1.70 µs | 1.35 µs |
| start-up of `python -c pass`: plain, under `whykilled run` | 5.6 ms, 48.4 ms | 14.2 ms, 70.1 ms |
| one memory sample of the supervisor, CPU | 142 µs | 40 µs |
| memory of the supervisor | 15.1 MiB resident | 11.5 MiB physical footprint |

A stack sample takes 9 to 10 µs to build and write. Inside a CPU-bound job it costs more,
because the sampler thread has to take the interpreter lock from the job's main thread.
That cost was measured with the sampler switched on and off between 0.25 s slices of one
job, at a stack every 0.001 s, and scaled down to the default rate. It came to about 0.3%
of one core on both machines, with intervals that reach from 0.1% to 0.5%.
`--stack-interval 0.5` takes a fifth as many samples. Both machines had little else to do
during these runs, and the cost on a busy machine was not measured for this version.

Whole runs of 0.4 s of CPU under `whykilled run` used 1.5% more CPU than plain runs on
Linux, which is within the noise, and 2.4% more on macOS. On macOS that is more than the
3 samples per run account for, and the cause has not been found.

A job that prints a line per step pays more: the job's stdout becomes line-buffered, and
whykilled copies every line. `--keep-buffering` removes most of that cost and risks
losing the last lines in a buffer when the job is killed.

## macOS

macOS has no cgroups and no OOM-kill counter. whykilled records the memory footprint of
the process tree and the system's memory pressure level, and it lowers its confidence: a
kill for memory cannot be ruled out there. The command is not killed together with
whykilled there either. The start of a report for a job that another process killed with
`kill -9`:

```console
whykilled: `python killed_from_outside.py` was killed by SIGKILL after 2.04 s (exit status 137)

Likely cause: SIGKILL sent from outside  [confidence: low]
  SIGKILL ended the command with no stop request before it. macOS reported memory pressure at the
  warning level, one below critical. That makes a kill for memory unlikely, but macOS has no counter
  that rules it out. The likely sender is another process.

Evidence
  - macOS memory pressure level was warning at the last sample, 0.02 s before the end (41% of memory
    free by the kernel's count)
  - process tree memory footprint was 9.7 MiB at the last sample, 0.02 s before the end
  - no signal reached whykilled before the kill
```

## What was checked

- The test suite (`pytest -m "not docker"`) passed on 2026-12-16 on macOS 26.6.2 on an
  Apple M2 with Python 3.10.22, 3.11.18, 3.12.11, 3.13.7, 3.14.7 and 3.15.2: 278 to 280
  tests passed on each, and 5 or 6 were skipped. Most tests start real processes and send
  real signals. The classification tests use synthetic records and fake cgroup trees.
  Ctrl-C and Ctrl-Z are tested on a pseudo-terminal, with a small job-control shell
  written for the tests in place of bash or zsh.
- [GitHub Actions][tests] runs the suite on Linux for every push, together with the
  container tests (`pytest -m docker`): a cgroup OOM kill at 256 MiB, a `kill -9` from
  outside, `docker stop`, and `docker kill`.
- `sh scripts/docker_cases.sh` gave the container examples above on 2026-12-09. Its output
  is [recorded/docker_cases.log]. The script gives its container and volume unique names
  and prints them as `job` and `records`.

Not checked: cgroup v1, a host OOM kill, userspace OOM killers such as systemd-oomd and
earlyoom, Kubernetes, Slurm, GPUs and `nvidia-smi` (a failing `nvidia-smi` is faked in a
test), a readable kernel log, bash and zsh job control, and full-screen programs in a
terminal.

## Development

From a checkout of the repository:

```bash
python3 -m venv ~/.venvs/whykilled
~/.venvs/whykilled/bin/pip install -e ".[dev]"
~/.venvs/whykilled/bin/pytest -m "not docker"
~/.venvs/whykilled/bin/pytest -m docker
~/.venvs/whykilled/bin/ruff check .
sh scripts/docker_cases.sh
```

`pytest -m docker` and `scripts/docker_cases.sh` need a running Docker daemon.

## License

MIT. See [LICENSE].

[examples/leak.py]: https://github.com/prawalpokharel/whykilled/blob/main/examples/leak.py
[scripts/overhead.py]: https://github.com/prawalpokharel/whykilled/blob/main/scripts/overhead.py
[recorded/overhead-linux.txt]: https://github.com/prawalpokharel/whykilled/blob/main/recorded/overhead-linux.txt
[recorded/overhead-macos.txt]: https://github.com/prawalpokharel/whykilled/blob/main/recorded/overhead-macos.txt
[recorded/docker_cases.log]: https://github.com/prawalpokharel/whykilled/blob/main/recorded/docker_cases.log
[LICENSE]: https://github.com/prawalpokharel/whykilled/blob/main/LICENSE
[tests]: https://github.com/prawalpokharel/whykilled/actions/workflows/tests.yml
