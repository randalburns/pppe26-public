# Reading the trend of the Karp–Flatt fraction

Measure the speedup $S$ on $n$ threads and solve Amdahl's law for the serial
fraction:

$$e = \frac{1/S - 1/n}{1 - 1/n}$$

One value of $e$ says little. Its trend as $n$ grows is a diagnosis. Each
program here produces one trend, measured on an Apple M5 (4 performance cores,
6 efficiency cores).

```
build:    make
measure:  make run      # writes NAME.M5.csv, about a minute
plot:     make plot     # writes NAME.svg
```

| program | trend of $e$ | what causes it |
|---|---|---|
| `flat.c` | flat, about 0.12 | one unit of work in ten is serial |
| `rising.c` | rising, 0.03 to 0.25 | the memory system fills up |
| `jumps.c` | steps up at the fifth thread, 0.017 to 0.035 | the fifth thread runs on a slower core |
| `falling.c` | falling, 0.97 to 0.34 | the parallel algorithm does twice the work |
| `cache.c` | negative and flat, about −0.11 | each thread's data fits in its own L1 |

## How it is measured

`harness.h` times `run(threads)` for every thread count in one process. It runs
each count once to warm up, then 9 times, in rounds that alternate between
ascending and descending counts. The CSV holds the median, fastest and slowest
time. Speedup and $e$ come from the medians, and speedup is against the
one-thread time of the same run.

macOS cannot pin a thread to a core. The scheduler decides where threads run.
The programs that stop at 4 threads assume the scheduler puts 4 busy threads
on the 4 performance cores. That was not checked directly.

Idle libomp workers spin for 200 ms by default. The harness turns that off
(`kmp_set_blocktime(0)`), so that the idle workers of a 10-thread run don't
hold the fast cores during the 2-thread run after it.

The numbers below were measured on 2026-11-30, on battery power, with a
browser and an editor open but idle. A second run gave the same speedups
within 1% for `flat`, `falling` and `cache`, within 3% for `rising`, and
within 1% for `jumps` except at 9 threads (6.78 against 6.48).

## flat: a fixed serial fraction

`flat.c` does 100,000 units of the same work. A unit is 4096 multiply-adds,
each waiting for the last. One unit in ten runs in a chain, where each needs
the result of the one before. The other nine in ten run in a `parallel for`.
The serial fraction is 0.10 by construction.

| threads | time (ms) | speedup | $e$ |
|---:|---:|---:|---:|
| 1 | 310.2 | 1.00 | |
| 2 | 172.2 | 1.80 | 0.110 |
| 3 | 128.8 | 2.41 | 0.123 |
| 4 | 104.8 | 2.96 | 0.117 |

![flat: speedup and e](flat.svg)

$e$ stays between 0.11 and 0.12. Amdahl's law describes this program, and
$1/e$, about 8.5, is the ceiling on its speedup. $e$ is a little above the 0.10
built in, because the parallel part does not speed up perfectly either: the
same loop with no serial part (`jumps.c`, 2 to 4 threads) has $e$ of 0.01 to
0.02.

## rising: a shared resource fills up

`rising.c` computes `a[i] = sqrt(b[i]) * sqrt(c[i])` over three arrays of
128 MB, 30 times. Every iteration is independent. Each one moves 24 bytes to or
from memory.

| threads | time (ms) | speedup | $e$ |
|---:|---:|---:|---:|
| 1 | 233.4 | 1.00 | |
| 2 | 120.2 | 1.94 | 0.030 |
| 3 | 101.5 | 2.30 | 0.153 |
| 4 | 101.9 | 2.29 | 0.249 |

![rising: speedup and e](rising.svg)

Nothing in this program is serial, and at two threads $e$ says so. Then it
climbs. One thread is limited by the square roots. Three threads ask for more
memory traffic than the machine delivers, and the fourth adds nothing: 101 ms
at three threads and at four. No fixed serial fraction fits a curve like this.
If speedup stays at 2.3, $e$ keeps rising toward 1/2.3, about 0.44.

The limit is memory and not the cores: the plain triad `a[i] = b[i] + 3*c[i]`
over the same arrays takes 3.4 ms a pass on one thread and 3.4 ms on four, and
that is the floor this program reaches (101 ms for 30 passes).

Between runs, $e$ at two threads varied from 0.004 to 0.030. The values at
three and four threads varied by 0.015 or less.

## jumps: a slower core joins

`jumps.c` is the parallel loop of `flat.c` with no serial part, with
`schedule(static)`, on 1 to 10 threads. The machine has 4 performance cores.
From the fifth thread on, something runs on an efficiency core.

| threads | time (ms) | speedup | $e$ |
|---:|---:|---:|---:|
| 1 | 307.8 | 1.00 | |
| 2 | 155.8 | 1.98 | 0.012 |
| 3 | 107.6 | 2.86 | 0.024 |
| 4 | 80.8 | 3.81 | 0.017 |
| 5 | 70.3 | 4.38 | 0.035 |
| 6 | 61.0 | 5.05 | 0.038 |
| 7 | 54.5 | 5.65 | 0.040 |
| 8 | 50.1 | 6.15 | 0.043 |
| 9 | 47.5 | 6.48 | 0.049 |
| 10 | 45.0 | 6.84 | 0.051 |

![jumps: speedup and e](jumps.svg)

The $e$ axis of this chart is zoomed, 0 to 0.08. The others run from −0.2 to
1.1.

$e$ is about 0.02 on the performance cores and doubles at the fifth thread.
The program did not change. The fifth core did: each performance core adds
about 0.95 to the speedup, each efficiency core about 0.5. Karp–Flatt counts
every core as a whole core, so the missing half shows up as serial fraction.
After the step, $e$ keeps creeping up, from 0.035 to 0.051. What causes the
creep was not measured.

The step is small, because the scheduler softens it. With a static schedule,
a thread that stayed on an efficiency core would finish its share long after
the others, and five threads would be slower than four. That is not what
happens. In a separate test that recorded when each thread finished, the five
threads of a 70 ms run all finished between 65 and 72 ms: no thread was left
behind, and none finished at the 62 ms a performance core would need. The
scheduler moves the threads around, so that they share the slow core.

It needs time to do that. With a unit of 64 multiply-adds, where the whole
one-thread run takes 27 ms, the same loop took 7.1 ms on four threads and
9.9 ms on five, and $e$ jumped from 0.016 to 0.21. The size of the jump depends
on how long the run is.

Steering threads 5 to 10 onto the efficiency cores with a background QoS class
(as `examples/sharing/sharing.M5.cpp` does) gives a larger jump, to an $e$ of
0.25 to 0.43, but the times were erratic: the slowest of 9 runs took up to twice
as long as the fastest. It is not used here.

## falling: going parallel has a price, paid once

`falling.c` computes a prefix sum, `y[i] = x[0] + ... + x[i]`, over 128 MB of
doubles, 20 times. The serial loop reads `x` once. The parallel algorithm
reads it twice: each thread sums its block, one thread adds up the block sums
so that each block knows where to start, and then each thread scans its block.
Speedup is against the serial loop, so one thread runs the serial loop.

| threads | time (ms) | speedup | $e$ |
|---:|---:|---:|---:|
| 1 | 178.0 | 1.00 | |
| 2 | 175.1 | 1.02 | 0.968 |
| 3 | 118.4 | 1.50 | 0.498 |
| 4 | 89.9 | 1.98 | 0.340 |

![falling: speedup and e](falling.svg)

Two threads are no faster than one, and $e$ is nearly 1. Then it falls, close
to $1/(n-1)$. The parallel algorithm does about twice the work of the serial
loop. That cost is paid once, on going parallel, and every later thread
divides it. If the time on $n$ threads is $k\,T_1/n$, then $e = (k-1)/(n-1)$,
and the table fits $k$ of about 2.

This is absolute speedup. Measured against the two-pass algorithm on one
thread (relative speedup), the same program gave speedups of 1.96, 2.84 and
3.69, and a flat $e$ of 0.02 to 0.03. The falling trend comes from the choice
of baseline. A falling $e$ says: something was paid for at the start that is
not being paid for again.

## cache: the extra cores bring cache with them

This is the other textbook cause of a falling $e$. On this machine it gave a
negative $e$, but not a falling one.

`cache.c` does 100 million random reads of a 512 KB table. The table is cut
into one slice per thread and each thread reads only its own slice. Each read
picks the next slot from the value just read, so every read waits for the one
before. The total work is the same at every thread count. A performance core
has 128 KB of private L1 cache: on one thread the table is four times that,
and on four threads each slice fits.

| threads | time (ms) | speedup | $e$ |
|---:|---:|---:|---:|
| 1 | 401.3 | 1.00 | |
| 2 | 178.4 | 2.25 | −0.111 |
| 3 | 104.6 | 3.84 | −0.109 |
| 4 | 65.6 | 6.12 | −0.115 |

![cache: speedup and e](cache.svg)

Speedup is superlinear, 6.1 on four cores, and $e$ is negative: no serial
fraction is below zero, so Amdahl's law is not the model here. But $e$ is flat
at −0.11. A likely reason, not measured: the share of a slice that fits in L1
grows in proportion to the thread count (a quarter, a half, three quarters,
all), so the time per read falls by the same amount with each thread, and that
gives a constant $e$.

The reads have to depend on each other for this to show. With independent
random reads of the same table, speedup was 1.98, 2.86 and 3.82 on 2, 3 and 4
threads: no gain from the smaller slices.

The M5's L2 is shared by the four performance cores, so adding cores adds L1
but no L2.

## fft_weak: weak scaling of an FFT

`fft_weak.c` is a different kind of experiment. The problem grows with the
threads: $N = n \times 2^{20}$ complex doubles on $n$ threads, so the memory
per thread is constant. It does not use `harness.h`.

```
make run_fft     # five repeats of ./fft_weak 20, and of ./fft_weak 20 serial
make plot        # also writes fft_weak.svg, from medians of the repeats
```

An FFT does $(N/2)\log_2 N$ butterflies, so the work per thread grows by one
stage for every doubling. Perfect parallelism would give a weak efficiency of
0.95 on two threads and 0.91 on four. Measured, over four repeats:

| threads | $N$ | bit reversal (ms) | stages (ms) | total (ms) | $T(1)/T(n)$ |
|---:|---:|---:|---:|---:|---:|
| 1 | $2^{20}$ | 2.9–4.6 | 9.9–11.9 | 12.9–16.5 | 1 |
| 2 | $2^{21}$ | 4.3–6.6 | 11.4–12.5 | 15.7–19.1 | 0.82–0.90 |
| 4 | $2^{22}$ | 6.4–7.3 | 20.1–20.3 | 26.6–27.5 | 0.48–0.60 |

![fft_weak: time by step, and weak efficiency](fft_weak.svg)

The stages scale to two threads and then stop: every stage streams the whole
array, and four threads are limited by the memory system, as in `rising.c`.
With `serial`, bit reversal stays on one thread and grows with $N$ (about 4,
8 and 14 ms); the efficiency at four threads falls to 0.45–0.47.
[Lecture 19](../../course_materials/19.weakscaling.md) has the analysis.

## The same programs on 32 cores

All of the above were also run on an AWS c7a.8xlarge: an AMD EPYC 9R14 with 32
identical cores, no SMT, one NUMA node, and four L3 caches shared by 8 cores
each ([machine.c7a.txt](machine.c7a.txt)). One thread is pinned per core, in
core order, so threads 1 to 8 share the first L3.

```
./run_cloud.sh c7a                       # on the machine: builds and runs everything
python plot_scaling.py c7a               # writes NAME.c7a.svg
python plot_fft.py c7a                   # writes fft_weak.c7a.svg
```

| program | speedup on 32 threads | $e$ | reading |
|---|---:|---|---|
| `flat.c` | 7.75 | 0.1007 to 0.1010 at every count | Amdahl's law, to three digits |
| `jumps.c` | 31.75 | at most 0.0002 | identical cores: no jump |
| `rising.c` | 30.5 | at most 0.010 | compute-bound on this machine |
| `rising.c -DTRIAD` | 4.62 | 0.78 rising to 0.88 at 8 threads, then falling to 0.19 | the first 8 cores share a memory limit |
| `falling.c` | 8.65 | 0.91 falling to 0.087, level from 4 to 8 threads | twice the work, and the same memory limit |
| `cache.c` | 64.9 | −0.156 rising to −0.016 | a slice fits L1 from 16 threads on |

![flat on 32 cores](flat.c7a.svg)
![the triad on 32 cores](rising_triad.c7a.svg)
![falling on 32 cores](falling.c7a.svg)
![cache on 32 cores](cache.c7a.svg)
![jumps on 32 cores](jumps.c7a.svg)
![rising on 32 cores](rising.c7a.svg)

The triad's speedup is 1.12 on every count from 2 to 8 threads, and from 8
threads on its time fits $T(n) = 8\,T(8)/n$ (145 ms predicted at 16 threads,
152 measured; 73 predicted at 32, 71 measured). That is what one core's worth
of memory bandwidth per group of 8 cores would give, with a static schedule.
Why a group is limited that way was not measured, and the instance shares its
processor with other tenants. A second run of the triad agreed within 1%.

The FFT, with $N$ from $2^{20}$ on one thread to $2^{25}$ on 32 (medians of
five repeats, which agreed within 1.5%):

| threads | bit reversal (ms) | stages (ms) | total (ms) | $T(1)/T(n)$ | serial bit reversal: total (ms) | $T(1)/T(n)$ |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.5 | 22.1 | 25.7 | 1 | 25.5 | 1 |
| 2 | 11.8 | 26.1 | 38.0 | 0.67 | 43.5 | 0.58 |
| 4 | 17.1 | 39.2 | 56.5 | 0.45 | 90.9 | 0.28 |
| 8 | 18.8 | 94.1 | 112.7 | 0.23 | 211 | 0.12 |
| 16 | 22.9 | 106.7 | 129.4 | 0.20 | 351 | 0.07 |
| 32 | 32.8 | 130.4 | 162.9 | 0.16 | 735 | 0.03 |

![fft_weak on 32 cores](fft_weak.c7a.svg)

## Caveats

* The scheduler places the threads. Results can change with load, power source
  and macOS version.
* All times are medians of 9. The CSVs also hold the fastest and slowest run.
  Single slow outliers appear (in `falling`, one three-thread run took 207 ms
  against a median of 118 ms), which is why the median is used.
* Even the cleanest loop here has an $e$ of 0.01 to 0.02 on 2 to 4 threads.
  What it is was not measured. A lower clock with more cores active is one
  guess.

## Close against spread on the 32 cores

`falling` and `rising_triad`, each run with `OMP_PROC_BIND=close` (fill one L3
group of 8 cores before the next) and with `OMP_PROC_BIND=spread` (deal the
threads across the four groups). `OMP_PLACES=cores` in both.

```bash
for b in falling rising_triad; do for bind in close spread; do
  OMP_PLACES=cores OMP_PROC_BIND=$bind MAX_THREADS=32 ./$b > $b.$bind.c7a.csv
done; done
python plot_bind.py
```

![close against spread](bind.c7a.svg)

With spread, the triad reaches 3.64× on 4 threads and 4.43× on 8 (1.12× and
1.11× with close), and `falling` loses its plateau from 4 to 8 threads. At 32
threads the two placements agree. The close runs here are a second instance of
the same type; they agree with `falling.c7a.csv` and `rising_triad.c7a.csv`
within 5%.
