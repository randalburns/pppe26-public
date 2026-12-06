# Activity 6 — Reading a Program with Karp–Flatt

## Background

Lecture 18 gave a way to read a speedup curve. Measure the speedup `S` on `n`
threads and compute the Karp–Flatt serial fraction

$$e = \frac{1/S - 1/n}{1 - 1/n}$$

One value of `e` says little. Its **trend** as `n` grows says what kind of
thing is limiting the program:

| trend of `e` | what it means |
|---|---|
| flat | a fixed serial fraction, as Amdahl's law assumes |
| rising | a cost that grows with the cores |
| falling | a cost paid once |
| a jump | the resources changed |

In this activity you measure `e` for a program on your own machine, on every
available thread count, and say what the trend tells you.

## Setup

You need `clang` and the OpenMP runtime `libomp`.

* macOS: `brew install libomp`
* Ubuntu: `sudo apt install clang libomp-dev`

Build the programs:

```bash
cd activities/activity6
make
```

Each program sweeps from one thread up to the number of logical CPUs
available to OpenMP. On systems with simultaneous multithreading,
this includes hardware threads that share a physical core. You can set
`MAX_THREADS` (2–64) to limit the sweep, for example
`MAX_THREADS=12 ./blur > blur.mine.csv`. Use the same limit for both
programs, and report it if you set one. The operating system chooses where
the threads run by default, so a change in core type may be hard to see.
Each program measures each thread count nine times and prints a table:

```
threads,seconds,min_seconds,max_seconds,speedup,e
```

* `seconds` is the median of the nine runs, and `speedup` and `e` are
  computed from the medians. The one-thread row is the speedup baseline,
  and `e` is undefined for that row
* runtime depends on the machine and how many thread counts you measure
* measure on a quiet machine: close what you can, and plug a laptop in.
  Lecture 18 lists what goes wrong when the machine is busy

To draw the speedup and `e`, use Python with `matplotlib`. If needed, install
it in a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install matplotlib
```

The examples below use `mine` to match the filenames `blur.mine.csv` and
`hashtable.mine.csv`. To mark a known boundary between faster and slower
cores, give the number of fast cores as the second argument, for example
`python3 plot.py mine 4`.

## Part 1 — An image blur

[blur.c](blur.c) blurs a large image. Each pixel of the output is the
average of the 9 pixels around it in the input.

```c
#pragma omp parallel for schedule(static) num_threads(threads)
for (long y = 1; y < H - 1; y++)
    for (long x = 1; x < W - 1; x++) {
        float s = 0;
        for (int dy = -1; dy <= 1; dy++)
            for (int dx = -1; dx <= 1; dx++) s += in[(y + dy) * W + x + dx];
        out[y * W + x] = s * (1.0f / 9);
    }
```

* every pixel is independent of every other. Nothing in this loop is serial
* the image is 8192 × 4096 floats: 128 MB in and 128 MB out
* each thread gets an equal band of rows

**1a.** Describe your machine: the processor, how many cores it has, and
whether they are all the same kind.

* macOS: `sysctl hw.perflevel0 hw.perflevel1`
* Linux: `lscpu` and `lscpu -e`

**1b.** Measure `e` across the thread counts in your sweep.

```bash
./blur > blur.mine.csv
python3 plot.py mine
```

Run it three times. If the results differ substantially, check for
background activity and try again. Mention any variation that affects your
interpretation. Hand in the table from one run and its chart
(`blur.mine.svg`).

**1c.** Describe the trend in `e`. Is it flat, rising or falling?

**1d.** What does that trend tell you about this program? The loop has no
serial part, so `e` is not measuring serial work. What is it measuring?

**1e.** Is there a jump in `e`? If there is, at which thread count? What
does the jump tell you about the machine underneath? Use your answer to 1a.
If you see no clear jump, report that and explain what your results show.

## Part 2 — A partitioned hash table

[hashtable.c](hashtable.c) counts keys in a hash table. It handles 40
million requests, each one "add one to the count for this key".

On **one thread** there is one table, and each request is applied as it is
read.

On **`n` threads** the table is cut into `n` partitions, and thread `t` owns
partition `t`. A key's hash says which partition it belongs to. No thread
ever touches another thread's partition, so there are no locks and no
atomics. This is how a distributed hash table works.

But a request can arrive at any thread, so the work takes two steps:

```c
// route: each thread reads its share of the requests and puts each one
// in an outbox for the thread that owns the key
for (long i = OPS * t / n; i < OPS * (t + 1) / n; i++) {
    uint64_t key = req[i];
    int owner = (int)((HASH(key) >> 32) * n >> 32);
    box[((long)t * n + owner) * cap + count[owner]++] = (uint32_t)key;
}

#pragma omp barrier                 // every request is in an outbox

// apply: each thread applies the requests that were sent to it
for (int s = 0; s < n; s++) {
    uint32_t *in = box + ((long)s * n + t) * cap;
    for (long i = 0; i < sent[s][t]; i++) update(mine, len, in[i]);
}
```

* the table is 4 MB and one tenth full
* both steps run in parallel. Nothing here is serial

**2a.** Measure `e` across the thread counts in your sweep.

```bash
./hashtable > hashtable.mine.csv
python3 plot.py mine
```

Run it three times, as in 1b. Hand in the table from one run and its chart
(`hashtable.mine.svg`).

**2b.** Describe the trend in `e`. Is it flat, rising or falling?

**2c.** Explain the trend in `e`. What in the program accounts for it, and
which properties of your machine show in the curve? Use your answer to 1a.

**2d.** Is there a jump in `e`? If there is, is it at the same thread count
as in Part 1? What does it tell you about the machine? If you see no clear
jump, report that and explain what your results show.

## What to hand in

* the description of your machine from 1a
* your tables and charts from 1b and 2a
* your answers to 1c, 1d, 1e, 2b, 2c and 2d, a few sentences each
