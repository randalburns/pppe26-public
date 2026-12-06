// hashtable.c -- a hash table partitioned by core, as in a distributed hash table.
//
//   ./hashtable [megabytes, default 4] [how full, default 0.1]
//
// 40 million requests, each "add one to the count for this key". The table
// is open addressing with linear probing.
//
// One thread: one table. Apply each request as it is read.
//
// n threads: the table is cut into n partitions and thread t owns partition
// t. A key's hash says which partition it belongs to. No thread touches
// another's partition, so there are no locks and no atomics. But a request
// can arrive at any thread, so the work has two steps:
//   route   each thread reads its share of the requests and puts each one
//           in an outbox for the thread that owns the key
//   apply   each thread applies the requests that were sent to it
#include "harness.h"
#include <stdint.h>
#include <string.h>

#define OPS 40000000L
// Mix the bits of a key (the finalizer of MurmurHash3). The high half of the
// result picks the partition and the low half picks the slot.
static inline uint64_t HASH(uint64_t k) {
    k ^= k >> 33; k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33; k *= 0xc4ceb9fe1a85ec53ULL;
    return k ^ (k >> 33);
}

typedef struct { uint64_t key, count; } slot;       // 16 bytes
static slot *table;                                 // SLOTS slots, cut into n partitions
static long SLOTS;
static uint32_t *req;                               // the requests: OPS keys
static uint32_t *box;                               // the outboxes: n x n arrays of keys
static long BOX;

// Add one to the count for `key` in a table of `len` slots.
static inline void update(slot *tab, uint64_t len, uint64_t key) {
    uint64_t i = (HASH(key) & 0xffffffffu) * len >> 32;
    while (tab[i].key && tab[i].key != key) i = i + 1 == len ? 0 : i + 1;
    tab[i].key = key;
    tab[i].count++;
}

static double run(int n) {
    if (n == 1) {                                   // one table: nothing to route
        memset(table, 0, SLOTS * sizeof(slot));
        for (long i = 0; i < OPS; i++) update(table, SLOTS, req[i]);
        return (double)table[SLOTS / 2].count;
    }

    long total = 0, cap = BOX / ((long)n * n);      // room in each outbox
    static long sent[MAXT][MAXT];                   // sent[t][o]: requests from t to o
    #pragma omp parallel num_threads(n) reduction(+:total)
    {
        int t = omp_get_thread_num();
        slot *mine = table + SLOTS * t / n;         // my partition
        uint64_t len = SLOTS / n;
        memset(mine, 0, len * sizeof(slot));

        long count[MAXT] = {0};                     // route: my share of the requests
        for (long i = OPS * t / n; i < OPS * (t + 1) / n; i++) {
            uint64_t key = req[i];
            int owner = (int)((HASH(key) >> 32) * n >> 32);
            if (count[owner] == cap) abort();
            box[((long)t * n + owner) * cap + count[owner]++] = (uint32_t)key;
        }
        for (int o = 0; o < n; o++) sent[t][o] = count[o];

        #pragma omp barrier                         // every request is in an outbox

        for (int s = 0; s < n; s++) {               // apply: what each thread sent me
            uint32_t *in = box + ((long)s * n + t) * cap;
            for (long i = 0; i < sent[s][t]; i++) update(mine, len, in[i]);
        }
        total += mine[len / 2].count;
    }
    return (double)total;
}

int main(int argc, char **argv) {
    double mb = argc > 1 ? atof(argv[1]) : 4;
    SLOTS = (long)(mb * 1024 * 1024 / sizeof(slot));
    table = malloc(SLOTS * sizeof(slot));
    memset(table, 0, SLOTS * sizeof(slot));
    req = malloc(OPS * sizeof(uint32_t));
    BOX = OPS * 3 / 2;
    box = malloc(BOX * sizeof(uint32_t));
    memset(box, 0, BOX * sizeof(uint32_t));
    double fill = argc > 2 ? atof(argv[2]) : 0.1;   // distinct keys / slots
    uint64_t r = 88172645463325252ULL, keys = (uint64_t)(SLOTS * fill);
    if (keys < 1) keys = 1;
    for (long i = 0; i < OPS; i++) {
        r ^= r << 13; r ^= r >> 7; r ^= r << 17;    // xorshift: the next random number
        req[i] = 1 + (r >> 11) % keys;
    }
    measure(run, omp_get_num_procs());              // every core, fast and slow
}
