#!/bin/bash
# run_cloud.sh -- run every scaling experiment on a many-core Linux machine.
#
#   ./run_cloud.sh [name, default c7a] [threads, default: the number of cores]
#
# Expects Ubuntu, with examples/scaling/ and not_presented/strong_scaling/
# from the course repository side by side under the current directory, as
# they are in the repository. Writes NAME.<name>.csv next to each program and
# machine.<name>.txt describing the hardware.
set -euo pipefail
NAME=${1:-c7a}
CORES=$(lscpu -p=CORE,SOCKET | grep -v '^#' | sort -u | wc -l)
export MAX_THREADS=${2:-$CORES}

sudo apt-get update -qq
sudo apt-get install -y -qq clang libomp-dev gcc make >/dev/null

# One thread per core, in core order, and never moved. Idle workers sleep.
export OMP_PLACES=cores OMP_PROC_BIND=close OMP_WAIT_POLICY=passive

cd examples/scaling
{ date -u; uname -r; clang --version | head -1; lscpu; echo; lscpu -e; echo
  echo "MAX_THREADS=$MAX_THREADS"; uptime; } > machine.$NAME.txt
make clean && make
make run run_fft MACHINE=$NAME

# The strong-scaling benchmark of the lecture's "flat" section: three serial
# fractions, every thread count, 15 repeats. It pins its own threads.
cd ../../not_presented/strong_scaling
gcc -O2 -fopenmp -o scaling_bench scaling_bench.c -lm
env -u OMP_PLACES -u OMP_PROC_BIND ./scaling_bench --serial-steps 322000,680000,2040000 \
    --max-threads "$MAX_THREADS" --reps 15 > scaling.$NAME.csv
echo done
