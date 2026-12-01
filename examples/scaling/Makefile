# clang and libomp on both systems: harness.h calls libomp's kmp_set_blocktime.
CC     = clang
ifeq ($(shell uname),Darwin)
CFLAGS = -Xpreprocessor -fopenmp -O3 \
         -I/opt/homebrew/opt/libomp/include
LDFLAGS = -L/opt/homebrew/opt/libomp/lib -lomp
else
CFLAGS = -fopenmp -O3
LDFLAGS = -lm
endif
PYTHON = ../../.venv/bin/python
MACHINE = M5        # names the result files: NAME.$(MACHINE).csv

BINS = flat rising jumps falling cache

all: $(BINS) fft_weak

$(BINS): %: %.c harness.h
	$(CC) $(CFLAGS) $(LDFLAGS) $< -o $@

rising_triad: rising.c harness.h
	$(CC) $(CFLAGS) -DTRIAD $(LDFLAGS) $< -o $@

# Measure on a quiet machine, on mains power. Overwrites NAME.$(MACHINE).csv.
# On a bigger machine: MAX_THREADS=32 make run run_fft MACHINE=c7a
run: $(BINS)
	for b in $(BINS); do ./$$b > $$b.$(strip $(MACHINE)).csv; done

# Weak scaling of an FFT: N grows with the threads. Not part of `make run`.
fft_weak: fft_weak.c
	$(CC) $(CFLAGS) $(LDFLAGS) $< -o $@

# Five repeats of each mode, one after the other, into one CSV each.
run_fft: fft_weak
	for i in 1 2 3 4 5; do ./fft_weak 20; done > fft_weak.$(strip $(MACHINE)).csv
	for i in 1 2 3 4 5; do ./fft_weak 20 serial; done > fft_weak.serial.$(strip $(MACHINE)).csv

plot:
	$(PYTHON) plot_scaling.py $(strip $(MACHINE))
	$(PYTHON) plot_fft.py $(strip $(MACHINE))

clean:
	rm -f $(BINS) fft_weak rising_triad

.PHONY: all run run_fft plot clean
