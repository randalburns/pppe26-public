# clang and libomp on both systems: harness.h calls libomp's kmp_set_blocktime.
CC     = clang
ifeq ($(shell uname),Darwin)
LIBOMP ?= $(shell brew --prefix libomp)
CFLAGS = -Xpreprocessor -fopenmp -O3 -I"$(LIBOMP)/include"
LDLIBS = -L"$(LIBOMP)/lib" -lomp
else
CFLAGS = -fopenmp -O3
LDLIBS = -lm
endif
PYTHON ?= python3
MACHINE = M5        # names the result files: NAME.$(MACHINE).csv

BINS = blur hashtable

all: $(BINS)

$(BINS): %: %.c harness.h
	$(CC) $(CFLAGS) $(LDFLAGS) $< -o $@ $(LDLIBS)

# Measure on a quiet machine, on mains power. Overwrites NAME.$(MACHINE).csv.
run: $(BINS)
	for b in $(BINS); do ./$$b > $$b.$(strip $(MACHINE)).csv; done

plot:
	$(PYTHON) plot.py $(strip $(MACHINE))

clean:
	rm -f $(BINS)

.PHONY: all run plot clean
