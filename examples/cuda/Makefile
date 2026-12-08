# CUDA examples for Lectures 20 and 21. Needs nvcc (the CUDA toolkit) and an
# NVIDIA GPU. With the toolkit in a conda environment: conda activate cuda
NVCC   = nvcc
FLAGS  = -O3 -Wno-deprecated-gpu-targets

BINS = device saxpy reduce diverge

all: $(BINS) matmul

$(BINS): %: %.cu
	$(NVCC) $(FLAGS) $< -o $@

# Lecture 21. cuBLAS is the reference.
matmul: matmul.cu
	$(NVCC) $(FLAGS) $< -o $@ -lcublas

clean:
	rm -f $(BINS) matmul

.PHONY: all clean
