# builds every CUDA/C benchmark into build/
ARCH ?= sm_89
NVCC ?= nvcc
NVFLAGS = -O3 -std=c++17 -arch=$(ARCH)

BINS = build/vecadd build/matmul build/attention build/launch_transfer build/vecadd_cpu

all: $(BINS)

build/vecadd: kernels/elementwise/vecadd.cu kernels/common.cuh | build
	$(NVCC) $(NVFLAGS) -o $@ $<

build/matmul: kernels/gemm/matmul.cu kernels/common.cuh | build
	$(NVCC) $(NVFLAGS) -o $@ $< -lcublas

build/attention: kernels/attention/attention.cu kernels/common.cuh | build
	$(NVCC) $(NVFLAGS) -o $@ $< -lcublas

build/launch_transfer: microbench/launch_and_transfer/launch_transfer.cu kernels/common.cuh | build
	$(NVCC) $(NVFLAGS) -o $@ $<

build/vecadd_cpu: microbench/launch_and_transfer/vecadd_cpu.cpp | build
	g++ -O2 -o $@ $<

build:
	mkdir -p build

clean:
	rm -rf build

.PHONY: all clean
