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

# CPU dot products; dp3 needs MKL (pip install mkl-devel puts it under the python prefix)
MKLROOT ?= $(shell python3 -c "import sys; print(sys.prefix)")
cpu: build/dp1 build/dp2 build/dp3

build/dp1: microbench/cpu_dot_product/dp1.c | build
	gcc -O3 -Wall -o $@ $<

build/dp2: microbench/cpu_dot_product/dp2.c | build
	gcc -O3 -Wall -o $@ $<

build/dp3: microbench/cpu_dot_product/dp3.c | build
	gcc -O3 -Wall -I$(MKLROOT)/include -Wl,-rpath,$(MKLROOT)/lib -o $@ $< \
		$(firstword $(wildcard $(MKLROOT)/lib/libmkl_rt.so) $(wildcard $(MKLROOT)/lib/libmkl_rt.so.*))

build:
	mkdir -p build

clean:
	rm -rf build

.PHONY: all cpu clean
