# Builds the engine kernels and one test program against the CPU emulator. Runs inside the dev container, from the
# repository root:  make -f tools/gpuemu/emu.mk TEST=tests/test_kernels.cu
EMU   := tools/gpuemu
B     ?= build/emu
TEST  ?= tests/test_kernels.cu
NAME  := $(basename $(notdir $(TEST)))
OPT   ?= -O3
CCACHE := $(shell command -v ccache 2>/dev/null)
NVCC  ?= $(CCACHE) nvcc

CUDA_INC := /usr/local/cuda/include
INC      := -Iinclude -I$(CUDA_INC) -I$(EMU)
RDMA     := $(if $(wildcard /usr/include/infiniband/verbs.h),-DNC_HAVE_IBVERBS=1)
WARN     := -Wall -Wno-unused-parameter
# Same code generation flags as the engine. code=compute_121a embeds the PTX and runs no ptxas, which is where most of
# the nvcc time and memory goes; -no-compress keeps that PTX readable for the emulator.
NVFLAGS  := $(OPT) -std=c++17 -gencode arch=compute_121a,code=compute_121a --no-compress --use_fast_math $(INC) $(RDMA) -MMD -MP -Xcompiler "$(WARN) -pthread" $(EXTRA)
CXXFLAGS := $(OPT) -std=c++17 $(WARN) -pthread $(INC) $(RDMA) -MMD -MP $(EXTRA)
RTFLAGS  := -O2 -g1 -std=c++17 -march=native -fPIC -pthread $(WARN) -Wno-misleading-indentation -Wno-sign-compare $(INC) -MMD -MP

KERNELS := $(basename $(notdir $(wildcard src/kernels/*.cu)))
AF_CU   := $(sort $(wildcard src/af/*.cu))
AF_CPP  := $(sort $(wildcard src/af/*.cpp))
AFOBJS  := $(AF_CU:src/af/%.cu=$(B)/af_%.cu.o) $(AF_CPP:src/af/%.cpp=$(B)/af_%.cpp.o)
OBJS    := $(KERNELS:%=$(B)/k_%.o) $(AFOBJS) $(B)/weight_loader.o $(B)/tp_comm.o $(B)/rdma_mesh.o $(B)/shm_ring.o $(B)/engine.o
RT      := $(B)/emu_core.o $(B)/emu_cuda.o $(B)/emu_blas.o $(B)/emu_verbs.o $(B)/emu_order.o

$(B)/$(NAME): $(OBJS) $(B)/t_$(NAME).o $(B)/libgpuemu.so | $(B)/libnccl.so.2
	$(CXX) -o $@ $(OBJS) $(B)/t_$(NAME).o -L$(B) -lgpuemu -Wl,-rpath,'$$ORIGIN' -pthread -lrt -ldl

$(B)/libgpuemu.so: $(RT)
	$(CXX) -shared -o $@ $(RT) -pthread -ldl
# dlopened by src/tp_comm.cpp; found through the run path of the test program
$(B)/libnccl.so.2: $(B)/emu_nccl.o $(B)/libgpuemu.so
	$(CXX) -shared -o $@ $(B)/emu_nccl.o -L$(B) -lgpuemu -Wl,-rpath,'$$ORIGIN' -Wl,-soname,libnccl.so.2 -pthread -lrt
$(B)/emu_%.o: $(EMU)/emu_%.cpp | $(B)
	$(CXX) $(RTFLAGS) -c $< -o $@
$(B)/k_%.o: src/kernels/%.cu | $(B)
	$(NVCC) $(NVFLAGS) -c $< -o $@
$(B)/engine.o: src/engine.cu | $(B)
	$(NVCC) $(NVFLAGS) -c $< -o $@
$(B)/af_%.cu.o: src/af/%.cu | $(B)
	$(NVCC) $(NVFLAGS) -c $< -o $@
$(B)/af_%.cpp.o: src/af/%.cpp | $(B)
	$(CXX) $(CXXFLAGS) -c $< -o $@
$(B)/t_$(NAME).o: $(TEST) | $(B)
	$(NVCC) $(NVFLAGS) -c $< -o $@
# mutate.py: a changed copy of one kernel file, the rest of the engine comes out of an archive
$(B)/libengine.a: $(OBJS)
	rm -f $@ && ar rcs $@ $(OBJS)
$(B)/mut/%.o: $(B)/mut/%.cu
	$(NVCC) $(NVFLAGS) -c $< -o $@
$(B)/mut/orig: $(B)/t_mutants.o $(B)/libengine.a $(B)/libgpuemu.so
	$(CXX) -o $@ $(B)/t_mutants.o $(B)/libengine.a -L$(B) -lgpuemu -Wl,-rpath,'$$ORIGIN/..' -pthread -lrt -ldl
$(B)/mut/%: $(B)/mut/%.o $(B)/t_mutants.o $(B)/libengine.a $(B)/libgpuemu.so
	$(CXX) -o $@ $(B)/t_mutants.o $< $(B)/libengine.a -L$(B) -lgpuemu -Wl,-rpath,'$$ORIGIN/..' -pthread -lrt -ldl
$(B)/shm_ring.o: src/shm_ring.c | $(B)
	$(CC) -O2 -std=c11 -pthread $(INC) -c $< -o $@
$(B)/%.o: src/%.cpp | $(B)
	$(CXX) $(CXXFLAGS) -c $< -o $@
$(B):
	mkdir -p $@

-include $(wildcard $(B)/*.d)
.SUFFIXES:
.DELETE_ON_ERROR:
