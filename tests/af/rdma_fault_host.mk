# tests/af/rdma_fault.cu without GPU kernels: the real src/tp_comm.cpp, src/rdma_mesh.cpp and src/af on the fake CUDA runtime,
# verbs and NCCL of tools/gpuemu, with the collectives of tests/af/host_collectives.cpp. Runs inside the dev container, from
# the repository root. A case takes two seconds instead of ten, so it also runs under a sanitizer.
#
#   make -f tests/af/rdma_fault_host.mk run ARGS='kill_ slow_'      build and run some cases (ARGS as for rdma_fault)
#   make -f tests/af/rdma_fault_host.mk run SAN=thread              all cases under ThreadSanitizer
#   make -f tests/af/rdma_fault_host.mk run SAN=address,undefined
#   make -f tests/af/rdma_fault_host.mk ipc SAN=thread              tests/af/ipc_writer.cpp: what clients see of a failure
#
# Two ranks need about 450 MiB. The sanitizer covers the engine code and the suite, not the emulator and the
# collectives, which move most of the data and stand for the GPU.
comma := ,
SAN   ?=
B     ?= build/fault_host$(if $(SAN),_$(firstword $(subst $(comma), ,$(SAN))))
ARGS  ?=
CCACHE := $(shell command -v ccache 2>/dev/null)
PLAIN := $(CCACHE) g++ -O2 -g -std=c++17 -pthread -Wall -Wno-unused-parameter -Iinclude -Itools/gpuemu -I/usr/local/cuda/include \
         -DNC_HAVE_IBVERBS=1 -MMD -MP
CXX   := $(PLAIN) $(if $(SAN),-fsanitize=$(SAN) -fno-omit-frame-pointer)
EMU   := core cuda blas verbs order
OBJS  := $(patsubst src/af/%.cpp,$(B)/%.o,$(wildcard src/af/*.cpp)) $(B)/tp_comm.o $(B)/rdma_mesh.o $(B)/rdma_fault.o

$(B)/rdma_fault: $(OBJS) $(B)/libgpuemu.so $(B)/libnccl.so.2
	$(CXX) -o $@ $(OBJS) -L$(B) -lgpuemu -Wl,-rpath,'$$ORIGIN' -lrt -ldl
$(B)/libgpuemu.so: $(EMU:%=$(B)/emu_%.o) $(B)/host_collectives.o
	$(PLAIN) -shared -o $@ $^ -ldl
$(B)/libnccl.so.2: $(B)/emu_nccl.o $(B)/libgpuemu.so
	$(PLAIN) -shared -o $@ $< -L$(B) -lgpuemu -Wl,-rpath,'$$ORIGIN' -Wl,-soname,libnccl.so.2 -lrt
$(B)/emu_%.o: tools/gpuemu/emu_%.cpp | $(B)
	$(PLAIN) -fPIC -march=native -Wno-misleading-indentation -Wno-sign-compare -c $< -o $@
$(B)/%.o: src/af/%.cpp | $(B)
	$(CXX) -c $< -o $@
$(B)/%.o: src/%.cpp | $(B)
	$(CXX) -c $< -o $@
$(B)/host_collectives.o: tests/af/host_collectives.cpp | $(B)
	$(PLAIN) -fPIC -c $< -o $@
$(B)/rdma_fault.o: tests/af/rdma_fault.cu | $(B)
	$(CXX) -x c++ -c $< -o $@
$(B):
	mkdir -p $@

$(B)/ipc_writer: tests/af/ipc_writer.cpp $(patsubst src/af/%.cpp,$(B)/%.o,$(wildcard src/af/*.cpp)) | $(B)
	$(CXX) -Wno-unused-function -MF $@.d -o $@ $< $(filter %.o,$^) -Wl,--unresolved-symbols=ignore-all
ipc: $(B)/ipc_writer
	TSAN_OPTIONS="exitcode=66 atexit_sleep_ms=0" UBSAN_OPTIONS="halt_on_error=1 exitcode=66" timeout 120 $(B)/ipc_writer

# EMU_STREAMS=async: streams run at the same time, as on a GPU. The processes of a case are killed on purpose, so a sanitizer
# must report at once and with an exit code of its own. A sanitizer resolves dlopen() itself and would find the real NCCL without
# the library path. The fake stack of AddressSanitizer makes the self test loops of rdma_mesh.cpp 50 times slower, longer than
# AF_RDMA_SELFTEST_MS allows, so it is off.
run: $(B)/rdma_fault
	LD_LIBRARY_PATH=$(CURDIR)/$(B) EMU_HOME=$(CURDIR)/tools/gpuemu EMU_CACHE=$(B)/cache EMU_STREAMS=async EMU_WORKERS=2 \
	TSAN_OPTIONS="exitcode=66 ignore_noninstrumented_modules=1 memory_limit_mb=300 atexit_sleep_ms=0 $(TSAN_OPTIONS)" ASAN_OPTIONS="exitcode=66 detect_leaks=0 quarantine_size_mb=16 detect_stack_use_after_return=0" UBSAN_OPTIONS="halt_on_error=1 exitcode=66" \
	$(B)/rdma_fault $(ARGS)

-include $(wildcard $(B)/*.d)
.PHONY: run ipc
