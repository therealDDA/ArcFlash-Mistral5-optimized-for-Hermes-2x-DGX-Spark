# Scheduler tests: the real src/engine.cu with a toy model on the CPU emulator. Runs inside the dev container, from the repository
# root:  make -f tests/af/sched.mk run
# The toy (toy_engine.cpp) replaces the methods below. They are weakened in a private copy of the engine object, so the engine source
# needs no test hooks. The kernels are not linked: a call to one that the toy does not provide ends the test with a null jump.
EMU := tools/gpuemu
B   ?= build/sched
CCACHE := $(shell command -v ccache 2>/dev/null)
INC := -Iinclude -I/usr/local/cuda/include -Itests/af
# No inlining and no cloning, so that every call inside engine.cu goes through the symbol that gets replaced.
KEEP := -O1 -g1 -fno-inline -fno-ipa-cp -fno-ipa-sra -fno-ipa-icf -fno-ipa-pure-const -fno-ipa-reference -fno-ipa-modref -fno-ipa-ra -fno-partial-inlining
CXXFLAGS := -O1 -g1 -std=c++17 -Wall -Wno-unused-parameter -pthread $(INC) -MMD -MP
E := _ZN2nc15NemoChonkEngine
REPLACED := 4initE 19forward_trunk_rangeE 19forward_trunk_lanesE 17forward_mtp_lanesE 17forward_mtp_layerE \
  28forward_mtp_cache_only_layerE 28forward_mtp_cache_only_lanesE 18run_lm_head_argmaxE 18run_lm_head_logitsE \
  22run_lm_head_draft_distE 23run_lm_head_verify_distE 24run_mtp_step_flash_graphE 25run_mtp_chain_flash_graphE \
  28run_trunk_verify_flash_graphE 26run_fused_spec_flash_graphE 32run_fused_multi_spec_flash_graphE
WEAK := $(foreach s,$(REPLACED),--weaken-symbol='$(E)$(s)*')

# .cu files with kernels are left out. The toy has host functions for the ones that the scheduler launches. A .cu and a .cpp file may
# have the same name.
AF := $(patsubst src/af/%.cpp,$(B)/afh_%.o,$(wildcard src/af/*.cpp)) $(patsubst src/af/%.cu,$(B)/af_%.o,$(shell grep -L '__global__' src/af/*.cu))
COMMON := $(B)/engine_weak.o $(B)/fs_weak.o $(B)/toy_engine.o $(filter-out %/afh_af_session_fs.o,$(AF))
# every part of the emulator runtime except its libnccl replacement, which is a library of its own
RT := $(patsubst $(EMU)/%.cpp,$(B)/%.o,$(filter-out %/emu_nccl.cpp,$(wildcard $(EMU)/emu_*.cpp)))
LINK = $(CXX) -o $@ $(filter %.o,$^) -L$(B) -lgpuemu -Wl,-rpath,'$$ORIGIN' -Wl,--unresolved-symbols=ignore-all -pthread -lrt -ldl

all: $(B)/sched_harness $(B)/sched_daemon
run: all
	EMU_HOME=$(CURDIR)/$(EMU) $(B)/sched_harness
	EMU_HOME=$(CURDIR)/$(EMU) python3 tests/af/daemon_test.py $(B)/sched_daemon

$(B)/sched_harness: $(COMMON) $(B)/sched_harness.o $(B)/libgpuemu.so
	$(LINK)
$(B)/sched_daemon: $(COMMON) $(B)/main.o $(B)/shm_ring.o $(B)/libgpuemu.so
	$(LINK)
$(B)/main.o: src/main.cpp | $(B)
	$(CCACHE) $(CXX) $(CXXFLAGS) -c $< -o $@
$(B)/shm_ring.o: src/shm_ring.c | $(B)
	$(CC) -O1 -g1 -Iinclude -c $< -o $@
$(B)/engine.o: src/engine.cu | $(B)
	$(CCACHE) nvcc -std=c++17 -gencode arch=compute_121a,code=compute_121a --no-compress --use_fast_math $(INC) -MMD -MP -Xcompiler "$(KEEP) -Wall -Wno-unused-parameter -pthread" -c $< -o $@
$(B)/engine_weak.o: $(B)/engine.o
	objcopy -w $(WEAK) $< $@
$(B)/fs_weak.o: $(B)/afh_af_session_fs.o
	objcopy -w --weaken-symbol='_ZN2nc7PosixFs4readE*' --weaken-symbol='_ZN2nc7PosixFs5writeE*' $< $@
$(B)/af_%.o: src/af/%.cu | $(B)
	$(CCACHE) $(CXX) $(CXXFLAGS) -x c++ -c $< -o $@
$(B)/afh_%.o: src/af/%.cpp | $(B)
	$(CCACHE) $(CXX) $(CXXFLAGS) -c $< -o $@
$(B)/%.o: tests/af/%.cpp | $(B)
	$(CCACHE) $(CXX) $(CXXFLAGS) -c $< -o $@
$(B)/emu_%.o: $(EMU)/emu_%.cpp | $(B)
	$(CCACHE) $(CXX) -O2 -g1 -std=c++17 -march=native -fPIC -pthread -Wall -Wno-misleading-indentation -Wno-sign-compare $(INC) -I$(EMU) -MMD -MP -c $< -o $@
$(B)/libgpuemu.so: $(RT)
	$(CXX) -shared -Wl,-z,defs -o $@ $(RT) -pthread -lrt -ldl
$(B):
	mkdir -p $@
-include $(wildcard $(B)/*.d)
.SUFFIXES:
.DELETE_ON_ERROR:
.PHONY: all run
