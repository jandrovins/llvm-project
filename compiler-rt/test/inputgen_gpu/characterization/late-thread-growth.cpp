// A thread may start after a peer has already used its arguments. Interleave
// complete accesses. The late start must preserve the first thread's write and
// the input it read before overwriting it; the threads share the object, so
// the late thread reads that write. A write past the object's capacity is
// error 9, asking for larger objects.
// RUN: %inputgen-gpu-cc -std=c11 -D__NVPTX__ -include %S/Inputs/hardware-ids.h -I%inputgen-gpu-src -c %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o %t.o
// RUN: %inputgen-gpu-cxx -std=c++17 -I%inputgen-gpu-include -I%inputgen-gpu-src %inputgen-gpu-src/host/InputGenGPUCodec.cpp %s %t.o -o %t
// RUN: %t %t.record
// REQUIRES: inputgen-gpu-host-test

#include "inputgen_gpu/InputGenGPUCodec.h"
#include "inputgen_gpu_runtime_internal.h"
#include <cassert>
#include <cstdint>
#include <cstring>

using namespace inputgen_gpu;

static unsigned Lane;
extern "C" unsigned inputgen_test_team() { return 0; }
extern "C" unsigned inputgen_test_thread() { return Lane; }

static char *start(Factory &F, unsigned Id) {
  Lane = Id;
  void *Args = __ig_prepare_thread(F.data(), sizeof(void *));
  assert(Args);
  void *Field = __ig_pre_load(Args, 0, sizeof(void *), alignof(void *),
                              INPUTGEN_GPU_VALUE_POINTER, INT64_MIN, INT64_MAX);
  assert(!__ig_error_pending());
  char *Buffer;
  std::memcpy(&Buffer, Field, sizeof(Buffer));
  return Buffer;
}

static uint32_t readWord(char *P) {
  void *Field = __ig_pre_load(P, 0, 4, 4, INPUTGEN_GPU_VALUE_INTEGER,
                              INT64_MIN, INT64_MAX);
  assert(!__ig_error_pending());
  uint32_t Word;
  std::memcpy(&Word, Field, sizeof(Word));
  return Word;
}

static void writeWord(char *P, uint32_t Word) {
  void *Field = __ig_pre_store(P, 0, 4, 4, INPUTGEN_GPU_VALUE_INTEGER);
  assert(!__ig_error_pending());
  std::memcpy(Field, &Word, sizeof(Word));
}

static void run(Factory &F) {
  char *First = start(F, 0);
  assert(readWord(First) == 7);
  writeWord(First, 41);

  char *Second = start(F, 1);
  assert(Second == First && readWord(Second) == 41);
  writeWord(Second + 16, 83);
  Lane = 0;
  assert(readWord(First) == 41);
  Lane = 1;
  assert(readWord(Second + 16) == 83);
}

int main(int, char **Argv) {
  FactoryConfig Config;
  Config.NumThreadsX = 2;
  Config.ObjectBytes = 32;
  Config.PoolBytes = 4096;
  Config.IntMin = Config.IntMax = 7;
  auto Generated = createGenerationFactory(Config);
  assert(Generated);
  run(Generated.value());
  assert(!writeGenerationRecord(Argv[1], Generated.value()));

  auto Replay = createReplayFactory(Argv[1]);
  assert(Replay);
  run(Replay.value());

  auto Far = createGenerationFactory(Config);
  assert(Far);
  char *Late = start(Far.value(), 1);
  __ig_pre_store(Late + 256, 0, 4, 4, INPUTGEN_GPU_VALUE_INTEGER);
  assert(inspectLaunchError(Far.value()).Code ==
             INPUTGEN_GPU_FACTORY_ERROR_OBJECT &&
         neededObjectBytes(Far.value()) == 260);
}
