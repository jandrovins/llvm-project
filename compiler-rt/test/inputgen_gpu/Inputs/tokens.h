// Pointer tokens for host tests of the generate image's callbacks. The program
// holds tokens: __ig_prepare_thread gives object 0's, and a pointer field's
// first value is its target's. A test calls the callbacks with tokens, and
// looks at the factory's bytes through real addresses.
#ifndef INPUTGEN_GPU_TEST_TOKENS_H
#define INPUTGEN_GPU_TEST_TOKENS_H

#include "inputgen_gpu_runtime_internal.h"
#include <cstdint>

// The token of Offset in object K of the slice whose object 0's token is
// Object0: ids of one slice are consecutive.
inline char *objectToken(void *Object0, uint64_t K, int64_t Offset = 0) {
  return static_cast<char *>(Object0) +
         (K << (INPUTGEN_GPU_POINTER_OFFSET_BITS + 3)) + Offset;
}

// The real address of Offset in object K of thread Thread of the factory at
// Factory, where the thread's table places the object in the pool.
inline char *objectData(void *Factory, uint32_t Thread, uint32_t K,
                        uint64_t Offset = 0) {
  auto *Header = static_cast<InputGenGPUFactoryHeader *>(Factory);
  auto *Slice = reinterpret_cast<InputGenGPUFactorySliceHeader *>(
      static_cast<char *>(Factory) +
      inputgenGPUSliceOffset(Header->ObjectsPerThread, Thread));
  return static_cast<char *>(Factory) +
         inputgenGPUPoolOffset(Header->ObjectsPerThread,
                               Header->NumGPUThreads) +
         inputgenGPUObjectBase(Slice, K) + Offset;
}

// How far an object byte's mask is from it, and its saved input twice as far:
// the pool's size.
inline uint64_t maskDistance(void *Factory) {
  return static_cast<InputGenGPUFactoryHeader *>(Factory)->PoolBytes;
}

// The real address a token stands for, checked as the program's own accesses
// are: a store of no bytes resolves it and changes nothing. Call it in the
// thread the token belongs to, after __ig_prepare_thread.
inline void *realAddress(void *Token) {
  return __ig_pre_store(Token, 0, 0, 1, INPUTGEN_GPU_VALUE_INTEGER);
}

#endif
