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

// The real address of Offset in object K of thread Thread's slice, for a
// factory of ObjectsPerThread objects of ObjectBytes bytes at Factory.
inline char *objectData(void *Factory, uint32_t ObjectsPerThread,
                        uint64_t ObjectBytes, uint32_t Thread, uint32_t K,
                        uint64_t Offset = 0) {
  return static_cast<char *>(Factory) +
         inputgenGPUSliceOffset(ObjectsPerThread, ObjectBytes, Thread) +
         inputgenGPUObjectOffset(ObjectsPerThread, ObjectBytes, K) + Offset;
}

// The real address a token stands for, checked as the program's own accesses
// are: a store of no bytes resolves it and changes nothing. Call it in the
// thread the token belongs to, after __ig_prepare_thread.
inline void *realAddress(void *Token) {
  return __ig_pre_store(Token, 0, 0, 1, INPUTGEN_GPU_VALUE_INTEGER);
}

#endif
