// What a host test reads of a factory the runtime ran on: the launch state, a
// thread's result slot and the launch's object table, at the offsets the
// factory's own header gives.
#ifndef INPUTGEN_GPU_TEST_LAUNCH_H
#define INPUTGEN_GPU_TEST_LAUNCH_H

#include "inputgen_gpu/InputGenGPUCodec.h"
#include "inputgen_gpu_runtime_internal.h"

#include <cstdint>
#include <cstring>

inline const InputGenGPUFactoryHeader *header(const inputgen_gpu::Factory &F) {
  return reinterpret_cast<const InputGenGPUFactoryHeader *>(F.data());
}

inline InputGenGPULaunchState *launchState(inputgen_gpu::Factory &F) {
  return reinterpret_cast<InputGenGPULaunchState *>(
      F.data() + inputgenGPULaunchStateOffset());
}

// The launch's first error code, 0 for none.
inline uint32_t launchError(inputgen_gpu::Factory &F) {
  return uint32_t(launchState(F)->ErrorWord);
}

// The thread that reported it.
inline uint32_t launchErrorThread(inputgen_gpu::Factory &F) {
  return uint32_t(launchState(F)->ErrorWord >> 32);
}

inline uint32_t objectCount(inputgen_gpu::Factory &F) {
  return launchState(F)->ObjectCount;
}

inline InputGenGPUResultSlot *slot(inputgen_gpu::Factory &F, uint32_t Thread) {
  return reinterpret_cast<InputGenGPUResultSlot *>(
      F.data() + inputgenGPUResultOffset(Thread));
}

inline InputGenGPUFactoryPointerRelation *relations(inputgen_gpu::Factory &F) {
  return reinterpret_cast<InputGenGPUFactoryPointerRelation *>(
      F.data() + inputgenGPUTableOffset(header(F)->NumGPUThreads));
}

// Where object Index's data is in F.
inline uint8_t *objectData(inputgen_gpu::Factory &F, uint32_t Index) {
  const InputGenGPUFactoryHeader *H = header(F);
  return F.data() + inputgenGPUPoolOffset(H->NumGPUThreads, H->MaxObjects) +
         inputgenGPUObjectBase(H->ArgumentReservation, H->ObjectBytes, Index);
}

#endif
