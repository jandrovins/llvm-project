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

// Where Offset of object Index's data is in F: object zero starts the pool,
// another object's bytes are in the piece its row of the piece table names.
inline uint8_t *objectData(inputgen_gpu::Factory &F, uint32_t Index,
                           uint64_t Offset = 0) {
  const InputGenGPUFactoryHeader *H = header(F);
  uint8_t *Pool =
      F.data() + inputgenGPUPoolOffset(H->NumGPUThreads, H->MaxObjects);
  if (!Index)
    return Pool + Offset;
  const auto *Row = reinterpret_cast<const InputGenGPUObjectPieces *>(
                        F.data() + inputgenGPUPieceTableOffset(
                                       H->NumGPUThreads, H->MaxObjects)) +
                    (Index - 1);
  uint64_t Start;
  uint32_t Piece = inputgenGPUPieceOf(uint64_t(Row->First) * 16, Offset, &Start);
  return Pool + uint64_t(Row->Bases[Piece]) * 16 + (Offset - Start);
}

#endif
