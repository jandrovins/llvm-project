//===-- InputGenGPUGlobals.h - InputGen GPU input globals -------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Which globals of a program are input, and how the host generates them.
//
// An input global is one the host may set before a launch and the program only
// reads: defined in the module, in the generic, global or constant address
// space, marked externally_initialized (as clang marks CUDA's __device__ and
// __constant__ variables), with an all-zero initializer, and never written by
// code the entry function reaches. A global with a nonzero initializer keeps
// it, as does a counter or any global whose address the analysis cannot follow.
// The host generates an input global's bytes before the launch, from the
// layout the pass emits, and writes them into the real global in every mode.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_TRANSFORMS_IPO_INPUTGENGPUGLOBALS_H
#define LLVM_TRANSFORMS_IPO_INPUTGENGPUGLOBALS_H

#include "InputGenGPUHints.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

#include <cstdint>
#include <limits>
#include <optional>

namespace llvm {

class Function;
class GlobalVariable;
class Instruction;
class IRBuilderBase;
class Module;
class Type;
class Value;

namespace inputgengpu {

// Count elements of Size bytes and value kind Kind at Offset, Offset + Stride,
// and so on, as InputGenGPUGlobalLayoutRun in compiler-rt's
// inputgen_gpu_runtime_internal.h. An integer element keeps to RangeMin to
// RangeMax, from the !range metadata of the loads reading it.
struct GlobalRun {
  uint64_t Offset = 0;
  uint64_t Stride = 0;
  uint32_t Count = 1;
  uint32_t Kind = 0;
  uint32_t Size = 0;
  int64_t RangeMin = std::numeric_limits<int64_t>::min();
  int64_t RangeMax = std::numeric_limits<int64_t>::max();
};

struct InputGlobal {
  GlobalVariable *Global;
  uint64_t Size;
  SmallVector<GlobalRun, 4> Runs;
  // The loads of a type holding a pointer, and the copies, that may read the
  // global's bytes, in the functions the entry reaches. A generated global
  // holds no pointer, so each gets a run-time check.
  SmallVector<Instruction *, 4> PointerReads;
};

// The input globals of the module, in module order, given the functions the
// entry reaches. None, after a warning, when the program must be rejected: an
// input global has a type the host cannot generate. The same in both images.
std::optional<SmallVector<InputGlobal, 4>>
findInputGlobals(Module &M, const FunctionSet &Reached, StringRef EntryName);

// The 64-bit FNV-1a hash of a name, as inputgenGPUNameHash in compiler-rt.
uint64_t globalNameHash(StringRef Name);

// Emits the layout of the input globals in the generate image, as the external
// constant byte array __ig_global_layout, which the host reads by name. Nothing
// when there is no input global: the host reads a missing layout as none.
void emitGlobalLayout(Module &M, ArrayRef<InputGlobal> Globals);

// Puts a check before each pointer read of an input global, in the generate
// image: __ig_check_global_pointer_load for each pointer a load reads, and
// __ig_check_global_copy for a copy, strict when what it writes may be read as
// a pointer. Each is error 5 when it reads an input global's bytes as a
// pointer. Before the instrumentation, so the checks see the program's own
// addresses.
void insertGlobalPointerChecks(Module &M, ArrayRef<InputGlobal> Globals);

// Pointer converted between the generic and global address spaces (0 and 1)
// without losing a pointer token's bits: PTX defines cvta only for real
// addresses, so a token is moved as an integer and a real pointer with the
// target's cast. Any other conversion is the target's cast.
Value *castKeepingTokens(IRBuilderBase &IRB, Value *Pointer, Type *DestTy);

// Emits the table of the input globals and their pointer fields that the
// checks read, and passes it to the runtime first thing in the entry kernel.
// Nothing when there is no input global.
void emitInputGlobalTable(Module &M, ArrayRef<InputGlobal> Globals,
                          Function &EntryPoint);

// Whether a call is one of the checks above, after which an error check goes.
bool isGlobalPointerCheck(const Instruction &I);

} // end namespace inputgengpu
} // end namespace llvm

#endif // LLVM_TRANSFORMS_IPO_INPUTGENGPUGLOBALS_H
