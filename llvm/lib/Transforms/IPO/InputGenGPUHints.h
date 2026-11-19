//===-- InputGenGPUHints.h - InputGen GPU value hints -----------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The analysis of how a program uses the scalars it loads, which the InputGen
// GPU pass turns into preferred ranges of generated values.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_TRANSFORMS_IPO_INPUTGENGPUHINTS_H
#define LLVM_TRANSFORMS_IPO_INPUTGENGPUHINTS_H

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/PassManager.h"

#include <cstdint>
#include <limits>

namespace llvm {

class Function;
class LoadInst;
class Module;
class Value;

namespace inputgengpu {

// The functions the pass instruments.
using FunctionSet = SmallSetVector<Function *, 8>;

// The values a load's uses are expected to want, as a signed interval at the
// load's width. The default, all of int64_t, is no preference. A hint from the
// constants a load is compared against is exact: when it lies wholly outside the
// integer range the user chose, the runtime takes its values anyway.
struct ValueHint {
  int64_t Min = std::numeric_limits<int64_t>::min();
  int64_t Max = std::numeric_limits<int64_t>::max();
  // From a loop bound (a count use) rather than comparison constants or an
  // index use.
  bool Bound = false;
  // One of a pair of loads reading consecutive elements of one array, such as
  // A[i] and A[i + 1] bounding a loop: the runtime makes the array ascending.
  bool Ascending = false;
  // From the constants the load is compared against. Never with Bound, so
  // never with Ascending.
  bool Exact = false;
  // Constants too far apart for one interval: the values the load is compared
  // against, ascending and distinct, at most MaxCandidates of them. Exact, with
  // Min and Max at no preference.
  SmallVector<int64_t, 0> Candidates;
  // Min to Max, with Exact, holds every value the program may hold here, such
  // as a C bool's 0 and 1: the runtime draws within it and checks bytes it did
  // not draw against it.
  bool Legal = false;
  // Every byte is a C bool, 0 or 1: a copy of adjacent bools read as one wider
  // integer.
  bool BoolBytes = false;
};

using HintMap = DenseMap<const LoadInst *, ValueHint>;

// The most candidates one load gets; past it, its constants give no hint.
constexpr unsigned MaxCandidates = 16;

// The hints of the loads of the instrumented functions that MayReadInput
// accepts, and which of them are ascending pairs. MayBeInputPointer says
// whether memory reached through a pointer may be input: an index into other
// memory wants no small value. Neither rejects a program. Invalidates the
// analyses of every instrumented function, which the instrumentation changes.
HintMap computeHints(Module &M, ModuleAnalysisManager &MAM,
                     const FunctionSet &Instrumented,
                     function_ref<bool(LoadInst &)> MayReadInput,
                     function_ref<bool(Value *)> MayBeInputPointer);

} // end namespace inputgengpu
} // end namespace llvm

#endif // LLVM_TRANSFORMS_IPO_INPUTGENGPUHINTS_H
