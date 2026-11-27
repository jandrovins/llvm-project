//===-- InputGenGPUByValue.h - InputGen GPU by-value structs ----*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Structs an AMDGPU entry function receives by value. Clang passes such a
// struct either as a pointer to a private copy (`ptr addrspace(5) byref(T)`) or
// flattened into its fields' values, which the function stores back into a
// private local of the struct's type. Either way the function reads the struct
// from private memory, where no access is input. The generate image instead
// gives a lowered copy of the function the struct as a by-value object of the
// factory (kind 8, a slot per thread, as NVPTX's `byval` arguments), so that
// the program's own loads draw its fields with their own kinds; the replay
// image calls the original function with the struct rebuilt from the record.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_TRANSFORMS_IPO_INPUTGENGPUBYVALUE_H
#define LLVM_TRANSFORMS_IPO_INPUTGENGPUBYVALUE_H

#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/Twine.h"

#include <cstdint>
#include <optional>

namespace llvm {

class Function;

namespace inputgengpu {

// A part of a struct an argument carries: the whole argument, or element
// Element of an aggregate argument, at byte Offset of the struct.
struct ByValueFragment {
  unsigned ArgNo;
  std::optional<unsigned> Element;
  uint64_t Offset;
};

// A struct the entry function receives by value, of Size bytes.
struct ByValueRegion {
  // The `byref` argument that points to the struct, or none for a struct
  // carried in Fragments.
  std::optional<unsigned> ByRefArgNo;
  SmallVector<ByValueFragment, 4> Fragments;
  uint64_t Size;
};

// The regions of an entry function, and for each argument the region that
// takes it in place, if any.
struct ByValueRegions {
  SmallVector<ByValueRegion, 2> Regions;
  SmallVector<std::optional<unsigned>, 8> RegionOfArg;

  bool consumes(unsigned ArgNo) const {
    return ArgNo < RegionOfArg.size() && RegionOfArg[ArgNo].has_value();
  }
};

// The by-value regions of an AMDGPU entry function: none when it takes no
// struct in either form (an aggregate argument in no region keeps the entry
// checks' rejection), and nothing, after Warn, when it does but uses one in a
// way the generate image cannot move to the factory.
std::optional<ByValueRegions>
findByValueRegions(Function &EntryFn, function_ref<void(const Twine &)> Warn);

// A new internal function in EntryFn's module that does what EntryFn does,
// taking its arguments no region consumes, in order, then one generic pointer
// per region, through which it reads and writes the struct. Regions must be
// what findByValueRegions found for EntryFn.
Function *lowerByValueRegions(Function &EntryFn, const ByValueRegions &Regions);

} // namespace inputgengpu
} // namespace llvm

#endif // LLVM_TRANSFORMS_IPO_INPUTGENGPUBYVALUE_H
