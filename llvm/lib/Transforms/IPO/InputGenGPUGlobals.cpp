//===-- InputGenGPUGlobals.cpp - InputGen GPU input globals ---------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "InputGenGPUGlobals.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/ConstantRange.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/IR/DiagnosticInfo.h"
#include "llvm/IR/GlobalAlias.h"
#include "llvm/IR/GlobalVariable.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Operator.h"
#include "llvm/Support/MathExtras.h"

#include <numeric>

using namespace llvm;
using namespace llvm::inputgengpu;

namespace {

// The value kinds of InputGenGPUGlobalLayoutRun. They must equal
// INPUTGEN_GPU_VALUE_* in compiler-rt's inputgen_gpu_runtime_internal.h, as the
// kinds in InputGenGPU.cpp must; inputgen_gpu_globals.ll pins them.
constexpr uint32_t IntegerKind = 1;
constexpr uint32_t FloatKind = 2;
constexpr uint32_t DoubleKind = 3;
constexpr uint32_t PointerKind = 4;
constexpr uint32_t HalfKind = 6;
constexpr uint32_t Integer128Kind = 7;

// The bounds of a layout, as the host checks them in generateInputGlobals.
constexpr unsigned MaxRunsPerGlobal = 1 << 16;
constexpr uint64_t MaxElements = uint64_t(1) << 26;
constexpr uint64_t MaxGlobalBytes = uint64_t(1) << 30;

// The uses one global's analysis may visit; past it, the global counts as
// written.
constexpr unsigned WalkBudget = 4096;

// Whether a value of this type holds a pointer.
bool containsPointer(Type *Ty) {
  if (Ty->isPointerTy())
    return true;
  if (auto *VTy = dyn_cast<VectorType>(Ty))
    return VTy->getElementType()->isPointerTy();
  if (auto *ATy = dyn_cast<ArrayType>(Ty))
    return containsPointer(ATy->getElementType());
  if (auto *STy = dyn_cast<StructType>(Ty))
    return any_of(STy->elements(), containsPointer);
  return false;
}

bool warn(LLVMContext &Ctx, const Twine &Message) {
  Ctx.diagnose(DiagnosticInfoInstrumentation(Message, DS_Warning));
  return false;
}

// Signed intervals, ascending and disjoint, a value must lie in one of.
using IntervalSet = SmallVector<std::pair<int64_t, int64_t>, 2>;

// The values a !range allows, as signed intervals: the metadata may list
// several pieces, and the hull of two would hold the gap between them. A piece
// that wraps around the signed limits counts as its two halves.
IntervalSet rangePieces(const MDNode &Range) {
  IntervalSet Pieces;
  for (unsigned I = 0; I + 1 < Range.getNumOperands(); I += 2) {
    ConstantRange Piece(
        mdconst::extract<ConstantInt>(Range.getOperand(I))->getValue(),
        mdconst::extract<ConstantInt>(Range.getOperand(I + 1))->getValue());
    if (!Piece.isSignWrappedSet()) {
      Pieces.push_back({Piece.getSignedMin().getSExtValue(),
                        Piece.getSignedMax().getSExtValue()});
      continue;
    }
    // [Lo, SMax] and [SMin, Hi - 1].
    unsigned Bits = Piece.getBitWidth();
    Pieces.push_back({Piece.getLower().getSExtValue(),
                      APInt::getSignedMaxValue(Bits).getSExtValue()});
    Pieces.push_back({APInt::getSignedMinValue(Bits).getSExtValue(),
                      (Piece.getUpper() - 1).getSExtValue()});
  }
  sort(Pieces);
  return Pieces;
}

// The values both sets allow.
IntervalSet intersect(const IntervalSet &A, const IntervalSet &B) {
  IntervalSet Both;
  for (auto [ALo, AHi] : A)
    for (auto [BLo, BHi] : B)
      if (std::max(ALo, BLo) <= std::min(AHi, BHi))
        Both.push_back({std::max(ALo, BLo), std::min(AHi, BHi)});
  sort(Both);
  return Both;
}

// The one interval of a nonempty set a run keeps to: the piece holding 0, else
// the lowest. Every value of it satisfies every load's !range.
std::pair<int64_t, int64_t> chooseInterval(const IntervalSet &Set) {
  for (auto Piece : Set)
    if (Piece.first <= 0 && 0 <= Piece.second)
      return Piece;
  return Set.front();
}

// Where a value that holds an address into the global may point: at a known
// offset modulo Modulus (0 for exactly Offset), or anywhere.
struct OffsetInfo {
  bool Known = false;
  int64_t Offset = 0;
  uint64_t Modulus = 0;
};

// An integer load with !range that may read the global.
struct RangedLoad {
  OffsetInfo Where;
  uint64_t Size;
  IntervalSet Allowed;
};

// What a value in the walk holds: an address into the candidate global, or
// the address of memory that holds such an address (a holder: a constant
// global whose initializer holds it, or a local the address is spilled to).
enum class Holds { Candidate, Holder };

class WriteAnalysis {
public:
  WriteAnalysis(GlobalVariable &GV, const FunctionSet &Reached)
      : GV(GV), Reached(Reached), DL(GV.getDataLayout()) {}

  // Whether code the entry reaches may write the global, collecting the
  // ranges of the loads that may read it, and its pointer reads.
  bool mayBeWritten(SmallVectorImpl<RangedLoad> &Ranges,
                    SmallVectorImpl<Instruction *> &PointerReads) {
    this->PointerReads = &PointerReads;
    push(&GV, Holds::Candidate, {true, 0, 0});
    while (!Worklist.empty()) {
      auto [V, Kind, Where] = Worklist.pop_back_val();
      for (const Use &U : V->uses()) {
        if (++Visited > WalkBudget)
          return true;
        bool Written = Kind == Holds::Candidate
                           ? visitCandidateUse(U, Where, Ranges)
                           : visitHolderUse(U);
        if (Written)
          return true;
      }
    }
    return false;
  }

private:
  struct Item {
    const Value *V;
    Holds Kind;
    OffsetInfo Where;
  };

  void push(const Value *V, Holds Kind, OffsetInfo Where) {
    if (Seen.insert({V, unsigned(Kind)}).second)
      Worklist.push_back({V, Kind, Where});
  }

  bool isReached(const Instruction &I) const {
    return Reached.contains(const_cast<Function *>(I.getFunction()));
  }

  // The offset after a GEP from a pointer at Where.
  OffsetInfo afterGEP(const GEPOperator &GEP, OffsetInfo Where) const {
    if (!Where.Known)
      return Where;
    unsigned Bits = DL.getIndexTypeSizeInBits(GEP.getType());
    SmallMapVector<Value *, APInt, 4> Variables;
    APInt Constant(Bits, 0);
    if (!GEP.collectOffset(DL, Bits, Variables, Constant) ||
        Constant.getSignificantBits() > 63)
      return {};
    Where.Offset += Constant.getSExtValue();
    for (auto &[Var, Scale] : Variables) {
      if (Scale.getSignificantBits() > 63)
        return {};
      Where.Modulus =
          std::gcd(Where.Modulus, uint64_t(std::abs(Scale.getSExtValue())));
    }
    return Where;
  }

  // Whether a constant holder's initializer can be followed: a constant
  // global with a definitive one. Its pointer loads give the address back.
  bool isConstantHolder(const GlobalVariable &Holder) const {
    return Holder.isConstant() && Holder.hasDefinitiveInitializer();
  }

  // Whether every use of a local is a load from it, a store into it or a
  // lifetime marker, so that the address it holds reaches nothing but its
  // loads (the -O0 spill of a pointer).
  static bool isPlainSlot(const AllocaInst &Slot) {
    for (const Use &U : Slot.uses()) {
      const User *R = U.getUser();
      if (isa<LoadInst>(R) || isa<LifetimeIntrinsic>(R))
        continue;
      auto *Store = dyn_cast<StoreInst>(R);
      if (!Store || Store->getPointerOperand() != &Slot)
        return false;
    }
    return true;
  }

  // A use of a constant that holds the address: a constant expression, an
  // alias, or a global's initializer. True when it may write the global.
  bool visitConstantUser(const User *R, Holds Kind, OffsetInfo Where) {
    if (auto *CE = dyn_cast<ConstantExpr>(R)) {
      switch (CE->getOpcode()) {
      case Instruction::GetElementPtr:
        push(CE, Kind, afterGEP(*cast<GEPOperator>(CE), Where));
        return false;
      case Instruction::BitCast:
      case Instruction::AddrSpaceCast:
        push(CE, Kind, Where);
        return false;
      default:
        return true;
      }
    }
    if (isa<GlobalAlias>(R)) {
      push(R, Kind, Where);
      return false;
    }
    if (auto *Holder = dyn_cast<GlobalVariable>(R)) {
      // Entries of llvm.used and llvm.compiler.used only keep the global.
      if (Holder->getName().starts_with("llvm."))
        return false;
      if (Kind != Holds::Candidate || !isConstantHolder(*Holder))
        return true;
      push(Holder, Holds::Holder, {});
      return false;
    }
    if (isa<ConstantAggregate>(R)) {
      // Part of an initializer: what holds it decides.
      for (const Use &Up : R->uses())
        if (visitConstantUser(Up.getUser(), Kind, Where))
          return true;
      return false;
    }
    return true;
  }

  bool visitCandidateUse(const Use &U, OffsetInfo Where,
                         SmallVectorImpl<RangedLoad> &Ranges) {
    const User *R = U.getUser();
    auto *I = dyn_cast<Instruction>(R);
    if (!I)
      return visitConstantUser(R, Holds::Candidate, Where);
    // Code the launch never runs writes nothing during it.
    if (!isReached(*I))
      return false;
    if (auto *Load = dyn_cast<LoadInst>(I)) {
      if (containsPointer(Load->getType()))
        PointerReads->push_back(const_cast<LoadInst *>(Load));
      if (auto *Range = Load->getMetadata(LLVMContext::MD_range);
          Range && Load->getType()->isIntegerTy() &&
          Load->getType()->getIntegerBitWidth() <= 64) {
        Ranges.push_back(
            {Where, DL.getTypeStoreSize(Load->getType()), rangePieces(*Range)});
      }
      return false;
    }
    if (isa<ICmpInst>(I) || isa<LifetimeIntrinsic>(I))
      return false;
    if (auto *GEP = dyn_cast<GetElementPtrInst>(I)) {
      push(GEP, Holds::Candidate, afterGEP(*cast<GEPOperator>(GEP), Where));
      return false;
    }
    if (isa<BitCastInst, AddrSpaceCastInst>(I)) {
      push(I, Holds::Candidate, Where);
      return false;
    }
    if (isa<PHINode, SelectInst>(I)) {
      if (isa<SelectInst>(I) && U.getOperandNo() == 0)
        return true;
      push(I, Holds::Candidate, {});
      return false;
    }
    if (auto *Store = dyn_cast<StoreInst>(I)) {
      if (U.getOperandNo() == StoreInst::getPointerOperandIndex())
        return true;
      // The address spilled to a local whose loads are followed.
      auto *Slot =
          dyn_cast<AllocaInst>(Store->getPointerOperand()->stripPointerCasts());
      if (!Slot || Slot->getFunction() != I->getFunction() ||
          !isPlainSlot(*Slot))
        return true;
      push(Slot, Holds::Holder, {});
      return false;
    }
    if (auto *Transfer = dyn_cast<MemTransferInst>(I)) {
      // Reading the global's bytes; writing into it is a write.
      if (U.getOperandNo() != 1 || Transfer->getRawDest() == U.get())
        return true;
      PointerReads->push_back(const_cast<MemTransferInst *>(Transfer));
      return false;
    }
    if (auto *Call = dyn_cast<CallBase>(I)) {
      Function *Callee = Call->getCalledFunction();
      if (!Callee || Callee->isDeclaration() || !Reached.contains(Callee) ||
          !Call->isArgOperand(&U))
        return true;
      unsigned ArgNo = Call->getArgOperandNo(&U);
      if (ArgNo >= Callee->arg_size() || Call->isByValArgument(ArgNo) ||
          Call->paramHasAttr(ArgNo, Attribute::InAlloca) ||
          Call->paramHasAttr(ArgNo, Attribute::Preallocated))
        return true;
      push(Callee->getArg(ArgNo), Holds::Candidate, {});
      return false;
    }
    // A store of the address elsewhere, an atomic, ptrtoint, a return, and
    // anything else the analysis does not know.
    return true;
  }

  bool visitHolderUse(const Use &U) {
    const User *R = U.getUser();
    auto *I = dyn_cast<Instruction>(R);
    if (!I)
      return visitConstantUser(R, Holds::Holder, {});
    if (!isReached(*I))
      return false;
    if (auto *Load = dyn_cast<LoadInst>(I)) {
      // A pointer read back from the holder is the address again; anything
      // else read from it could carry the address away.
      if (!Load->getType()->isPointerTy())
        return true;
      push(Load, Holds::Candidate, {});
      return false;
    }
    if (isa<StoreInst>(I))
      // Another pointer stored into a spill slot writes nothing of the global;
      // a store of the slot's own address carries it away.
      return U.getOperandNo() != StoreInst::getPointerOperandIndex() ||
             !isa<AllocaInst>(U.get()->stripPointerCasts());
    if (isa<ICmpInst>(I) || isa<LifetimeIntrinsic>(I))
      return false;
    if (isa<GetElementPtrInst, BitCastInst, AddrSpaceCastInst>(I)) {
      push(I, Holds::Holder, {});
      return false;
    }
    // A copy out of the holder, a call, and anything else: the address
    // escapes the walk.
    return true;
  }

  GlobalVariable &GV;
  const FunctionSet &Reached;
  const DataLayout &DL;
  SmallVector<Item, 16> Worklist;
  DenseSet<std::pair<const Value *, unsigned>> Seen;
  unsigned Visited = 0;
  SmallVectorImpl<Instruction *> *PointerReads = nullptr;
};

// Appends the runs of a value of type Ty at Base. False for a type the host
// cannot generate.
bool describeType(Type *Ty, uint64_t Base, const DataLayout &DL,
                  SmallVectorImpl<GlobalRun> &Runs) {
  auto Scalar = [&](uint32_t Kind, uint64_t Size) {
    Runs.push_back({Base, 0, 1, Kind, uint32_t(Size)});
    return true;
  };
  if (auto *IntTy = dyn_cast<IntegerType>(Ty)) {
    switch (IntTy->getBitWidth()) {
    case 1:
      // An i1 in memory is a byte holding 0 or 1.
      Runs.push_back({Base, 0, 1, IntegerKind, 1, 0, 1});
      return true;
    case 8:
    case 16:
    case 32:
    case 64:
      return Scalar(IntegerKind, IntTy->getBitWidth() / 8);
    case 128:
      return Scalar(Integer128Kind, 16);
    default:
      return false;
    }
  }
  if (Ty->isHalfTy())
    return Scalar(HalfKind, 2);
  if (Ty->isFloatTy())
    return Scalar(FloatKind, 4);
  if (Ty->isDoubleTy())
    return Scalar(DoubleKind, 8);
  if (Ty->isPointerTy()) {
    uint64_t Size = DL.getTypeStoreSize(Ty);
    return (Size == 4 || Size == 8) && Scalar(PointerKind, Size);
  }
  if (auto *STy = dyn_cast<StructType>(Ty)) {
    const StructLayout *Layout = DL.getStructLayout(STy);
    for (unsigned I = 0; I < STy->getNumElements(); ++I)
      if (!describeType(STy->getElementType(I),
                        Base + Layout->getElementOffset(I), DL, Runs))
        return false;
    return true;
  }
  Type *Element;
  uint64_t Count;
  if (auto *ATy = dyn_cast<ArrayType>(Ty)) {
    Element = ATy->getElementType();
    Count = ATy->getNumElements();
  } else if (auto *VTy = dyn_cast<FixedVectorType>(Ty)) {
    Element = VTy->getElementType();
    Count = VTy->getNumElements();
    // A vector's elements are packed: they must fill whole bytes.
    if (DL.getTypeSizeInBits(Element) % 8)
      return false;
  } else {
    return false;
  }
  if (!Count)
    return true;
  uint64_t Stride = isa<ArrayType>(Ty) ? DL.getTypeAllocSize(Element)
                                       : DL.getTypeStoreSize(Element);
  SmallVector<GlobalRun, 4> Inner;
  if (!describeType(Element, 0, DL, Inner))
    return false;
  for (const GlobalRun &Run : Inner) {
    if (Run.Count == 1) {
      if (Count > UINT32_MAX)
        return false;
      GlobalRun Outer = Run;
      Outer.Offset += Base;
      Outer.Stride = Stride;
      Outer.Count = uint32_t(Count);
      Runs.push_back(Outer);
      continue;
    }
    // An array inside each element: one run per element, within bounds.
    if (Count > MaxRunsPerGlobal || Runs.size() + Count > MaxRunsPerGlobal)
      return false;
    for (uint64_t E = 0; E < Count; ++E) {
      GlobalRun Copy = Run;
      Copy.Offset += Base + E * Stride;
      Runs.push_back(Copy);
    }
  }
  return Runs.size() <= MaxRunsPerGlobal;
}

// Whether the load at Where may read the element at Offset.
bool mayRead(const OffsetInfo &Where, uint64_t Offset) {
  if (!Where.Known)
    return true;
  int64_t Delta = int64_t(Offset) - Where.Offset;
  return Where.Modulus ? Delta % int64_t(Where.Modulus) == 0 : Delta == 0;
}

// The runs a run splits into when each element keeps to the ranges of the
// loads that may read it, which must meet. A load at a known offset reads the
// elements at that offset, modulo its variable indices' scales; one at an
// unknown offset may read any element of its size. Ranges also narrow elements
// no load reads, which is safe: those have no metadata to satisfy. Consecutive
// elements with one range stay one run. False when an element's ranges do not
// meet, or a large run would need splitting.
bool applyRanges(const GlobalRun &Run, ArrayRef<RangedLoad> Ranges,
                 SmallVectorImpl<GlobalRun> &Out) {
  // The loads that may read an element of the run. Past the first elements a
  // long run is assumed read, which only narrows it.
  constexpr uint32_t MaxScannedElements = 1 << 16;
  SmallVector<const RangedLoad *, 4> Loads;
  for (const RangedLoad &Load : Ranges) {
    if (Run.Kind != IntegerKind || Load.Size != Run.Size)
      continue;
    bool Reads = Run.Count > MaxScannedElements;
    for (uint32_t E = 0; !Reads && E < Run.Count; ++E)
      Reads = mayRead(Load.Where, Run.Offset + E * Run.Stride);
    if (Reads)
      Loads.push_back(&Load);
  }
  if (Loads.empty()) {
    Out.push_back(Run);
    return true;
  }
  // The values every given load allows, and the interval chosen from them,
  // or false when no value satisfies them all.
  auto Keep = [](GlobalRun &Target, ArrayRef<const RangedLoad *> From) {
    IntervalSet Allowed = From.front()->Allowed;
    for (const RangedLoad *Load : From.drop_front())
      Allowed = intersect(Allowed, Load->Allowed);
    if (Allowed.empty())
      return false;
    std::tie(Target.RangeMin, Target.RangeMax) = chooseInterval(Allowed);
    return true;
  };
  // Usually some value satisfies every load: then the whole run keeps to it.
  GlobalRun Whole = Run;
  if (Keep(Whole, Loads)) {
    Out.push_back(Whole);
    return true;
  }
  // Otherwise each element keeps to the ranges of the loads that may read it.
  constexpr uint32_t MaxSplitElements = 4096;
  if (Run.Count > MaxSplitElements)
    return false;
  size_t First = Out.size();
  for (uint32_t E = 0; E < Run.Count; ++E) {
    GlobalRun Element = Run;
    Element.Offset = Run.Offset + E * Run.Stride;
    Element.Count = 1;
    SmallVector<const RangedLoad *, 4> Reading;
    for (const RangedLoad *Load : Loads)
      if (mayRead(Load->Where, Element.Offset))
        Reading.push_back(Load);
    if (!Reading.empty() && !Keep(Element, Reading))
      return false;
    if (Out.size() > First) {
      GlobalRun &Last = Out.back();
      if (Last.RangeMin == Element.RangeMin &&
          Last.RangeMax == Element.RangeMax &&
          Last.Offset + Last.Count * Run.Stride == Element.Offset) {
        ++Last.Count;
        continue;
      }
    }
    Out.push_back(Element);
  }
  return true;
}

// Whether a global may be input at all, before the write analysis.
bool isInputCandidate(const GlobalVariable &GV) {
  if (GV.isDeclaration() || !GV.isExternallyInitialized() ||
      GV.getName().starts_with("llvm.") || GV.getName().starts_with("__ig_") ||
      !GV.getInitializer()->isNullValue())
    return false;
  unsigned AS = GV.getAddressSpace();
  return AS == 0 || AS == 1 || AS == 4;
}

template <class T> void append(std::string &Bytes, T Value) {
  for (unsigned I = 0; I < sizeof(T); ++I)
    Bytes.push_back(char(uint64_t(Value) >> (8 * I)));
}

} // namespace

std::optional<SmallVector<InputGlobal, 4>>
inputgengpu::findInputGlobals(Module &M, const FunctionSet &Reached,
                              StringRef EntryName) {
  const DataLayout &DL = M.getDataLayout();
  SmallVector<InputGlobal, 4> Globals;
  for (GlobalVariable &GV : M.globals()) {
    if (!isInputCandidate(GV))
      continue;
    SmallVector<RangedLoad, 4> Ranges;
    SmallVector<Instruction *, 4> PointerReads;
    if (WriteAnalysis(GV, Reached).mayBeWritten(Ranges, PointerReads))
      continue;
    InputGlobal Global{&GV,
                       DL.getTypeAllocSize(GV.getValueType()),
                       {},
                       std::move(PointerReads)};
    uint64_t Elements = 0;
    bool Described = Global.Size && Global.Size <= MaxGlobalBytes &&
                     describeType(GV.getValueType(), 0, DL, Global.Runs);
    for (const GlobalRun &Run : Global.Runs)
      Elements += Run.Count;
    if (!Described || Elements > MaxElements) {
      warn(M.getContext(), "InputGen GPU cannot generate input global '" +
                               GV.getName() + "', read by '" + EntryName +
                               "': its type has a field it cannot generate, "
                               "or it is too large");
      return std::nullopt;
    }
    SmallVector<GlobalRun, 4> Ranged;
    for (const GlobalRun &Run : Global.Runs)
      if (!applyRanges(Run, Ranges, Ranged)) {
        warn(M.getContext(), "InputGen GPU cannot generate input global '" +
                                 GV.getName() + "', read by '" + EntryName +
                                 "': loads of one of its fields give it !range "
                                 "metadata that do not meet");
        return std::nullopt;
      }
    if (Ranged.size() > MaxRunsPerGlobal) {
      warn(M.getContext(), "InputGen GPU cannot generate input global '" +
                               GV.getName() + "', read by '" + EntryName +
                               "': it is too large");
      return std::nullopt;
    }
    Global.Runs = std::move(Ranged);
    Globals.push_back(std::move(Global));
  }
  return Globals;
}

uint64_t inputgengpu::globalNameHash(StringRef Name) {
  uint64_t Hash = 0xcbf29ce484222325ULL;
  for (char C : Name) {
    Hash ^= uint8_t(C);
    Hash *= 0x100000001b3ULL;
  }
  return Hash;
}

void inputgengpu::emitGlobalLayout(Module &M, ArrayRef<InputGlobal> Globals) {
  // The host reads a missing layout as no input globals.
  if (Globals.empty())
    return;
  // InputGenGPUGlobalLayoutHeader, then per global an
  // InputGenGPUGlobalLayoutEntry, its name padded to 8 bytes, and its
  // InputGenGPUGlobalLayoutRun records, all little-endian as on both targets.
  std::string Bytes;
  append<uint32_t>(Bytes, 0x4C47474Cu); // INPUTGEN_GPU_GLOBAL_LAYOUT_MAGIC
  append<uint32_t>(Bytes, 1);           // INPUTGEN_GPU_GLOBAL_LAYOUT_VERSION
  append<uint32_t>(Bytes, Globals.size());
  append<uint32_t>(Bytes, 0);
  for (const InputGlobal &Global : Globals) {
    StringRef Name = Global.Global->getName();
    append<uint64_t>(Bytes, Global.Size);
    append<uint32_t>(Bytes, Name.size());
    append<uint32_t>(Bytes, Global.Global->getAddressSpace());
    append<uint32_t>(Bytes, Global.Runs.size());
    append<uint32_t>(Bytes, 0);
    Bytes += Name;
    Bytes.append(alignTo(Name.size(), 8) - Name.size(), '\0');
    for (const GlobalRun &Run : Global.Runs) {
      append<uint64_t>(Bytes, Run.Offset);
      append<uint64_t>(Bytes, Run.Stride);
      append<uint32_t>(Bytes, Run.Count);
      append<uint32_t>(Bytes, Run.Kind);
      append<uint32_t>(Bytes, Run.Size);
      append<uint32_t>(Bytes, 0);
      append<int64_t>(Bytes, Run.RangeMin);
      append<int64_t>(Bytes, Run.RangeMax);
    }
  }
  Constant *Init =
      ConstantDataArray::getString(M.getContext(), Bytes, /*AddNull=*/false);
  auto *Layout = new GlobalVariable(
      M, Init->getType(), /*isConstant=*/true, GlobalValue::ExternalLinkage,
      Init, "__ig_global_layout", nullptr, GlobalValue::NotThreadLocal,
      M.getDataLayout().getDefaultGlobalsAddressSpace());
  // Exported, so that the host finds it by name on every target.
  Layout->setVisibility(GlobalValue::ProtectedVisibility);
  Layout->setAlignment(Align(8));
}

namespace {

constexpr StringLiteral CheckPointerLoadName = "__ig_check_global_pointer_load";
constexpr StringLiteral CheckCopyName = "__ig_check_global_copy";

// The offsets and sizes of the pointers a value of type Ty holds at Base.
void pointerElements(Type *Ty, uint64_t Base, const DataLayout &DL,
                     SmallVectorImpl<std::pair<uint64_t, uint64_t>> &Out) {
  if (Ty->isPointerTy()) {
    Out.push_back({Base, DL.getTypeStoreSize(Ty)});
    return;
  }
  if (auto *VTy = dyn_cast<FixedVectorType>(Ty)) {
    uint64_t Size = DL.getTypeStoreSize(VTy->getElementType());
    if (VTy->getElementType()->isPointerTy())
      for (unsigned I = 0; I < VTy->getNumElements(); ++I)
        Out.push_back({Base + I * Size, Size});
    return;
  }
  if (auto *ATy = dyn_cast<ArrayType>(Ty)) {
    uint64_t Stride = DL.getTypeAllocSize(ATy->getElementType());
    for (uint64_t I = 0; I < ATy->getNumElements(); ++I)
      pointerElements(ATy->getElementType(), Base + I * Stride, DL, Out);
    return;
  }
  if (auto *STy = dyn_cast<StructType>(Ty)) {
    const StructLayout *Layout = DL.getStructLayout(STy);
    for (unsigned I = 0; I < STy->getNumElements(); ++I)
      pointerElements(STy->getElementType(I),
                      Base + Layout->getElementOffset(I), DL, Out);
  }
}

// Whether the memory a copy writes may later be read as a pointer: unless it
// is a local whose every use, through GEPs and casts, is a store into it, a
// lifetime marker, a load of a type without pointers, or a copy out of it into
// memory of which the same holds, within a few copies.
bool mayBeReadAsPointer(const Value *Dest, unsigned Depth = 4) {
  SmallVector<const Value *> Objects;
  getUnderlyingObjects(Dest, Objects);
  for (const Value *Object : Objects) {
    if (!isa<AllocaInst>(Object))
      return true;
    SmallVector<const Value *> Worklist = {Object};
    SmallPtrSet<const Value *, 8> Visited = {Object};
    while (!Worklist.empty()) {
      const Value *Address = Worklist.pop_back_val();
      for (const Use &U : Address->uses()) {
        const User *R = U.getUser();
        if (auto *Load = dyn_cast<LoadInst>(R)) {
          if (containsPointer(Load->getType()))
            return true;
          continue;
        }
        if (isa<StoreInst>(R)) {
          if (U.getOperandNo() != StoreInst::getPointerOperandIndex())
            return true;
          continue;
        }
        if (isa<LifetimeIntrinsic>(R))
          continue;
        if (auto *Transfer = dyn_cast<MemTransferInst>(R)) {
          if (U.getOperandNo() == 0)
            continue;
          if (!Depth || mayBeReadAsPointer(Transfer->getRawDest(), Depth - 1))
            return true;
          continue;
        }
        if (isa<GetElementPtrInst, BitCastInst, AddrSpaceCastInst>(R)) {
          if (Visited.insert(R).second)
            Worklist.push_back(R);
          continue;
        }
        return true;
      }
    }
  }
  return false;
}

// The generic address the checks take. A global pointer may hold a token,
// which the runtime then leaves to the access's own callback.
Value *genericAddress(IRBuilder<> &IRB, Value *Pointer) {
  return castKeepingTokens(IRB, Pointer, IRB.getPtrTy());
}

} // namespace

Value *inputgengpu::castKeepingTokens(IRBuilderBase &IRB, Value *Pointer,
                                      Type *DestTy) {
  unsigned From = Pointer->getType()->getPointerAddressSpace();
  unsigned To = DestTy->getPointerAddressSpace();
  if (From == To || From > 1 || To > 1 || isa<Constant>(Pointer))
    return IRB.CreatePointerBitCastOrAddrSpaceCast(Pointer, DestTy);
  Value *Bits = IRB.CreatePtrToInt(Pointer, IRB.getInt64Ty(), "inputgen.bits");
  Value *Tagged = IRB.CreateICmpEQ(IRB.CreateLShr(Bits, 62),
                                   IRB.getInt64(1), "inputgen.token");
  Value *Token = IRB.CreateIntToPtr(Bits, DestTy, "inputgen.as.token");
  Value *Real = IRB.CreateAddrSpaceCast(Pointer, DestTy, "inputgen.as.real");
  return IRB.CreateSelect(Tagged, Token, Real, "inputgen.cast");
}

void inputgengpu::insertGlobalPointerChecks(Module &M,
                                            ArrayRef<InputGlobal> Globals) {
  LLVMContext &Ctx = M.getContext();
  const DataLayout &DL = M.getDataLayout();
  Type *PtrTy = PointerType::get(Ctx, 0);
  Type *Int64Ty = Type::getInt64Ty(Ctx);
  FunctionCallee CheckLoad = M.getOrInsertFunction(
      CheckPointerLoadName, Type::getVoidTy(Ctx), PtrTy, Int64Ty);
  FunctionCallee CheckCopy =
      M.getOrInsertFunction(CheckCopyName, Type::getVoidTy(Ctx), PtrTy, Int64Ty,
                            Type::getInt32Ty(Ctx));
  SmallPtrSet<Instruction *, 8> Done;
  for (const InputGlobal &Global : Globals)
    for (Instruction *Read : Global.PointerReads) {
      if (!Done.insert(Read).second)
        continue;
      IRBuilder<> IRB(Read);
      if (auto *Load = dyn_cast<LoadInst>(Read)) {
        SmallVector<std::pair<uint64_t, uint64_t>, 4> Pointers;
        pointerElements(Load->getType(), 0, DL, Pointers);
        Value *Base = genericAddress(IRB, Load->getPointerOperand());
        for (auto [Offset, Size] : Pointers)
          IRB.CreateCall(CheckLoad, {IRB.CreateConstInBoundsGEP1_64(
                                         IRB.getInt8Ty(), Base, Offset),
                                     IRB.getInt64(Size)});
        continue;
      }
      auto *Transfer = cast<MemTransferInst>(Read);
      IRB.CreateCall(
          CheckCopy,
          {genericAddress(IRB, Transfer->getRawSource()),
           IRB.CreateZExtOrTrunc(Transfer->getLength(), Int64Ty),
           IRB.getInt32(mayBeReadAsPointer(Transfer->getRawDest()))});
    }
}

void inputgengpu::emitInputGlobalTable(Module &M, ArrayRef<InputGlobal> Globals,
                                       Function &EntryPoint) {
  // Without input globals the runtime's table stays empty.
  if (Globals.empty())
    return;
  LLVMContext &Ctx = M.getContext();
  Type *PtrTy = PointerType::get(Ctx, 0);
  Type *Int64Ty = Type::getInt64Ty(Ctx);
  Type *Int32Ty = Type::getInt32Ty(Ctx);
  // InputGenGPUInputGlobal and InputGenGPUPointerRun.
  auto *EntryTy =
      StructType::get(Ctx, {PtrTy, Int64Ty, PtrTy, Int32Ty, Int32Ty});
  auto *RunTy = StructType::get(Ctx, {Int64Ty, Int64Ty, Int32Ty, Int32Ty});
  // In global memory, as the hint candidates are.
  auto Emit = [&](Constant *Init, StringRef Name) -> Constant * {
    auto *Global = new GlobalVariable(
        M, Init->getType(), /*isConstant=*/true, GlobalValue::PrivateLinkage,
        Init, Name, nullptr, GlobalValue::NotThreadLocal, /*AddressSpace=*/1);
    Global->setAlignment(Align(8));
    return ConstantExpr::getAddrSpaceCast(Global, PtrTy);
  };
  SmallVector<Constant *> Entries;
  for (const InputGlobal &Global : Globals) {
    SmallVector<Constant *> Runs;
    for (const GlobalRun &Run : Global.Runs)
      if (Run.Kind == PointerKind)
        Runs.push_back(
            ConstantStruct::get(RunTy, {ConstantInt::get(Int64Ty, Run.Offset),
                                        ConstantInt::get(Int64Ty, Run.Stride),
                                        ConstantInt::get(Int32Ty, Run.Count),
                                        ConstantInt::get(Int32Ty, Run.Size)}));
    Constant *RunTable =
        Runs.empty()
            ? Constant::getNullValue(PtrTy)
            : Emit(ConstantArray::get(ArrayType::get(RunTy, Runs.size()), Runs),
                   "inputgen.pointer_runs");
    Entries.push_back(ConstantStruct::get(
        EntryTy,
        {ConstantExpr::getPointerBitCastOrAddrSpaceCast(Global.Global, PtrTy),
         ConstantInt::get(Int64Ty, Global.Size), RunTable,
         ConstantInt::get(Int32Ty, Runs.size()),
         ConstantInt::get(Int32Ty, 0)}));
  }
  Constant *Table =
      Entries.empty()
          ? Constant::getNullValue(PtrTy)
          : Emit(ConstantArray::get(ArrayType::get(EntryTy, Entries.size()),
                                    Entries),
                 "inputgen.input_globals");
  FunctionCallee SetInputGlobals = M.getOrInsertFunction(
      "__ig_set_input_globals", Type::getVoidTy(Ctx), PtrTy, Int32Ty);
  IRBuilder<> IRB(&*EntryPoint.getEntryBlock().getFirstInsertionPt());
  IRB.CreateCall(SetInputGlobals,
                 {Table, ConstantInt::get(Int32Ty, Globals.size())});
}

bool inputgengpu::isGlobalPointerCheck(const Instruction &I) {
  auto *Call = dyn_cast<CallInst>(&I);
  Function *Callee = Call ? Call->getCalledFunction() : nullptr;
  return Callee && (Callee->getName() == CheckPointerLoadName ||
                    Callee->getName() == CheckCopyName);
}
