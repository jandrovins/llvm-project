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
#include "llvm/IR/ConstantRange.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/IR/DiagnosticInfo.h"
#include "llvm/IR/GlobalAlias.h"
#include "llvm/IR/GlobalVariable.h"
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

bool warn(LLVMContext &Ctx, const Twine &Message) {
  Ctx.diagnose(DiagnosticInfoInstrumentation(Message, DS_Warning));
  return false;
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
  int64_t Min, Max;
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
  // ranges of the loads that may read it.
  bool mayBeWritten(SmallVectorImpl<RangedLoad> &Ranges) {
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
      if (auto *Range = Load->getMetadata(LLVMContext::MD_range);
          Range && Load->getType()->isIntegerTy() &&
          Load->getType()->getIntegerBitWidth() <= 64) {
        ConstantRange CR = getConstantRangeFromMetadata(*Range);
        Ranges.push_back({Where, DL.getTypeStoreSize(Load->getType()),
                          CR.getSignedMin().getSExtValue(),
                          CR.getSignedMax().getSExtValue()});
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
    if (auto *Transfer = dyn_cast<MemTransferInst>(I))
      // Reading the global's bytes; writing into it is a write.
      return U.getOperandNo() != 1 || Transfer->getRawDest() == U.get();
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

// Keeps each integer run to the ranges of the loads that may read one of its
// elements. A load at a known offset reads the elements at that offset, modulo
// its variable indices' scales; one at an unknown offset may read any element
// of its size.
void applyRanges(SmallVectorImpl<GlobalRun> &Runs,
                 ArrayRef<RangedLoad> Ranges) {
  for (GlobalRun &Run : Runs) {
    if (Run.Kind != IntegerKind)
      continue;
    for (const RangedLoad &Load : Ranges) {
      if (Load.Size != Run.Size)
        continue;
      bool Reads = !Load.Where.Known;
      for (uint64_t E = 0; !Reads && E < Run.Count; ++E) {
        int64_t Offset = int64_t(Run.Offset + E * Run.Stride);
        int64_t Delta = Offset - Load.Where.Offset;
        Reads = Load.Where.Modulus ? Delta % int64_t(Load.Where.Modulus) == 0
                                   : Delta == 0;
      }
      if (!Reads)
        continue;
      int64_t Min = std::max(Run.RangeMin, Load.Min);
      int64_t Max = std::min(Run.RangeMax, Load.Max);
      // Ranges that do not meet cannot both hold; keep the first.
      if (Min <= Max) {
        Run.RangeMin = Min;
        Run.RangeMax = Max;
      }
    }
  }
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
    if (WriteAnalysis(GV, Reached).mayBeWritten(Ranges))
      continue;
    InputGlobal Global{&GV, DL.getTypeAllocSize(GV.getValueType()), {}};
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
    applyRanges(Global.Runs, Ranges);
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
