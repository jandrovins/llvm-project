//===-- InputGenGPUByValue.cpp - InputGen GPU by-value structs ------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "InputGenGPUByValue.h"

#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Analysis/SimplifyQuery.h"
#include "llvm/Analysis/Utils/Local.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/Attributes.h"
#include "llvm/IR/ConstantRange.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Operator.h"
#include "llvm/Transforms/Utils/Cloning.h"

using namespace llvm;
using namespace llvm::inputgengpu;

namespace {

// A region with the instructions that make it: its root, the private alloca or
// the `byref` argument the function reads the struct through, and what fills
// the root from the arguments (stores, the extractvalues feeding them, or the
// copy of the `byref` argument into the function's own local).
struct RegionDetail {
  ByValueRegion Region;
  Value *Root;
  SmallVector<Instruction *, 8> Initializers;
};

// A struct's fragment types: whole bytes whose replay load gives back exactly
// the stored bytes.
bool isByteExact(Type *Ty) {
  if (auto *Array = dyn_cast<ArrayType>(Ty))
    return isByteExact(Array->getElementType());
  if (Ty->isPointerTy())
    return Ty->getPointerAddressSpace() <= 1;
  if (Ty->isIntegerTy()) {
    unsigned Width = Ty->getIntegerBitWidth();
    return Width == 8 || Width == 16 || Width == 32 || Width == 64 ||
           Width == 128;
  }
  return Ty->isHalfTy() || Ty->isFloatTy() || Ty->isDoubleTy();
}

// Whether the argument promises something about its value that a value drawn
// for the struct's bytes would not keep.
bool constrainsValue(const Argument &Arg) {
  for (Attribute::AttrKind Kind :
       {Attribute::Range, Attribute::NoFPClass, Attribute::NonNull,
        Attribute::Alignment, Attribute::Dereferenceable,
        Attribute::DereferenceableOrNull})
    if (Arg.hasAttribute(Kind))
      return true;
  return false;
}

// The bytes of Ty at Offset that are not padding.
void markDataBytes(Type *Ty, uint64_t Offset, const DataLayout &DL,
                   BitVector &Data) {
  if (auto *Struct = dyn_cast<StructType>(Ty)) {
    const StructLayout *Layout = DL.getStructLayout(Struct);
    for (unsigned I = 0; I < Struct->getNumElements(); ++I)
      markDataBytes(Struct->getElementType(I),
                    Offset + Layout->getElementOffset(I).getFixedValue(), DL,
                    Data);
    return;
  }
  if (auto *Array = dyn_cast<ArrayType>(Ty)) {
    uint64_t Stride = DL.getTypeAllocSize(Array->getElementType());
    for (uint64_t I = 0; I < Array->getNumElements(); ++I)
      markDataBytes(Array->getElementType(), Offset + I * Stride, DL, Data);
    return;
  }
  uint64_t Size = DL.getTypeStoreSize(Ty).getFixedValue();
  Data.set(Offset, std::min<uint64_t>(Offset + Size, Data.size()));
}

// The byte range [Min, Max] relative to a region's root a pointer of its tree
// may have, or nothing when unknown.
struct OffsetRange {
  int64_t Min;
  int64_t Max;
};

// The pointers derived from Root by GEPs, with their offset ranges, and the
// other uses of each, or false when a use is one the lowering does not move:
// loads, stores and atomics through the pointer, a cast to the generic address
// space, memory intrinsics and lifetime markers. Uses in Skip are ignored.
bool collectTree(
    Value *Root, const DataLayout &DL,
    const SmallPtrSetImpl<Instruction *> &Skip,
    SmallVectorImpl<std::pair<Value *, std::optional<OffsetRange>>> &Pointers,
    SmallVectorImpl<std::pair<Instruction *, Value *>> &Uses) {
  unsigned IndexWidth =
      DL.getIndexSizeInBits(Root->getType()->getPointerAddressSpace());
  Pointers.push_back({Root, OffsetRange{0, 0}});
  for (size_t Index = 0; Index < Pointers.size(); ++Index) {
    auto [V, Range] = Pointers[Index];
    for (User *U : V->users()) {
      auto *I = dyn_cast<Instruction>(U);
      if (!I)
        return false;
      if (Skip.contains(I))
        continue;
      if (auto *GEP = dyn_cast<GetElementPtrInst>(I)) {
        if (GEP->getPointerOperand() != V)
          return false;
        std::optional<OffsetRange> GEPRange;
        SmallMapVector<Value *, APInt, 4> Variables;
        APInt Constant(IndexWidth, 0);
        if (Range && GEP->collectOffset(DL, IndexWidth, Variables, Constant)) {
          int64_t Min = Range->Min + Constant.getSExtValue();
          int64_t Max = Range->Max + Constant.getSExtValue();
          bool Known = true;
          for (auto &[Variable, Scale] : Variables) {
            ConstantRange CR = computeConstantRange(
                Variable, /*ForSigned=*/true, SimplifyQuery(DL, GEP));
            if (CR.isFullSet() || CR.getBitWidth() > 64) {
              Known = false;
              break;
            }
            int64_t A = CR.getSignedMin().getSExtValue() * Scale.getSExtValue();
            int64_t B = CR.getSignedMax().getSExtValue() * Scale.getSExtValue();
            Min += std::min(A, B);
            Max += std::max(A, B);
          }
          if (Known)
            GEPRange = OffsetRange{Min, Max};
        }
        Pointers.push_back({GEP, GEPRange});
        continue;
      }
      if (auto *Load = dyn_cast<LoadInst>(I);
          Load && Load->getPointerOperand() == V) {
        Uses.push_back({I, V});
        continue;
      }
      if (auto *Store = dyn_cast<StoreInst>(I);
          Store && Store->getPointerOperand() == V &&
          Store->getValueOperand() != V) {
        Uses.push_back({I, V});
        continue;
      }
      if (auto *RMW = dyn_cast<AtomicRMWInst>(I);
          RMW && RMW->getPointerOperand() == V && RMW->getValOperand() != V) {
        Uses.push_back({I, V});
        continue;
      }
      if (auto *CmpXchg = dyn_cast<AtomicCmpXchgInst>(I);
          CmpXchg && CmpXchg->getPointerOperand() == V &&
          CmpXchg->getCompareOperand() != V &&
          CmpXchg->getNewValOperand() != V) {
        Uses.push_back({I, V});
        continue;
      }
      if (auto *Cast = dyn_cast<AddrSpaceCastInst>(I);
          Cast && Cast->getDestAddressSpace() == 0) {
        Uses.push_back({I, V});
        continue;
      }
      if (auto *Mem = dyn_cast<MemIntrinsic>(I);
          Mem && Mem->getLength() != V &&
          (!isa<MemSetInst>(Mem) || cast<MemSetInst>(Mem)->getValue() != V)) {
        Uses.push_back({I, V});
        continue;
      }
      if (isa<LifetimeIntrinsic>(I)) {
        Uses.push_back({I, V});
        continue;
      }
      return false;
    }
  }
  return true;
}

// Whether every instruction of Root's tree in its function's entry block that
// is not one of Initializers or a GEP comes after the last initializer, so the
// struct is whole before the function first uses it.
bool initializersComeFirst(
    Value *Root, ArrayRef<Instruction *> Initializers,
    ArrayRef<std::pair<Value *, std::optional<OffsetRange>>> Pointers,
    ArrayRef<std::pair<Instruction *, Value *>> Uses) {
  if (Initializers.empty())
    return true;
  BasicBlock *Entry = Initializers.front()->getParent();
  SmallPtrSet<const Instruction *, 16> Init(Initializers.begin(),
                                            Initializers.end());
  SmallPtrSet<const Instruction *, 16> Other;
  for (auto [I, Pointer] : Uses)
    Other.insert(I);
  unsigned InitLeft = 0;
  for (Instruction *I : Initializers)
    if (I->getParent() != Entry)
      return false;
    else if (!isa<ExtractValueInst>(I))
      ++InitLeft;
  for (Instruction &I : *Entry) {
    if (!InitLeft)
      return true;
    if (Init.contains(&I) && !isa<ExtractValueInst>(I)) {
      --InitLeft;
      continue;
    }
    if (Other.contains(&I))
      return false;
  }
  return InitLeft == 0;
}

// The region a private alloca of the entry block holds, when the function
// stores arguments into it as clang does for a struct it receives flattened.
std::optional<RegionDetail> findCoerceRegion(AllocaInst &Local, Function &Fn,
                                             const DataLayout &DL) {
  Type *Ty = Local.getAllocatedType();
  if (!Local.isStaticAlloca() || Local.isArrayAllocation() ||
      !(Ty->isStructTy() || Ty->isArrayTy()))
    return std::nullopt;
  uint64_t Size = DL.getTypeAllocSize(Ty).getFixedValue();
  if (Size == 0 || Size > (uint64_t(1) << 16))
    return std::nullopt;

  RegionDetail Detail;
  Detail.Root = &Local;
  Detail.Region.Size = Size;
  // The stores of arguments, or of single elements of aggregate arguments, at
  // a constant offset of the local, in the entry block.
  DenseMap<const Argument *, unsigned> Stored;
  bool Anchored = false;
  for (Instruction &I : Fn.getEntryBlock()) {
    auto *Store = dyn_cast<StoreInst>(&I);
    if (!Store)
      continue;
    if (Store->getPointerAddressSpace() != Local.getAddressSpace())
      continue;
    APInt Offset(DL.getIndexSizeInBits(Local.getAddressSpace()), 0);
    if (Store->getPointerOperand()->stripAndAccumulateConstantOffsets(
            DL, Offset, /*AllowNonInbounds=*/true) != &Local)
      continue;
    Value *Stored0 = Store->getValueOperand();
    auto *Extract = dyn_cast<ExtractValueInst>(Stored0);
    auto *Arg =
        dyn_cast<Argument>(Extract ? Extract->getAggregateOperand() : Stored0);
    if (!Arg || (Extract && Extract->getNumIndices() != 1))
      continue;
    // A fragment must round-trip through the replay's load and the original
    // store, from an argument that promises nothing about its value.
    if (!Store->isSimple() || !isByteExact(Stored0->getType()) ||
        constrainsValue(*Arg) || Arg->hasByRefAttr() || Arg->hasByValAttr() ||
        Offset.isNegative())
      return std::nullopt;
    if (Arg->getType()->isAggregateType())
      Anchored = true;
    Detail.Region.Fragments.push_back(
        {Arg->getArgNo(),
         Extract ? std::optional<unsigned>(Extract->getIndices()[0])
                 : std::nullopt,
         Offset.getZExtValue()});
    Detail.Initializers.push_back(Store);
    if (Extract)
      Detail.Initializers.push_back(Extract);
    ++Stored[Arg];
  }
  if (!Anchored)
    return std::nullopt;

  // Each fragment once, disjoint, inside the struct; each consumed argument
  // used by nothing but its fragments' stores and the extractvalues feeding
  // them.
  SmallPtrSet<Instruction *, 16> Init(Detail.Initializers.begin(),
                                      Detail.Initializers.end());
  for (auto [Arg, Count] : Stored) {
    for (const User *U : Arg->users()) {
      auto *I = dyn_cast<Instruction>(U);
      if (!I || !Init.contains(I))
        return std::nullopt;
      if (auto *Extract = dyn_cast<ExtractValueInst>(I))
        if (!Extract->hasOneUser() ||
            !Init.contains(cast<Instruction>(*Extract->user_begin())))
          return std::nullopt;
    }
  }
  BitVector Covered(Size);
  for (const ByValueFragment &Fragment : Detail.Region.Fragments) {
    Type *ArgTy = Fn.getArg(Fragment.ArgNo)->getType();
    Type *FragmentTy = Fragment.Element
                           ? GetElementPtrInst::getTypeAtIndex(
                                 ArgTy, uint64_t(*Fragment.Element))
                           : ArgTy;
    uint64_t FragmentSize = DL.getTypeStoreSize(FragmentTy).getFixedValue();
    if (Fragment.Offset + FragmentSize > Size ||
        Covered.find_first_in(Fragment.Offset,
                              Fragment.Offset + FragmentSize) != -1)
      return std::nullopt;
    Covered.set(Fragment.Offset, Fragment.Offset + FragmentSize);
  }
  // A whole argument and an element of it, or one element twice, would leave
  // replay two values for one argument part.
  SmallPtrSet<const Argument *, 4> Whole;
  DenseSet<std::pair<unsigned, unsigned>> Elements;
  for (const ByValueFragment &Fragment : Detail.Region.Fragments) {
    const Argument *Arg = Fn.getArg(Fragment.ArgNo);
    if (!Fragment.Element
            ? !Whole.insert(Arg).second
            : !Elements.insert({Fragment.ArgNo, *Fragment.Element}).second)
      return std::nullopt;
  }
  for (const ByValueFragment &Fragment : Detail.Region.Fragments)
    if (Fragment.Element && Whole.contains(Fn.getArg(Fragment.ArgNo)))
      return std::nullopt;
  return Detail;
}

// Whether every byte the function may read from the region before writing it
// is one a fragment holds, so that replay, which rebuilds only the fragments,
// reads what generation drew. Padding is never data. A pointer that escapes
// the tree may read anything, so then the fragments must hold every data byte.
bool readsOnlyFragments(
    const RegionDetail &Detail, const DataLayout &DL,
    ArrayRef<std::pair<Value *, std::optional<OffsetRange>>> Pointers,
    ArrayRef<std::pair<Instruction *, Value *>> Uses, Function &Fn) {
  const ByValueRegion &Region = Detail.Region;
  BitVector Covered(Region.Size);
  for (const ByValueFragment &Fragment : Region.Fragments) {
    Type *ArgTy = Fn.getArg(Fragment.ArgNo)->getType();
    Type *FragmentTy = Fragment.Element
                           ? GetElementPtrInst::getTypeAtIndex(
                                 ArgTy, uint64_t(*Fragment.Element))
                           : ArgTy;
    uint64_t End =
        Fragment.Offset + DL.getTypeStoreSize(FragmentTy).getFixedValue();
    Covered.set(Fragment.Offset, End);
  }
  BitVector Data(Region.Size);
  markDataBytes(cast<AllocaInst>(Detail.Root)->getAllocatedType(), 0, DL, Data);
  BitVector Uncovered = Data;
  Uncovered.reset(Covered);
  if (Uncovered.none())
    return true;

  DenseMap<Value *, std::optional<OffsetRange>> RangeOf;
  for (auto [Pointer, Range] : Pointers)
    RangeOf[Pointer] = Range;
  // Every byte the access may read, at any offset it may have, is a
  // fragment's.
  auto InFragments = [&](Value *Pointer, uint64_t Size) {
    std::optional<OffsetRange> Range = RangeOf.lookup(Pointer);
    if (!Range || Range->Min < 0 || uint64_t(Range->Max) + Size > Region.Size)
      return false;
    return Covered.find_first_unset_in(Range->Min, Range->Max + Size) == -1;
  };
  for (auto [I, Pointer] : Uses) {
    if (isa<StoreInst, LifetimeIntrinsic, MemSetInst>(I))
      continue;
    if (auto *Copy = dyn_cast<MemTransferInst>(I)) {
      if (Copy->getRawSource() != Pointer)
        continue;
      auto *Length = dyn_cast<ConstantInt>(Copy->getLength());
      if (!Length || !InFragments(Pointer, Length->getZExtValue()))
        return false;
      continue;
    }
    if (auto *Load = dyn_cast<LoadInst>(I)) {
      if (!InFragments(Pointer,
                       DL.getTypeStoreSize(Load->getType()).getFixedValue()))
        return false;
      continue;
    }
    // Atomics read, and a pointer cast to the generic address space escapes.
    return false;
  }
  return true;
}

// The region of a `byref` argument in private memory. When the argument's only
// use is a full copy into a fresh local of the entry block, before every other
// use of that local, the local is the struct and the copy its initializer.
RegionDetail findByRefRegion(Argument &Arg, const DataLayout &DL) {
  RegionDetail Detail;
  Detail.Root = &Arg;
  Detail.Region.ByRefArgNo = Arg.getArgNo();
  Detail.Region.Size =
      DL.getTypeAllocSize(Arg.getParamByRefType()).getFixedValue();
  if (!Arg.hasOneUser())
    return Detail;
  auto *Copy = dyn_cast<MemCpyInst>(*Arg.user_begin());
  auto *Length = Copy ? dyn_cast<ConstantInt>(Copy->getLength()) : nullptr;
  auto *Local = Copy ? dyn_cast<AllocaInst>(Copy->getRawDest()) : nullptr;
  if (!Copy || Copy->isVolatile() || Copy->getRawSource() != &Arg || !Length ||
      Length->getZExtValue() != Detail.Region.Size || !Local ||
      !Local->isStaticAlloca() ||
      Local->getAllocationSize(DL) != TypeSize::getFixed(Detail.Region.Size) ||
      Copy->getParent() != &Arg.getParent()->getEntryBlock() ||
      Local->getParent() != Copy->getParent())
    return Detail;
  RegionDetail Elided = Detail;
  Elided.Root = Local;
  Elided.Initializers = {Copy};
  SmallPtrSet<Instruction *, 1> Skip = {Copy};
  SmallVector<std::pair<Value *, std::optional<OffsetRange>>> Pointers;
  SmallVector<std::pair<Instruction *, Value *>> Uses;
  if (collectTree(Local, DL, Skip, Pointers, Uses) &&
      initializersComeFirst(Local, Elided.Initializers, Pointers, Uses))
    return Elided;
  return Detail;
}

std::optional<SmallVector<RegionDetail, 2>>
findRegions(Function &Fn, function_ref<void(const Twine &)> Warn) {
  SmallVector<RegionDetail, 2> Details;
  if (!Fn.getParent()->getTargetTriple().isAMDGPU() || Fn.isDeclaration())
    return Details;
  const DataLayout &DL = Fn.getDataLayout();
  unsigned PrivateAS = DL.getAllocaAddrSpace();
  auto Unsupported = [&]() {
    Warn("InputGen GPU does not support how '" + Fn.getName() +
         "' uses its by-value argument");
    return std::nullopt;
  };
  for (Argument &Arg : Fn.args())
    if (Arg.hasByRefAttr() &&
        Arg.getType()->getPointerAddressSpace() == PrivateAS)
      Details.push_back(findByRefRegion(Arg, DL));
  for (Instruction &I : Fn.getEntryBlock())
    if (auto *Local = dyn_cast<AllocaInst>(&I);
        Local && Local->getAddressSpace() == PrivateAS)
      if (std::optional<RegionDetail> Detail = findCoerceRegion(*Local, Fn, DL))
        Details.push_back(std::move(*Detail));

  for (RegionDetail &Detail : Details) {
    SmallPtrSet<Instruction *, 16> Skip(Detail.Initializers.begin(),
                                        Detail.Initializers.end());
    SmallVector<std::pair<Value *, std::optional<OffsetRange>>> Pointers;
    SmallVector<std::pair<Instruction *, Value *>> Uses;
    if (!collectTree(Detail.Root, DL, Skip, Pointers, Uses))
      return Unsupported();
    if (!Detail.Region.ByRefArgNo &&
        (!initializersComeFirst(Detail.Root, Detail.Initializers, Pointers,
                                Uses) ||
         !readsOnlyFragments(Detail, DL, Pointers, Uses, Fn)))
      return Unsupported();
  }
  // A lowered copy of the function has another prototype than the one a
  // musttail call in it must keep.
  if (!Details.empty())
    for (Instruction &I : instructions(Fn))
      if (auto *Call = dyn_cast<CallInst>(&I); Call && Call->isMustTailCall())
        return Unsupported();
  return Details;
}

// Move the tree of Root, a private pointer, onto Base, a generic one: each
// pointer of the tree is Base plus its offset from Root, accumulated in the
// private address space's index width as its GEPs compute it there and sign
// extended once, where an access, a cast or a memory intrinsic uses it.
// Lifetime markers go. No access below keeps !noalias.addrspace, since the
// bytes are now the factory's.
void moveTree(Value *Root, Value *Base, const DataLayout &DL) {
  SmallVector<std::pair<Value *, Value *>> Work = {{Root, nullptr}};
  SmallVector<Instruction *> Dead;
  auto At = [&](Value *Offset, Instruction *Before) -> Value * {
    if (!Offset)
      return Base;
    IRBuilder<> Builder(Before);
    return Builder.CreateGEP(Builder.getInt8Ty(), Base,
                             Builder.CreateSExt(Offset, Builder.getInt64Ty()));
  };
  while (!Work.empty()) {
    auto [V, Offset] = Work.pop_back_val();
    for (User *U : make_early_inc_range(V->users())) {
      auto *I = cast<Instruction>(U);
      if (auto *GEP = dyn_cast<GetElementPtrInst>(I)) {
        IRBuilder<> Builder(GEP);
        Value *Delta = emitGEPOffset(&Builder, DL, GEP);
        Work.push_back(
            {GEP, Offset ? Builder.CreateAdd(Offset, Delta) : Delta});
        Dead.push_back(GEP);
        continue;
      }
      if (isa<LifetimeIntrinsic>(I)) {
        I->eraseFromParent();
        continue;
      }
      if (auto *Cast = dyn_cast<AddrSpaceCastInst>(I)) {
        Cast->replaceAllUsesWith(At(Offset, Cast));
        Cast->eraseFromParent();
        continue;
      }
      if (auto *Mem = dyn_cast<MemIntrinsic>(I)) {
        IRBuilder<> Builder(Mem);
        Value *Dest =
            Mem->getRawDest() == V ? At(Offset, Mem) : Mem->getRawDest();
        CallInst *New;
        if (auto *Set = dyn_cast<MemSetInst>(Mem)) {
          New = Builder.CreateMemSet(Dest, Set->getValue(), Set->getLength(),
                                     Set->getDestAlign(), Set->isVolatile());
        } else {
          auto *Transfer = cast<MemTransferInst>(Mem);
          Value *Source = Transfer->getRawSource() == V
                              ? At(Offset, Mem)
                              : Transfer->getRawSource();
          New = isa<MemMoveInst>(Transfer)
                    ? Builder.CreateMemMove(Dest, Transfer->getDestAlign(),
                                            Source, Transfer->getSourceAlign(),
                                            Transfer->getLength(),
                                            Transfer->isVolatile())
                    : Builder.CreateMemCpy(Dest, Transfer->getDestAlign(),
                                           Source, Transfer->getSourceAlign(),
                                           Transfer->getLength(),
                                           Transfer->isVolatile());
        }
        New->copyMetadata(*Mem);
        Mem->eraseFromParent();
        continue;
      }
      // A load, store or atomic through the pointer.
      for (Use &Operand : I->operands())
        if (Operand.get() == V)
          Operand.set(At(Offset, I));
      I->setMetadata(LLVMContext::MD_noalias_addrspace, nullptr);
    }
  }
  for (Instruction *GEP : reverse(Dead))
    GEP->eraseFromParent();
}

} // namespace

std::optional<ByValueRegions>
llvm::inputgengpu::findByValueRegions(Function &EntryFn,
                                      function_ref<void(const Twine &)> Warn) {
  std::optional<SmallVector<RegionDetail, 2>> Details =
      findRegions(EntryFn, Warn);
  if (!Details)
    return std::nullopt;
  ByValueRegions Result;
  Result.RegionOfArg.resize(EntryFn.arg_size());
  for (auto [Index, Detail] : enumerate(*Details)) {
    if (Detail.Region.ByRefArgNo)
      Result.RegionOfArg[*Detail.Region.ByRefArgNo] = Index;
    for (const ByValueFragment &Fragment : Detail.Region.Fragments)
      Result.RegionOfArg[Fragment.ArgNo] = Index;
    Result.Regions.push_back(Detail.Region);
  }
  return Result;
}

Function *
llvm::inputgengpu::lowerByValueRegions(Function &EntryFn,
                                       const ByValueRegions &Regions) {
  std::optional<SmallVector<RegionDetail, 2>> Details =
      findRegions(EntryFn, [](const Twine &) {});
  assert(Details && Details->size() == Regions.Regions.size() &&
         "lowering what findByValueRegions found");
  Module &M = *EntryFn.getParent();
  LLVMContext &Ctx = M.getContext();
  const DataLayout &DL = M.getDataLayout();
  PointerType *PtrTy = PointerType::get(Ctx, 0);

  // Work on a copy with the same prototype, then move its body into a function
  // with the new one.
  ValueToValueMapTy Map;
  Function *Copy = CloneFunction(&EntryFn, Map);
  SmallVector<Instruction *> Bases;
  for (unsigned I = 0; I < Details->size(); ++I)
    Bases.push_back(
        new FreezeInst(PoisonValue::get(PtrTy), "inputgen.byvalue",
                       Copy->getEntryBlock().getFirstInsertionPt()));
  for (auto [Detail, Base] : zip(*Details, Bases)) {
    for (Instruction *I : Detail.Initializers)
      if (!isa<ExtractValueInst>(I))
        cast<Instruction>(Map[I])->eraseFromParent();
    for (Instruction *I : Detail.Initializers)
      if (isa<ExtractValueInst>(I))
        cast<Instruction>(Map[I])->eraseFromParent();
    Value *Root = Map[Detail.Root];
    moveTree(Root, Base, DL);
    if (auto *Local = dyn_cast<AllocaInst>(Root))
      Local->eraseFromParent();
  }

  SmallVector<Type *> Params;
  SmallVector<AttributeSet> ParamAttrs;
  AttributeList Attrs = EntryFn.getAttributes();
  for (Argument &Arg : EntryFn.args())
    if (!Regions.consumes(Arg.getArgNo())) {
      Params.push_back(Arg.getType());
      ParamAttrs.push_back(Attrs.getParamAttrs(Arg.getArgNo()));
    }
  unsigned Kept = Params.size();
  for (unsigned I = 0; I < Details->size(); ++I) {
    Params.push_back(PtrTy);
    ParamAttrs.push_back(AttributeSet());
  }
  auto *Type = FunctionType::get(EntryFn.getReturnType(), Params, false);
  Function *Lowered = Function::Create(
      Type, GlobalValue::ExternalLinkage, EntryFn.getAddressSpace(),
      EntryFn.getName() + ".inputgen.byvalue", &M);
  // Personality, section, alignment and the like, as the copy has them; its
  // linkage and attributes are the lowered function's own.
  Lowered->copyAttributesFrom(Copy);
  Lowered->setLinkage(GlobalValue::InternalLinkage);
  Lowered->setVisibility(GlobalValue::DefaultVisibility);
  Lowered->setCallingConv(EntryFn.getCallingConv());
  // The function now reads and writes the struct through its new arguments.
  AttributeSet FnAttrs =
      Attrs.getFnAttrs().removeAttribute(Ctx, Attribute::Memory);
  Lowered->setAttributes(
      AttributeList::get(Ctx, FnAttrs, Attrs.getRetAttrs(), ParamAttrs));
  SmallVector<std::pair<unsigned, MDNode *>> MDs;
  Copy->getAllMetadata(MDs);
  for (auto [Kind, Node] : MDs) {
    Lowered->setMetadata(Kind, Node);
    Copy->setMetadata(Kind, nullptr);
  }
  Lowered->splice(Lowered->end(), Copy);
  unsigned Next = 0;
  for (Argument &Arg : Copy->args()) {
    if (Regions.consumes(Arg.getArgNo())) {
      assert(Arg.use_empty() && "a consumed argument only filled its region");
      continue;
    }
    Argument *New = Lowered->getArg(Next++);
    New->takeName(&Arg);
    Arg.replaceAllUsesWith(New);
  }
  for (auto [Index, Base] : enumerate(Bases)) {
    Base->replaceAllUsesWith(Lowered->getArg(Kept + Index));
    Lowered->getArg(Kept + Index)->setName("inputgen.byvalue");
    Base->eraseFromParent();
  }
  Copy->eraseFromParent();
  return Lowered;
}
