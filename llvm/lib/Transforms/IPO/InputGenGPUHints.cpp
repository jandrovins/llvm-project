//===-- InputGenGPUHints.cpp - InputGen GPU value hints -------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "InputGenGPUHints.h"

#include "llvm/ADT/APInt.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/MathExtras.h"

#include <limits>
#include <optional>

using namespace llvm;
using namespace llvm::inputgengpu;

#define DEBUG_TYPE "inputgen-gpu"

STATISTIC(NumHintBudgetExhausted,
          "Loads whose hint analysis ran out of budget and got no hint");

static cl::opt<bool> InputGenGPUHints(
    "inputgen-gpu-hints", cl::Hidden, cl::init(true),
    cl::desc("Prefer generated values by how the program uses them"));

static cl::opt<unsigned> InputGenGPUHintMax(
    "inputgen-gpu-hint-max", cl::Hidden, cl::init(8),
    cl::desc("Largest preferred value of a size or an index"));

namespace {

// The hint preferring Min to Max.
ValueHint interval(int64_t Min, int64_t Max, bool Bound, bool Exact) {
  ValueHint Hint;
  Hint.Min = Min;
  Hint.Max = Max;
  Hint.Bound = Bound;
  Hint.Exact = Exact;
  return Hint;
}

// The most work the analysis of one load does, across functions: each value
// reached, each offset it carries, each user scanned and each switch case,
// call argument and caller inspected costs one unit. Past it the load gets no
// hint. The budget bounds the walks, not LLVM's own LoopInfo and dominator
// tree.
static cl::opt<unsigned> InputGenGPUHintBudget(
    "inputgen-gpu-hint-budget", cl::Hidden, cl::init(1024),
    cl::desc("Most work the hint analysis of one load may do"));

// The widest set of comparison constants one interval covers. Wider sets of at
// most MaxCandidates constants become candidates.
constexpr uint64_t MaxConstantSpan = 64;

// Works out a load's hint from how its value is used in the instrumented
// functions. Two forward walks follow the value:
//
//  * an exact one, through extensions that convert back exactly, -O0 spills
//    to a local with one dominating store, and direct calls, collecting the
//    constants it is compared against: the constant itself for equality and
//    switch cases, and the constant and its neighbours for an order;
//  * an approximate one, also through arithmetic, conversions, PHIs, selects,
//    locals with several stores and the results of instrumented functions,
//    noting whether the value reaches an index or the bound of a loop exit.
//
// Neither ever rejects a program: anything else ends that path of the walk.
class HintAnalysis {
public:
  HintAnalysis(FunctionAnalysisManager &FAM, const FunctionSet &Instrumented,
               function_ref<bool(Value *)> MayBeInputPointer,
               uint64_t MaxPreferred)
      : FAM(FAM), Instrumented(Instrumented),
        MayBeInputPointer(MayBeInputPointer), MaxPreferred(MaxPreferred) {}

  std::optional<ValueHint> hintFor(LoadInst &Load);

private:
  // An extension on the exact walk's path from the load: the value had
  // FromWidth bits before it.
  struct Extension {
    unsigned FromWidth;
    bool Signed;
    bool operator==(const Extension &Other) const {
      return FromWidth == Other.FromWidth && Signed == Other.Signed;
    }
  };
  struct ExactValue {
    Value *V;
    SmallVector<Extension, 2> Path;
  };

  struct Uses {
    SmallVector<APInt> Constants;
    bool Index = false;
    bool Count = false;
    // The least value the load needs so that every index it reaches as
    // itself minus a constant is not negative.
    int64_t MinIndexed = 0;
  };

  // The constant offsets, from the load, of a value on the approximate walk:
  // the value is the load plus one of them on some path. Arithmetic other than
  // adding a constant gives none. A loop that keeps adding to a value, such as
  // a counter, gives more than MaxOffsets, and then none count.
  static constexpr unsigned MaxOffsets = 4;
  struct Offsets {
    SmallVector<int64_t, MaxOffsets> Known;
    bool TooMany = false;
  };

  bool walkExact(LoadInst &Load, Uses &Found);
  bool walkApproximate(LoadInst &Load, Uses &Found);
  bool spend(unsigned Cost = 1) {
    Visited += Cost;
    return Visited <= InputGenGPUHintBudget;
  }
  // Charges the scan of V's users: one unit per user, plus the switch cases,
  // call arguments, comparison users and function callers the walks inspect
  // for it. Each walk charges a value's scan once, the first time it scans
  // it, so the total depends on what is reached, not on the order.
  bool spendScan(Value &V);
  // Adds From's offsets to To. Each offset To gains costs one unit of the
  // budget, and a value with too many costs as much as MaxOffsets + 1, so the
  // total spent depends only on the walk's result, not its order.
  bool merge(Offsets &To, const Offsets &From, bool &Grew);
  // The offsets the result of Fn has from its argument ArgNo, when Fn returns
  // that argument plus constants: an empty set if it does not. Calls inside Fn
  // are not followed, so a summary depends on Fn alone. Computed once per load
  // analysis; false if the budget runs out.
  bool summary(Function &Fn, unsigned ArgNo, Offsets &Result);
  // Every offset of From plus every offset of By, dropping sums that overflow;
  // too many if either has too many or there are more than MaxOffsets.
  static Offsets shifted(const Offsets &From, const Offsets &By);
  static Offsets single(int64_t Offset) {
    Offsets Result;
    Result.Known.push_back(Offset);
    return Result;
  }
  // The offsets U, a user of V, has given V's, when U only adds a constant
  // to V, extends, truncates or merges it; nullopt for any other user.
  static std::optional<Offsets> keptOffsets(User *U, Value *V,
                                            const Offsets &Current);

  // The defined, instrumented function a call passes its arguments to.
  Function *instrumentedCallee(User *U) const {
    auto *Call = dyn_cast<CallBase>(U);
    Function *Callee = Call ? Call->getCalledFunction() : nullptr;
    if (!Callee || Callee->isDeclaration() || Callee->isVarArg() ||
        !Instrumented.contains(Callee))
      return nullptr;
    return Callee;
  }

  // Whether a store writes a local that only loads and stores use, through
  // address space casts, and if so its loads and how many stores it has.
  struct SlotScan {
    bool Local = false;
    SmallVector<LoadInst *> Loads;
    unsigned Stores = 0;
  };
  // The scan of the local Store writes, done once per load analysis, each
  // pointer visited counting against the budget; null if the budget runs out.
  const SlotScan *scanSlot(StoreInst &Store);
  bool exitsLoop(ICmpInst &Cmp);

  FunctionAnalysisManager &FAM;
  const FunctionSet &Instrumented;
  function_ref<bool(Value *)> MayBeInputPointer;
  uint64_t MaxPreferred;
  // Per load analysis.
  unsigned Visited = 0;
  DenseMap<StoreInst *, SlotScan> SlotScans;
  DenseMap<std::pair<Function *, unsigned>, Offsets> Summaries;
};

const HintAnalysis::SlotScan *HintAnalysis::scanSlot(StoreInst &Store) {
  auto [It, New] = SlotScans.try_emplace(&Store);
  SlotScan &Scan = It->second;
  if (!New)
    return &Scan;
  auto *Local =
      dyn_cast<AllocaInst>(Store.getPointerOperand()->stripPointerCasts());
  if (!Local)
    return &Scan;
  SmallVector<Value *> Pointers = {Local};
  while (!Pointers.empty()) {
    if (!spend())
      return nullptr;
    Value *Pointer = Pointers.pop_back_val();
    for (User *U : Pointer->users()) {
      if (auto *Load = dyn_cast<LoadInst>(U)) {
        Scan.Loads.push_back(Load);
      } else if (auto *SlotStore = dyn_cast<StoreInst>(U);
                 SlotStore && SlotStore->getPointerOperand() == Pointer &&
                 SlotStore->getValueOperand() != Pointer) {
        ++Scan.Stores;
      } else if (isa<AddrSpaceCastInst>(U)) {
        Pointers.push_back(U);
      } else if (!isa<LifetimeIntrinsic>(U)) {
        Scan.Loads.clear();
        return &Scan;
      }
    }
  }
  Scan.Local = true;
  return &Scan;
}

bool HintAnalysis::merge(Offsets &To, const Offsets &From, bool &Grew) {
  if (To.TooMany)
    return true;
  auto TooMany = [&] {
    unsigned Cost = MaxOffsets + 1 - To.Known.size();
    To.Known.clear();
    To.TooMany = Grew = true;
    return spend(Cost);
  };
  if (From.TooMany)
    return TooMany();
  for (int64_t Offset : From.Known) {
    if (is_contained(To.Known, Offset))
      continue;
    if (To.Known.size() == MaxOffsets)
      return TooMany();
    To.Known.push_back(Offset);
    Grew = true;
    if (!spend())
      return false;
  }
  return true;
}

bool HintAnalysis::spendScan(Value &V) {
  // Uses of W, counted only as far as the budget left, so that counting
  // costs no more than the budget allows.
  auto UsesUpToBudget = [&](Value &W) {
    unsigned Left = InputGenGPUHintBudget >= Visited
                        ? InputGenGPUHintBudget - Visited + 1
                        : 1;
    unsigned Count = 0;
    for (auto It = W.use_begin(); It != W.use_end() && Count < Left; ++It)
      ++Count;
    return Count;
  };
  for (User *U : V.users()) {
    unsigned Cost = 1;
    if (auto *Switch = dyn_cast<SwitchInst>(U))
      Cost += Switch->getNumCases();
    else if (auto *Call = dyn_cast<CallBase>(U))
      Cost += Call->arg_size();
    else if (isa<ICmpInst>(U))
      Cost += UsesUpToBudget(*U);
    else if (auto *Ret = dyn_cast<ReturnInst>(U))
      Cost += UsesUpToBudget(*Ret->getFunction());
    if (!spend(Cost))
      return false;
  }
  return true;
}

bool HintAnalysis::exitsLoop(ICmpInst &Cmp) {
  LoopInfo &LI = FAM.getResult<LoopAnalysis>(*Cmp.getFunction());
  for (User *U : Cmp.users()) {
    auto *Branch = dyn_cast<CondBrInst>(U);
    if (!Branch)
      continue;
    Loop *L = LI.getLoopFor(Branch->getParent());
    if (L && any_of(successors(Branch),
                    [&](BasicBlock *Succ) { return !L->contains(Succ); }))
      return true;
  }
  return false;
}

bool HintAnalysis::walkExact(LoadInst &Load, Uses &Found) {
  unsigned Width = Load.getType()->getIntegerBitWidth();
  // A constant on the path, at the load's width, if it converts back exactly.
  auto AtLoadWidth = [](APInt C,
                        ArrayRef<Extension> Path) -> std::optional<APInt> {
    for (const Extension &E : reverse(Path)) {
      APInt Narrow = C.trunc(E.FromWidth);
      unsigned Wide = C.getBitWidth();
      if ((E.Signed ? Narrow.sext(Wide) : Narrow.zext(Wide)) != C)
        return std::nullopt;
      C = Narrow;
    }
    return C;
  };
  auto Collect = [&](const APInt &C, ArrayRef<Extension> Path) {
    if (std::optional<APInt> AtWidth = AtLoadWidth(C, Path)) {
      assert(AtWidth->getBitWidth() == Width);
      Found.Constants.push_back(*AtWidth);
    }
  };

  // A value reached through different extensions converts constants back
  // differently, so each pair of value and path is visited once.
  SmallVector<SmallVector<Extension, 2>> Paths;
  DenseSet<std::pair<Value *, unsigned>> Seen;
  SmallVector<ExactValue> Worklist;
  auto Push = [&](Value *V, ArrayRef<Extension> Path) {
    auto Known = find_if(
        Paths, [&](ArrayRef<Extension> Other) { return Other == Path; });
    unsigned PathId = Known - Paths.begin();
    if (Known == Paths.end())
      Paths.emplace_back(Path);
    if (!Seen.insert({V, PathId}).second)
      return true;
    Worklist.push_back({V, SmallVector<Extension, 2>(Path)});
    return spend();
  };
  if (!Push(&Load, {}))
    return false;
  while (!Worklist.empty()) {
    ExactValue Current = Worklist.pop_back_val();
    Value *V = Current.V;
    if (!spendScan(*V))
      return false;
    for (User *U : V->users()) {
      if (auto *Cmp = dyn_cast<ICmpInst>(U)) {
        auto *C = dyn_cast<ConstantInt>(
            Cmp->getOperand(Cmp->getOperand(0) == V ? 1 : 0));
        if (!C)
          continue;
        const APInt &Value = C->getValue();
        Collect(Value, Current.Path);
        if (!Cmp->isRelational())
          continue;
        // The neighbours on each side of an order, without wrapping.
        bool Signed = Cmp->isSigned();
        if (Signed ? !Value.isMinSignedValue() : !Value.isMinValue())
          Collect(Value - 1, Current.Path);
        if (Signed ? !Value.isMaxSignedValue() : !Value.isMaxValue())
          Collect(Value + 1, Current.Path);
      } else if (auto *Switch = dyn_cast<SwitchInst>(U)) {
        if (Switch->getCondition() == V)
          for (auto Case : Switch->cases())
            Collect(Case.getCaseValue()->getValue(), Current.Path);
      } else if (isa<SExtInst, ZExtInst>(U)) {
        SmallVector<Extension, 2> Path(Current.Path);
        Path.push_back({V->getType()->getIntegerBitWidth(), isa<SExtInst>(U)});
        if (!Push(U, Path))
          return false;
      } else if (auto *Store = dyn_cast<StoreInst>(U)) {
        // An -O0 spill: one store, before every load of the same type.
        if (Store->getValueOperand() != V)
          continue;
        const SlotScan *Scan = scanSlot(*Store);
        if (!Scan)
          return false;
        if (!Scan->Local || Scan->Stores != 1)
          continue;
        DominatorTree &DT =
            FAM.getResult<DominatorTreeAnalysis>(*Store->getFunction());
        if (!all_of(Scan->Loads, [&](LoadInst *SlotLoad) {
              return SlotLoad->getType() == V->getType() &&
                     DT.dominates(Store, SlotLoad);
            }))
          continue;
        for (LoadInst *SlotLoad : Scan->Loads)
          if (!Push(SlotLoad, Current.Path))
            return false;
      } else if (Function *Callee = instrumentedCallee(U)) {
        auto *Call = cast<CallBase>(U);
        for (unsigned I = 0; I < Call->arg_size(); ++I)
          if (Call->getArgOperand(I) == V && I < Callee->arg_size() &&
              !Push(Callee->getArg(I), Current.Path))
            return false;
      }
    }
  }
  return true;
}

HintAnalysis::Offsets HintAnalysis::shifted(const Offsets &From,
                                            const Offsets &By) {
  Offsets Result;
  // A value that is not the load plus a constant on any path stays so.
  if ((!From.TooMany && From.Known.empty()) ||
      (!By.TooMany && By.Known.empty()))
    return Result;
  if (From.TooMany || By.TooMany) {
    Result.TooMany = true;
    return Result;
  }
  for (int64_t A : From.Known)
    for (int64_t B : By.Known) {
      int64_t Sum;
      if (AddOverflow(A, B, Sum) || is_contained(Result.Known, Sum))
        continue;
      if (Result.Known.size() == MaxOffsets) {
        Result.Known.clear();
        Result.TooMany = true;
        return Result;
      }
      Result.Known.push_back(Sum);
    }
  return Result;
}

std::optional<HintAnalysis::Offsets>
HintAnalysis::keptOffsets(User *U, Value *V, const Offsets &Current) {
  if (auto *Binary = dyn_cast<BinaryOperator>(U)) {
    auto *C = dyn_cast<ConstantInt>(
        Binary->getOperand(Binary->getOperand(0) == V ? 1 : 0));
    if (!C || C->getValue().getSignificantBits() > 64)
      return std::nullopt;
    int64_t Value = C->getSExtValue();
    if (Binary->getOpcode() == Instruction::Add)
      return shifted(Current, single(Value));
    if (Binary->getOpcode() == Instruction::Sub && Binary->getOperand(0) == V &&
        Value != std::numeric_limits<int64_t>::min())
      return shifted(Current, single(-Value));
    return std::nullopt;
  }
  if (isa<SExtInst, ZExtInst, TruncInst, PHINode>(U))
    return Current;
  if (auto *Select = dyn_cast<SelectInst>(U);
      Select && Select->getCondition() != V)
    return Current;
  return std::nullopt;
}

bool HintAnalysis::summary(Function &Fn, unsigned ArgNo, Offsets &Result) {
  auto [It, New] = Summaries.try_emplace({&Fn, ArgNo});
  if (!New) {
    Result = It->second;
    return true;
  }
  Offsets Returned;
  DenseMap<Value *, Offsets> Reached;
  SmallVector<Value *> Worklist;
  auto Push = [&](Value *V, const Offsets &Incoming) {
    auto [At, First] = Reached.try_emplace(V);
    bool Grew = First;
    if ((First && !spend()) || !merge(At->second, Incoming, Grew))
      return false;
    if (Grew)
      Worklist.push_back(V);
    return true;
  };
  if (!Push(Fn.getArg(ArgNo), single(0)))
    return false;
  DenseSet<Value *> Scanned;
  while (!Worklist.empty()) {
    Value *V = Worklist.pop_back_val();
    if (Scanned.insert(V).second && !spendScan(*V))
      return false;
    Offsets Current = Reached.lookup(V);
    for (User *U : V->users()) {
      if (isa<ReturnInst>(U)) {
        bool Grew = false;
        if (!merge(Returned, Current, Grew))
          return false;
      } else if (auto *Store = dyn_cast<StoreInst>(U)) {
        if (Store->getValueOperand() != V)
          continue;
        const SlotScan *Scan = scanSlot(*Store);
        if (!Scan)
          return false;
        if (Scan->Local)
          for (LoadInst *SlotLoad : Scan->Loads)
            if (!Push(SlotLoad, Current))
              return false;
      } else if (std::optional<Offsets> Kept = keptOffsets(U, V, Current)) {
        if (U->getType()->isIntegerTy() && !Push(U, *Kept))
          return false;
      }
    }
  }
  Summaries[{&Fn, ArgNo}] = Returned;
  Result = Returned;
  return true;
}

bool HintAnalysis::walkApproximate(LoadInst &Load, Uses &Found) {
  DenseMap<Value *, Offsets> Reached;
  SmallVector<Value *> Worklist;
  // Reach V, carrying Incoming's offsets, and visit it again whenever what it
  // carries grows.
  auto Push = [&](Value *V, const Offsets &Incoming) {
    if (!(V->getType()->isIntegerTy() || V->getType()->isFloatingPointTy()))
      return true;
    auto [At, First] = Reached.try_emplace(V);
    bool Grew = First;
    if ((First && !spend()) || !merge(At->second, Incoming, Grew))
      return false;
    if (Grew)
      Worklist.push_back(V);
    return true;
  };
  const Offsets None;
  // The indices reached, to read their offsets once the walk is complete.
  SmallVector<Value *> Indices;
  if (!Push(&Load, single(0)))
    return false;
  DenseSet<Value *> Scanned;
  while (!Worklist.empty()) {
    Value *V = Worklist.pop_back_val();
    if (Scanned.insert(V).second && !spendScan(*V))
      return false;
    // A copy: pushing may grow the map.
    Offsets Current = Reached.lookup(V);
    for (User *U : V->users()) {
      if (auto *GEP = dyn_cast<GetElementPtrInst>(U)) {
        // Only an index into memory that may be input wants a small value:
        // the factory never checks a local, a global or another address
        // space, and K says nothing about their sizes.
        Value *Base = GEP->getPointerOperand();
        if (Base != V && MayBeInputPointer(Base)) {
          Found.Index = true;
          Indices.push_back(V);
        }
      } else if (auto *Cmp = dyn_cast<ICmpInst>(U)) {
        Value *Other = Cmp->getOperand(Cmp->getOperand(0) == V ? 1 : 0);
        Found.Count |= !isa<Constant>(Other) && exitsLoop(*Cmp);
      } else if (std::optional<Offsets> Kept = keptOffsets(U, V, Current)) {
        if (!Push(U, *Kept))
          return false;
      } else if (isa<BinaryOperator, UnaryOperator, CastInst>(U)) {
        if (!Push(U, None))
          return false;
      } else if (auto *Store = dyn_cast<StoreInst>(U)) {
        if (Store->getValueOperand() != V)
          continue;
        const SlotScan *Scan = scanSlot(*Store);
        if (!Scan)
          return false;
        if (Scan->Local)
          for (LoadInst *SlotLoad : Scan->Loads)
            if (!Push(SlotLoad, Current))
              return false;
      } else if (auto *Ret = dyn_cast<ReturnInst>(U)) {
        // A helper's result, such as an index computed by a function, is
        // reached; the offsets it carries come from the summary at each call,
        // so that one call's offsets never reach another's result.
        Function *Fn = Ret->getFunction();
        for (User *FnUser : Fn->users())
          if (auto *Call = dyn_cast<CallBase>(FnUser);
              Call && Call->getCalledFunction() == Fn &&
              Instrumented.contains(Call->getFunction()) && !Push(Call, None))
            return false;
      } else if (Function *Callee = instrumentedCallee(U)) {
        auto *Call = cast<CallBase>(U);
        for (unsigned I = 0; I < Call->arg_size(); ++I) {
          if (Call->getArgOperand(I) != V || I >= Callee->arg_size())
            continue;
          Offsets Returned;
          if (!Push(Callee->getArg(I), Current) ||
              !summary(*Callee, I, Returned) ||
              !Push(Call, shifted(Current, Returned)))
            return false;
        }
      }
    }
  }
  // An index that is the load minus C needs the load to be at least C.
  for (Value *Index : Indices) {
    const Offsets &Final = Reached.lookup(Index);
    if (Final.TooMany)
      continue;
    for (int64_t Offset : Final.Known)
      if (Offset < 0 && Offset != std::numeric_limits<int64_t>::min())
        Found.MinIndexed = std::max(Found.MinIndexed, -Offset);
  }
  return true;
}

std::optional<ValueHint> HintAnalysis::hintFor(LoadInst &Load) {
  Type *Ty = Load.getType();
  bool IsInteger = Ty->isIntegerTy(8) || Ty->isIntegerTy(16) ||
                   Ty->isIntegerTy(32) || Ty->isIntegerTy(64);
  if (!IsInteger && !Ty->isFloatTy() && !Ty->isDoubleTy())
    return std::nullopt;

  Visited = 0;
  SlotScans.clear();
  Summaries.clear();
  Uses Found;
  if ((IsInteger && !walkExact(Load, Found)) || !walkApproximate(Load, Found)) {
    ++NumHintBudgetExhausted;
    LLVM_DEBUG(dbgs() << "InputGenGPU: the hint budget ran out for " << Load
                      << " in '" << Load.getFunction()->getName() << "'\n");
    return std::nullopt;
  }

  uint64_t Preferred =
      std::min<uint64_t>(MaxPreferred, std::numeric_limits<int64_t>::max());
  if (!IsInteger) {
    // Only the sign of a floating-point value that becomes a size or an index.
    if (Found.Index || Found.Count)
      return interval(0, std::numeric_limits<int64_t>::max(), /*Bound=*/false,
                      /*Exact=*/false);
    return std::nullopt;
  }

  if (!Found.Constants.empty()) {
    // The runtime generates signed values at the load's width, so compare
    // there; an unsigned constant reads as the signed value of its bits.
    APInt Min = Found.Constants.front(), Max = Min;
    for (const APInt &C : Found.Constants) {
      Min = APIntOps::smin(Min, C);
      Max = APIntOps::smax(Max, C);
    }
    // One constant: let the comparison go either way.
    if (Min == Max) {
      if (Max.isMaxSignedValue())
        Min -= 1;
      else
        Max += 1;
    }
    unsigned Width = Min.getBitWidth();
    APInt Span = Max.sext(Width + 1) - Min.sext(Width + 1);
    if (Span.ule(MaxConstantSpan))
      return interval(Min.getSExtValue(), Max.getSExtValue(), /*Bound=*/false,
                      /*Exact=*/true);
    // Too far apart for one interval, such as switch cases 3, 500 and 9000:
    // the constants themselves, if there are few enough.
    SmallVector<int64_t> Values;
    for (const APInt &C : Found.Constants)
      Values.push_back(C.getSExtValue());
    llvm::sort(Values);
    Values.erase(llvm::unique(Values), Values.end());
    if (Values.size() <= MaxCandidates) {
      ValueHint Hint;
      Hint.Exact = true;
      Hint.Candidates.assign(Values.begin(), Values.end());
      return Hint;
    }
  }
  // A size or an index from its least needed value; at least to K.
  auto From = [&](int64_t Least) {
    Least = std::max(Least, Found.MinIndexed);
    return interval(Least, std::max(Least, int64_t(Preferred)),
                    /*Bound=*/Found.Count, /*Exact=*/false);
  };
  if (Found.Count)
    return From(1);
  if (Found.Index)
    return From(0);
  return std::nullopt;
}

// The value a load from a local reads when the local has one store, which
// dominates the load: the stored value, as at -O0 for a parameter's spill or
// a variable assigned once. Null otherwise.
Value *slotValue(LoadInst &Load, DominatorTree &DT) {
  auto *Local =
      dyn_cast<AllocaInst>(Load.getPointerOperand()->stripPointerCasts());
  if (!Local)
    return nullptr;
  StoreInst *Only = nullptr;
  SmallVector<Value *> Pointers = {Local};
  while (!Pointers.empty()) {
    Value *Pointer = Pointers.pop_back_val();
    for (User *U : Pointer->users()) {
      if (auto *Store = dyn_cast<StoreInst>(U);
          Store && Store->getPointerOperand() == Pointer &&
          Store->getValueOperand() != Pointer) {
        if (Only)
          return nullptr;
        Only = Store;
      } else if (isa<AddrSpaceCastInst>(U)) {
        Pointers.push_back(U);
      } else if (!isa<LoadInst, LifetimeIntrinsic>(U)) {
        return nullptr;
      }
    }
  }
  if (!Only || Only->getValueOperand()->getType() != Load.getType() ||
      !DT.dominates(Only, &Load))
    return nullptr;
  return Only->getValueOperand();
}

// V with -O0 spills, pointer casts and extensions looked through, and the
// constants added on the way: V is the result plus that constant.
std::pair<Value *, int64_t> canonical(Value *V, DominatorTree &DT) {
  int64_t Added = 0;
  // Each step strips one instruction or follows one spill to its stored value.
  // A chain of spills can lead back to an earlier one (a local storing a value
  // loaded from itself), so the steps are bounded.
  for (unsigned Step = 0; Step < 64; ++Step) {
    V = V->stripPointerCasts();
    if (isa<SExtInst, ZExtInst>(V)) {
      V = cast<Instruction>(V)->getOperand(0);
    } else if (auto *Load = dyn_cast<LoadInst>(V)) {
      Value *Stored = slotValue(*Load, DT);
      if (!Stored)
        break;
      V = Stored;
    } else if (auto *Binary = dyn_cast<BinaryOperator>(V)) {
      auto *C = dyn_cast<ConstantInt>(Binary->getOperand(1));
      if (!C || C->getValue().getSignificantBits() > 64)
        break;
      int64_t Value = C->getSExtValue();
      if (Binary->getOpcode() == Instruction::Sub &&
          Value != std::numeric_limits<int64_t>::min())
        Value = -Value;
      else if (Binary->getOpcode() != Instruction::Add)
        break;
      if (AddOverflow(Added, Value, Added))
        break;
      V = Binary->getOperand(0);
    } else {
      break;
    }
  }
  return {V, Added};
}

// Where a load reads, as an element of an array: the array's base and the
// variable part of the index, both canonical, the element size, and the
// element number relative to them.
struct ElementAddress {
  Value *Base = nullptr;
  Value *Index = nullptr;
  uint64_t Size = 0;
  int64_t Element = 0;
};

std::optional<ElementAddress> elementAddress(LoadInst &Load,
                                             DominatorTree &DT) {
  const DataLayout &DL = Load.getDataLayout();
  uint64_t Size = DL.getTypeStoreSize(Load.getType()).getFixedValue();
  int64_t Offset = 0;
  Value *Pointer =
      GetPointerBaseWithConstantOffset(Load.getPointerOperand(), Offset, DL);
  ElementAddress Address;
  Address.Size = Size;
  int64_t Element = 0;
  if (auto *GEP = dyn_cast<GetElementPtrInst>(Pointer);
      GEP && GEP->getNumIndices() == 1 &&
      DL.getTypeAllocSize(GEP->getSourceElementType()).getFixedValue() ==
          Size) {
    auto [Index, Added] = canonical(GEP->getOperand(1), DT);
    Address.Index = Index;
    Element = Added;
    Pointer = GEP->getPointerOperand();
  }
  Address.Base = canonical(Pointer, DT).first;
  if (Offset % int64_t(Size) ||
      AddOverflow(Element, Offset / int64_t(Size), Address.Element))
    return std::nullopt;
  return Address;
}

// Marks pairs of loop-bound loads in one function that read consecutive
// elements of one array at a variable index: A[i] and A[i + 1], as CSR row
// offsets bound a row's loop. Fields at constant offsets, such as adjacent
// scalar arguments, are not arrays and do not pair.
void markAscendingPairs(Function &Fn, HintMap &Hints,
                        FunctionAnalysisManager &FAM) {
  DominatorTree &DT = FAM.getResult<DominatorTreeAnalysis>(Fn);
  SmallVector<std::pair<LoadInst *, ElementAddress>> Bounds;
  for (Instruction &I : instructions(Fn))
    if (auto *Load = dyn_cast<LoadInst>(&I);
        Load && Load->getType()->isIntegerTy())
      if (auto It = Hints.find(Load); It != Hints.end() && It->second.Bound)
        if (std::optional<ElementAddress> Address = elementAddress(*Load, DT);
            Address && Address->Index)
          Bounds.push_back({Load, *Address});
  for (auto &[First, A] : Bounds)
    for (auto &[Second, B] : Bounds)
      if (A.Base == B.Base && A.Index == B.Index && A.Size == B.Size &&
          First->getType() == Second->getType() && B.Element - A.Element == 1) {
        Hints[First].Ascending = true;
        Hints[Second].Ascending = true;
      }
}

} // namespace

HintMap
llvm::inputgengpu::computeHints(Module &M, ModuleAnalysisManager &MAM,
                                const FunctionSet &Instrumented,
                                function_ref<bool(LoadInst &)> MayReadInput,
                                function_ref<bool(Value *)> MayBeInputPointer) {
  HintMap Hints;
  if (!InputGenGPUHints)
    return Hints;
  FunctionAnalysisManager &FAM =
      MAM.getResult<FunctionAnalysisManagerModuleProxy>(M).getManager();
  HintAnalysis Analysis(FAM, Instrumented, MayBeInputPointer,
                        InputGenGPUHintMax);
  for (Function *Fn : Instrumented)
    for (Instruction &I : instructions(Fn))
      if (auto *Load = dyn_cast<LoadInst>(&I); Load && MayReadInput(*Load))
        if (std::optional<ValueHint> Hint = Analysis.hintFor(*Load))
          Hints[Load] = *Hint;
  for (Function *Fn : Instrumented)
    markAscendingPairs(*Fn, Hints, FAM);
  // The instrumentation changes every function analyzed.
  for (Function *Fn : Instrumented)
    FAM.invalidate(*Fn, PreservedAnalyses::none());
  return Hints;
}