//===-- InputGenGPU.cpp - InputGen GPU instrumentation pass ---------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/Transforms/IPO/InputGenGPU.h"
#include "llvm/Transforms/IPO/Instrumentor.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/AttributeMask.h"
#include "llvm/IR/CallingConv.h"
#include "llvm/IR/DiagnosticInfo.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/TargetParser/Triple.h"

#include <limits>
#include <type_traits>

using namespace llvm;
using namespace llvm::instrumentor;

static cl::opt<std::string> InputGenGPUEntryFunction(
    "inputgen-gpu-entry-function",
    cl::desc("Device function wrapped by the InputGen GPU entry kernel"),
    cl::init(""));

static cl::opt<std::string>
    InputGenGPURuntimeBitcode("inputgen-gpu-runtime-bitcode",
                              cl::desc("InputGen GPU runtime bitcode file"));

namespace {

using FunctionSet = SmallSetVector<Function *, 8>;

constexpr StringLiteral InputGenGPUEntryPointName = "__ig_entry";

bool warn(LLVMContext &Ctx, const Twine &Message) {
  Ctx.diagnose(DiagnosticInfoInstrumentation(Message, DS_Warning));
  return false;
}

// The scalar types whose generated value the runtime can fabricate.
bool isSupportedScalarType(Type *Ty, const DataLayout &DL) {
  if (!(Ty->isIntegerTy() || Ty->isFloatTy() || Ty->isDoubleTy()))
    return false;
  uint64_t Size = DL.getTypeStoreSize(Ty).getFixedValue();
  return Size == 1 || Size == 2 || Size == 4 || Size == 8;
}

// The kind of an accessed value or a result, rather than llvm::Type::TypeID,
// which is an LLVM implementation detail. These literals must equal
// INPUTGEN_GPU_VALUE_* in compiler-rt's
// lib/inputgen_gpu/inputgen_gpu_runtime_internal.h. LLVM cannot include it, so
// nothing enforces that; a divergence shows up as a device
// INPUTGEN_GPU_FACTORY_ERROR_TYPE or a wrongly printed result in the end-to-end
// tests.
uint32_t valueKind(Type *Ty) {
  return Ty->isIntegerTy() ? 1 : Ty->isFloatTy() ? 2 : Ty->isDoubleTy() ? 3 : 4;
}

Value *getValueKind(Value &V, Type &Ty, InstrumentationConfig &,
                    InstrumentorIRBuilderTy &) {
  return ConstantInt::get(cast<IntegerType>(&Ty),
                          valueKind(getLoadStoreType(&V)));
}

// Whether the callbacks handle a load or store of this type: a pointer load, or
// a scalar whose value the runtime can fabricate. Atomic and volatile accesses
// are handled like the others: an object belongs to one GPU thread, so there is
// nothing to synchronize with, and the access itself keeps its ordering.
bool hasCallbackType(Instruction &I) {
  Type *ValueTy = getLoadStoreType(&I);
  return (isa<LoadInst>(I) && ValueTy->isPointerTy()) ||
         isSupportedScalarType(ValueTy, I.getDataLayout());
}

// Whether a load or store gets a callback. The callbacks then decide whether
// its pointer belongs to an InputGen object.
bool isInstrumentedAccess(Instruction &I, const FunctionSet &Instrumented) {
  return hasCallbackType(I) && getLoadStoreAddressSpace(&I) == 0 &&
         Instrumented.contains(I.getFunction());
}

// Whether a pointer may point into the factory: anything but a local or a
// global may be input.
bool mayBeFactoryMemory(Value *Pointer) {
  return !isa<AllocaInst, GlobalVariable>(getUnderlyingObject(Pointer));
}

// The AS0 pointer of an access no callback covers, so the pass must reject it
// if it may reach the factory: atomicrmw and cmpxchg, which the Instrumentor
// does not instrument, and loads and stores of other types. Null for anything
// else.
Value *uncoveredAccessPointer(Instruction &I) {
  Value *Pointer = nullptr;
  if (auto *RMW = dyn_cast<AtomicRMWInst>(&I))
    Pointer = RMW->getPointerOperand();
  else if (auto *CmpXchg = dyn_cast<AtomicCmpXchgInst>(&I))
    Pointer = CmpXchg->getPointerOperand();
  else if (isa<LoadInst, StoreInst>(I) && !hasCallbackType(I))
    Pointer = getLoadStorePointerOperand(&I);
  if (!Pointer || Pointer->getType()->getPointerAddressSpace() != 0)
    return nullptr;
  return Pointer;
}

// Instrument the selected function and every direct, defined callee it can
// reach, since real pointers pass across those calls unchanged.
bool collectInstrumentedFunctions(Function *EntryFn,
                                  InstrumentorIRBuilderTy &IIRB,
                                  FunctionSet &Instrumented) {
  Instrumented.insert(EntryFn);
  // The set grows during this walk, so index it rather than iterate.
  for (size_t Index = 0; Index < Instrumented.size(); ++Index) {
    Function *Fn = Instrumented[Index];
    // The Instrumentor leaves these functions alone, so none of their accesses
    // would get a callback.
    if (Fn->hasFnAttribute(Attribute::DisableSanitizerInstrumentation) ||
        Fn->getName().starts_with("__ig_"))
      return warn(IIRB.Ctx, "InputGen GPU cannot instrument '" + Fn->getName() +
                                "', reached from '" + EntryFn->getName() + "'");
    for (Instruction &I : instructions(Fn)) {
      if (auto *Store = dyn_cast<StoreInst>(&I)) {
        if (Store->getValueOperand()->getType()->isPointerTy() &&
            mayBeFactoryMemory(Store->getPointerOperand()))
          return warn(IIRB.Ctx,
                      "InputGen GPU does not yet support pointer stores in '" +
                          EntryFn->getName() +
                          "'; logical relation updates must be implemented "
                          "first");
      }
      if (Value *Pointer = uncoveredAccessPointer(I);
          Pointer && mayBeFactoryMemory(Pointer))
        return warn(IIRB.Ctx, Twine("InputGen GPU does not support this ") +
                                  I.getOpcodeName() +
                                  " of memory that may be input in '" +
                                  EntryFn->getName() + "'");
      // A lifetime marker only describes a local, which is never input.
      auto *Call = dyn_cast<CallBase>(&I);
      if (!Call || isa<LifetimeIntrinsic>(Call))
        continue;
      Function *Callee = Call->getCalledFunction();
      if (Callee && !Callee->isDeclaration()) {
        Instrumented.insert(Callee);
      } else if (any_of(Call->args(), [](Value *Arg) {
                   return Arg->getType()->isPointerTy();
                 })) {
        return warn(IIRB.Ctx,
                    "InputGen GPU does not support passing pointer arguments "
                    "to indirect or external calls in '" +
                        EntryFn->getName() + "'");
      }
    }
  }
  return true;
}

// Discard the attributes instrumentation invalidates: the function gains
// runtime calls touching memory no argument reaches, and it writes through
// pointers it only read. An optimizer believing them, on the function or on a
// call to it, could delete the accesses being observed.
void dropInvalidatedAttributes(Function &Fn) {
  AttributeMask InvalidatedPointerAttrs;
  for (Attribute::AttrKind Kind :
       {Attribute::ReadOnly, Attribute::WriteOnly, Attribute::ReadNone,
        Attribute::NoAlias, Attribute::Captures})
    InvalidatedPointerAttrs.addAttribute(Kind);
  auto DropFrom = [&](auto &FunctionOrCall) {
    FunctionOrCall.removeFnAttr(Attribute::Memory);
    FunctionOrCall.removeFnAttr(Attribute::NoSync);
    for (Argument &Arg : Fn.args())
      if (Arg.getType()->isPointerTy())
        FunctionOrCall.removeParamAttrs(Arg.getArgNo(),
                                        InvalidatedPointerAttrs);
  };
  DropFrom(Fn);
  for (User *U : Fn.users())
    if (auto *Call = dyn_cast<CallBase>(U);
        Call && Call->getCalledFunction() == &Fn)
      DropFrom(*Call);

  // AMDGPUAttributor believes an existing "amdgpu-no-*" attribute instead of
  // re-deriving it, but the runtime reads hardware IDs to locate this thread's
  // slice. A stale attribute gives it a garbage thread index.
  SmallVector<StringRef> StaleTargetAttrs;
  for (const Attribute &A : Fn.getAttributes().getFnAttrs())
    if (A.isStringAttribute() && A.getKindAsString().starts_with("amdgpu-no-"))
      StaleTargetAttrs.push_back(A.getKindAsString());
  for (StringRef Kind : StaleTargetAttrs)
    Fn.removeFnAttr(Kind);
}

// Build the kernel that gives every GPU thread a factory slice, loads the
// arguments from its object zero, and calls the user function.
bool createInputGenGPUEntryKernel(Module &M, InstrumentorIRBuilderTy &IIRB,
                                  StringRef EntryFunctionName,
                                  FunctionSet &Instrumented) {
  Function *EntryFn = M.getFunction(EntryFunctionName);
  if (!EntryFn || EntryFn->isDeclaration())
    return warn(IIRB.Ctx, "inputgen entry function '" + EntryFunctionName +
                              "' was not found or is only a declaration");

  if (!collectInstrumentedFunctions(EntryFn, IIRB, Instrumented))
    return false;

  const Triple &T = M.getTargetTriple();
  CallingConv::ID KernelCallingConv;
  if (T.isAMDGPU()) {
    KernelCallingConv = CallingConv::AMDGPU_KERNEL;
  } else if (T.isNVPTX()) {
    KernelCallingConv = CallingConv::PTX_Kernel;
  } else {
    return warn(IIRB.Ctx,
                "InputGen GPU objects require AMDGPU or NVPTX, not target '" +
                    T.str() + "'");
  }

  if (M.getNamedValue(InputGenGPUEntryPointName))
    return warn(IIRB.Ctx, "inputgen entry point '" + InputGenGPUEntryPointName +
                              "' already exists");

  // Pointer target objects are created lazily, by the first load of the pointer
  // field that refers to them.
  const DataLayout &DL = M.getDataLayout();
  SmallVector<uint64_t> ArgumentOffsets;
  uint64_t ArgumentBytes = 0;
  for (Argument &Arg : EntryFn->args()) {
    Type *Ty = Arg.getType();
    if (Ty->isPointerTy() && Ty->getPointerAddressSpace() != 0)
      return warn(
          IIRB.Ctx,
          "InputGen GPU objects require generic pointer arguments in '" +
              EntryFunctionName + "'");
    if (!Ty->isPointerTy() && !isSupportedScalarType(Ty, DL))
      return warn(IIRB.Ctx,
                  "InputGen GPU objects do not support argument type in '" +
                      EntryFunctionName + "'");

    ArgumentBytes = alignTo(ArgumentBytes, DL.getABITypeAlign(Ty).value());
    ArgumentOffsets.push_back(ArgumentBytes);
    ArgumentBytes += DL.getTypeStoreSize(Ty).getFixedValue();
  }
  ArgumentBytes = alignTo(ArgumentBytes, uint64_t(8));

  Type *RetTy = EntryFn->getReturnType();
  if (!RetTy->isVoidTy() && !isSupportedScalarType(RetTy, DL))
    return warn(IIRB.Ctx,
                "InputGen GPU objects do not support the return type of '" +
                    EntryFunctionName + "'");

  // Everything above can reject the program, and so leaves the module alone.
  // The launcher passes the factory, the kernel's only argument.
  Function *EntryPoint = Function::Create(
      FunctionType::get(IIRB.VoidTy, {IIRB.PtrTy}, false),
      GlobalValue::ExternalLinkage, InputGenGPUEntryPointName, M);
  EntryPoint->setCallingConv(KernelCallingConv);
  EntryPoint->addFnAttr("instrument");

  Argument *Context = &*EntryPoint->arg_begin();
  Context->setName("context");

  // Use a plain IRBuilder: InstrumentorIRBuilder's bookkeeping skips
  // pass-created instructions, while the scalar argument loads need hooks.
  BasicBlock *EntryBB = BasicBlock::Create(IIRB.Ctx, "entry", EntryPoint);
  IRBuilder<> IRB(EntryBB);

  FunctionCallee PrepareThread = M.getOrInsertFunction(
      "__ig_prepare_thread", IIRB.PtrTy, IIRB.PtrTy, IIRB.Int64Ty);
  Value *ArgumentData =
      IRB.CreateCall(PrepareThread,
                     {Context, ConstantInt::get(IIRB.Int64Ty, ArgumentBytes)},
                     "inputgen.arguments");

  // A failed slice initialization has no argument object, so return before any
  // load dereferences null. The runtime keeps its error for the launcher.
  BasicBlock *AbortBB =
      BasicBlock::Create(IIRB.Ctx, "inputgen.abort", EntryPoint);
  BasicBlock *ContinueBB =
      BasicBlock::Create(IIRB.Ctx, "inputgen.continue", EntryPoint);
  IRB.CreateCondBr(IRB.CreateIsNull(ArgumentData), AbortBB, ContinueBB);
  IRB.SetInsertPoint(AbortBB);
  IRB.CreateRetVoid();
  IRB.SetInsertPoint(ContinueBB);

  // Ordinary loads, so that they are instrumented like any other.
  SmallVector<Value *> CallArguments;
  for (auto [Arg, Offset] : zip(EntryFn->args(), ArgumentOffsets)) {
    Value *Address = IRB.CreateInBoundsGEP(
        IIRB.Int8Ty, ArgumentData, ConstantInt::get(IIRB.Int64Ty, Offset));
    CallArguments.push_back(
        IRB.CreateLoad(Arg.getType(), Address, Arg.getName()));
  }

  CallInst *Call =
      IRB.CreateCall(EntryFn->getFunctionType(), EntryFn, CallArguments);
  if (!RetTy->isVoidTy()) {
    // Store 64 bits the launcher prints from the kind alone. IR integers have
    // no sign: extend as the return attribute says, and a bool to 0 or 1, else
    // as signed. A floating-point value keeps its bits.
    Value *Bits;
    if (RetTy->isFloatingPointTy())
      Bits = IRB.CreateZExt(
          IRB.CreateBitCast(Call,
                            IRB.getIntNTy(RetTy->getPrimitiveSizeInBits())),
          IIRB.Int64Ty);
    else if (RetTy->isIntegerTy(1) || EntryFn->hasRetAttribute(Attribute::ZExt))
      Bits = IRB.CreateZExtOrTrunc(Call, IIRB.Int64Ty);
    else
      Bits = IRB.CreateSExtOrTrunc(Call, IIRB.Int64Ty);
    FunctionCallee StoreResult = M.getOrInsertFunction(
        "__ig_store_result", IIRB.VoidTy, IIRB.Int64Ty, IIRB.Int32Ty);
    IRB.CreateCall(StoreResult,
                   {Bits, ConstantInt::get(IIRB.Int32Ty, valueKind(RetTy))});
  }
  IRB.CreateRetVoid();

  Instrumented.insert(EntryPoint);
  return true;
}

// The values a load's uses are expected to want, as a signed interval at the
// load's width. The default, all of int64_t, is no preference.
struct ValueHint {
  int64_t Min = std::numeric_limits<int64_t>::min();
  int64_t Max = std::numeric_limits<int64_t>::max();
};

using HintMap = DenseMap<const LoadInst *, ValueHint>;

class InputGenGPUConfig final : public InstrumentationConfig {
public:
  InputGenGPUConfig(FunctionSet &Instrumented, const HintMap &Hints)
      : Instrumented(Instrumented), Hints(Hints) {}

private:
  void populate(InstrumentorIRBuilderTy &IIRB) override {
    RuntimePrefix->setString("__ig_");
    HostEnabled->setBool(false);
    GPUEnabled->setBool(true);
    RuntimeBitcodes->setStringList(StringRef(InputGenGPURuntimeBitcode));
    InlineRuntimeEagerly->setBool(false);

    addMemoryCallback<LoadIO>(IIRB);
    addMemoryCallback<StoreIO>(IIRB);
  }

  ValueHint hintFor(Value &V) const {
    return Hints.lookup(dyn_cast<LoadInst>(&V));
  }

  // The arguments are __ig_pre_load's and __ig_pre_store's parameters, in
  // order.
  template <typename IO> void addMemoryCallback(InstrumentorIRBuilderTy &IIRB) {
    auto *Callback = InstrumentationConfig::allocate<IO>(
        InstrumentationLocation::INSTRUCTION_PRE);
    Callback->CB = [this](Value &V) {
      return isInstrumentedAccess(cast<Instruction>(V), Instrumented);
    };
    Callback->IRTArgs = {
        IRTArg(IIRB.PtrTy, "pointer", "The accessed pointer.",
               IRTArg::REPLACABLE, IO::getPointer, IO::setPointer),
        IRTArg(IIRB.Int32Ty, "pointer_as", "The pointer's address space.",
               IRTArg::NONE, IO::getPointerAS),
        IRTArg(IIRB.Int64Ty, "value_size", "The size of the accessed value.",
               IRTArg::NONE, IO::getValueSize),
        IRTArg(IIRB.Int64Ty, "alignment", "The known access alignment.",
               IRTArg::NONE, IO::getAlignment),
        IRTArg(IIRB.Int32Ty, "value_kind", "The kind of the accessed value.",
               IRTArg::NONE, getValueKind)};
    if constexpr (std::is_same_v<IO, LoadIO>) {
      auto HintBound = [this](bool Max) {
        return [this, Max](Value &V, Type &Ty, InstrumentationConfig &,
                           InstrumentorIRBuilderTy &) -> Value * {
          ValueHint Hint = hintFor(V);
          return ConstantInt::getSigned(cast<IntegerType>(&Ty),
                                        Max ? Hint.Max : Hint.Min);
        };
      };
      Callback->IRTArgs.push_back(IRTArg(IIRB.Int64Ty, "hint_min",
                                         "The least preferred value.",
                                         IRTArg::NONE, HintBound(false)));
      Callback->IRTArgs.push_back(IRTArg(IIRB.Int64Ty, "hint_max",
                                         "The greatest preferred value.",
                                         IRTArg::NONE, HintBound(true)));
    }
    addChoice(*Callback, IIRB.Ctx);
  }

  FunctionSet &Instrumented;
  const HintMap &Hints;
};

// An error can be pending before an instrumented access, whose callback may
// have reported it, and after a direct call to an instrumented function. Stop
// there, so that the access does not run and a helper's error reaches the
// kernel.
void addInputGenGPUErrorPropagation(Module &M, FunctionSet &Instrumented) {
  FunctionCallee ErrorPending = M.getOrInsertFunction(
      "__ig_error_pending", Type::getInt32Ty(M.getContext()));

  for (Function *Fn : Instrumented) {
    SmallVector<Instruction *> Guarded;
    for (Instruction &I : instructions(Fn)) {
      if (isa<LoadInst, StoreInst>(I)) {
        if (isInstrumentedAccess(I, Instrumented))
          Guarded.push_back(&I);
      } else if (auto *Call = dyn_cast<CallInst>(&I)) {
        Function *Callee = Call->getCalledFunction();
        if (Callee && Instrumented.contains(Callee))
          Guarded.push_back(Call->getNextNode());
      }
    }
    if (Guarded.empty())
      continue;

    BasicBlock *ErrorBB =
        BasicBlock::Create(M.getContext(), "inputgen.error", Fn);
    IRBuilder<> ErrorBuilder(ErrorBB);
    if (Fn->getReturnType()->isVoidTy())
      ErrorBuilder.CreateRetVoid();
    else
      ErrorBuilder.CreateRet(Constant::getNullValue(Fn->getReturnType()));

    for (Instruction *I : reverse(Guarded)) {
      BasicBlock *BB = I->getParent();
      BasicBlock *ContinueBB = BB->splitBasicBlock(I, "inputgen.no-error");
      BB->getTerminator()->eraseFromParent();
      IRBuilder<> GuardBuilder(BB);
      Value *HasError = GuardBuilder.CreateICmpNE(
          GuardBuilder.CreateCall(ErrorPending), GuardBuilder.getInt32(0));
      GuardBuilder.CreateCondBr(HasError, ErrorBB, ContinueBB);
    }
  }
}

} // namespace

PreservedAnalyses InputGenGPUPass::run(Module &M, ModuleAnalysisManager &MAM) {
  if (InputGenGPUEntryFunction.empty())
    return PreservedAnalyses::all();

  InstrumentorIRBuilderTy IIRB(M);
  FunctionSet Instrumented;
  if (!createInputGenGPUEntryKernel(M, IIRB, InputGenGPUEntryFunction,
                                    Instrumented))
    return PreservedAnalyses::all();

  // Do this before the Instrumentor runs so no consumer, in this pipeline or a
  // later one, ever sees a function whose attributes contradict its body.
  for (Function *Fn : Instrumented)
    dropInvalidatedAttributes(*Fn);

  HintMap Hints;
  InputGenGPUConfig IConf(Instrumented, Hints);
  (void)InstrumentorPass(/*FS=*/nullptr, &IConf, &IIRB).run(M, MAM);
  addInputGenGPUErrorPropagation(M, Instrumented);
  // Wrapper creation itself mutates the module even when no callback is
  // inserted, so the Instrumentor's change result alone is insufficient.
  return PreservedAnalyses::none();
}
