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
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/AttributeMask.h"
#include "llvm/IR/CallingConv.h"
#include "llvm/IR/DiagnosticInfo.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/IntrinsicsAMDGPU.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/TargetParser/Triple.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"

#include <limits>
#include <optional>
#include <type_traits>

using namespace llvm;
using namespace llvm::instrumentor;

#define DEBUG_TYPE "inputgen-gpu"

STATISTIC(NumHintBudgetExhausted,
          "Loads whose hint analysis ran out of budget and got no hint");

static cl::opt<std::string> InputGenGPUEntryFunction(
    "inputgen-gpu-entry-function",
    cl::desc("Device function wrapped by the InputGen GPU entry kernel"),
    cl::init(""));

static cl::opt<std::string>
    InputGenGPURuntimeBitcode("inputgen-gpu-runtime-bitcode",
                              cl::desc("InputGen GPU runtime bitcode file"));

static cl::opt<bool> InputGenGPUHints(
    "inputgen-gpu-hints", cl::Hidden, cl::init(true),
    cl::desc("Prefer generated values by how the program uses them"));

static cl::opt<unsigned> InputGenGPUHintMax(
    "inputgen-gpu-hint-max", cl::Hidden, cl::init(8),
    cl::desc("Largest preferred value of a size or an index"));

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
// A pointer of the global address space has its own kind, 5, so that the
// runtime writes a new pointer in the form such a pointer holds.
uint32_t valueKind(Type *Ty) {
  if (Ty->isPointerTy())
    return Ty->getPointerAddressSpace() == 1 ? 5 : 4;
  return Ty->isIntegerTy() ? 1 : Ty->isFloatTy() ? 2 : 3;
}

constexpr uint32_t IntegerKind = 1;
constexpr uint32_t PointerKind = 4;

// The access type of a TBAA access tag {base, access, offset} in clang's scalar
// format, whose type nodes are {name, parent, ...}; null for anything else,
// such as the struct-path format whose type nodes start with their parent.
const MDNode *tbaaAccessType(const MDNode *Tag) {
  if (!Tag || Tag->getNumOperands() < 3)
    return nullptr;
  auto *Type = dyn_cast_or_null<MDNode>(Tag->getOperand(1));
  if (!Type || Type->getNumOperands() < 2 ||
      !isa_and_present<MDString>(Type->getOperand(0)))
    return nullptr;
  return Type;
}

StringRef tbaaName(const MDNode *Type) {
  return cast<MDString>(Type->getOperand(0))->getString();
}

// Whether a TBAA type is a pointer: clang makes every pointer type descend from
// "any pointer". This is clang's convention, not LLVM's; another front end's
// pointers are not recognized.
bool isTBAAPointer(const MDNode *Type) {
  // Type graphs are acyclic and shallow; the bound only guards malformed ones.
  for (unsigned Depth = 0; Type && Depth < 16; ++Depth) {
    if (Type->getNumOperands() < 2 ||
        !isa_and_present<MDString>(Type->getOperand(0)))
      return false;
    if (tbaaName(Type) == "any pointer")
      return true;
    Type = dyn_cast_or_null<MDNode>(Type->getOperand(1));
  }
  return false;
}

bool hasTBAAPointer(const Instruction &I) {
  return isTBAAPointer(tbaaAccessType(I.getMetadata(LLVMContext::MD_tbaa)));
}

// A load's kind. A 64-bit integer load copies a pointer, as InstCombine makes
// of a small struct copy, when it is tagged as a pointer. Optimizations that
// merge loads drop the merged load's tag, so a load with no tag also copies a
// pointer when its value is stored under a pointer tag. A load tagged as
// another type keeps its kind, whatever its users do. Such a load reads the
// field as a pointer: an unseen field then gets its object, never generated
// bits.
uint32_t loadKind(LoadInst &Load) {
  Type *Ty = Load.getType();
  if (!Ty->isIntegerTy(64))
    return valueKind(Ty);
  if (Load.getMetadata(LLVMContext::MD_tbaa))
    return hasTBAAPointer(Load) ? PointerKind : valueKind(Ty);
  if (any_of(Load.users(), [&](User *U) {
        auto *Store = dyn_cast<StoreInst>(U);
        return Store && Store->getValueOperand() == &Load &&
               hasTBAAPointer(*Store);
      }))
    return PointerKind;
  return valueKind(Ty);
}

// Added to an integer load's kind when the load reads one of a pair of
// consecutive array elements bounding sizes, such as A[i] and A[i + 1]: the
// runtime generates such an array ascending. It must equal
// INPUTGEN_GPU_VALUE_ASCENDING in inputgen_gpu_runtime_internal.h.
constexpr uint32_t AscendingKind = 0x100;

Value *getValueKind(Value &V, Type &Ty, InstrumentationConfig &,
                    InstrumentorIRBuilderTy &) {
  return ConstantInt::get(cast<IntegerType>(&Ty),
                          valueKind(getLoadStoreType(&V)));
}

// The type a load, store, atomicrmw or cmpxchg accesses.
Type *accessedType(Instruction &I) {
  if (auto *RMW = dyn_cast<AtomicRMWInst>(&I))
    return RMW->getValOperand()->getType();
  if (auto *CmpXchg = dyn_cast<AtomicCmpXchgInst>(&I))
    return CmpXchg->getNewValOperand()->getType();
  return getLoadStoreType(&I);
}

// Whether the callbacks handle an access of this type: a pointer, or a scalar
// whose value the runtime can fabricate. Atomic and volatile accesses are
// handled like the others: an object belongs to one GPU thread, so there is
// nothing to synchronize with, and the access itself keeps its ordering.
bool hasCallbackType(Instruction &I) {
  Type *ValueTy = accessedType(I);
  return ValueTy->isPointerTy() ||
         isSupportedScalarType(ValueTy, I.getDataLayout());
}

// What an address space means for InputGen. Objects live in the factory, which
// is global memory, reached through generic (AS0) and global (AS1) pointers.
// Shared and private memory (AS3, AS5) are the kernel's own, so never input.
// InputGen does not support any other address space for memory that may be
// input, constant memory (AS4) included: on AMDGPU, the compiler may assume
// that nothing writes it during the launch, and the callbacks do.
enum class AddressSpaceUse { MayBeInput, Never, Unsupported };

AddressSpaceUse addressSpaceUse(unsigned AS) {
  switch (AS) {
  case 0:
  case 1:
    return AddressSpaceUse::MayBeInput;
  case 3:
  case 5:
    return AddressSpaceUse::Never;
  default:
    return AddressSpaceUse::Unsupported;
  }
}

// Whether an underlying object can never be in the factory: a local, a global,
// or memory the AMDGPU target provides with the launch, such as what HIP reads
// blockDim and gridDim from.
bool isNeverFactoryObject(const Value *Object) {
  if (isa<AllocaInst, GlobalVariable>(Object))
    return true;
  auto *Intrinsic = dyn_cast<IntrinsicInst>(Object);
  if (!Intrinsic)
    return false;
  switch (Intrinsic->getIntrinsicID()) {
  case Intrinsic::amdgcn_implicitarg_ptr:
  case Intrinsic::amdgcn_dispatch_ptr:
  case Intrinsic::amdgcn_kernarg_segment_ptr:
  case Intrinsic::amdgcn_queue_ptr:
  case Intrinsic::amdgcn_implicit_buffer_ptr:
    return true;
  default:
    return false;
  }
}

// Whether a pointer may point into the factory: unless every object it may come
// from, through PHIs and selects, never is. A search that gives up keeps the
// value itself as an object, so it stays possibly input.
bool mayBeFactoryMemory(const Value *Pointer) {
  SmallVector<const Value *> Objects;
  getUnderlyingObjects(Pointer, Objects);
  return !all_of(Objects, isNeverFactoryObject);
}

// Whether an access through a pointer gets a callback. A generic access always
// does, and the runtime tells factory memory from the rest by its address; a
// global one only when it may reach the factory, so global variables keep
// their own accesses.
bool isCheckedPointer(Value *Pointer) {
  unsigned AS = Pointer->getType()->getPointerAddressSpace();
  return addressSpaceUse(AS) == AddressSpaceUse::MayBeInput &&
         (AS == 0 || mayBeFactoryMemory(Pointer));
}

// Whether a load or store gets a callback.
bool isInstrumentedAccess(Instruction &I, const FunctionSet &Instrumented) {
  return hasCallbackType(I) &&
         isCheckedPointer(getLoadStorePointerOperand(&I)) &&
         Instrumented.contains(I.getFunction());
}

// Whether a memset gets the __ig_pre_memset callback, like loads and stores.
bool isInstrumentedMemset(Instruction &I, const FunctionSet &Instrumented) {
  auto *Memset = dyn_cast<MemSetInst>(&I);
  return Memset && isCheckedPointer(Memset->getRawDest()) &&
         Instrumented.contains(I.getFunction());
}

// One field of a typed copy: its offset in the copy, the type it is copied
// as, and its TBAA access tag.
struct CopyField {
  uint64_t Offset;
  Type *Ty;
  MDNode *Tag;
};

// The IR type a field of a typed copy is copied as, given its TBAA type and
// size; null when either does not establish a supported scalar. Names are
// clang's: every char type is "omnipotent char", which is also how clang
// describes a union or an array as a whole, so only a single byte of it is a
// scalar.
Type *copyFieldType(const MDNode *TBAAType, uint64_t Size, LLVMContext &Ctx,
                    const DataLayout &DL) {
  if (isTBAAPointer(TBAAType))
    return Size == DL.getPointerSize(0) ? PointerType::get(Ctx, 0) : nullptr;
  StringRef Name = tbaaName(TBAAType);
  uint64_t Expected = StringSwitch<uint64_t>(Name)
                          .Cases({"omnipotent char", "_Bool", "bool"}, 1)
                          .Case("short", 2)
                          .Cases({"int", "float"}, 4)
                          .Cases({"long", "long long", "double"}, 8)
                          .Default(0);
  if (!Expected || Size != Expected)
    return nullptr;
  if (Name == "float")
    return Type::getFloatTy(Ctx);
  if (Name == "double")
    return Type::getDoubleTy(Ctx);
  return Type::getIntNTy(Ctx, 8 * Size);
}

// The fields of a memcpy the pass can copy field by field, from the
// !tbaa.struct clang puts on aggregate copies; by LangRef, bytes no field
// covers are padding. Empty for a copy of length 0, and nothing for a copy
// that is volatile, has a length that is not a constant of at most 64 bits, has
// no !tbaa.struct or one with no field, or has a field that is unsupported, not
// wholly inside the copy, or overlapping the one before. The verifier checks
// none of the latter.
std::optional<SmallVector<CopyField>> describeTypedCopy(MemTransferInst &Copy) {
  auto *LengthValue = dyn_cast<ConstantInt>(Copy.getLength());
  if (Copy.isVolatile() || !LengthValue || LengthValue->getBitWidth() > 64)
    return std::nullopt;
  uint64_t Length = LengthValue->getZExtValue();
  SmallVector<CopyField> Fields;
  if (Length == 0)
    return Fields;
  MDNode *Struct = Copy.getMetadata(LLVMContext::MD_tbaa_struct);
  if (!Struct || Struct->getNumOperands() % 3 != 0)
    return std::nullopt;
  uint64_t End = 0;
  for (unsigned I = 0; I < Struct->getNumOperands(); I += 3) {
    auto *Offset =
        mdconst::dyn_extract_or_null<ConstantInt>(Struct->getOperand(I));
    auto *Size =
        mdconst::dyn_extract_or_null<ConstantInt>(Struct->getOperand(I + 1));
    auto *Tag = dyn_cast_or_null<MDNode>(Struct->getOperand(I + 2));
    if (!Offset || !Size || Offset->getBitWidth() > 64 ||
        Size->getBitWidth() > 64)
      return std::nullopt;
    uint64_t FieldOffset = Offset->getZExtValue();
    uint64_t FieldSize = Size->getZExtValue();
    if (FieldOffset < End || FieldOffset > Length ||
        FieldSize > Length - FieldOffset)
      return std::nullopt;
    const MDNode *TBAAType = tbaaAccessType(Tag);
    Type *Ty = TBAAType ? copyFieldType(TBAAType, FieldSize, Copy.getContext(),
                                        Copy.getDataLayout())
                        : nullptr;
    if (!Ty)
      return std::nullopt;
    Fields.push_back({FieldOffset, Ty, Tag});
    End = FieldOffset + FieldSize;
  }
  // A nonzero copy with no field would be left in place unchecked.
  if (Fields.empty())
    return std::nullopt;
  return Fields;
}

// Whether a pointer may reach the factory: a generic or global pointer that
// does not come only from locals and globals. Other address spaces are used
// directly or rejected.
bool mayBeInputPointer(Value *Pointer) {
  return addressSpaceUse(Pointer->getType()->getPointerAddressSpace()) ==
             AddressSpaceUse::MayBeInput &&
         mayBeFactoryMemory(Pointer);
}

// The pointer of a memory access instruction, or null.
Value *accessPointer(Instruction &I) {
  if (auto *RMW = dyn_cast<AtomicRMWInst>(&I))
    return RMW->getPointerOperand();
  if (auto *CmpXchg = dyn_cast<AtomicCmpXchgInst>(&I))
    return CmpXchg->getPointerOperand();
  return getLoadStorePointerOperand(&I);
}

// The pointer of an access of a type without callbacks that may reach the
// factory, so the pass must reject the program; null otherwise.
Value *uncoveredAccessPointer(Instruction &I) {
  Value *Pointer = accessPointer(I);
  if (!Pointer || !mayBeInputPointer(Pointer) || hasCallbackType(I))
    return nullptr;
  return Pointer;
}

// Whether an atomicrmw or cmpxchg gets __ig_pre_load, which the pass adds
// itself since the Instrumentor has no such opportunity.
bool isInstrumentedAtomic(Instruction &I, const FunctionSet &Instrumented) {
  return isa<AtomicRMWInst, AtomicCmpXchgInst>(I) && hasCallbackType(I) &&
         isCheckedPointer(accessPointer(I)) &&
         Instrumented.contains(I.getFunction());
}

// A pointer that may reach the factory in an address space InputGen does not
// support, or null.
Value *unsupportedAddressSpacePointer(Value *Pointer) {
  return Pointer &&
                 addressSpaceUse(
                     Pointer->getType()->getPointerAddressSpace()) ==
                     AddressSpaceUse::Unsupported &&
                 mayBeFactoryMemory(Pointer)
             ? Pointer
             : nullptr;
}

bool warnUnsupportedAddressSpace(LLVMContext &Ctx, Instruction &I,
                                 Value *Pointer, StringRef EntryName) {
  return warn(Ctx, Twine("InputGen GPU does not support this ") +
                       I.getOpcodeName() + " of memory in address space " +
                       Twine(Pointer->getType()->getPointerAddressSpace()) +
                       " that may be input in '" + EntryName + "'");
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
      if (Value *Pointer = unsupportedAddressSpacePointer(accessPointer(I)))
        return warnUnsupportedAddressSpace(IIRB.Ctx, I, Pointer,
                                           EntryFn->getName());
      if (uncoveredAccessPointer(I))
        return warn(IIRB.Ctx, Twine("InputGen GPU does not support this ") +
                                  I.getOpcodeName() +
                                  " of memory that may be input in '" +
                                  EntryFn->getName() + "'");
      // A lifetime marker only describes a local, which is never input.
      auto *Call = dyn_cast<CallBase>(&I);
      if (!Call || isa<LifetimeIntrinsic>(Call))
        continue;
      // A memset needs no type, only a checked range.
      if (auto *Memset = dyn_cast<MemSetInst>(Call)) {
        if (Value *Pointer =
                unsupportedAddressSpacePointer(Memset->getRawDest()))
          return warnUnsupportedAddressSpace(IIRB.Ctx, I, Pointer,
                                             EntryFn->getName());
        if (Memset->getLength()->getType()->getIntegerBitWidth() > 64)
          return warn(IIRB.Ctx, "InputGen GPU does not support a memset "
                                "length wider than 64 bits in '" +
                                    EntryFn->getName() + "'");
        continue;
      }
      // A copy of memory that may be input is lowered to one load and store
      // per field, so it needs the type of each field.
      if (auto *Transfer = dyn_cast<MemTransferInst>(Call)) {
        for (Value *End : {Transfer->getRawDest(), Transfer->getRawSource()})
          if (Value *Pointer = unsupportedAddressSpacePointer(End))
            return warnUnsupportedAddressSpace(IIRB.Ctx, I, Pointer,
                                               EntryFn->getName());
        if ((!mayBeInputPointer(Transfer->getRawDest()) &&
             !mayBeInputPointer(Transfer->getRawSource())) ||
            describeTypedCopy(*Transfer))
          continue;
        bool IsCopy = isa<MemCpyInst>(Transfer);
        return warn(IIRB.Ctx,
                    Twine("InputGen GPU cannot ") + (IsCopy ? "copy" : "move") +
                        " memory that may be input without the type of each "
                        "field (" +
                        (IsCopy ? "a memcpy with !tbaa.struct of scalar "
                                  "fields, from -O1 and above"
                                : "a memmove with !tbaa.struct of scalar "
                                  "fields, which clang does not emit") +
                        ") in '" + EntryFn->getName() + "'");
      }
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
    if (Ty->isPointerTy() && addressSpaceUse(Ty->getPointerAddressSpace()) !=
                                 AddressSpaceUse::MayBeInput)
      return warn(IIRB.Ctx, "InputGen GPU objects require generic or global "
                            "pointer arguments in '" +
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
  // From a loop bound (a count use) rather than comparison constants or an
  // index use.
  bool Bound = false;
  // One of a pair of loads reading consecutive elements of one array, such as
  // A[i] and A[i + 1] bounding a loop: the runtime makes the array ascending.
  bool Ascending = false;
};

using HintMap = DenseMap<const LoadInst *, ValueHint>;

// The most work the analysis of one load does, across functions: each value
// reached, each offset it carries, each user scanned and each switch case,
// call argument and caller inspected costs one unit. Past it the load gets no
// hint. The budget bounds the walks, not LLVM's own LoopInfo and dominator
// tree.
static cl::opt<unsigned> InputGenGPUHintBudget(
    "inputgen-gpu-hint-budget", cl::Hidden, cl::init(1024),
    cl::desc("Most work the hint analysis of one load may do"));

// The widest set of comparison constants one hint covers.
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
               uint64_t MaxPreferred)
      : FAM(FAM), Instrumented(Instrumented), MaxPreferred(MaxPreferred) {}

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
        if (Base != V && mayBeInputPointer(Base)) {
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
      return ValueHint{0, std::numeric_limits<int64_t>::max()};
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
      return ValueHint{Min.getSExtValue(), Max.getSExtValue()};
  }
  // A size or an index from its least needed value; at least to K.
  auto From = [&](int64_t Least) {
    Least = std::max(Least, Found.MinIndexed);
    return ValueHint{Least, std::max(Least, int64_t(Preferred)),
                     /*Bound=*/Found.Count};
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

// The hints of the instrumented loads that may read input: the scalar
// arguments, and fields of the objects they point to.
HintMap computeHints(Module &M, ModuleAnalysisManager &MAM,
                     const FunctionSet &Instrumented) {
  HintMap Hints;
  if (!InputGenGPUHints)
    return Hints;
  FunctionAnalysisManager &FAM =
      MAM.getResult<FunctionAnalysisManagerModuleProxy>(M).getManager();
  HintAnalysis Analysis(FAM, Instrumented, InputGenGPUHintMax);
  for (Function *Fn : Instrumented)
    for (Instruction &I : instructions(Fn))
      if (auto *Load = dyn_cast<LoadInst>(&I);
          Load && isInstrumentedAccess(*Load, Instrumented) &&
          mayBeFactoryMemory(Load->getPointerOperand()))
        if (std::optional<ValueHint> Hint = Analysis.hintFor(*Load))
          Hints[Load] = *Hint;
  for (Function *Fn : Instrumented)
    markAscendingPairs(*Fn, Hints, FAM);
  // The instrumentation changes every function analyzed.
  for (Function *Fn : Instrumented)
    FAM.invalidate(*Fn, PreservedAnalyses::none());
  return Hints;
}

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
    if constexpr (std::is_same_v<IO, LoadIO>)
      Callback->IRTArgs.back().GetterCB =
          [this](Value &V, Type &Ty, InstrumentationConfig &IConf,
                 InstrumentorIRBuilderTy &IIRB) -> Value * {
        uint32_t Kind = loadKind(cast<LoadInst>(V));
        // Only an integer can be an element of an ascending array.
        if (Kind == IntegerKind && hintFor(V).Ascending)
          Kind |= AscendingKind;
        return ConstantInt::get(cast<IntegerType>(&Ty), Kind);
      };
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

// Replace each copy of memory that may be input by one load per field from the
// source, then one store per field to the destination, so the callbacks see
// each field with its type: a pointer field is loaded as a pointer and gets its
// object. Loading all fields before storing any is correct for every overlap,
// so a memmove is lowered the same way. Plain
// IRBuilder, not the Instrumentor's, so that the Instrumentor instruments the
// new accesses. collectInstrumentedFunctions accepted only copies this lowers.
void lowerTypedCopies(FunctionSet &Instrumented) {
  for (Function *Fn : Instrumented) {
    SmallVector<MemTransferInst *> Copies;
    for (Instruction &I : instructions(Fn))
      if (auto *Copy = dyn_cast<MemTransferInst>(&I);
          Copy && (mayBeInputPointer(Copy->getRawDest()) ||
                   mayBeInputPointer(Copy->getRawSource())))
        Copies.push_back(Copy);
    for (MemTransferInst *Copy : Copies) {
      std::optional<SmallVector<CopyField>> Fields = describeTypedCopy(*Copy);
      assert(Fields && "collectInstrumentedFunctions rejects untyped copies");
      if (Fields->empty())
        continue;
      IRBuilder<> Builder(Copy);
      Align SourceAlign = Copy->getSourceAlign().valueOrOne();
      Align DestAlign = Copy->getDestAlign().valueOrOne();
      auto FieldAt = [&](Value *Base, uint64_t Offset) {
        return Offset ? Builder.CreateConstInBoundsGEP1_64(Builder.getInt8Ty(),
                                                           Base, Offset)
                      : Base;
      };
      SmallVector<Value *> Values;
      for (const CopyField &Field : *Fields) {
        LoadInst *Load = Builder.CreateAlignedLoad(
            Field.Ty, FieldAt(Copy->getRawSource(), Field.Offset),
            commonAlignment(SourceAlign, Field.Offset));
        Load->setMetadata(LLVMContext::MD_tbaa, Field.Tag);
        Values.push_back(Load);
      }
      for (auto [Field, Loaded] : zip(*Fields, Values)) {
        StoreInst *Store = Builder.CreateAlignedStore(
            Loaded, FieldAt(Copy->getRawDest(), Field.Offset),
            commonAlignment(DestAlign, Field.Offset));
        Store->setMetadata(LLVMContext::MD_tbaa, Field.Tag);
      }
      Copy->eraseFromParent();
    }
  }
}

// Check the range of each memset of memory that may be input before it runs,
// with __ig_pre_memset, which takes the generic address and the real address
// space; error propagation then stops it on an error.
void addMemsetCallbacks(Module &M, FunctionSet &Instrumented) {
  LLVMContext &Ctx = M.getContext();
  FunctionCallee PreMemset = M.getOrInsertFunction(
      "__ig_pre_memset", Type::getVoidTy(Ctx), PointerType::get(Ctx, 0),
      Type::getInt32Ty(Ctx), Type::getInt64Ty(Ctx));
  for (Function *Fn : Instrumented)
    for (Instruction &I : instructions(Fn))
      if (isInstrumentedMemset(I, Instrumented)) {
        auto &Memset = cast<MemSetInst>(I);
        IRBuilder<> Builder(&Memset);
        Value *Dest = Memset.getRawDest();
        Builder.CreateCall(
            PreMemset,
            {Builder.CreatePointerBitCastOrAddrSpaceCast(
                 Dest, PointerType::get(Ctx, 0)),
             Builder.getInt32(Dest->getType()->getPointerAddressSpace()),
             Builder.CreateZExt(Memset.getLength(), Builder.getInt64Ty())});
      }
}

// Give each atomicrmw and cmpxchg of memory that may be input __ig_pre_load,
// as a load of the value it reads, and let it access memory through the
// returned generic pointer, as the Instrumentor does for loads. After the
// callback no byte the atomic accesses is unseen, so what it writes needs no
// callback, and a cmpxchg that fails writes nothing. No hint: the analysis
// follows loads only.
void addAtomicCallbacks(Module &M, FunctionSet &Instrumented) {
  LLVMContext &Ctx = M.getContext();
  Type *PtrTy = PointerType::get(Ctx, 0);
  Type *Int64Ty = Type::getInt64Ty(Ctx);
  Type *Int32Ty = Type::getInt32Ty(Ctx);
  FunctionCallee PreLoad =
      M.getOrInsertFunction("__ig_pre_load", PtrTy, PtrTy, Int32Ty, Int64Ty,
                            Int64Ty, Int32Ty, Int64Ty, Int64Ty);
  const DataLayout &DL = M.getDataLayout();
  for (Function *Fn : Instrumented)
    for (Instruction &I : instructions(Fn)) {
      if (!isInstrumentedAtomic(I, Instrumented))
        continue;
      Value *Pointer = accessPointer(I);
      Type *Ty = accessedType(I);
      Align Alignment = isa<AtomicRMWInst>(I)
                            ? cast<AtomicRMWInst>(I).getAlign()
                            : cast<AtomicCmpXchgInst>(I).getAlign();
      IRBuilder<> Builder(&I);
      Value *Generic = Builder.CreateCall(
          PreLoad,
          {Builder.CreatePointerBitCastOrAddrSpaceCast(Pointer, PtrTy),
           Builder.getInt32(Pointer->getType()->getPointerAddressSpace()),
           Builder.getInt64(DL.getTypeStoreSize(Ty).getFixedValue()),
           Builder.getInt64(Alignment.value()), Builder.getInt32(valueKind(Ty)),
           Builder.getInt64(std::numeric_limits<int64_t>::min()),
           Builder.getInt64(std::numeric_limits<int64_t>::max())});
      I.setOperand(isa<AtomicRMWInst>(I)
                       ? AtomicRMWInst::getPointerOperandIndex()
                       : AtomicCmpXchgInst::getPointerOperandIndex(),
                   Generic);
    }
}

// An error can be pending before an instrumented access, whose callback may
// have reported it, and after a direct call or invoke of an instrumented
// function. Stop there, so that the access does not run and a helper's error
// reaches the kernel. After an invoke the check goes on its normal edge, split
// so that other predecessors of the destination do not run it; a failing
// function returns normally, so the unwind edge needs none.
void addInputGenGPUErrorPropagation(Module &M, FunctionSet &Instrumented) {
  FunctionCallee ErrorPending = M.getOrInsertFunction(
      "__ig_error_pending", Type::getInt32Ty(M.getContext()));

  for (Function *Fn : Instrumented) {
    SmallVector<Instruction *> Guarded;
    SmallVector<InvokeInst *> Invokes;
    for (Instruction &I : instructions(Fn)) {
      if (isa<LoadInst, StoreInst>(I)) {
        if (isInstrumentedAccess(I, Instrumented))
          Guarded.push_back(&I);
      } else if (isInstrumentedMemset(I, Instrumented) ||
                 isInstrumentedAtomic(I, Instrumented)) {
        Guarded.push_back(&I);
      } else if (auto *Call = dyn_cast<CallInst>(&I)) {
        Function *Callee = Call->getCalledFunction();
        if (Callee && Instrumented.contains(Callee))
          Guarded.push_back(Call->getNextNode());
      } else if (auto *Invoke = dyn_cast<InvokeInst>(&I)) {
        Function *Callee = Invoke->getCalledFunction();
        if (Callee && Instrumented.contains(Callee))
          Invokes.push_back(Invoke);
      }
    }
    for (InvokeInst *Invoke : Invokes)
      Guarded.push_back(SplitEdge(Invoke->getParent(), Invoke->getNormalDest())
                            ->getTerminator());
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
  lowerTypedCopies(Instrumented);
  // A checked load reads bytes the callback may write just before, during the
  // launch, so they are not invariant. Kept, the metadata would let the backend
  // read them through a cache that does not see that write.
  for (Function *Fn : Instrumented)
    for (Instruction &I : instructions(Fn))
      if (isa<LoadInst>(I) && isInstrumentedAccess(I, Instrumented))
        I.setMetadata(LLVMContext::MD_invariant_load, nullptr);

  HintMap Hints = computeHints(M, MAM, Instrumented);
  InputGenGPUConfig IConf(Instrumented, Hints);
  (void)InstrumentorPass(/*FS=*/nullptr, &IConf, &IIRB).run(M, MAM);
  addMemsetCallbacks(M, Instrumented);
  addAtomicCallbacks(M, Instrumented);
  addInputGenGPUErrorPropagation(M, Instrumented);
  // Wrapper creation itself mutates the module even when no callback is
  // inserted, so the Instrumentor's change result alone is insufficient.
  return PreservedAnalyses::none();
}
