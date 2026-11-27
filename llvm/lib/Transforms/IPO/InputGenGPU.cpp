//===-- InputGenGPU.cpp - InputGen GPU instrumentation pass ---------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/Transforms/IPO/InputGenGPU.h"
#include "InputGenGPUByValue.h"
#include "InputGenGPUGlobals.h"
#include "InputGenGPUHints.h"
#include "llvm/Transforms/IPO/Instrumentor.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/AttributeMask.h"
#include "llvm/IR/CallingConv.h"
#include "llvm/IR/ConstantRange.h"
#include "llvm/IR/DebugInfo.h"
#include "llvm/IR/DiagnosticInfo.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/IntrinsicsAMDGPU.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/IRReader/IRReader.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/TargetParser/Triple.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/ValueMapper.h"

#include <limits>
#include <map>
#include <optional>
#include <type_traits>
#include <vector>

using namespace llvm;
using namespace llvm::inputgengpu;
using namespace llvm::instrumentor;
using namespace llvm::PatternMatch;

#define DEBUG_TYPE "inputgen-gpu"

static cl::opt<std::string> InputGenGPUEntryFunction(
    "inputgen-gpu-entry-function",
    cl::desc("Device function wrapped by the InputGen GPU entry kernel"),
    cl::init(""));

static cl::opt<std::string>
    InputGenGPURuntimeBitcode("inputgen-gpu-runtime-bitcode",
                              cl::desc("InputGen GPU runtime bitcode file"));

// For tests: name each input global on stderr.
static cl::opt<bool> InputGenGPUListInputGlobals(
    "inputgen-gpu-list-input-globals", cl::Hidden,
    cl::desc("Print the input globals the InputGen GPU pass finds"));

namespace {
// The generate image is the program instrumented with the callbacks that
// fabricate, record and check its input. The replay image is the program's own
// code: the pass only adds the kernels that run it on a recorded input.
enum class ImageKind { Generate, Replay };
} // namespace

static cl::opt<ImageKind> InputGenGPUImage(
    "inputgen-gpu-image", cl::desc("The image the InputGen GPU pass builds"),
    cl::values(clEnumValN(ImageKind::Generate, "generate",
                          "the instrumented program, to generate and record "
                          "input and to replay it with checks"),
               clEnumValN(ImageKind::Replay, "replay",
                          "the program unchanged, to replay recorded input")),
    cl::init(ImageKind::Generate));

namespace {

constexpr StringLiteral InputGenGPUEntryPointName = "__ig_entry";
// The replay image's kernels: one checks the input globals and puts the
// recorded pointers in place, in a launch of its own, and the other runs the
// program. They call these runtime functions and __ig_setup_globals, and no
// other.
constexpr StringLiteral ReplaySetupName = "__ig_replay_setup";
constexpr StringLiteral ReplayEntryPointName = "__ig_replay_entry";
constexpr StringLiteral WritePointerFieldsName = "__ig_write_pointer_fields";
constexpr StringLiteral PrepareReplayName = "__ig_prepare_replay";
constexpr StringLiteral StoreReplayResultName = "__ig_store_replay_result";
// The generate image's setup kernel, and the runtime function both images'
// setup kernels call to check the input globals and give their addresses.
constexpr StringLiteral SetupName = "__ig_setup";
constexpr StringLiteral SetupGlobalsName = "__ig_setup_globals";
// Both images' copy of the entry function's name, which the host prints.
constexpr StringLiteral EntryNameGlobalName = "__ig_entry_name";

bool warn(LLVMContext &Ctx, const Twine &Message) {
  Ctx.diagnose(DiagnosticInfoInstrumentation(Message, DS_Warning));
  return false;
}

// The scalar types of at most 64 bits whose generated value the runtime can
// fabricate: the ones atomics may have.
bool isNarrowScalarType(Type *Ty, const DataLayout &DL) {
  if (!(Ty->isIntegerTy() || Ty->isFloatTy() || Ty->isDoubleTy()))
    return false;
  uint64_t Size = DL.getTypeStoreSize(Ty).getFixedValue();
  return Size == 1 || Size == 2 || Size == 4 || Size == 8;
}

// The scalar types whose generated value the runtime can fabricate, for loads,
// stores, arguments and results: the narrow ones, half and i128. No other wide
// integer, such as i127, which has the same store size.
bool isSupportedScalarType(Type *Ty, const DataLayout &DL) {
  return isNarrowScalarType(Ty, DL) || Ty->isHalfTy() || Ty->isIntegerTy(128);
}

// The kind of an accessed value or a result, rather than llvm::Type::TypeID,
// which is an LLVM implementation detail. These literals must equal
// INPUTGEN_GPU_VALUE_* in compiler-rt's
// lib/inputgen_gpu/inputgen_gpu_runtime_internal.h. LLVM cannot include it, so
// nothing enforces that; a divergence shows up as a device
// INPUTGEN_GPU_FACTORY_ERROR_TYPE or a wrongly printed result in the end-to-end
// tests.
// A pointer of the global address space has its own kind, 5, so that the
// runtime writes a new pointer in the form such a pointer holds. A half has
// kind 6 and an i128 kind 7.
uint32_t valueKind(Type *Ty) {
  if (Ty->isPointerTy())
    return Ty->getPointerAddressSpace() == 1 ? 5 : 4;
  if (Ty->isHalfTy())
    return 6;
  if (Ty->isIntegerTy(128))
    return 7;
  return Ty->isIntegerTy() ? 1 : Ty->isFloatTy() ? 2 : 3;
}

constexpr uint32_t IntegerKind = 1;
constexpr uint32_t PointerKind = 4;
// The pointer to a by-value argument's struct that __ig_entry loads from
// object 0, as INPUTGEN_GPU_VALUE_BYVAL_POINTER: the runtime makes the struct a
// by-value object. Only that load, which carries ByValArgumentMD, has it.
constexpr uint32_t ByValPointerKind = 8;
constexpr StringLiteral ByValArgumentMD = "inputgen.byval_argument";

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
  if (Load.getMetadata(ByValArgumentMD))
    return ByValPointerKind;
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

// Added to an integer load's kind when its hint comes from the constants it is
// compared against: the runtime then takes the hint's values even outside the
// integer range, when the hint has none inside it. It must equal INPUTGEN_GPU_VALUE_EXACT_HINT in
// inputgen_gpu_runtime_internal.h.
constexpr uint32_t ExactHintKind = 0x200;
// With ExactHintKind, the hint holds every value the program may hold, as
// INPUTGEN_GPU_VALUE_LEGAL.
constexpr uint32_t LegalKind = 0x400;
// Every byte is a C bool, as INPUTGEN_GPU_VALUE_BOOL_BYTES.
constexpr uint32_t BoolBytesKind = 0x800;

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
// nothing to synchronize with, and the access itself keeps its ordering. An
// atomic access of a wider scalar (an atomic load or store, atomicrmw or
// cmpxchg) has no test that it works, so it stays rejected.
bool hasCallbackType(Instruction &I) {
  Type *ValueTy = accessedType(I);
  if (ValueTy->isPointerTy())
    return true;
  const DataLayout &DL = I.getDataLayout();
  if (I.isAtomic())
    return isNarrowScalarType(ValueTy, DL);
  return isSupportedScalarType(ValueTy, DL);
}

// The most alignment an access of an object may claim: objects' data is 16-byte
// aligned, and native replay keeps an access's own alignment.
constexpr uint64_t MaxObjectAlignment = 16;

// The metadata a vector access may carry and each element access then carries
// too. Constraints on the loaded values (!range, !nofpclass and the pointer
// ones) are not among them: the callbacks would not enforce them per element.
bool isSplittableVectorMetadata(unsigned Kind) {
  switch (Kind) {
  case LLVMContext::MD_tbaa:
  case LLVMContext::MD_alias_scope:
  case LLVMContext::MD_noalias:
  case LLVMContext::MD_nontemporal:
  case LLVMContext::MD_noundef:
  case LLVMContext::MD_invariant_load:
  case LLVMContext::MD_access_group:
  case LLVMContext::MD_noalias_addrspace:
    return true;
  default:
    return false;
  }
}

// The element type of a load or store of a vector the generate image can split
// into one access per element, each with its scalar or pointer callback: not
// atomic or volatile, a fixed number of whole-byte elements the callbacks
// support (pointers only in generic or global memory), aligned at most as
// objects are, and carrying only metadata every element can keep. Null
// otherwise. Element I is at byte I times the element's store size.
Type *splittableVectorElement(Instruction &I) {
  auto *Load = dyn_cast<LoadInst>(&I);
  auto *Store = dyn_cast<StoreInst>(&I);
  if ((!Load && !Store) || I.isAtomic() ||
      (Load ? Load->isVolatile() : Store->isVolatile()))
    return nullptr;
  auto *VecTy = dyn_cast<FixedVectorType>(getLoadStoreType(&I));
  if (!VecTy)
    return nullptr;
  Type *ElementTy = VecTy->getElementType();
  const DataLayout &DL = I.getDataLayout();
  if (auto *PtrTy = dyn_cast<PointerType>(ElementTy)) {
    if (PtrTy->getAddressSpace() > 1)
      return nullptr;
  } else if (!isSupportedScalarType(ElementTy, DL)) {
    return nullptr;
  }
  if (DL.getTypeSizeInBits(ElementTy) !=
      8 * DL.getTypeStoreSize(ElementTy).getFixedValue())
    return nullptr;
  if (getLoadStoreAlignment(&I).value() > MaxObjectAlignment)
    return nullptr;
  SmallVector<std::pair<unsigned, MDNode *>> MDs;
  I.getAllMetadataOtherThanDebugLoc(MDs);
  if (any_of(MDs, [](const auto &MD) {
        return !isSplittableVectorMetadata(MD.first);
      }))
    return nullptr;
  return ElementTy;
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

bool isNullLike(const Value *V) {
  return isa<ConstantPointerNull, UndefValue>(V);
}

// The values a pointer may hold, through PHIs, selects, casts and aliases.
// A GEP is not looked through: it can rebuild any address from an integer,
// such as a null base plus an input pointer's bits. False if the walk gives
// up.
bool collectPointerLeaves(const Value *Pointer,
                          SmallVectorImpl<const Value *> &Leaves) {
  SmallPtrSet<const Value *, 8> Visited;
  SmallVector<const Value *> Worklist = {Pointer};
  while (!Worklist.empty()) {
    const Value *V = Worklist.pop_back_val();
    if (!Visited.insert(V).second)
      continue;
    if (Visited.size() > 64)
      return false;
    if (auto *Phi = dyn_cast<PHINode>(V)) {
      append_range(Worklist, Phi->incoming_values());
    } else if (auto *Select = dyn_cast<SelectInst>(V)) {
      Worklist.push_back(Select->getTrueValue());
      Worklist.push_back(Select->getFalseValue());
    } else if (auto *Alias = dyn_cast<GlobalAlias>(V);
               Alias && !Alias->isInterposable()) {
      Worklist.push_back(Alias->getAliasee());
    } else if (auto *Cast = dyn_cast<Operator>(V);
               Cast && (Cast->getOpcode() == Instruction::BitCast ||
                        Cast->getOpcode() == Instruction::AddrSpaceCast)) {
      Worklist.push_back(Cast->getOperand(0));
    } else {
      Leaves.push_back(V);
    }
  }
  return true;
}

// Whether a pointer passed to code the pass cannot see may point into the
// factory: shared and private memory never does, and otherwise one of the
// values it may be is neither null nor based on a local, a global or memory
// the launch provides. What that memory holds is not looked at: an external
// function may read input through a pointer stored in a local it is given.
bool mayPointIntoFactory(const Value *Pointer) {
  if (addressSpaceUse(Pointer->getType()->getPointerAddressSpace()) ==
      AddressSpaceUse::Never)
    return false;
  SmallVector<const Value *> Leaves;
  if (!collectPointerLeaves(Pointer, Leaves))
    return true;
  return any_of(Leaves, [](const Value *Leaf) {
    return !isNullLike(Leaf) && mayBeFactoryMemory(Leaf);
  });
}

bool isProgramCallee(const Value *Callee, SmallPtrSetImpl<const Value *> &Seen);

// Whether a constant holds nothing but functions, null and plain data, as a
// table of functions does.
bool holdsOnlyFunctions(const Constant *C) {
  if (isa<Function>(C) || isa<ConstantData>(C))
    return true;
  if (isa<ConstantAggregate>(C))
    return all_of(C->operands(), [](const Use &Op) {
      return holdsOnlyFunctions(cast<Constant>(Op));
    });
  return false;
}

// Whether a use of a global is only its listing in llvm.used or
// llvm.compiler.used, which CUDA adds for device variables.
bool isUsedListEntry(const User *U) {
  return isa<ConstantAggregate>(U) && all_of(U->users(), [](const User *L) {
           auto *List = dyn_cast<GlobalVariable>(L);
           return List && (List->getName() == "llvm.used" ||
                           List->getName() == "llvm.compiler.used");
         });
}

// Whether every use of a local or global, through GEPs, casts, PHIs and
// selects, loads it, marks its lifetime, or stores a program callee into it.
// Anything else, such as passing it to a call that may write it, an atomic or
// a copy into it, or storing its address, could put another value there.
bool storesOnlyProgramCallees(const Value *Object,
                              SmallPtrSetImpl<const Value *> &Seen) {
  SmallPtrSet<const Value *, 8> Visited = {Object};
  SmallVector<const Value *> Worklist = {Object};
  while (!Worklist.empty()) {
    const Value *Address = Worklist.pop_back_val();
    for (const User *U : Address->users()) {
      auto *Op = dyn_cast<Operator>(U);
      if (isa<GEPOperator, PHINode, SelectInst>(U) ||
          (Op && (Op->getOpcode() == Instruction::BitCast ||
                  Op->getOpcode() == Instruction::AddrSpaceCast))) {
        if (Visited.insert(U).second)
          Worklist.push_back(U);
        continue;
      }
      if (isa<LoadInst>(U) || isa<LifetimeIntrinsic>(U) || isUsedListEntry(U))
        continue;
      auto *Store = dyn_cast<StoreInst>(U);
      if (Store && Store->getPointerOperand() == Address &&
          Store->getValueOperand() != Address &&
          isProgramCallee(Store->getValueOperand(), Seen))
        continue;
      return false;
    }
  }
  return true;
}

// Whether an object a callee is loaded from holds only program callees: a
// constant table, or a local or a global that no code outside this module can
// name, whose initial value and every store are program callees.
bool isCalleeTable(const Value *Object, SmallPtrSetImpl<const Value *> &Seen) {
  // An object reached again within one query: the query fails anyway if
  // anything else it reaches does.
  if (!Seen.insert(Object).second)
    return true;
  if (auto *Global = dyn_cast<GlobalVariable>(Object)) {
    if (!Global->hasDefinitiveInitializer() ||
        !holdsOnlyFunctions(Global->getInitializer()))
      return false;
    if (Global->isConstant())
      return true;
    return Global->hasLocalLinkage() && storesOnlyProgramCallees(Global, Seen);
  }
  return isa<AllocaInst>(Object) && storesOnlyProgramCallees(Object, Seen);
}

// Whether a function pointer is one the program made: a function, or a load
// from a table of them. Input holds generated values, never function
// addresses, so calling a pointer that may come from input jumps into data.
bool isProgramCallee(const Value *Callee,
                     SmallPtrSetImpl<const Value *> &Seen) {
  SmallVector<const Value *> Leaves;
  if (!collectPointerLeaves(Callee, Leaves))
    return false;
  for (const Value *Leaf : Leaves) {
    if (isa<Function>(Leaf) || isNullLike(Leaf))
      continue;
    auto *Load = dyn_cast<LoadInst>(Leaf);
    if (!Load)
      return false;
    // The table behind the load, indexing included.
    SmallVector<const Value *> Objects;
    getUnderlyingObjects(Load->getPointerOperand(), Objects);
    if (!all_of(Objects, [&](const Value *Object) {
          return isCalleeTable(Object, Seen);
        }))
      return false;
  }
  return true;
}

bool isProgramCallee(const Value *Callee) {
  SmallPtrSet<const Value *, 8> Seen;
  return isProgramCallee(Callee, Seen);
}

// The functions a callee isProgramCallee accepts may be: those it is, those in
// the tables it is loaded from, and those stored into them, followed as
// isProgramCallee follows them.
void collectProgramCallees(const Value *Callee,
                           SmallPtrSetImpl<const Value *> &Seen,
                           SmallSetVector<Function *, 8> &Callees) {
  auto AddConstant = [&](const Constant *C, auto &Self) -> void {
    if (auto *Fn = dyn_cast<Function>(C)) {
      Callees.insert(const_cast<Function *>(Fn));
      return;
    }
    if (isa<ConstantAggregate>(C))
      for (const Use &Op : C->operands())
        Self(cast<Constant>(Op), Self);
  };
  SmallVector<const Value *> Leaves;
  if (!collectPointerLeaves(Callee, Leaves))
    return;
  for (const Value *Leaf : Leaves) {
    if (auto *Fn = dyn_cast<Function>(Leaf)) {
      Callees.insert(const_cast<Function *>(Fn));
      continue;
    }
    auto *Load = dyn_cast<LoadInst>(Leaf);
    if (!Load)
      continue;
    SmallVector<const Value *> Objects;
    getUnderlyingObjects(Load->getPointerOperand(), Objects);
    for (const Value *Object : Objects) {
      if (!Seen.insert(Object).second)
        continue;
      if (auto *Global = dyn_cast<GlobalVariable>(Object);
          Global && Global->hasDefinitiveInitializer())
        AddConstant(Global->getInitializer(), AddConstant);
      // The values stored into the table, through its GEPs and casts.
      SmallVector<const Value *> Worklist = {Object};
      SmallPtrSet<const Value *, 8> Visited = {Object};
      while (!Worklist.empty()) {
        const Value *Address = Worklist.pop_back_val();
        for (const User *U : Address->users()) {
          if (auto *Store = dyn_cast<StoreInst>(U)) {
            if (Store->getPointerOperand() == Address)
              collectProgramCallees(Store->getValueOperand(), Seen, Callees);
            continue;
          }
          if (isa<GEPOperator, PHINode, SelectInst, BitCastOperator,
                  AddrSpaceCastOperator>(U) &&
              Visited.insert(U).second)
            Worklist.push_back(U);
        }
      }
    }
  }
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

// Whether a memset becomes the runtime's __ig_memset, like loads and stores get
// callbacks.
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

// Whether the generate image splits this access into its elements
// (splitVectorAccesses): a splittable vector load or store of memory that may
// be input. Decided before any attribute is dropped, since provenance through
// a `returned` argument depends on them.
bool isSplitVectorAccess(Instruction &I) {
  Value *Pointer = getLoadStorePointerOperand(&I);
  return Pointer && mayBeInputPointer(Pointer) && splittableVectorElement(I);
}

// The pointer of an access of a type without callbacks that may reach the
// factory, so the pass must reject the program; null otherwise. A vector
// access the generate image splits has its elements' callbacks.
Value *uncoveredAccessPointer(Instruction &I) {
  Value *Pointer = accessPointer(I);
  if (!Pointer || !mayBeInputPointer(Pointer) || hasCallbackType(I) ||
      isSplitVectorAccess(I))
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

// Intrinsics that access memory through something other than a scalar pointer
// operand, which admission checks: masked and vector-predicated accesses,
// whose lanes have no callback; anything taking a vector of pointers, such as
// a gather or a histogram update; and AMDGPU's buffer accesses, which address
// memory through a resource descriptor. The pass rejects them.
bool accessesMemoryUnseen(const IntrinsicInst &II) {
  Intrinsic::ID ID = II.getIntrinsicID();
  switch (ID) {
  case Intrinsic::masked_load:
  case Intrinsic::masked_store:
  case Intrinsic::masked_expandload:
  case Intrinsic::masked_compressstore:
    return true;
  default:
    break;
  }
  if (VPIntrinsic::getMemoryPointerParamPos(ID))
    return true;
  if (any_of(II.args(), [](const Value *Arg) {
        return Arg->getType()->isVectorTy() &&
               Arg->getType()->getScalarType()->isPointerTy();
      }))
    return true;
  StringRef Name = II.getCalledFunction()->getName();
  return Name.starts_with("llvm.amdgcn.raw.") ||
         Name.starts_with("llvm.amdgcn.struct.") ||
         Name.starts_with("llvm.amdgcn.s.buffer.") ||
         Name.starts_with("llvm.amdgcn.buffer.");
}

// Device printf, assert and heap functions, which the pass rejects by name, so
// that it does whether or not a device library defines them.
bool isUnsupportedLibraryCall(const Function &Fn) {
  StringRef Name = Fn.getName();
  return Name == "vprintf" || Name == "printf" ||
         Name.starts_with("__ockl_printf_") || Name == "__assertfail" ||
         Name == "__assert_fail" || Name == "malloc" || Name == "free";
}

// Whether a vector, array or struct type holds a 64-bit pointer outside the
// generic and global address spaces, which may carry a token's bits.
bool holdsSegmentPointer(Type *Ty, const DataLayout &DL) {
  return any_of(Ty->subtypes(), [&](Type *Element) {
    if (auto *Ptr = dyn_cast<PointerType>(Element))
      return Ptr->getAddressSpace() > 1 &&
             DL.getPointerSizeInBits(Ptr->getAddressSpace()) == 64;
    return holdsSegmentPointer(Element, DL);
  });
}

// Why an instruction would put a pointer that may be a token where no callback
// sees it, or null: a pointer outside the generic and global address spaces
// read from memory that may be input, whose first touch would write a generic
// pointer; a vector or aggregate of such 64-bit pointers read from generic or
// global memory, which may hold a token's bits copied as integers and which,
// unlike a single pointer, addSegmentCastChecks does not check; or a vector
// cast of pointers out of the generic or global address spaces.
const char *unsupportedPointerFlow(Instruction &I) {
  if (Value *Pointer = accessPointer(I);
      Pointer && isa<LoadInst, AtomicRMWInst, AtomicCmpXchgInst>(I) &&
      mayBeInputPointer(Pointer)) {
    Type *Ty = accessedType(I)->getScalarType();
    if (Ty->isPointerTy() && Ty->getPointerAddressSpace() > 1)
      return "reading a pointer outside the generic and global address spaces "
             "from memory that may be input";
  }
  if (auto *Load = dyn_cast<LoadInst>(&I);
      Load && Load->getPointerAddressSpace() <= 1 &&
      holdsSegmentPointer(Load->getType(), Load->getDataLayout()))
    return "reading a vector or aggregate of pointers outside the generic and "
           "global address spaces from generic or global memory";
  // va_arg reads and advances the argument list without a callback.
  if (isa<VAArgInst>(I))
    return "va_arg";
  // A segment pointer made from integers the runtime cannot check as one
  // 64-bit value.
  if (auto *IntToPtr = dyn_cast<IntToPtrInst>(&I);
      IntToPtr && IntToPtr->getAddressSpace() > 1 &&
      (IntToPtr->getType()->isVectorTy() ||
       IntToPtr->getOperand(0)->getType()->getIntegerBitWidth() > 64))
    return "converting a vector or an integer wider than 64 bits into a "
           "pointer outside the generic and global address spaces";
  if (auto *Cast = dyn_cast<AddrSpaceCastInst>(&I);
      Cast && Cast->getType()->isVectorTy() && Cast->getSrcAddressSpace() <= 1 &&
      !isa<Constant>(Cast->getPointerOperand()))
    return "a vector address-space cast of generic or global pointers";
  return nullptr;
}

// Instrument the selected function and every function it can call, directly
// or through a program function pointer, since pointers, tokens included, pass
// across those calls unchanged. Anything else that could see a token without a
// callback is rejected: inline asm, calls of functions the pass cannot
// instrument, intrinsics given a pointer that may be input, masked and
// vector-predicated memory intrinsics, by-value copies of memory that may be
// input, and the pointer flows unsupportedPointerFlow names.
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
      if (Value *Pointer = uncoveredAccessPointer(I);
          Pointer && isa<LoadInst, StoreInst>(I) &&
          isa<FixedVectorType>(getLoadStoreType(&I)) &&
          getLoadStoreAlignment(&I).value() > MaxObjectAlignment)
        return warn(IIRB.Ctx,
                    Twine("InputGen GPU does not support this ") +
                        I.getOpcodeName() + " of a vector aligned to " +
                        Twine(getLoadStoreAlignment(&I).value()) +
                        " bytes, more than objects are, in '" +
                        EntryFn->getName() + "'");
      if (uncoveredAccessPointer(I))
        return warn(IIRB.Ctx, Twine("InputGen GPU does not support this ") +
                                  I.getOpcodeName() +
                                  " of memory that may be input in '" +
                                  EntryFn->getName() + "'");
      if (const char *Reason = unsupportedPointerFlow(I))
        return warn(IIRB.Ctx, Twine("InputGen GPU does not support ") + Reason +
                                  " in '" + EntryFn->getName() + "'");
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
      // Code the pass cannot see may use any value as an address, read a
      // token from memory or a global it names, or get one split in halves,
      // so it is rejected whatever its operands.
      if (Call->isInlineAsm() || isa<CallBrInst>(Call))
        return warn(IIRB.Ctx, "InputGen GPU does not support inline assembly "
                              "in '" +
                                  EntryFn->getName() + "'");
      Function *Callee = Call->getCalledFunction();
      if (Callee && Callee->isIntrinsic()) {
        if (accessesMemoryUnseen(*cast<IntrinsicInst>(Call)))
          return warn(IIRB.Ctx, "InputGen GPU does not support the memory "
                                "intrinsic '" +
                                    Callee->getName() + "' in '" +
                                    EntryFn->getName() + "'");
        // Intrinsics do not follow pointers stored in memory; one given a
        // pointer into the factory would access it without a callback.
        if (any_of(Call->args(), [](Value *Arg) {
              return Arg->getType()->isPointerTy() && mayPointIntoFactory(Arg);
            }))
          return warn(IIRB.Ctx, "InputGen GPU does not support passing a "
                                "pointer that may be input to the intrinsic '" +
                                    Callee->getName() + "' in '" +
                                    EntryFn->getName() + "'");
        continue;
      }
      // The functions the call may run: its callee, or the program functions
      // an indirect call may reach.
      SmallSetVector<Function *, 8> Callees;
      if (Callee) {
        Callees.insert(Callee);
      } else {
        if (!isProgramCallee(Call->getCalledOperand()))
          return warn(IIRB.Ctx,
                      "InputGen GPU does not support calling a function "
                      "pointer that may come from input in '" +
                          EntryFn->getName() + "'");
        SmallPtrSet<const Value *, 8> Seen;
        collectProgramCallees(Call->getCalledOperand(), Seen, Callees);
      }
      for (Function *Target : Callees) {
        // The generate image passes the entry function's by-value arguments
        // by reference (dropEntryByVal), which only the entry kernel's call
        // may do.
        if (Target == EntryFn && any_of(EntryFn->args(), [](Argument &Arg) {
              return Arg.hasByValAttr();
            }))
          return warn(IIRB.Ctx, "InputGen GPU does not support calling '" +
                                    EntryFn->getName() +
                                    "', which takes arguments by value, from "
                                    "code it reaches");
        // An available_externally body is replaced at link time by code
        // without callbacks. printf and the device library's assert and heap
        // are not supported even where a library defines them.
        if (Target->isDeclarationForLinker() || isUnsupportedLibraryCall(*Target))
          return warn(IIRB.Ctx, "InputGen GPU does not support calling '" +
                                    Target->getName() +
                                    "', which it cannot instrument, in '" +
                                    EntryFn->getName() + "'");
        Instrumented.insert(Target);
      }
      // The copy a byval argument implies runs in the call's lowering, with
      // no callback.
      for (unsigned ArgNo = 0; ArgNo < Call->arg_size(); ++ArgNo)
        if (Call->getParamByValType(ArgNo) &&
            mayBeInputPointer(Call->getArgOperand(ArgNo)))
          return warn(IIRB.Ctx, "InputGen GPU does not support passing memory "
                                "that may be input by value in '" +
                                    EntryFn->getName() + "'");
    }
  }
  return true;
}

// Discard the attributes instrumentation invalidates: the function gains
// runtime calls touching memory no argument reaches, and it writes through
// pointers it only read. An optimizer believing them, on the function or on a
// call to it, could delete the accesses being observed.
AttributeMask invalidatedPointerAttrs() {
  AttributeMask Mask;
  for (Attribute::AttrKind Kind :
       {Attribute::ReadOnly, Attribute::WriteOnly, Attribute::ReadNone,
        Attribute::NoAlias, Attribute::Captures})
    Mask.addAttribute(Kind);
  return Mask;
}

// What instrumentation invalidates on a function or a call of one: its memory
// effects, nosync, and what its pointer parameters promise.
template <typename FunctionOrCall>
void dropInvalidated(FunctionOrCall &Target, FunctionType *Ty) {
  Target.removeFnAttr(Attribute::Memory);
  Target.removeFnAttr(Attribute::NoSync);
  for (auto [ArgNo, ParamTy] : enumerate(Ty->params()))
    if (ParamTy->isPointerTy())
      Target.removeParamAttrs(ArgNo, invalidatedPointerAttrs());
}

void dropInvalidatedAttributes(Function &Fn) {
  dropInvalidated(Fn, Fn.getFunctionType());
  for (User *U : Fn.users())
    if (auto *Call = dyn_cast<CallBase>(U);
        Call && Call->getCalledFunction() == &Fn)
      dropInvalidated(*Call, Call->getFunctionType());
  // An indirect call may reach instrumented functions too
  // (collectInstrumentedFunctions), so it promises no more than they do.
  for (Instruction &I : instructions(Fn))
    if (auto *Call = dyn_cast<CallBase>(&I);
        Call && !Call->getCalledFunction() && !Call->isInlineAsm())
      dropInvalidated(*Call, Call->getFunctionType());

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

// What a kernel needs to know to call the entry function.
struct EntryCall {
  // The function the kernel calls: in the generate image of an entry function
  // with AMDGPU by-value regions, its lowered copy (lowerByValueRegions), and
  // OriginalFn the program's own.
  Function *EntryFn;
  Function *OriginalFn = nullptr;
  CallingConv::ID KernelCallingConv;
  // Where each argument of EntryFn is in object zero, and the bytes they take
  // together. An argument a region consumes takes none.
  SmallVector<uint64_t> ArgumentOffsets;
  uint64_t ArgumentBytes;
  // The structs the entry function receives by value in AMDGPU's forms, and
  // where each one's pointer is in object zero, after the arguments.
  ByValueRegions ByValue;
  SmallVector<uint64_t> RegionOffsets;
  // The input globals admission found on the lowered copy of the module, for
  // the replay image of an entry function with regions.
  std::optional<SmallVector<InputGlobal, 4>> PreflightGlobals;
};

// Whether the address of a by-value argument, through GEPs and casts, is
// converted into a shared, private or constant pointer. In the generate image
// the argument is the generated object itself (dropEntryByVal), whose token
// cannot be such a pointer, while the program's own copy is private memory.
bool castsByValIntoSegment(Argument &Arg) {
  SmallVector<const Value *> Worklist = {&Arg};
  SmallPtrSet<const Value *, 16> Seen = {&Arg};
  while (!Worklist.empty()) {
    const Value *V = Worklist.pop_back_val();
    for (const User *U : V->users()) {
      if (auto *Cast = dyn_cast<AddrSpaceCastInst>(U);
          Cast && Cast->getDestAddressSpace() > 1)
        return true;
      if (isa<GetElementPtrInst, BitCastInst, AddrSpaceCastInst, PHINode,
              SelectInst>(U) &&
          Seen.insert(U).second)
        Worklist.push_back(U);
    }
  }
  return false;
}

// Check that the pass can run the entry function, for either image, and say how
// to call it. Rejects with a warning and changes nothing.
std::optional<EntryCall> checkEntryFunction(Module &M,
                                            InstrumentorIRBuilderTy &IIRB,
                                            StringRef EntryFunctionName,
                                            FunctionSet &Instrumented,
                                            ImageKind Image) {
  EntryCall Entry;
  Entry.EntryFn = M.getFunction(EntryFunctionName);
  Function *EntryFn = Entry.EntryFn;
  auto Reject = [&](const Twine &Message) {
    warn(IIRB.Ctx, Message);
    return std::nullopt;
  };
  // An available_externally body is replaced at link time by code without
  // callbacks, so it counts as a declaration, as for every callee.
  if (!EntryFn || EntryFn->isDeclarationForLinker())
    return Reject("inputgen entry function '" + EntryFunctionName +
                  "' was not found or is only a declaration");
  if (isUnsupportedLibraryCall(*EntryFn))
    return Reject("InputGen GPU does not support '" + EntryFunctionName +
                  "' as the entry function");

  // Structs the entry function receives by value in AMDGPU's forms. With any,
  // both images decide admission alike on a lowered copy of the whole module,
  // which is then dropped with everything lowering added to it: the generate
  // image runs that lowered function, and the replay image the program's own.
  std::optional<ByValueRegions> ByValue = findByValueRegions(
      *EntryFn, [&](const Twine &Message) { warn(IIRB.Ctx, Message); });
  if (!ByValue)
    return std::nullopt;
  Entry.ByValue = std::move(*ByValue);
  if (Entry.ByValue.Regions.empty()) {
    if (!collectInstrumentedFunctions(EntryFn, IIRB, Instrumented))
      return std::nullopt;
  } else {
    ValueToValueMapTy Map;
    std::unique_ptr<Module> Preflight = CloneModule(M, Map);
    auto *CopiedEntry = cast<Function>(Map[EntryFn]);
    Function *Lowered = lowerByValueRegions(*CopiedEntry, Entry.ByValue);
    // Under the entry function's name, as its diagnostics say.
    Lowered->takeName(CopiedEntry);
    FunctionSet Reached;
    if (!collectInstrumentedFunctions(Lowered, IIRB, Reached))
      return std::nullopt;
    std::optional<SmallVector<InputGlobal, 4>> Globals =
        findInputGlobals(*Preflight, Reached, EntryFunctionName);
    if (!Globals)
      return std::nullopt;
    // The same globals of the program's module, by name.
    Entry.PreflightGlobals.emplace();
    for (InputGlobal &Global : *Globals) {
      Global.Global = M.getNamedGlobal(Global.Global->getName());
      Global.PointerReads.clear();
      Entry.PreflightGlobals->push_back(std::move(Global));
    }
    if (Image == ImageKind::Generate) {
      Entry.OriginalFn = EntryFn;
      Entry.EntryFn = lowerByValueRegions(*EntryFn, Entry.ByValue);
      if (!collectInstrumentedFunctions(Entry.EntryFn, IIRB, Instrumented))
        return std::nullopt;
    }
  }

  const Triple &T = M.getTargetTriple();
  if (T.isAMDGPU()) {
    Entry.KernelCallingConv = CallingConv::AMDGPU_KERNEL;
  } else if (T.isNVPTX()) {
    Entry.KernelCallingConv = CallingConv::PTX_Kernel;
  } else {
    return Reject("InputGen GPU objects require AMDGPU or NVPTX, not target '" +
                  T.str() + "'");
  }
  for (Argument &Arg : EntryFn->args())
    if (Arg.hasByValAttr() && castsByValIntoSegment(Arg))
      return Reject("InputGen GPU does not support converting the address of "
                    "a by-value argument of '" +
                    EntryFunctionName +
                    "' into a shared, private or constant pointer");
  // A pointer token is 64 bits, little-endian, and moves by 64-bit offsets.
  const DataLayout &Layout = M.getDataLayout();
  for (unsigned AS : {0u, 1u})
    if (!Layout.isLittleEndian() || Layout.getPointerSizeInBits(AS) != 64 ||
        Layout.getIndexSizeInBits(AS) != 64)
      return Reject("InputGen GPU requires 64-bit little-endian generic and "
                    "global pointers");

  // The replay image may not even declare what the pass adds to it, since the
  // pass leaves everything the module has as it is.
  static constexpr StringLiteral GenerateNames[] = {
      InputGenGPUEntryPointName, SetupName, EntryNameGlobalName};
  ArrayRef<StringLiteral> Reserved = GenerateNames;
  static constexpr StringLiteral ReplayNames[] = {
      ReplaySetupName,    ReplayEntryPointName,  WritePointerFieldsName,
      PrepareReplayName,  StoreReplayResultName, SetupGlobalsName,
      EntryNameGlobalName};
  if (Image == ImageKind::Replay)
    Reserved = ReplayNames;
  for (StringRef Name : Reserved)
    if (M.getNamedValue(Name))
      return Reject("inputgen entry point '" + Name + "' already exists");

  // Pointer target objects are created lazily, by the first load of the pointer
  // field that refers to them.
  const DataLayout &DL = M.getDataLayout();
  Entry.ArgumentBytes = 0;
  SmallVector<uint64_t> Offsets;
  for (Argument &Arg : EntryFn->args()) {
    // A region takes its arguments' place: its pointer comes below.
    if (Entry.ByValue.consumes(Arg.getArgNo())) {
      Offsets.push_back(0);
      continue;
    }
    Type *Ty = Arg.getType();
    if (Ty->isPointerTy() && addressSpaceUse(Ty->getPointerAddressSpace()) !=
                                 AddressSpaceUse::MayBeInput)
      return Reject("InputGen GPU objects require generic or global "
                    "pointer arguments in '" +
                    EntryFunctionName + "'");
    if (!Ty->isPointerTy() && !isSupportedScalarType(Ty, DL))
      return Reject("InputGen GPU objects do not support argument type in '" +
                    EntryFunctionName + "'");

    Entry.ArgumentBytes =
        alignTo(Entry.ArgumentBytes, DL.getABITypeAlign(Ty).value());
    Offsets.push_back(Entry.ArgumentBytes);
    Entry.ArgumentBytes += DL.getTypeStoreSize(Ty).getFixedValue();
  }
  for (unsigned I = 0; I < Entry.ByValue.Regions.size(); ++I) {
    Entry.ArgumentBytes = alignTo(Entry.ArgumentBytes, uint64_t(8));
    Entry.RegionOffsets.push_back(Entry.ArgumentBytes);
    Entry.ArgumentBytes += 8;
  }
  Entry.ArgumentBytes = alignTo(Entry.ArgumentBytes, uint64_t(8));
  // The lowered function takes the kept arguments, then the regions' pointers.
  if (Entry.OriginalFn) {
    for (auto [ArgNo, Offset] : enumerate(Offsets))
      if (!Entry.ByValue.consumes(ArgNo))
        Entry.ArgumentOffsets.push_back(Offset);
    append_range(Entry.ArgumentOffsets, Entry.RegionOffsets);
  } else {
    Entry.ArgumentOffsets = std::move(Offsets);
  }

  Type *RetTy = EntryFn->getReturnType();
  if (!RetTy->isVoidTy() && !isSupportedScalarType(RetTy, DL))
    return Reject("InputGen GPU objects do not support the return type of '" +
                  EntryFunctionName + "'");
  return Entry;
}

// A kernel the launcher starts with the factory, its only argument.
Function *createKernel(Module &M, InstrumentorIRBuilderTy &IIRB, StringRef Name,
                       const EntryCall &Entry) {
  Function *Kernel =
      Function::Create(FunctionType::get(IIRB.VoidTy, {IIRB.PtrTy}, false),
                       GlobalValue::ExternalLinkage, Name, M);
  Kernel->setCallingConv(Entry.KernelCallingConv);
  Kernel->getArg(0)->setName("context");
  return Kernel;
}

// Return from the kernel when preparing the thread's slice gave no argument
// object, before any load dereferences null. The runtime keeps its error for
// the launcher.
void returnIfUnprepared(IRBuilder<> &IRB, Value *ArgumentData) {
  Function *Kernel = IRB.GetInsertBlock()->getParent();
  LLVMContext &Ctx = Kernel->getContext();
  BasicBlock *AbortBB = BasicBlock::Create(Ctx, "inputgen.abort", Kernel);
  BasicBlock *ContinueBB = BasicBlock::Create(Ctx, "inputgen.continue", Kernel);
  IRB.CreateCondBr(IRB.CreateIsNull(ArgumentData), AbortBB, ContinueBB);
  IRB.SetInsertPoint(AbortBB);
  IRB.CreateRetVoid();
  IRB.SetInsertPoint(ContinueBB);
}

// The result of the entry function as the two words the runtime stores: its
// low and high 64 bits in the slice header's canonical form for its kind.
struct ResultWords {
  Value *Low;
  Value *High;
};

// Load the arguments from object zero and call the entry function. Gives the
// call, and in Result the words of its result the launcher prints from the
// kind alone, or nulls for void. IR integers have no sign: an integer of up to
// 64 bits is extended to 64 bits as the return attribute says, and a bool to 0
// or 1, else as signed; its high word is then the sign of that. An i128 gives
// its two halves. A floating-point value keeps its bits, with a zero high word.
CallInst *callEntryFunction(IRBuilder<> &IRB, InstrumentorIRBuilderTy &IIRB,
                            const EntryCall &Entry, Value *ArgumentData,
                            ResultWords &Result) {
  Function *EntryFn = Entry.EntryFn;
  const DataLayout &DL = EntryFn->getDataLayout();
  auto Field = [&](uint64_t Offset) {
    return IRB.CreateInBoundsGEP(IIRB.Int8Ty, ArgumentData,
                                 ConstantInt::get(IIRB.Int64Ty, Offset));
  };
  // Object 0 holds a by-value struct's pointer, an object every thread shares.
  // In the generate image the load names it a by-value object, whose bytes
  // each thread writes in its own slot (loadKind); the replay image passes the
  // pointer, and the call copies, or rebuilds an AMDGPU region's arguments.
  auto LoadByValuePointer = [&](uint64_t Offset, const Twine &Name) {
    LoadInst *Loaded = IRB.CreateLoad(IIRB.PtrTy, Field(Offset), Name);
    Loaded->setMetadata(ByValArgumentMD, MDNode::get(IIRB.Ctx, {}));
    return Loaded;
  };
  // In the replay image, the program's own function takes the regions'
  // structs in AMDGPU's forms, rebuilt from the recorded objects.
  SmallVector<Value *> RegionPointers;
  if (!Entry.OriginalFn)
    for (uint64_t Offset : Entry.RegionOffsets)
      RegionPointers.push_back(LoadByValuePointer(Offset, "inputgen.byvalue"));
  unsigned Kept = EntryFn->arg_size() - Entry.RegionOffsets.size();
  SmallVector<Value *> CallArguments;
  SmallVector<std::pair<unsigned, Type *>> ByRefArguments;
  for (auto [Arg, Offset] : zip(EntryFn->args(), Entry.ArgumentOffsets)) {
    unsigned ArgNo = Arg.getArgNo();
    if (Entry.OriginalFn && ArgNo >= Kept) {
      CallArguments.push_back(LoadByValuePointer(Offset, Arg.getName()));
      continue;
    }
    if (!Entry.OriginalFn && Entry.ByValue.consumes(ArgNo)) {
      unsigned RegionIndex = *Entry.ByValue.RegionOfArg[ArgNo];
      const ByValueRegion &Region = Entry.ByValue.Regions[RegionIndex];
      Value *Object = RegionPointers[RegionIndex];
      if (Region.ByRefArgNo) {
        // A private copy, as a caller passes a struct by reference.
        Type *StructTy = Arg.getParamByRefType();
        Align StructAlign = Arg.getParamAlign().value_or(Align(1));
        IRBuilder<> EntryIRB(&*IRB.GetInsertBlock()
                                   ->getParent()
                                   ->getEntryBlock()
                                   .getFirstInsertionPt());
        AllocaInst *Copy = EntryIRB.CreateAlloca(
            StructTy, DL.getAllocaAddrSpace(), nullptr, Arg.getName());
        Copy->setAlignment(StructAlign);
        IRB.CreateMemCpy(Copy, StructAlign, Object, Align(16), Region.Size);
        CallArguments.push_back(Copy);
        ByRefArguments.push_back({ArgNo, StructTy});
        continue;
      }
      // The argument, or each of its elements the struct holds, from its place
      // in the struct; an element the struct does not hold is zero.
      Value *Rebuilt = Constant::getNullValue(Arg.getType());
      for (const ByValueFragment &Fragment : Region.Fragments) {
        if (Fragment.ArgNo != ArgNo)
          continue;
        Value *Address = IRB.CreateConstInBoundsGEP1_64(IIRB.Int8Ty, Object,
                                                        Fragment.Offset);
        Align FieldAlign = commonAlignment(Align(16), Fragment.Offset);
        if (!Fragment.Element) {
          Rebuilt = IRB.CreateAlignedLoad(Arg.getType(), Address, FieldAlign);
          continue;
        }
        Type *ElementTy = GetElementPtrInst::getTypeAtIndex(
            Arg.getType(), uint64_t(*Fragment.Element));
        Rebuilt = IRB.CreateInsertValue(
            Rebuilt, IRB.CreateAlignedLoad(ElementTy, Address, FieldAlign),
            *Fragment.Element);
      }
      CallArguments.push_back(Rebuilt);
      continue;
    }
    LoadInst *Loaded =
        IRB.CreateLoad(Arg.getType(), Field(Offset), Arg.getName());
    if (Arg.hasByValAttr())
      Loaded->setMetadata(ByValArgumentMD, MDNode::get(IIRB.Ctx, {}));
    CallArguments.push_back(Loaded);
  }

  CallInst *Call =
      IRB.CreateCall(EntryFn->getFunctionType(), EntryFn, CallArguments);
  Call->setCallingConv(EntryFn->getCallingConv());
  for (auto [ArgNo, StructTy] : ByRefArguments) {
    Call->addParamAttr(ArgNo, Attribute::getWithByRefType(IIRB.Ctx, StructTy));
    if (MaybeAlign ParamAlign = EntryFn->getParamAlign(ArgNo))
      Call->addParamAttr(ArgNo,
                         Attribute::getWithAlignment(IIRB.Ctx, *ParamAlign));
  }
  Type *RetTy = EntryFn->getReturnType();
  Result = {nullptr, nullptr};
  if (RetTy->isVoidTy())
    return Call;
  if (RetTy->isFloatingPointTy()) {
    Result.Low = IRB.CreateZExt(
        IRB.CreateBitCast(Call, IRB.getIntNTy(RetTy->getPrimitiveSizeInBits())),
        IIRB.Int64Ty);
    Result.High = ConstantInt::get(IIRB.Int64Ty, 0);
    return Call;
  }
  if (RetTy->isIntegerTy(128)) {
    Result.Low = IRB.CreateTrunc(Call, IIRB.Int64Ty);
    Result.High = IRB.CreateTrunc(IRB.CreateLShr(Call, 64), IIRB.Int64Ty);
    return Call;
  }
  if (RetTy->isIntegerTy(1) || EntryFn->hasRetAttribute(Attribute::ZExt))
    Result.Low = IRB.CreateZExtOrTrunc(Call, IIRB.Int64Ty);
  else
    Result.Low = IRB.CreateSExtOrTrunc(Call, IIRB.Int64Ty);
  Result.High = IRB.CreateAShr(Result.Low, 63);
  return Call;
}

// Build the generate image's kernel, which gives every GPU thread a factory
// slice, loads the arguments from its object zero, and calls the entry
// function.
void createInputGenGPUEntryKernel(Module &M, InstrumentorIRBuilderTy &IIRB,
                                  const EntryCall &Entry,
                                  FunctionSet &Instrumented) {
  Function *EntryPoint =
      createKernel(M, IIRB, InputGenGPUEntryPointName, Entry);
  EntryPoint->addFnAttr("instrument");

  // Use a plain IRBuilder: InstrumentorIRBuilder's bookkeeping skips
  // pass-created instructions, while the scalar argument loads need hooks.
  IRBuilder<> IRB(BasicBlock::Create(IIRB.Ctx, "entry", EntryPoint));

  FunctionCallee PrepareThread = M.getOrInsertFunction(
      "__ig_prepare_thread", IIRB.PtrTy, IIRB.PtrTy, IIRB.Int64Ty);
  Value *ArgumentData =
      IRB.CreateCall(PrepareThread,
                     {EntryPoint->getArg(0),
                      ConstantInt::get(IIRB.Int64Ty, Entry.ArgumentBytes)},
                     "inputgen.arguments");
  returnIfUnprepared(IRB, ArgumentData);

  // The arguments are ordinary loads, so that they are instrumented like any
  // other.
  ResultWords Result;
  callEntryFunction(IRB, IIRB, Entry, ArgumentData, Result);
  if (Result.Low) {
    FunctionCallee StoreResult =
        M.getOrInsertFunction("__ig_store_result", IIRB.VoidTy, IIRB.Int64Ty,
                              IIRB.Int64Ty, IIRB.Int32Ty);
    IRB.CreateCall(
        StoreResult,
        {Result.Low, Result.High, ConstantInt::get(IIRB.Int32Ty,
                                valueKind(Entry.EntryFn->getReturnType()))});
  }
  IRB.CreateRetVoid();

  Instrumented.insert(EntryPoint);
}

// An exported constant global, which the host finds by name on every target.
GlobalVariable *exportConstant(Module &M, Constant *Init, StringRef Name) {
  auto *Global = new GlobalVariable(
      M, Init->getType(), /*isConstant=*/true, GlobalValue::ExternalLinkage,
      Init, Name, nullptr, GlobalValue::NotThreadLocal,
      M.getDataLayout().getDefaultGlobalsAddressSpace());
  Global->setVisibility(GlobalValue::ProtectedVisibility);
  Global->setAlignment(Align(8));
  return Global;
}

// The by-value arguments' slots, as INPUTGEN_GPU_BYVAL_SLOTS_NAME in
// inputgen_gpu_runtime_internal.h describes them: for each by-value argument,
// its offset in object 0, its slot's offset in a thread's slots, and its size,
// or null when the entry function takes nothing by value.
Constant *byValSlotTable(Module &M, const EntryCall &Entry) {
  LLVMContext &Ctx = M.getContext();
  const DataLayout &DL = M.getDataLayout();
  Type *Int64Ty = Type::getInt64Ty(Ctx);
  auto *EntryTy = StructType::get(Ctx, {Int64Ty, Int64Ty, Int64Ty});
  SmallVector<Constant *> Entries;
  uint64_t SlotOffset = 0;
  for (auto [Arg, Offset] : zip(Entry.EntryFn->args(), Entry.ArgumentOffsets)) {
    if (!Arg.hasByValAttr())
      continue;
    uint64_t Size = DL.getTypeAllocSize(Arg.getParamByValType());
    Entries.push_back(ConstantStruct::get(
        EntryTy, {ConstantInt::get(Int64Ty, Offset),
                  ConstantInt::get(Int64Ty, SlotOffset),
                  ConstantInt::get(Int64Ty, Size)}));
    SlotOffset += alignTo(Size, 16);
  }
  for (auto [Region, Offset] :
       zip(Entry.ByValue.Regions, Entry.RegionOffsets)) {
    Entries.push_back(
        ConstantStruct::get(EntryTy, {ConstantInt::get(Int64Ty, Offset),
                                      ConstantInt::get(Int64Ty, SlotOffset),
                                      ConstantInt::get(Int64Ty, Region.Size)}));
    SlotOffset += alignTo(Region.Size, 16);
  }
  if (Entries.empty())
    return nullptr;
  return ConstantArray::get(ArrayType::get(EntryTy, Entries.size()), Entries);
}

// The replay image copies each by-value argument's struct from the object its
// recorded relation names, with no callback to check it, so the host checks
// the record against the image's own by-value arguments first: the image
// carries their table, and always their count, zero when there are none, so
// that a missing table is an error rather than none. Data only: the program's
// functions are not touched.
void emitReplayByValTable(Module &M, const EntryCall &Entry) {
  Constant *Init = byValSlotTable(M, Entry);
  if (Init)
    exportConstant(M, Init, "__ig_byval_slots");
  uint64_t Count = Init ? cast<ArrayType>(Init->getType())->getNumElements() : 0;
  exportConstant(M, ConstantInt::get(Type::getInt32Ty(M.getContext()), Count),
                 "__ig_byval_count");
}

// A thread writes a by-value struct in its own slot, so that its writes stay
// its own, as a by-value parameter's do. The slot table (byValSlotTable) is
// exported for the host, which reserves the slots, and __ig_entry hands it to
// the runtime first. A program that takes nothing by value gets neither.
void emitByValSlots(Module &M, const EntryCall &Entry, Function &EntryPoint) {
  LLVMContext &Ctx = M.getContext();
  Type *Int32Ty = Type::getInt32Ty(Ctx);
  PointerType *PtrTy = PointerType::get(Ctx, 0);
  Constant *Init = byValSlotTable(M, Entry);
  // Without one, the runtime's table stays empty.
  if (!Init)
    return;
  GlobalVariable *Slots = exportConstant(M, Init, "__ig_byval_slots");
  uint64_t Count = cast<ArrayType>(Init->getType())->getNumElements();
  Constant *Table = ConstantExpr::getPointerBitCastOrAddrSpaceCast(Slots, PtrTy);
  FunctionCallee SetSlots = M.getOrInsertFunction(
      "__ig_set_byval_slots", Type::getVoidTy(Ctx), PtrTy, Int32Ty);
  IRBuilder<> IRB(&*EntryPoint.getEntryBlock().getFirstInsertionPt());
  IRB.CreateCall(SetSlots, {Table, ConstantInt::get(Int32Ty, Count)});
}

// Record the entry function's name, NUL-terminated, in the image, so that the
// host can name the program its kernels run.
void emitEntryName(Module &M, const Function &EntryFn) {
  Constant *Init =
      ConstantDataArray::getString(M.getContext(), EntryFn.getName());
  auto *Name = new GlobalVariable(
      M, Init->getType(), /*isConstant=*/true, GlobalValue::ExternalLinkage,
      Init, EntryNameGlobalName, nullptr, GlobalValue::NotThreadLocal,
      M.getDataLayout().getDefaultGlobalsAddressSpace());
  // Exported, so that the host finds it by name on every target.
  Name->setVisibility(GlobalValue::ProtectedVisibility);
}

// The runtime functions the replay kernels call, as the runtime declares them.
FunctionType *replayRuntimeType(InstrumentorIRBuilderTy &IIRB, StringRef Name) {
  if (Name == WritePointerFieldsName)
    return FunctionType::get(IIRB.VoidTy, {IIRB.PtrTy}, false);
  if (Name == SetupGlobalsName)
    return FunctionType::get(IIRB.VoidTy,
                             {IIRB.PtrTy, IIRB.PtrTy, IIRB.Int32Ty}, false);
  if (Name == PrepareReplayName)
    return FunctionType::get(IIRB.PtrTy, {IIRB.PtrTy, IIRB.Int64Ty, IIRB.PtrTy},
                             false);
  assert(Name == StoreReplayResultName && "not a replay runtime function");
  return FunctionType::get(
      IIRB.VoidTy, {IIRB.PtrTy, IIRB.Int64Ty, IIRB.Int64Ty, IIRB.Int32Ty},
      false);
}

FunctionCallee replayRuntimeFunction(Module &M, InstrumentorIRBuilderTy &IIRB,
                                     StringRef Name) {
  return M.getOrInsertFunction(Name, replayRuntimeType(IIRB, Name));
}

// Build the replay image's two kernels. They are all the pass adds to the
// program besides the runtime functions they call: nothing is instrumented.
// Calls __ig_setup_globals with the image's input globals, built on the
// kernel's stack, so that the replay image gains no global: each one's name
// hash, size and generic address, or 0 for NVPTX constant memory, which a
// kernel cannot write and the host writes by name.
void callSetupGlobals(IRBuilder<> &IRB, InstrumentorIRBuilderTy &IIRB,
                      FunctionCallee SetupGlobals, Value *Context,
                      ArrayRef<InputGlobal> Globals) {
  Module &M = *IRB.GetInsertBlock()->getModule();
  auto *EntryTy =
      StructType::get(IIRB.Ctx, {IIRB.Int64Ty, IIRB.Int64Ty, IIRB.PtrTy});
  Value *Table = ConstantPointerNull::get(IIRB.PtrTy);
  if (!Globals.empty()) {
    auto *TableTy = ArrayType::get(EntryTy, Globals.size());
    AllocaInst *Slot =
        IRB.CreateAlloca(TableTy, M.getDataLayout().getAllocaAddrSpace(),
                         nullptr, "inputgen.globals");
    for (auto [Index, Global] : enumerate(Globals)) {
      GlobalVariable *GV = Global.Global;
      bool HostWrites =
          M.getTargetTriple().isNVPTX() && GV->getAddressSpace() == 4;
      Constant *Address =
          HostWrites
              ? ConstantPointerNull::get(IIRB.PtrTy)
              : ConstantExpr::getPointerBitCastOrAddrSpaceCast(GV, IIRB.PtrTy);
      Value *Fields[] = {
          ConstantInt::get(IIRB.Int64Ty, globalNameHash(GV->getName())),
          ConstantInt::get(IIRB.Int64Ty, Global.Size), Address};
      for (unsigned Field = 0; Field < 3; ++Field)
        IRB.CreateStore(
            Fields[Field],
            IRB.CreateInBoundsGEP(
                TableTy, Slot,
                {IRB.getInt32(0), IRB.getInt32(Index), IRB.getInt32(Field)}));
    }
    Table = IRB.CreateAddrSpaceCast(Slot, IIRB.PtrTy);
  }
  IRB.CreateCall(
      SetupGlobals,
      {Context, Table, ConstantInt::get(IIRB.Int32Ty, Globals.size())});
}

void createReplayKernels(Module &M, InstrumentorIRBuilderTy &IIRB,
                         const EntryCall &Entry,
                         ArrayRef<InputGlobal> Globals) {
  Function *Setup = createKernel(M, IIRB, ReplaySetupName, Entry);
  IRBuilder<> SetupIRB(BasicBlock::Create(IIRB.Ctx, "entry", Setup));
  // A program without input globals has nothing to set up.
  if (!Globals.empty())
    callSetupGlobals(SetupIRB, IIRB,
                     replayRuntimeFunction(M, IIRB, SetupGlobalsName),
                     Setup->getArg(0), Globals);
  SetupIRB.CreateCall(replayRuntimeFunction(M, IIRB, WritePointerFieldsName),
                      {Setup->getArg(0)});
  SetupIRB.CreateRetVoid();

  Function *EntryPoint = createKernel(M, IIRB, ReplayEntryPointName, Entry);
  IRBuilder<> IRB(BasicBlock::Create(IIRB.Ctx, "entry", EntryPoint));

  // The runtime gives the kernel its slice before the program runs, so that
  // storing the result afterwards does not depend on anything the unchecked
  // program can overwrite.
  AllocaInst *SliceSlot =
      IRB.CreateAlloca(IIRB.PtrTy, nullptr, "inputgen.slice");
  Value *ArgumentData =
      IRB.CreateCall(replayRuntimeFunction(M, IIRB, PrepareReplayName),
                     {EntryPoint->getArg(0),
                      ConstantInt::get(IIRB.Int64Ty, Entry.ArgumentBytes),
                      IRB.CreateAddrSpaceCast(SliceSlot, IIRB.PtrTy)},
                     "inputgen.arguments");
  returnIfUnprepared(IRB, ArgumentData);

  // Keep the program's function as it is: a later optimization must not merge
  // it into the kernel.
  ResultWords Result;
  callEntryFunction(IRB, IIRB, Entry, ArgumentData, Result)
      ->addFnAttr(Attribute::NoInline);
  if (Result.Low) {
    IRB.CreateCall(
        replayRuntimeFunction(M, IIRB, StoreReplayResultName),
        {IRB.CreateLoad(IIRB.PtrTy, SliceSlot), Result.Low, Result.High,
         ConstantInt::get(IIRB.Int32Ty,
                          valueKind(Entry.EntryFn->getReturnType()))});
  }
  IRB.CreateRetVoid();
}

// The replay kernels' runtime functions, and the functions those call, found in
// the runtime bitcode. The module linker is not used to bring them in: it also
// merges module flags and named metadata into the program's module and defines
// whatever else of the runtime that module happens to declare. These functions
// are copied instead, and nothing the program's module has is touched.
class ReplayRuntime {
public:
  // Read the runtime and find the functions. False, after a diagnostic, if the
  // file cannot be read or holds something that cannot be copied.
  bool load(Module &M, InstrumentorIRBuilderTy &IIRB, bool StoresResult,
            bool SetsUpGlobals) {
    if (InputGenGPURuntimeBitcode.empty())
      return true;
    SMDiagnostic Err;
    Runtime = parseIRFile(InputGenGPURuntimeBitcode, Err, M.getContext());
    if (!Runtime)
      return error(M, "failed to parse runtime bitcode file '" +
                          InputGenGPURuntimeBitcode + "': " + Err.getMessage());
    // The triples must be compatible as the IR linker, which builds the
    // generate image, judges them: an AMDGPU runtime built for no particular
    // processor serves a program built for one, whose triple then names it
    // (amdgpu9.0a-amd-amdhsa for gfx90a).
    if ((!Runtime->getTargetTriple().empty() &&
         !Runtime->getTargetTriple().isCompatibleWith(M.getTargetTriple())) ||
        (!Runtime->getDataLayout().isDefault() &&
         Runtime->getDataLayout() != M.getDataLayout()))
      return error(M, "runtime bitcode file '" + InputGenGPURuntimeBitcode +
                          "' is for another target: '" +
                          Runtime->getTargetTriple().str() + "' with '" +
                          Runtime->getDataLayoutStr() + "', the program '" +
                          M.getTargetTriple().str() + "' with '" +
                          M.getDataLayoutStr() + "'");
    // The program's module gets no debug info it did not have.
    StripDebugInfo(*Runtime);

    for (StringRef Name : {SetupGlobalsName, WritePointerFieldsName,
                           PrepareReplayName, StoreReplayResultName}) {
      // A program without input globals needs no setup of them.
      if (Name == SetupGlobalsName && !SetsUpGlobals)
        continue;
      Function *Root = Runtime->getFunction(Name);
      if (!Root || Root->isDeclaration() ||
          Root->getFunctionType() != replayRuntimeType(IIRB, Name))
        return error(M, "runtime bitcode file '" + InputGenGPURuntimeBitcode +
                            "' does not define '" + Name +
                            "' as the replay image calls it");
      // A program without a result has no call that stores one.
      if (Name != StoreReplayResultName || StoresResult)
        Functions.insert(Root);
    }
    NumCalled = Functions.size();
    // The set grows during this walk, so index it rather than iterate.
    for (size_t Index = 0; Index < Functions.size(); ++Index) {
      SmallVector<const Value *> Worklist;
      SmallPtrSet<const Value *, 16> Seen;
      for (const Instruction &I : instructions(Functions[Index]))
        Worklist.append(I.value_op_begin(), I.value_op_end());
      while (!Worklist.empty()) {
        const Value *V = Worklist.pop_back_val();
        if (!isa<Constant>(V) || !Seen.insert(V).second)
          continue;
        auto *Global = dyn_cast<GlobalValue>(V);
        if (!Global) {
          Worklist.append(cast<Constant>(V)->value_op_begin(),
                          cast<Constant>(V)->value_op_end());
          continue;
        }
        auto *Fn = dyn_cast<Function>(Global);
        // The functions may use neither state of the runtime's own, which
        // every thread of the launch would share, nor anything outside it.
        if (!Fn || (Fn->isDeclaration() && !Fn->isIntrinsic()))
          return error(M, "runtime function '" + Functions[Index]->getName() +
                              "' of the replay image uses '" +
                              Global->getName() +
                              "', which is not a function of the runtime");
        if (!Fn->isDeclaration())
          Functions.insert(const_cast<Function *>(Fn));
        else
          Intrinsics.insert(Fn);
      }
    }
    return true;
  }

  // Copy the functions into M, which declares the three it calls.
  void copyInto(Module &M) {
    ValueToValueMapTy VMap;
    for (const Function *Intrinsic : Intrinsics)
      VMap[Intrinsic] = M.getOrInsertFunction(Intrinsic->getName(),
                                              Intrinsic->getFunctionType(),
                                              Intrinsic->getAttributes())
                            .getCallee();
    // Those the kernels call, and so declared, come first. Any other is a
    // helper only they reach: it becomes internal, under a name the module does
    // not use.
    for (auto [Index, Fn] : enumerate(Functions))
      VMap[Fn] = Index < NumCalled
                     ? M.getFunction(Fn->getName())
                     : Function::Create(
                           Fn->getFunctionType(), GlobalValue::InternalLinkage,
                           Fn->getAddressSpace(), Fn->getName(), &M);
    for (Function *Fn : Functions) {
      Function *Copy = cast<Function>(VMap[Fn]);
      for (auto [Arg, CopyArg] : zip(Fn->args(), Copy->args())) {
        CopyArg.setName(Arg.getName());
        VMap[&Arg] = &CopyArg;
      }
      // Not CloneFunctionInto, which would also give the module a list of
      // debug info compile units.
      SmallVector<ReturnInst *, 8> Returns;
      CloneFunctionAttributesInto(Copy, Fn, VMap, /*ModuleLevelChanges=*/true);
      CloneFunctionMetadataInto(*Copy, *Fn, VMap, RF_None);
      CloneFunctionBodyInto(*Copy, *Fn, VMap, RF_None, Returns);
      if (Copy->hasLocalLinkage()) {
        Copy->setVisibility(GlobalValue::DefaultVisibility);
        Copy->setDSOLocal(true);
      }
    }
  }

private:
  bool error(Module &M, const Twine &Message) {
    M.getContext().diagnose(DiagnosticInfoInstrumentation(Message, DS_Error));
    return false;
  }

  std::unique_ptr<Module> Runtime;
  SetVector<Function *> Functions;
  size_t NumCalled = 0;
  SmallSetVector<const Function *, 8> Intrinsics;
};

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

  // A load whose value the program may only hold in an interval is drawn and
  // checked in that interval, as a legal hint: its candidates in the interval,
  // else the interval itself. Any other value would be one the program never
  // holds there, such as a C bool of 12, which an optimized read's !range makes
  // poison. The bound is the whole interval, not the comparison's part of it,
  // since the program may store any value of the interval there. A byte that
  // clang's -O0 code only reads as a truth value draws 0 or 1 but is not
  // checked: with no TBAA type it may be a char holding any value.
  ValueHint hintFor(Value &V) const {
    auto *Load = dyn_cast<LoadInst>(&V);
    ValueHint Hint = Hints.lookup(Load);
    if (!Load)
      return Hint;
    // Another thread may store to an atomic load's bytes outside the
    // runtime's lock, so the runtime does not read them to check the value:
    // the interval only bounds what is drawn, and the generate image drops
    // the load's !range (dropAtomicRanges).
    if (isBoolTyped(*Load) && !Load->getType()->isIntegerTy(8)) {
      ValueHint Bytes;
      if (Load->isAtomic()) {
        Bytes.Min = 0;
        Bytes.Max = 1;
        Bytes.Exact = true;
      } else {
        Bytes.BoolBytes = true;
      }
      return Bytes;
    }
    if (std::optional<std::pair<int64_t, int64_t>> Interval =
            legalInterval(*Load)) {
      auto [Min, Max] = *Interval;
      erase_if(Hint.Candidates,
               [&](int64_t C) { return C < Min || C > Max; });
      Hint.Min = Min;
      Hint.Max = Max;
      Hint.Exact = true;
      Hint.Legal = !Load->isAtomic();
      Hint.Bound = Hint.Ascending = false;
      return Hint;
    }
    if (isUntypedTruthByte(*Load)) {
      ValueHint Truth;
      Truth.Min = 0;
      Truth.Max = 1;
      Truth.Exact = true;
      return Truth;
    }
    return Hint;
  }

  // Whether a load's TBAA type is clang's C or C++ bool.
  static bool isBoolTyped(LoadInst &Load) {
    const MDNode *TBAAType =
        tbaaAccessType(Load.getMetadata(LLVMContext::MD_tbaa));
    return TBAAType &&
           (tbaaName(TBAAType) == "_Bool" || tbaaName(TBAAType) == "bool");
  }

  // The values a load may give the program, as a signed interval of its
  // stored bytes: one piece of its !range, the one holding 0 or else the
  // lowest, read unsigned when the piece fits that way (an i1, a byte of 100
  // to 200) and signed otherwise; and 0 to 1 for an i1 and a byte that clang's
  // TBAA calls a bool (an optimized copy's field keeps only that, and code
  // after it may assume 0 or 1). A byte with a TBAA type that is no bool, as a
  // char, keeps all its values.
  static std::optional<std::pair<int64_t, int64_t>>
  legalInterval(LoadInst &Load) {
    Type *Ty = Load.getType();
    if (!Ty->isIntegerTy() || Ty->getIntegerBitWidth() > 64)
      return std::nullopt;
    const DataLayout &DL = Load.getDataLayout();
    int64_t Highest = std::numeric_limits<int64_t>::max();
    if (uint64_t Bits = DL.getTypeStoreSizeInBits(Ty); Bits < 64)
      Highest = (int64_t(1) << (Bits - 1)) - 1;
    if (MDNode *Range = Load.getMetadata(LLVMContext::MD_range)) {
      std::optional<ConstantRange> Chosen;
      for (unsigned I = 0; I + 1 < Range->getNumOperands(); I += 2) {
        ConstantRange Piece(
            mdconst::extract<ConstantInt>(Range->getOperand(I))->getValue(),
            mdconst::extract<ConstantInt>(Range->getOperand(I + 1))->getValue());
        if (Piece.contains(APInt::getZero(Piece.getBitWidth()))) {
          Chosen = Piece;
          break;
        }
        if (!Chosen || Piece.getUnsignedMin().ult(Chosen->getUnsignedMin()))
          Chosen = Piece;
      }
      if (!Chosen)
        return std::nullopt;
      if (!Chosen->isWrappedSet() &&
          Chosen->getUnsignedMin().ule(uint64_t(Highest)))
        return std::make_pair(
            int64_t(Chosen->getUnsignedMin().getZExtValue()),
            int64_t(std::min<uint64_t>(Chosen->getUnsignedMax().getZExtValue(),
                                       uint64_t(Highest))));
      if (!Chosen->isSignWrappedSet() && Ty->getIntegerBitWidth() > 1)
        return std::make_pair(Chosen->getSignedMin().getSExtValue(),
                              Chosen->getSignedMax().getSExtValue());
      return std::nullopt;
    }
    if (Ty->isIntegerTy(1) || (Ty->isIntegerTy(8) && isBoolTyped(Load)))
      return std::make_pair(int64_t(0), int64_t(1));
    return std::nullopt;
  }

  // Whether a load is a byte with no TBAA type that the program only reads as
  // a truth value, truncated to i1 or compared with zero: how clang reads a C
  // bool at -O0, and also a char tested against zero.
  static bool isUntypedTruthByte(LoadInst &Load) {
    auto IsTruthTest = [](User *U) {
      if (auto *Trunc = dyn_cast<TruncInst>(U))
        return Trunc->getType()->isIntegerTy(1);
      auto *Cmp = dyn_cast<ICmpInst>(U);
      return Cmp && Cmp->isEquality() && match(Cmp->getOperand(1), m_Zero());
    };
    return Load.getType()->isIntegerTy(8) &&
           !Load.getMetadata(LLVMContext::MD_tbaa) && !Load.use_empty() &&
           all_of(Load.users(), IsTruthTest);
  }

  // The generic address of a constant array of the load's candidates, one per
  // distinct list in the module, or null if it has none. The array is global
  // (AS1) memory, which the runtime reads and the pass never instruments.
  Constant *candidateList(LoadInst &Load, PointerType &Ty) {
    ValueHint Hint = hintFor(Load);
    if (Hint.Candidates.empty())
      return ConstantPointerNull::get(&Ty);
    std::vector<int64_t> Values(Hint.Candidates.begin(), Hint.Candidates.end());
    Constant *&List = CandidateLists[Values];
    if (!List) {
      Module &M = *Load.getModule();
      Constant *Init =
          ConstantDataArray::get(M.getContext(), ArrayRef<int64_t>(Values));
      auto *Global = new GlobalVariable(
          M, Init->getType(), /*isConstant=*/true, GlobalValue::PrivateLinkage,
          Init, "inputgen.candidates", nullptr,
          GlobalValue::NotThreadLocal, /*AddressSpace=*/1);
      Global->setUnnamedAddr(GlobalValue::UnnamedAddr::Global);
      Global->setAlignment(Align(8));
      List = ConstantExpr::getAddrSpaceCast(Global, &Ty);
    }
    return List;
  }

  // The arguments are __ig_pre_load's and __ig_pre_store's parameters, in
  // order.
  template <typename IO> void addMemoryCallback(InstrumentorIRBuilderTy &IIRB) {
    auto *Callback = InstrumentationConfig::allocate<IO>(
        InstrumentationLocation::INSTRUCTION_PRE);
    Callback->CB = [this](Value &V) {
      return isInstrumentedAccess(cast<Instruction>(V), Instrumented);
    };
    // A global pointer reaches the callback through castKeepingTokens, so a
    // token keeps its bits; what the callback returns is a real address.
    auto GetPointer = [](Value &V, Type &Ty, InstrumentationConfig &IConf,
                         InstrumentorIRBuilderTy &IIRB) -> Value * {
      return castKeepingTokens(IIRB.IRB, IO::getPointer(V, Ty, IConf, IIRB),
                               &Ty);
    };
    Callback->IRTArgs = {
        IRTArg(IIRB.PtrTy, "pointer", "The accessed pointer.",
               IRTArg::REPLACABLE, GetPointer, IO::setPointer),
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
        // Only an integer can be an element of an ascending array, or have an
        // exact hint; the two never come together.
        ValueHint Hint = hintFor(V);
        if (Kind == IntegerKind && Hint.BoolBytes)
          Kind |= BoolBytesKind;
        else if (Kind == IntegerKind && Hint.Ascending)
          Kind |= AscendingKind;
        else if (Kind == IntegerKind && Hint.Exact)
          Kind |= ExactHintKind | (Hint.Legal ? LegalKind : 0);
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
      Callback->IRTArgs.push_back(IRTArg(
          IIRB.PtrTy, "candidates", "The values the load is compared against.",
          IRTArg::NONE,
          [this](Value &V, Type &Ty, InstrumentationConfig &,
                 InstrumentorIRBuilderTy &) -> Value * {
            return candidateList(cast<LoadInst>(V), cast<PointerType>(Ty));
          }));
      Callback->IRTArgs.push_back(IRTArg(
          IIRB.Int32Ty, "candidate_count", "The number of candidates.",
          IRTArg::NONE,
          [this](Value &V, Type &Ty, InstrumentationConfig &,
                 InstrumentorIRBuilderTy &) -> Value * {
            return ConstantInt::get(&Ty, hintFor(V).Candidates.size());
          }));
    }
    addChoice(*Callback, IIRB.Ctx);
  }

  FunctionSet &Instrumented;
  const HintMap &Hints;
  std::map<std::vector<int64_t>, Constant *> CandidateLists;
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

// Replace each vector access admission accepted for splitting
// (isSplitVectorAccess, collected before attributes were dropped) by one access
// per element, in increasing order, so that each element gets its scalar or
// pointer callback and draws its own value. A load rebuilds the vector with
// insertelement; a store takes each element with extractelement. Every element
// access keeps the vector access's metadata, all of which applies per element
// (splittableVectorElement). Plain IRBuilder, as in lowerTypedCopies.
void splitVectorAccesses(ArrayRef<Instruction *> Accesses) {
  for (Instruction *I : Accesses) {
    Type *ElementTy = splittableVectorElement(*I);
    assert(ElementTy && "only splittable accesses are collected");
    auto *VecTy = cast<FixedVectorType>(getLoadStoreType(I));
    const DataLayout &DL = I->getDataLayout();
    uint64_t ElementSize = DL.getTypeStoreSize(ElementTy).getFixedValue();
    Value *Pointer = getLoadStorePointerOperand(I);
    Align VecAlign = getLoadStoreAlignment(I);
    SmallVector<std::pair<unsigned, MDNode *>> MDs;
    I->getAllMetadataOtherThanDebugLoc(MDs);
    IRBuilder<> Builder(I);
    auto ElementAt = [&](unsigned Index) {
      uint64_t Offset = Index * ElementSize;
      return Offset ? Builder.CreateConstGEP1_64(Builder.getInt8Ty(), Pointer,
                                                 Offset)
                    : Pointer;
    };
    auto CopyMetadata = [&](Instruction *Element) {
      for (const auto &[Kind, Node] : MDs)
        Element->setMetadata(Kind, Node);
    };
    if (auto *Load = dyn_cast<LoadInst>(I)) {
      Value *Vector = PoisonValue::get(VecTy);
      for (unsigned Index = 0; Index < VecTy->getNumElements(); ++Index) {
        LoadInst *Element = Builder.CreateAlignedLoad(
            ElementTy, ElementAt(Index),
            commonAlignment(VecAlign, Index * ElementSize));
        CopyMetadata(Element);
        Vector = Builder.CreateInsertElement(Vector, Element, Index);
      }
      Vector->takeName(Load);
      Load->replaceAllUsesWith(Vector);
    } else {
      auto *Store = cast<StoreInst>(I);
      for (unsigned Index = 0; Index < VecTy->getNumElements(); ++Index) {
        StoreInst *Element = Builder.CreateAlignedStore(
            Builder.CreateExtractElement(Store->getValueOperand(), Index),
            ElementAt(Index), commonAlignment(VecAlign, Index * ElementSize));
        CopyMetadata(Element);
      }
    }
    I->eraseFromParent();
  }
}

constexpr StringLiteral MemsetName = "__ig_memset";

// Each memset of memory that may be input becomes __ig_memset, which takes
// the generic address, the real address space, the byte, the length, the
// alignment and whether it is volatile, and writes the range itself: an
// object's range may lie in pieces apart in the pool, which no one address of
// the program's own memset reaches. It writes nothing on an error, and error
// propagation stops the caller after it.
void addMemsetCallbacks(Module &M, FunctionSet &Instrumented) {
  LLVMContext &Ctx = M.getContext();
  Type *PtrTy = PointerType::get(Ctx, 0);
  Type *Int32Ty = Type::getInt32Ty(Ctx), *Int64Ty = Type::getInt64Ty(Ctx);
  FunctionCallee Fill =
      M.getOrInsertFunction(MemsetName, Type::getVoidTy(Ctx), PtrTy, Int32Ty,
                            Int32Ty, Int64Ty, Int64Ty, Int32Ty);
  for (Function *Fn : Instrumented) {
    SmallVector<MemSetInst *> Memsets;
    for (Instruction &I : instructions(Fn))
      if (isInstrumentedMemset(I, Instrumented))
        Memsets.push_back(cast<MemSetInst>(&I));
    for (MemSetInst *Memset : Memsets) {
      IRBuilder<> Builder(Memset);
      Value *Dest = Memset->getRawDest();
      Builder.CreateCall(
          Fill, {castKeepingTokens(Builder, Dest, PtrTy),
                 Builder.getInt32(Dest->getType()->getPointerAddressSpace()),
                 Builder.CreateZExt(Memset->getValue(), Int32Ty),
                 Builder.CreateZExt(Memset->getLength(), Int64Ty),
                 Builder.getInt64(Memset->getDestAlign().valueOrOne().value()),
                 Builder.getInt32(Memset->isVolatile())});
      Memset->eraseFromParent();
    }
  }
}

// Whether I is a call of __ig_memset, which may report an error.
bool isMemsetCall(const Instruction &I) {
  auto *Call = dyn_cast<CallInst>(&I);
  return Call && Call->getCalledFunction() &&
         Call->getCalledFunction()->getName() == MemsetName;
}

// The program's own casts between the generic and global address spaces of a
// pointer that may be a token keep its bits (castKeepingTokens): PTX defines
// cvta only for real addresses.
void convertProgramCasts(FunctionSet &Instrumented) {
  for (Function *Fn : Instrumented) {
    SmallVector<AddrSpaceCastInst *> Casts;
    for (Instruction &I : instructions(Fn))
      if (auto *Cast = dyn_cast<AddrSpaceCastInst>(&I);
          Cast && !Cast->getType()->isVectorTy() &&
          Cast->getSrcAddressSpace() <= 1 && Cast->getDestAddressSpace() <= 1 &&
          mayBeFactoryMemory(Cast->getPointerOperand()))
        Casts.push_back(Cast);
    for (AddrSpaceCastInst *Cast : Casts) {
      IRBuilder<> Builder(Cast);
      Value *Kept =
          castKeepingTokens(Builder, Cast->getPointerOperand(), Cast->getType());
      Kept->takeName(Cast);
      Cast->replaceAllUsesWith(Kept);
      Cast->eraseFromParent();
    }
  }
}

// The copy a byval argument of the entry function implies runs in the call's
// lowering, with no callback, from object 0's pointer. In the generate image
// the function takes the object itself instead: it reads and writes the struct
// through its pointer, with callbacks, and the object is private to the entry
// kernel's call, so a by-value copy's semantics are kept. Every call site
// loses the attribute too; the program's own kernels never run in the generate
// image, and admission rejects any other call of the entry function. The
// replay image keeps the attribute and copies the recorded bytes natively.
void dropEntryByVal(Function &EntryFn) {
  for (Argument &Arg : EntryFn.args()) {
    if (!Arg.hasByValAttr())
      continue;
    unsigned ArgNo = Arg.getArgNo();
    EntryFn.removeParamAttr(ArgNo, Attribute::ByVal);
    for (User *U : EntryFn.users())
      if (auto *Call = dyn_cast<CallBase>(U);
          Call && Call->getCalledFunction() == &EntryFn)
        Call->removeParamAttr(ArgNo, Attribute::ByVal);
  }
}

constexpr StringLiteral SegmentCheckName = "__ig_check_segment_cast";

// A factory pointer is never in shared, private or constant memory, so a
// conversion of one into such an address space, by addrspacecast of a pointer
// that may be input or by inttoptr of a 64-bit integer, first asks the runtime,
// which reports error 7 for a token; so does a 64-bit pointer of such an
// address space read from generic or global memory, once read. The error branch then skips the
// conversion's uses (addInputGenGPUErrorPropagation).
void addSegmentCastChecks(Module &M, FunctionSet &Instrumented) {
  LLVMContext &Ctx = M.getContext();
  Type *PtrTy = PointerType::get(Ctx, 0);
  FunctionCallee Check = M.getOrInsertFunction(
      SegmentCheckName, Type::getVoidTy(Ctx), PtrTy);
  for (Function *Fn : Instrumented) {
    SmallVector<Instruction *> Casts;
    SmallVector<LoadInst *> Loaded;
    for (Instruction &I : instructions(Fn)) {
      if (auto *Cast = dyn_cast<AddrSpaceCastInst>(&I);
          Cast && !Cast->getType()->isVectorTy() &&
          Cast->getSrcAddressSpace() <= 1 && Cast->getDestAddressSpace() > 1 &&
          mayBeFactoryMemory(Cast->getPointerOperand()))
        Casts.push_back(Cast);
      if (auto *IntToPtr = dyn_cast<IntToPtrInst>(&I);
          IntToPtr && !IntToPtr->getType()->isVectorTy() &&
          IntToPtr->getAddressSpace() > 1 &&
          IntToPtr->getOperand(0)->getType()->isIntegerTy(64))
        Casts.push_back(IntToPtr);
      // A 64-bit segment pointer read back from memory may hold a token's
      // bits, as when a struct with such a field is copied from input as an
      // integer; it is checked once read, before any use.
      if (auto *Load = dyn_cast<LoadInst>(&I);
          Load && Load->getType()->isPointerTy() &&
          Load->getPointerAddressSpace() <= 1 &&
          Load->getType()->getPointerAddressSpace() > 1 &&
          M.getDataLayout().getPointerSizeInBits(
              Load->getType()->getPointerAddressSpace()) == 64)
        Loaded.push_back(Load);
    }
    for (Instruction *Cast : Casts) {
      IRBuilder<> Builder(Cast);
      Value *Source = Cast->getOperand(0);
      Builder.CreateCall(Check, {Source->getType()->isPointerTy()
                                     ? castKeepingTokens(Builder, Source, PtrTy)
                                     : Builder.CreateIntToPtr(Source, PtrTy)});
    }
    for (LoadInst *Load : Loaded) {
      IRBuilder<> Builder(Load->getNextNode());
      Builder.CreateCall(Check, {Builder.CreateIntToPtr(
                                    Builder.CreatePtrToInt(Load,
                                                           Builder.getInt64Ty()),
                                    PtrTy)});
    }
  }
}

bool isSegmentCastCheck(const Instruction &I) {
  auto *Call = dyn_cast<CallInst>(&I);
  Function *Callee = Call ? Call->getCalledFunction() : nullptr;
  return Callee && Callee->getName() == SegmentCheckName;
}

// What a pointer token, or the null or zero the error path returns, breaks in
// the generate image. A token is no address, so nothing is dereferenceable or
// initialized through it; the error path returns zero or null, whatever the
// function promised of its result, and returns where a function promised not
// to. Parameters keep align and nonnull, which hold of tokens.
void dropTokenPromises(Function &Fn) {
  AttributeMask ParamMask, RetMask;
  // sret and byref imply dereferenceable storage too; every instrumented
  // function and every call of one loses them alike, so caller and callee
  // still agree.
  for (Attribute::AttrKind Kind :
       {Attribute::Dereferenceable, Attribute::DereferenceableOrNull,
        Attribute::Initializes, Attribute::Returned, Attribute::StructRet,
        Attribute::ByRef})
    ParamMask.addAttribute(Kind);
  for (Attribute::AttrKind Kind :
       {Attribute::Dereferenceable, Attribute::DereferenceableOrNull,
        Attribute::NonNull, Attribute::NoUndef, Attribute::Range,
        Attribute::Alignment, Attribute::NoFPClass})
    RetMask.addAttribute(Kind);
  auto Drop = [&](auto &Target, FunctionType *Ty) {
    for (unsigned ArgNo = 0; ArgNo < Ty->getNumParams(); ++ArgNo)
      Target.removeParamAttrs(ArgNo, ParamMask);
    Target.removeRetAttrs(RetMask);
    Target.removeFnAttr(Attribute::NoReturn);
  };
  auto DropCall = [&](CallBase &Call) {
    Drop(Call, Call.getFunctionType());
    for (unsigned Kind : {LLVMContext::MD_range, LLVMContext::MD_nonnull,
                          LLVMContext::MD_noundef})
      Call.setMetadata(Kind, nullptr);
  };
  Drop(Fn, Fn.getFunctionType());
  for (User *U : Fn.users())
    if (auto *Call = dyn_cast<CallBase>(U);
        Call && Call->getCalledFunction() == &Fn)
      DropCall(*Call);

  SmallVector<AssumeInst *> Assumes;
  for (Instruction &I : instructions(Fn)) {
    if (isa<LoadInst, IntToPtrInst>(I)) {
      I.setMetadata(LLVMContext::MD_dereferenceable, nullptr);
      I.setMetadata(LLVMContext::MD_dereferenceable_or_null, nullptr);
    }
    // An indirect call reaches only instrumented functions.
    if (auto *Call = dyn_cast<CallBase>(&I);
        Call && !Call->getCalledFunction() && !Call->isInlineAsm())
      DropCall(*Call);
    if (auto *Assume = dyn_cast<AssumeInst>(&I))
      Assumes.push_back(Assume);
  }
  for (AssumeInst *Assume : Assumes) {
    SmallVector<OperandBundleDef> Kept;
    for (unsigned Index = 0; Index < Assume->getNumOperandBundles(); ++Index) {
      OperandBundleUse Bundle = Assume->getOperandBundleAt(Index);
      if (Bundle.getTagName() != "dereferenceable" &&
          Bundle.getTagName() != "dereferenceable_or_null")
        Kept.emplace_back(Bundle);
    }
    if (Kept.size() == Assume->getNumOperandBundles())
      continue;
    CallInst *Replacement =
        CallInst::Create(Assume, Kept, Assume->getIterator());
    Replacement->takeName(Assume);
    Assume->replaceAllUsesWith(Replacement);
    Assume->eraseFromParent();
  }
}

// The object behind a token is only 16-byte aligned, while the token is
// aligned as its offset, so an access through a callback's result claims at
// most 16 bytes of alignment. The callback checks the original alignment on
// the offset.
void capCheckedAlignment(FunctionSet &Instrumented) {
  const Align Max(16);
  auto IsCallbackResult = [](Value *Pointer) {
    auto *Call = dyn_cast<CallInst>(Pointer->stripPointerCasts());
    Function *Callee = Call ? Call->getCalledFunction() : nullptr;
    return Callee && Callee->getName().starts_with("__ig_pre_");
  };
  for (Function *Fn : Instrumented)
    for (Instruction &I : instructions(Fn)) {
      if (auto *Load = dyn_cast<LoadInst>(&I)) {
        if (IsCallbackResult(Load->getPointerOperand()) &&
            Load->getAlign() > Max)
          Load->setAlignment(Max);
      } else if (auto *Store = dyn_cast<StoreInst>(&I)) {
        if (IsCallbackResult(Store->getPointerOperand()) &&
            Store->getAlign() > Max)
          Store->setAlignment(Max);
      } else if (auto *RMW = dyn_cast<AtomicRMWInst>(&I)) {
        if (IsCallbackResult(RMW->getPointerOperand()) && RMW->getAlign() > Max)
          RMW->setAlignment(Max);
      } else if (auto *CmpXchg = dyn_cast<AtomicCmpXchgInst>(&I)) {
        if (IsCallbackResult(CmpXchg->getPointerOperand()) &&
            CmpXchg->getAlign() > Max)
          CmpXchg->setAlignment(Max);
      } else if (auto *Memset = dyn_cast<MemSetInst>(&I)) {
        if (IsCallbackResult(Memset->getRawDest()) &&
            Memset->getDestAlign().valueOrOne() > Max)
          Memset->setDestAlignment(Max);
      }
    }
}

// Give each atomicrmw and cmpxchg of memory that may be input __ig_pre_load,
// as a load of the value it reads, and let it access memory through the
// returned generic pointer, as the Instrumentor does for loads. After the
// callback no byte the atomic accesses is unseen, so what it writes needs no
// callback, and a cmpxchg that fails writes nothing. No hint and no
// candidates: the analysis follows loads only.
void addAtomicCallbacks(Module &M, FunctionSet &Instrumented) {
  LLVMContext &Ctx = M.getContext();
  Type *PtrTy = PointerType::get(Ctx, 0);
  Type *Int64Ty = Type::getInt64Ty(Ctx);
  Type *Int32Ty = Type::getInt32Ty(Ctx);
  FunctionCallee PreLoad =
      M.getOrInsertFunction("__ig_pre_load", PtrTy, PtrTy, Int32Ty, Int64Ty,
                            Int64Ty, Int32Ty, Int64Ty, Int64Ty, PtrTy, Int32Ty);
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
          {castKeepingTokens(Builder, Pointer, PtrTy),
           Builder.getInt32(Pointer->getType()->getPointerAddressSpace()),
           Builder.getInt64(DL.getTypeStoreSize(Ty).getFixedValue()),
           Builder.getInt64(Alignment.value()), Builder.getInt32(valueKind(Ty)),
           Builder.getInt64(std::numeric_limits<int64_t>::min()),
           Builder.getInt64(std::numeric_limits<int64_t>::max()),
           ConstantPointerNull::get(cast<PointerType>(PtrTy)),
           Builder.getInt32(0)});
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
// Whether a call may run an instrumented function, which may raise an error: a
// direct call of one, or an indirect call, whose program callees are
// instrumented (collectInstrumentedFunctions).
bool mayCallInstrumented(const CallBase &Call,
                         const FunctionSet &Instrumented) {
  if (Function *Callee = Call.getCalledFunction())
    return Instrumented.contains(Callee);
  return !Call.isInlineAsm();
}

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
      } else if (isGlobalPointerCheck(I) || isSegmentCastCheck(I) ||
                 isMemsetCall(I)) {
        Guarded.push_back(I.getNextNode());
      } else if (isInstrumentedMemset(I, Instrumented) ||
                 isInstrumentedAtomic(I, Instrumented)) {
        Guarded.push_back(&I);
      } else if (auto *Call = dyn_cast<CallInst>(&I)) {
        // A musttail call must be followed by its ret, so it gets no check.
        // Nothing is lost: the caller returns at once, and its own caller, or
        // __ig_entry after the entry function, checks the error.
        if (mayCallInstrumented(*Call, Instrumented) && !Call->isMustTailCall())
          Guarded.push_back(Call->getNextNode());
      } else if (auto *Invoke = dyn_cast<InvokeInst>(&I)) {
        if (mayCallInstrumented(*Invoke, Instrumented))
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
  std::optional<EntryCall> Entry = checkEntryFunction(
      M, IIRB, InputGenGPUEntryFunction, Instrumented, InputGenGPUImage);
  if (!Entry)
    return PreservedAnalyses::all();
  // Both images find the same input globals, so they reject the same programs.
  // With by-value regions, the replay image takes those admission found on the
  // lowered copy, as the generate image finds them on its lowered module.
  std::optional<SmallVector<InputGlobal, 4>> InputGlobals =
      Entry->PreflightGlobals && InputGenGPUImage == ImageKind::Replay
          ? Entry->PreflightGlobals
          : findInputGlobals(M, Instrumented, InputGenGPUEntryFunction);
  if (!InputGlobals)
    return PreservedAnalyses::all();
  if (InputGenGPUListInputGlobals)
    for (const InputGlobal &Global : *InputGlobals)
      errs() << "InputGen GPU input global '" << Global.Global->getName()
             << "'\n";

  // The replay image is the program as it is, plus the kernels and the runtime
  // functions they call. Everything below is for the generate image.
  if (InputGenGPUImage == ImageKind::Replay) {
    ReplayRuntime Runtime;
    if (!Runtime.load(M, IIRB, !Entry->EntryFn->getReturnType()->isVoidTy(),
                      !InputGlobals->empty()))
      return PreservedAnalyses::all();
    createReplayKernels(M, IIRB, *Entry, *InputGlobals);
    emitEntryName(M, *Entry->EntryFn);
    emitReplayByValTable(M, *Entry);
    Runtime.copyInto(M);
    return PreservedAnalyses::none();
  }
  // The vector accesses to split, as admission decided, before attributes are
  // dropped below.
  SmallVector<Instruction *> SplitAccesses;
  for (Function *Fn : Instrumented)
    for (Instruction &I : instructions(Fn))
      if (isSplitVectorAccess(I))
        SplitAccesses.push_back(&I);
  // Before anything moves or lowers the reads they guard.
  insertGlobalPointerChecks(M, *InputGlobals);
  createInputGenGPUEntryKernel(M, IIRB, *Entry, Instrumented);
  emitByValSlots(M, *Entry, *M.getFunction(InputGenGPUEntryPointName));
  emitGlobalLayout(M, *InputGlobals);
  emitEntryName(M, Entry->OriginalFn ? *Entry->OriginalFn : *Entry->EntryFn);
  emitInputGlobalTable(M, *InputGlobals,
                       *M.getFunction(InputGenGPUEntryPointName));
  // The setup kernel, launched before __ig_entry: it checks the input globals
  // against the factory and gives their addresses for the host to write. A
  // program without input globals needs none, and the host launches none.
  if (!InputGlobals->empty()) {
    Function *Setup = createKernel(M, IIRB, SetupName, *Entry);
    IRBuilder<> IRB(BasicBlock::Create(IIRB.Ctx, "entry", Setup));
    callSetupGlobals(
        IRB, IIRB,
        M.getOrInsertFunction(SetupGlobalsName,
                              replayRuntimeType(IIRB, SetupGlobalsName)),
        Setup->getArg(0), *InputGlobals);
    IRB.CreateRetVoid();
  }

  // Do this before the Instrumentor runs so no consumer, in this pipeline or a
  // later one, ever sees a function whose attributes contradict its body.
  dropEntryByVal(*Entry->EntryFn);
  for (Function *Fn : Instrumented) {
    dropInvalidatedAttributes(*Fn);
    dropTokenPromises(*Fn);
  }
  lowerTypedCopies(Instrumented);
  splitVectorAccesses(SplitAccesses);
  convertProgramCasts(Instrumented);
  addSegmentCastChecks(M, Instrumented);
  // A checked load reads bytes the callback may write just before, during the
  // launch, so they are not invariant. Kept, the metadata would let the backend
  // read them through a cache that does not see that write.
  for (Function *Fn : Instrumented)
    for (Instruction &I : instructions(Fn))
      if (isa<LoadInst>(I) && isInstrumentedAccess(I, Instrumented))
        I.setMetadata(LLVMContext::MD_invariant_load, nullptr);

  // The hints of the instrumented loads that may read input: the scalar
  // arguments, and fields of the objects they point to.
  HintMap Hints = computeHints(
      M, MAM, Instrumented,
      [&](LoadInst &Load) {
        return isInstrumentedAccess(Load, Instrumented) &&
               mayBeFactoryMemory(Load.getPointerOperand());
      },
      mayBeInputPointer);
  InputGenGPUConfig IConf(Instrumented, Hints);
  (void)InstrumentorPass(/*FS=*/nullptr, &IConf, &IIRB).run(M, MAM);
  addMemsetCallbacks(M, Instrumented);
  addAtomicCallbacks(M, Instrumented);
  addInputGenGPUErrorPropagation(M, Instrumented);
  // A GEP of a token may cross what LLVM takes for an object's end, so no GEP
  // keeps a wrap flag. Last, so that the pass's own GEPs are covered.
  for (Function *Fn : Instrumented)
    for (Instruction &I : instructions(Fn))
      if (auto *GEP = dyn_cast<GetElementPtrInst>(&I))
        GEP->setNoWrapFlags(GEPNoWrapFlags::none());
  capCheckedAlignment(Instrumented);
  // An atomic load's value is not checked against its interval (hintFor), so
  // a value another thread stored outside it must not become poison.
  for (Function *Fn : Instrumented)
    for (Instruction &I : instructions(Fn))
      if (auto *Load = dyn_cast<LoadInst>(&I); Load && Load->isAtomic())
        Load->setMetadata(LLVMContext::MD_range, nullptr);
  // Wrapper creation itself mutates the module even when no callback is
  // inserted, so the Instrumentor's change result alone is insufficient.
  return PreservedAnalyses::none();
}
