; Address spaces. Generic (AS0) and global (AS1) memory may be input: an AS1
; access that may reach the factory gets its callback with the generic address
; and address space 1, and then accesses memory through the returned generic
; pointer. A load of a global pointer has value kind 5. A checked load loses
; !invariant.load. Global variables, shared (AS3) and private (AS5) memory are
; used directly. Any other address space that may reach the factory is
; rejected, constant memory (AS4) included, but AS4 constant globals and the
; AMDGPU launch-information pointers are used directly, also through a PHI or
; a select.
; RUN: split-file %s %t
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/global.ll 2>&1 | FileCheck %s
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/global-amdgpu.ll 2>&1 | FileCheck %s --check-prefix=AMDGCN
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/inferred-amdgpu.ll 2>&1 | FileCheck %s --check-prefix=INFERRED
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/never-input.ll 2>&1 | FileCheck %s --check-prefix=NEVER
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/as4-load.ll 2>&1 | FileCheck %s --check-prefix=AS4-LOAD
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/as4-store.ll 2>&1 | FileCheck %s --check-prefix=AS4-STORE
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/as4-phi.ll 2>&1 | FileCheck %s --check-prefix=AS4-LOAD
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/as4-memset.ll 2>&1 | FileCheck %s --check-prefix=AS4-MEMSET
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/as4-copy.ll 2>&1 | FileCheck %s --check-prefix=AS4-COPY
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/as1-vector.ll 2>&1 | FileCheck %s --check-prefix=AS1-VECTOR
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/as3-arg.ll 2>&1 | FileCheck %s --check-prefix=ARG
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/as4-arg.ll 2>&1 | FileCheck %s --check-prefix=ARG
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/as5-arg.ll 2>&1 | FileCheck %s --check-prefix=ARG
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/as7-arg.ll 2>&1 | FileCheck %s --check-prefix=ARG

; CHECK-NOT: warning:
; CHECK-LABEL: define i32 @entry(
; An AS1 load and store through an argument.
; CHECK: [[A_REAL:%.*]] = addrspacecast ptr addrspace(1) %a to ptr
; CHECK-NEXT: [[A:%.*]] = select i1 {{%.*}}, ptr {{%.*}}, ptr [[A_REAL]]
; CHECK-NEXT: [[AR:%.*]] = call ptr @__ig_pre_load(ptr [[A]], i32 1, i64 4, i64 4, i32 1,
; CHECK: %x = load i32, ptr [[AR]], align 4
; CHECK: [[A1_REAL:%.*]] = addrspacecast ptr addrspace(1) %a1 to ptr
; CHECK-NEXT: [[A1:%.*]] = select i1 {{%.*}}, ptr {{%.*}}, ptr [[A1_REAL]]
; CHECK-NEXT: [[A1R:%.*]] = call ptr @__ig_pre_store(ptr [[A1]], i32 1, i64 4, i64 4, i32 1)
; CHECK: store i32 %x, ptr [[A1R]], align 4
; A global pointer field: kind 5 for its load and its store.
; CHECK: call ptr @__ig_pre_load(ptr {{%.*}}, i32 1, i64 8, i64 8, i32 5,
; CHECK: %q = load ptr addrspace(1), ptr
; CHECK: call ptr @__ig_pre_store(ptr {{%.*}}, i32 1, i64 8, i64 8, i32 5)
; CHECK: store ptr addrspace(1) %q, ptr
; What clang emits for __ldg: the program's cast keeps a token's bits, and the
; load is checked and loses !invariant.load.
; CHECK: [[GBITS:%.*]] = ptrtoint ptr %g to i64
; CHECK: [[GTOKEN:%.*]] = inttoptr i64 [[GBITS]] to ptr addrspace(1)
; CHECK-NEXT: [[GREAL:%.*]] = addrspacecast ptr %g to ptr addrspace(1)
; CHECK-NEXT: %c = select i1 {{%.*}}, ptr addrspace(1) [[GTOKEN]], ptr addrspace(1) [[GREAL]]
; CHECK: [[C_REAL:%.*]] = addrspacecast ptr addrspace(1) %c to ptr
; CHECK-NEXT: [[C:%.*]] = select i1 {{%.*}}, ptr {{%.*}}, ptr [[C_REAL]]
; CHECK-NEXT: [[CR:%.*]] = call ptr @__ig_pre_load(ptr [[C]], i32 1, i64 4, i64 4, i32 1,
; CHECK: %y = load i32, ptr [[CR]], align 4{{$}}
; A memset of global memory: __ig_memset gets the generic address and AS 1,
; and writes the range itself.
; CHECK: [[M_REAL:%.*]] = addrspacecast ptr addrspace(1) %a to ptr
; CHECK-NEXT: [[M:%.*]] = select i1 {{%.*}}, ptr {{%.*}}, ptr [[M_REAL]]
; CHECK-NEXT: call void @__ig_memset(ptr [[M]], i32 1, i32 0, i64 %n, i64 {{[0-9]+}}, i32 0)
; CHECK-NOT: call void @llvm.memset.p1.i64
; Global variables and shared memory are used directly.
; CHECK: %d = load i32, ptr addrspace(1) @dev, align 4
; CHECK-NEXT: %s = load i32, ptr addrspace(3) @shared, align 4
; An index into global memory that may be input gets the index hint.
; CHECK: [[Q_REAL:%.*]] = addrspacecast ptr addrspace(1) %q to ptr
; CHECK-NEXT: [[Q:%.*]] = select i1 {{%.*}}, ptr {{%.*}}, ptr [[Q_REAL]]
; CHECK-NEXT: call ptr @__ig_pre_load(ptr [[Q]], i32 1, i64 4, i64 4, i32 1, i64 0, i64 8, ptr null, i32 0)
; The entry kernel loads the global pointer argument with kind 5.
; CHECK-LABEL: define ptx_kernel void @__ig_entry(
; CHECK: call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 8, i64 8, i32 5,
; CHECK-NEXT: call i32 @__ig_error_pending()
; CHECK: %a = load ptr addrspace(1), ptr

; The same for amdgcn, with an AS1 argument, a global pointer field, an invariant
; load and an atomic.
; AMDGCN-NOT: warning:
; AMDGCN-LABEL: define i32 @entry(
; AMDGCN: [[A_REAL:%.*]] = addrspacecast ptr addrspace(1) %a to ptr
; AMDGCN-NEXT: [[A:%.*]] = select i1 {{%.*}}, ptr {{%.*}}, ptr [[A_REAL]]
; AMDGCN-NEXT: [[AR:%.*]] = call ptr @__ig_pre_load(ptr [[A]], i32 1, i64 8, i64 8, i32 5,
; AMDGCN: %q = load ptr addrspace(1), ptr [[AR]], align 8
; AMDGCN: [[Q_REAL:%.*]] = addrspacecast ptr addrspace(1) %q to ptr
; AMDGCN-NEXT: [[Q:%.*]] = select i1 {{%.*}}, ptr {{%.*}}, ptr [[Q_REAL]]
; AMDGCN-NEXT: [[QR:%.*]] = call ptr @__ig_pre_load(ptr [[Q]], i32 1, i64 4, i64 4, i32 1,
; AMDGCN: %x = load i32, ptr [[QR]], align 4{{$}}
; AMDGCN: [[R_REAL:%.*]] = addrspacecast ptr addrspace(1) %q to ptr
; AMDGCN-NEXT: [[R:%.*]] = select i1 {{%.*}}, ptr {{%.*}}, ptr [[R_REAL]]
; AMDGCN-NEXT: [[RR:%.*]] = call ptr @__ig_pre_load(ptr [[R]], i32 1, i64 4, i64 4, i32 1,
; AMDGCN: %old = atomicrmw add ptr [[RR]], i32 1 monotonic, align 4
; AMDGCN-LABEL: define amdgpu_kernel void @__ig_entry(
; AMDGCN: call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 8, i64 8, i32 5,

; The IR infer-address-spaces makes for AMDGPU of a generic argument cast to
; global and back (inputgen_gpu_inferred_address_spaces.ll runs that pass when
; the AMDGPU target is built): both accesses became AS1, and both are checked.
; INFERRED-NOT: warning:
; INFERRED-LABEL: define i32 @entry(
; INFERRED: [[E_REAL:%.*]] = addrspacecast ptr addrspace(1) %e to ptr
; INFERRED-NEXT: [[E:%.*]] = select i1 {{%.*}}, ptr {{%.*}}, ptr [[E_REAL]]
; INFERRED-NEXT: [[ER:%.*]] = call ptr @__ig_pre_load(ptr [[E]], i32 1, i64 4, i64 4, i32 1,
; INFERRED: %v = load i32, ptr [[ER]], align 4
; INFERRED: [[G_REAL:%.*]] = addrspacecast ptr addrspace(1) %g to ptr
; INFERRED-NEXT: [[G:%.*]] = select i1 {{%.*}}, ptr {{%.*}}, ptr [[G_REAL]]
; INFERRED-NEXT: [[GR:%.*]] = call ptr @__ig_pre_store(ptr [[G]], i32 1, i64 4, i64 4, i32 1)
; INFERRED: store i32 1, ptr [[GR]], align 4

; NEVER-NOT: warning:
; NEVER-NOT: call ptr @__ig_pre_load
; NEVER: define {{.*}} @__ig_entry

; AS4-LOAD: warning: InputGen GPU does not support this load of memory in address space 4 that may be input in 'entry'
; AS4-LOAD-NOT: @__ig_entry
; AS4-STORE: warning: InputGen GPU does not support this store of memory in address space 4 that may be input in 'entry'
; AS4-STORE-NOT: @__ig_entry
; AS4-MEMSET: warning: InputGen GPU does not support this call of memory in address space 4 that may be input in 'entry'
; AS4-MEMSET-NOT: @__ig_entry
; AS4-COPY: warning: InputGen GPU does not support this call of memory in address space 4 that may be input in 'entry'
; AS4-COPY-NOT: @__ig_entry
; An AS1 vector load is split into its elements, each an AS1 access with its
; callback, and the vector is rebuilt.
; AS1-VECTOR-NOT: warning:
; AS1-VECTOR-LABEL: define i32 @entry(
; AS1-VECTOR: call ptr @__ig_pre_load(ptr %{{.*}}, i32 1, i64 4, i64 8,
; AS1-VECTOR: [[E0:%.*]] = load i32, ptr %{{.*}}, align 8
; AS1-VECTOR-NEXT: [[V0:%.*]] = insertelement <2 x i32> poison, i32 [[E0]], i64 0
; AS1-VECTOR-NEXT: [[P1:%.*]] = getelementptr i8, ptr addrspace(1) %p, i64 4
; AS1-VECTOR: call ptr @__ig_pre_load(ptr %{{.*}}, i32 1, i64 4, i64 4,
; AS1-VECTOR: [[E1:%.*]] = load i32, ptr %{{.*}}, align 4
; AS1-VECTOR-NEXT: %v = insertelement <2 x i32> [[V0]], i32 [[E1]], i64 1
; AS1-VECTOR-NOT: load <2 x i32>
; AS1-VECTOR: define {{.*}}void @__ig_entry(
; ARG: warning: InputGen GPU objects require generic or global pointer arguments in 'entry'
; ARG-NOT: @__ig_entry

;--- global.ll
target triple = "nvptx64-nvidia-cuda"
@dev = addrspace(1) global i32 11
@shared = addrspace(3) global i32 0

define i32 @entry(ptr addrspace(1) %a, ptr %g, i64 %n) {
  %x = load i32, ptr addrspace(1) %a, align 4
  %a1 = getelementptr inbounds i32, ptr addrspace(1) %a, i64 1
  store i32 %x, ptr addrspace(1) %a1, align 4
  %pp = getelementptr inbounds i8, ptr addrspace(1) %a, i64 8
  %q = load ptr addrspace(1), ptr addrspace(1) %pp, align 8
  store ptr addrspace(1) %q, ptr addrspace(1) %pp, align 8
  %c = addrspacecast ptr %g to ptr addrspace(1)
  %y = load i32, ptr addrspace(1) %c, align 4, !invariant.load !0
  call void @llvm.memset.p1.i64(ptr addrspace(1) %a, i8 0, i64 %n, i1 false)
  %d = load i32, ptr addrspace(1) @dev, align 4
  %s = load i32, ptr addrspace(3) @shared, align 4
  %i = load i32, ptr addrspace(1) %q, align 4
  %e = getelementptr inbounds i32, ptr addrspace(1) %q, i32 %i
  %z = load i32, ptr addrspace(1) %e, align 4
  %r1 = add i32 %y, %d
  %r2 = add i32 %r1, %s
  %r3 = add i32 %r2, %z
  ret i32 %r3
}
declare void @llvm.memset.p1.i64(ptr addrspace(1), i8, i64, i1)
!0 = !{}

;--- global-amdgpu.ll
target triple = "amdgcn-amd-amdhsa"
define i32 @entry(ptr addrspace(1) %a) {
  %q = load ptr addrspace(1), ptr addrspace(1) %a, align 8
  %x = load i32, ptr addrspace(1) %q, align 4, !invariant.load !0
  %old = atomicrmw add ptr addrspace(1) %q, i32 1 monotonic, align 4
  %r = add i32 %x, %old
  ret i32 %r
}
!0 = !{}

;--- inferred-amdgpu.ll
target triple = "amdgcn-amd-amdhsa"
define i32 @entry(ptr %p, i64 %i) {
  %g = addrspacecast ptr %p to ptr addrspace(1)
  %e = getelementptr inbounds i32, ptr addrspace(1) %g, i64 %i
  %v = load i32, ptr addrspace(1) %e, align 4
  store i32 1, ptr addrspace(1) %g, align 4
  ret i32 %v
}

;--- never-input.ll
; Constant globals, launch information, and locals, also through a PHI or a
; select, are never input: no callback and no rejection, even for a vector load.
target triple = "amdgcn-amd-amdhsa"
@tableA = addrspace(4) constant [4 x i32] [i32 1, i32 2, i32 3, i32 4]
@tableB = addrspace(4) constant [4 x i32] [i32 5, i32 6, i32 7, i32 8]

define i32 @entry(i1 %c, i32 %n) {
entry:
  %t = select i1 %c, ptr addrspace(4) @tableA, ptr addrspace(4) @tableB
  %v0 = load i32, ptr addrspace(4) %t, align 4
  %implicit = call ptr addrspace(4) @llvm.amdgcn.implicitarg.ptr()
  %dim = getelementptr inbounds i8, ptr addrspace(4) %implicit, i64 12
  %blockDim = load i16, ptr addrspace(4) %dim, align 4
  %dispatch = call ptr addrspace(4) @llvm.amdgcn.dispatch.ptr()
  %packet = load <2 x i16>, ptr addrspace(4) %dispatch, align 4
  %l1 = alloca [2 x i32], align 4, addrspace(5)
  %l2 = alloca [2 x i32], align 4, addrspace(5)
  %l = select i1 %c, ptr addrspace(5) %l1, ptr addrspace(5) %l2
  %pair = load <2 x i32>, ptr addrspace(5) %l, align 8
  %g1 = addrspacecast ptr addrspace(5) %l1 to ptr
  %g2 = addrspacecast ptr addrspace(5) %l2 to ptr
  %g = select i1 %c, ptr %g1, ptr %g2
  %gpair = load <2 x i32>, ptr %g, align 8
  br label %loop
loop:
  %p = phi ptr addrspace(4) [ @tableA, %entry ], [ %next, %loop ]
  %acc = phi i32 [ %v0, %entry ], [ %sum, %loop ]
  %v = load i32, ptr addrspace(4) %p, align 4
  %sum = add i32 %acc, %v
  %next = getelementptr inbounds i32, ptr addrspace(4) %p, i64 1
  %done = icmp eq ptr addrspace(4) %next, getelementptr (i8, ptr addrspace(4) @tableA, i64 16)
  br i1 %done, label %exit, label %loop
exit:
  %b = zext i16 %blockDim to i32
  %r = add i32 %sum, %b
  ret i32 %r
}
declare ptr addrspace(4) @llvm.amdgcn.implicitarg.ptr()
declare ptr addrspace(4) @llvm.amdgcn.dispatch.ptr()

;--- as4-load.ll
target triple = "amdgcn-amd-amdhsa"
define i32 @entry(ptr %p) {
  %c = addrspacecast ptr %p to ptr addrspace(4)
  %v = load i32, ptr addrspace(4) %c, align 4
  ret i32 %v
}

;--- as4-store.ll
target triple = "amdgcn-amd-amdhsa"
define void @entry(ptr %p) {
  %c = addrspacecast ptr %p to ptr addrspace(4)
  store i32 1, ptr addrspace(4) %c, align 4
  ret void
}

;--- as4-phi.ll
; A PHI mixing a constant global with memory that may be input.
target triple = "amdgcn-amd-amdhsa"
@table = addrspace(4) constant i32 1
define i32 @entry(ptr %p, i1 %c) {
entry:
  %cast = addrspacecast ptr %p to ptr addrspace(4)
  br i1 %c, label %other, label %join
other:
  br label %join
join:
  %q = phi ptr addrspace(4) [ @table, %entry ], [ %cast, %other ]
  %v = load i32, ptr addrspace(4) %q, align 4
  ret i32 %v
}

;--- as4-memset.ll
target triple = "amdgcn-amd-amdhsa"
define void @entry(ptr %p) {
  %c = addrspacecast ptr %p to ptr addrspace(4)
  call void @llvm.memset.p4.i64(ptr addrspace(4) %c, i8 0, i64 4, i1 false)
  ret void
}
declare void @llvm.memset.p4.i64(ptr addrspace(4), i8, i64, i1)

;--- as4-copy.ll
target triple = "amdgcn-amd-amdhsa"
define void @entry(ptr %p, ptr %d) {
  %c = addrspacecast ptr %p to ptr addrspace(4)
  call void @llvm.memcpy.p0.p4.i64(ptr %d, ptr addrspace(4) %c, i64 4, i1 false)
  ret void
}
declare void @llvm.memcpy.p0.p4.i64(ptr, ptr addrspace(4), i64, i1)

;--- as1-vector.ll
target triple = "nvptx64-nvidia-cuda"
define i32 @entry(ptr addrspace(1) %p) {
  %v = load <2 x i32>, ptr addrspace(1) %p, align 8
  %e = extractelement <2 x i32> %v, i32 0
  ret i32 %e
}

;--- as3-arg.ll
target triple = "nvptx64-nvidia-cuda"
define void @entry(ptr addrspace(3) %p) { ret void }

;--- as4-arg.ll
target triple = "amdgcn-amd-amdhsa"
define void @entry(ptr addrspace(4) %p) { ret void }

;--- as5-arg.ll
target triple = "amdgcn-amd-amdhsa"
define void @entry(ptr addrspace(5) %p) { ret void }

;--- as7-arg.ll
target triple = "amdgcn-amd-amdhsa"
define void @entry(ptr addrspace(7) %p) { ret void }
