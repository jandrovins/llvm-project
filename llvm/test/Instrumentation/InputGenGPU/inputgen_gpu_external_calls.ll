; A pointer argument of a call the pass does not instrument is accepted when it
; cannot point into the factory: null, a local or a global, memory the launch
; provides, or shared or private memory. What that memory holds is not looked
; at. A pointer that may point into the factory stays rejected, as today.
; RUN: split-file %s %t
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/null.ll 2>&1 | FileCheck %s --check-prefix=GENERATE --implicit-check-not=warning:
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/null.ll 2>&1 | FileCheck %s --check-prefix=REPLAY --implicit-check-not=warning:
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/null.ll 2>&1 | FileCheck %s --check-prefix=GENERATE --implicit-check-not=warning:
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/null.ll 2>&1 | FileCheck %s --check-prefix=REPLAY --implicit-check-not=warning:
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/constant-gep.ll 2>&1 | FileCheck %s --check-prefix=GENERATE --implicit-check-not=warning:
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/constant-gep.ll 2>&1 | FileCheck %s --check-prefix=REPLAY --implicit-check-not=warning:
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/constant-gep.ll 2>&1 | FileCheck %s --check-prefix=GENERATE --implicit-check-not=warning:
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/constant-gep.ll 2>&1 | FileCheck %s --check-prefix=REPLAY --implicit-check-not=warning:
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/printf-O0.ll 2>&1 | FileCheck %s --check-prefix=GENERATE --implicit-check-not=warning:
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/printf-O0.ll 2>&1 | FileCheck %s --check-prefix=REPLAY --implicit-check-not=warning:
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/printf-O0.ll 2>&1 | FileCheck %s --check-prefix=GENERATE --implicit-check-not=warning:
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/printf-O0.ll 2>&1 | FileCheck %s --check-prefix=REPLAY --implicit-check-not=warning:
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/printf-O2.ll 2>&1 | FileCheck %s --check-prefix=GENERATE --implicit-check-not=warning:
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/printf-O2.ll 2>&1 | FileCheck %s --check-prefix=REPLAY --implicit-check-not=warning:
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/printf-O2.ll 2>&1 | FileCheck %s --check-prefix=GENERATE --implicit-check-not=warning:
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/printf-O2.ll 2>&1 | FileCheck %s --check-prefix=REPLAY --implicit-check-not=warning:
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/local-holding-input.ll 2>&1 | FileCheck %s --check-prefix=GENERATE --implicit-check-not=warning:
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/local-holding-input.ll 2>&1 | FileCheck %s --check-prefix=REPLAY --implicit-check-not=warning:
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/local-holding-input.ll 2>&1 | FileCheck %s --check-prefix=GENERATE --implicit-check-not=warning:
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/local-holding-input.ll 2>&1 | FileCheck %s --check-prefix=REPLAY --implicit-check-not=warning:
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/null-select.ll 2>&1 | FileCheck %s --check-prefix=GENERATE --implicit-check-not=warning:
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/null-select.ll 2>&1 | FileCheck %s --check-prefix=REPLAY --implicit-check-not=warning:
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/null-select.ll 2>&1 | FileCheck %s --check-prefix=GENERATE --implicit-check-not=warning:
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/null-select.ll 2>&1 | FileCheck %s --check-prefix=REPLAY --implicit-check-not=warning:
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/null-phi.ll 2>&1 | FileCheck %s --check-prefix=GENERATE --implicit-check-not=warning:
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/null-phi.ll 2>&1 | FileCheck %s --check-prefix=REPLAY --implicit-check-not=warning:
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/null-phi.ll 2>&1 | FileCheck %s --check-prefix=GENERATE --implicit-check-not=warning:
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/null-phi.ll 2>&1 | FileCheck %s --check-prefix=REPLAY --implicit-check-not=warning:
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/shared-private.ll 2>&1 | FileCheck %s --check-prefix=GENERATE --implicit-check-not=warning:
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/shared-private.ll 2>&1 | FileCheck %s --check-prefix=REPLAY --implicit-check-not=warning:
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/shared-private.ll 2>&1 | FileCheck %s --check-prefix=GENERATE --implicit-check-not=warning:
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/shared-private.ll 2>&1 | FileCheck %s --check-prefix=REPLAY --implicit-check-not=warning:
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/launch-pointer.ll 2>&1 | FileCheck %s --check-prefix=GENERATE --implicit-check-not=warning:
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/launch-pointer.ll 2>&1 | FileCheck %s --check-prefix=REPLAY --implicit-check-not=warning:
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/rebuilt-address.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/rebuilt-address.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/rebuilt-address.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/rebuilt-address.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/argument.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/argument.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/argument.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/argument.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/loaded.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/loaded.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/loaded.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/loaded.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/call-result.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/call-result.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/call-result.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/call-result.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/input-select.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/input-select.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/input-select.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/input-select.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/constant-parameter.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/constant-parameter.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/constant-parameter.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/constant-parameter.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; GENERATE: define {{(ptx_kernel|amdgpu_kernel)}} void @__ig_entry(
; REPLAY: define {{(ptx_kernel|amdgpu_kernel)}} void @__ig_replay_entry(
; REJECTED: warning: InputGen GPU does not support passing pointer arguments to indirect or external calls in 'entry'

;--- null.ll
; Accepted: null, and a format string with no arguments.
declare void @consume(ptr)
declare i32 @vprintf(ptr, ptr)
@.str = private unnamed_addr constant [6 x i8] c"v=%d\0A\00", align 1
@global = internal global i32 0
define i32 @entry(ptr %p) {
  call void @consume(ptr null)
  %c = call i32 @vprintf(ptr @.str, ptr null)
  %v = load i32, ptr %p, align 4
  ret i32 %v
}

;--- constant-gep.ll
; Accepted: A constant-expression GEP into a format string.
declare void @consume(ptr)
declare i32 @vprintf(ptr, ptr)
@.str = private unnamed_addr constant [6 x i8] c"v=%d\0A\00", align 1
@global = internal global i32 0
define void @entry(ptr %p) {
  call void @consume(ptr getelementptr inbounds (i8, ptr @.str, i64 2))
  ret void
}

;--- printf-O0.ll
; Accepted: printf at -O0: the arguments go through a GEP into a local buffer.
declare void @consume(ptr)
declare i32 @vprintf(ptr, ptr)
@.str = private unnamed_addr constant [6 x i8] c"v=%d\0A\00", align 1
@global = internal global i32 0
%printf_args = type { i32 }
define i32 @entry(ptr %p) {
  %buf.storage = alloca %printf_args, align 8, addrspace(5)
  %buf = addrspacecast ptr addrspace(5) %buf.storage to ptr
  %v = load i32, ptr %p, align 4
  %field = getelementptr inbounds nuw %printf_args, ptr %buf, i32 0, i32 0
  store i32 %v, ptr %field, align 8
  %c = call i32 @vprintf(ptr @.str, ptr %buf)
  ret i32 %v
}

;--- printf-O2.ll
; Accepted: printf at -O2: the value is stored straight into the buffer.
declare void @consume(ptr)
declare i32 @vprintf(ptr, ptr)
@.str = private unnamed_addr constant [6 x i8] c"v=%d\0A\00", align 1
@global = internal global i32 0
define i32 @entry(ptr %p) {
  %buf.storage = alloca i32, align 8, addrspace(5)
  %buf = addrspacecast ptr addrspace(5) %buf.storage to ptr
  %v = load i32, ptr %p, align 4
  store i32 %v, ptr %buf, align 8
  %c = call i32 @vprintf(ptr nonnull @.str, ptr nonnull %buf)
  ret i32 %v
}

;--- local-holding-input.ll
; Accepted: A local holding an input pointer: accepted, since what a local holds is not looked at.
declare void @consume(ptr)
declare i32 @vprintf(ptr, ptr)
@.str = private unnamed_addr constant [6 x i8] c"v=%d\0A\00", align 1
@global = internal global i32 0
define void @entry(ptr %p) {
  %l.storage = alloca ptr, align 8, addrspace(5)
  %l = addrspacecast ptr addrspace(5) %l.storage to ptr
  store ptr %p, ptr %l, align 8
  call void @consume(ptr %l)
  ret void
}

;--- null-select.ll
; Accepted: A select of a global and null.
declare void @consume(ptr)
declare i32 @vprintf(ptr, ptr)
@.str = private unnamed_addr constant [6 x i8] c"v=%d\0A\00", align 1
@global = internal global i32 0
define void @entry(i1 %c) {
  %a = select i1 %c, ptr @global, ptr null
  call void @consume(ptr %a)
  ret void
}

;--- null-phi.ll
; Accepted: A PHI of a local and null.
declare void @consume(ptr)
declare i32 @vprintf(ptr, ptr)
@.str = private unnamed_addr constant [6 x i8] c"v=%d\0A\00", align 1
@global = internal global i32 0
define void @entry(i1 %c) {
start:
  %l.storage = alloca i32, align 8, addrspace(5)
  %l = addrspacecast ptr addrspace(5) %l.storage to ptr
  br i1 %c, label %join, label %other
other:
  br label %join
join:
  %a = phi ptr [ %l, %start ], [ null, %other ]
  call void @consume(ptr %a)
  ret void
}

;--- shared-private.ll
; Accepted: Shared and private pointers of any origin, here helper parameters.
declare void @consume(ptr)
declare i32 @vprintf(ptr, ptr)
@.str = private unnamed_addr constant [6 x i8] c"v=%d\0A\00", align 1
@global = internal global i32 0
@lds = internal addrspace(3) global i32 undef
declare void @consume3(ptr addrspace(3))
declare void @consume5(ptr addrspace(5))
define internal void @pass_shared(ptr addrspace(3) %s) {
  call void @consume3(ptr addrspace(3) %s)
  ret void
}
define internal void @pass_private(ptr addrspace(5) %s) {
  call void @consume5(ptr addrspace(5) %s)
  ret void
}
define void @entry() {
  %l = alloca i32, align 4, addrspace(5)
  call void @pass_shared(ptr addrspace(3) @lds)
  call void @pass_private(ptr addrspace(5) %l)
  ret void
}

;--- launch-pointer.ll
; Accepted on AMDGPU: Memory the AMDGPU launch provides.
declare void @consume4(ptr addrspace(4))
declare ptr addrspace(4) @llvm.amdgcn.implicitarg.ptr()
define void @entry() {
  %k = call ptr addrspace(4) @llvm.amdgcn.implicitarg.ptr()
  call void @consume4(ptr addrspace(4) %k)
  ret void
}

;--- rebuilt-address.ll
; Rejected: An address rebuilt from an input pointer's bits by a GEP on null.
declare void @consume(ptr)
declare i32 @vprintf(ptr, ptr)
@.str = private unnamed_addr constant [6 x i8] c"v=%d\0A\00", align 1
@global = internal global i32 0
define void @entry(ptr %p) {
  %bits = ptrtoint ptr %p to i64
  %q = getelementptr i8, ptr null, i64 %bits
  call void @consume(ptr %q)
  ret void
}

;--- argument.ll
; Rejected: An entry argument.
declare void @consume(ptr)
declare i32 @vprintf(ptr, ptr)
@.str = private unnamed_addr constant [6 x i8] c"v=%d\0A\00", align 1
@global = internal global i32 0
define void @entry(ptr %p) {
  call void @consume(ptr %p)
  ret void
}

;--- loaded.ll
; Rejected: A pointer loaded from input.
declare void @consume(ptr)
declare i32 @vprintf(ptr, ptr)
@.str = private unnamed_addr constant [6 x i8] c"v=%d\0A\00", align 1
@global = internal global i32 0
define void @entry(ptr %p) {
  %q = load ptr, ptr %p, align 8
  call void @consume(ptr %q)
  ret void
}

;--- call-result.ll
; Rejected: A pointer an external function returns.
declare void @consume(ptr)
declare i32 @vprintf(ptr, ptr)
@.str = private unnamed_addr constant [6 x i8] c"v=%d\0A\00", align 1
@global = internal global i32 0
declare ptr @get()
define void @entry() {
  %q = call ptr @get()
  call void @consume(ptr %q)
  ret void
}

;--- input-select.ll
; Rejected: A select of an input pointer and a global.
declare void @consume(ptr)
declare i32 @vprintf(ptr, ptr)
@.str = private unnamed_addr constant [6 x i8] c"v=%d\0A\00", align 1
@global = internal global i32 0
define void @entry(ptr %p, i1 %c) {
  %a = select i1 %c, ptr %p, ptr @global
  call void @consume(ptr %a)
  ret void
}

;--- constant-parameter.ll
; Rejected: A constant-memory pointer that is a helper's parameter, given input.
declare void @consume(ptr)
declare i32 @vprintf(ptr, ptr)
@.str = private unnamed_addr constant [6 x i8] c"v=%d\0A\00", align 1
@global = internal global i32 0
declare void @consume4(ptr addrspace(4))
define internal void @pass_constant(ptr addrspace(4) %c) {
  call void @consume4(ptr addrspace(4) %c)
  ret void
}
define void @entry(ptr %p) {
  %c = addrspacecast ptr %p to ptr addrspace(4)
  call void @pass_constant(ptr addrspace(4) %c)
  ret void
}
