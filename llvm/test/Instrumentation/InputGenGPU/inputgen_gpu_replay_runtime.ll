; What the replay image takes from the runtime, and what makes the pass refuse
; to build one. It copies the three functions its kernels call and the helpers
; those reach, and nothing else: no callback, even one the program declares,
; and no state. Anything it cannot bring in that way is an error that leaves
; the module alone, as does a program that already uses one of the five names
; the pass adds.
; RUN: split-file %s %t
;
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-image=replay -inputgen-gpu-runtime-bitcode=%S/runtimes/inputgen_gpu_replay_rt.ll -inputgen-gpu-entry-function=entry -S %t/program.ll | FileCheck %s --check-prefix=COPIED
; COPIED-NOT: define {{.*}}@__ig_pre_load
; COPIED-NOT: define {{.*}}@__ig_error_pending
; COPIED-NOT: FactoryContextBits
; COPIED-NOT: generatedBits
; COPIED: declare ptr @__ig_pre_load(ptr, i32, i64, i64, i32, i64, i64)
; COPIED: define i32 @entry(ptr %p)
; COPIED: define ptx_kernel void @__ig_replay_setup(ptr %context)
; COPIED: define protected void @__ig_write_pointer_fields(ptr %context)
; COPIED: define ptx_kernel void @__ig_replay_entry(ptr %context)
; COPIED: define protected ptr @__ig_prepare_replay(ptr %context, i64 %argument_bytes, ptr %slice)
; COPIED: define protected void @__ig_store_replay_result(ptr %slice, i64 %bits, i64 %high, i32 %kind)
; COPIED: define internal ptr @find_slice(ptr %context)
; COPIED-NOT: define
;
; A program without a result stores none, so that function stays out.
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-runtime-bitcode=%S/runtimes/inputgen_gpu_replay_rt.ll -inputgen-gpu-entry-function=nothing -S %t/program.ll | FileCheck %s --check-prefix=VOID
; VOID-NOT: __ig_store_replay_result
; VOID: define ptx_kernel void @__ig_replay_entry(ptr %context)
; VOID: call void @nothing(ptr %p) #
; VOID-NEXT: ret void
; VOID-NOT: __ig_store_replay_result
;
; A runtime function of the replay image may use neither a global variable,
; which every thread of the launch would share, nor a function from outside.
; RUN: not opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-image=replay -inputgen-gpu-runtime-bitcode=%t/global.ll -inputgen-gpu-entry-function=entry -S %t/program.ll 2>&1 | FileCheck %s --check-prefix=GLOBAL
; GLOBAL: error: runtime function '__ig_prepare_replay' of the replay image uses 'State', which is not a function of the runtime
; GLOBAL-NOT: __ig_replay
; RUN: not opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-image=replay -inputgen-gpu-runtime-bitcode=%t/external.ll -inputgen-gpu-entry-function=entry -S %t/program.ll 2>&1 | FileCheck %s --check-prefix=EXTERNAL
; EXTERNAL: error: runtime function '__ig_write_pointer_fields' of the replay image uses 'elsewhere', which is not a function of the runtime
; EXTERNAL-NOT: __ig_replay
;
; A runtime without one of the three, or with another signature, or built for
; another target.
; RUN: not opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-image=replay -inputgen-gpu-runtime-bitcode=%S/runtimes/inputgen_gpu_state_rt.ll -inputgen-gpu-entry-function=entry -S %t/program.ll 2>&1 | FileCheck %s --check-prefix=MISSING
; MISSING: error: runtime bitcode file '{{.*}}inputgen_gpu_state_rt.ll' does not define '__ig_write_pointer_fields' as the replay image calls it
; MISSING-NOT: __ig_replay
; RUN: not opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-image=replay -inputgen-gpu-runtime-bitcode=%t/signature.ll -inputgen-gpu-entry-function=entry -S %t/program.ll 2>&1 | FileCheck %s --check-prefix=SIGNATURE
; SIGNATURE: error: runtime bitcode file '{{.*}}signature.ll' does not define '__ig_prepare_replay' as the replay image calls it
; SIGNATURE-NOT: __ig_replay
; RUN: not opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-image=replay -inputgen-gpu-runtime-bitcode=%t/target.ll -inputgen-gpu-entry-function=entry -S %t/program.ll 2>&1 | FileCheck %s --check-prefix=TARGET
; TARGET: error: runtime bitcode file '{{.*}}target.ll' is for another target
; TARGET-NOT: __ig_replay
; Triples are compared as the IR linker compares them for the generate image:
; an AMDGPU runtime with no subarch serves a program whose triple names one,
; as clang writes it for -mcpu=gfx90a; a runtime for another processor of the
; same family does not.
; RUN: echo 'target triple = "amdgpu-amd-amdhsa"' > %t/generic-rt.ll
; RUN: cat %S/runtimes/inputgen_gpu_replay_rt.ll >> %t/generic-rt.ll
; RUN: opt -mtriple=amdgpu9.0a-amd-amdhsa -passes=inputgen-gpu -inputgen-gpu-image=replay -inputgen-gpu-runtime-bitcode=%t/generic-rt.ll -inputgen-gpu-entry-function=entry -S %t/program.ll 2>&1 | FileCheck %s --check-prefix=SUBARCH
; SUBARCH-NOT: error:
; SUBARCH: define amdgpu_kernel void @__ig_replay_entry(ptr %context)
; RUN: echo 'target triple = "amdgpu9.08-amd-amdhsa"' > %t/gfx908-rt.ll
; RUN: cat %S/runtimes/inputgen_gpu_replay_rt.ll >> %t/gfx908-rt.ll
; RUN: not opt -mtriple=amdgpu9.0a-amd-amdhsa -passes=inputgen-gpu -inputgen-gpu-image=replay -inputgen-gpu-runtime-bitcode=%t/gfx908-rt.ll -inputgen-gpu-entry-function=entry -S %t/program.ll 2>&1 | FileCheck %s --check-prefix=OTHERCPU
; OTHERCPU: error: runtime bitcode file '{{.*}}gfx908-rt.ll' is for another target: 'amdgpu9.08-amd-amdhsa' with '{{.*}}', the program 'amdgpu9.0a-amd-amdhsa' with
; OTHERCPU-NOT: __ig_replay
; RUN: not opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-image=replay -inputgen-gpu-runtime-bitcode=%t/absent.ll -inputgen-gpu-entry-function=entry -S %t/program.ll 2>&1 | FileCheck %s --check-prefix=ABSENT
; ABSENT: error: failed to parse runtime bitcode file '{{.*}}absent.ll'
; ABSENT-NOT: __ig_replay
;
; The five names the pass adds are reserved in the replay image, declared or
; defined; the generate image's kernel name is not.
; RUN: sed -e 's/@taken/@__ig_replay_entry/' %t/taken.ll | opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S 2>&1 | FileCheck %s --check-prefix=TAKEN -DNAME=__ig_replay_entry
; RUN: sed -e 's/@taken/@__ig_replay_setup/' %t/taken.ll | opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S 2>&1 | FileCheck %s --check-prefix=TAKEN -DNAME=__ig_replay_setup
; RUN: sed -e 's/@taken/@__ig_write_pointer_fields/' %t/taken.ll | opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S 2>&1 | FileCheck %s --check-prefix=TAKEN -DNAME=__ig_write_pointer_fields
; RUN: sed -e 's/@taken/@__ig_prepare_replay/' %t/taken.ll | opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S 2>&1 | FileCheck %s --check-prefix=TAKEN -DNAME=__ig_prepare_replay
; RUN: sed -e 's/@taken/@__ig_store_replay_result/' %t/taken.ll | opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S 2>&1 | FileCheck %s --check-prefix=TAKEN -DNAME=__ig_store_replay_result
; TAKEN: warning: {{.*}}inputgen entry point '[[NAME]]' already exists
; TAKEN: declare void @[[NAME]]()
; TAKEN-NOT: define {{.*}}@__ig_
; RUN: sed -e 's/@taken/@__ig_entry/' %t/taken.ll | opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S 2>&1 | FileCheck %s --check-prefix=FREE
; FREE-NOT: warning:
; FREE: define amdgpu_kernel void @__ig_replay_entry(
;
; A program the generate image rejects has no replay image either, with the
; same warning: no record could exist for it.
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/rejected.ll 2>&1 | FileCheck %s --check-prefix=REJECTED
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-image=replay -inputgen-gpu-runtime-bitcode=%S/runtimes/inputgen_gpu_replay_rt.ll -inputgen-gpu-entry-function=entry -S %t/rejected.ll 2>&1 | FileCheck %s --check-prefix=REJECTED
; REJECTED: warning: InputGen GPU does not support this load of memory that may be input in 'entry'
; REJECTED-NOT: @__ig_

;--- program.ll
declare ptr @__ig_pre_load(ptr, i32, i64, i64, i32, i64, i64)
@callback = global ptr @__ig_pre_load

define i32 @entry(ptr %p) {
  %v = load i32, ptr %p, align 4
  ret i32 %v
}

define void @nothing(ptr %p) {
  store i32 1, ptr %p, align 4
  ret void
}

;--- taken.ll
declare void @taken()
@user = global ptr @taken

define i32 @entry(ptr %p) {
  %v = load i32, ptr %p, align 4
  ret i32 %v
}

;--- rejected.ll
define <4 x i32> @helper(ptr %p) {
  %v = load <4 x i32>, ptr %p, align 16
  ret <4 x i32> %v
}

define i32 @entry(ptr %p) {
  %v = call <4 x i32> @helper(ptr %p)
  %r = extractelement <4 x i32> %v, i32 0
  ret i32 %r
}

;--- global.ll
@State = internal global i64 0

define void @__ig_write_pointer_fields(ptr %context) {
  ret void
}

define ptr @__ig_prepare_replay(ptr %context, i64 %argument_bytes, ptr %slice) {
  store i64 %argument_bytes, ptr @State, align 8
  ret ptr %context
}

define void @__ig_store_replay_result(ptr %slice, i64 %bits, i64 %high, i32 %kind) {
  ret void
}

;--- external.ll
declare void @elsewhere(ptr)

define void @__ig_write_pointer_fields(ptr %context) {
  call void @elsewhere(ptr %context)
  ret void
}

define ptr @__ig_prepare_replay(ptr %context, i64 %argument_bytes, ptr %slice) {
  ret ptr %context
}

define void @__ig_store_replay_result(ptr %slice, i64 %bits, i64 %high, i32 %kind) {
  ret void
}

;--- signature.ll
define void @__ig_write_pointer_fields(ptr %context) {
  ret void
}

define ptr @__ig_prepare_replay(ptr %context, i64 %argument_bytes) {
  ret ptr %context
}

define void @__ig_store_replay_result(ptr %slice, i64 %bits, i64 %high, i32 %kind) {
  ret void
}

;--- target.ll
target triple = "x86_64-unknown-linux-gnu"

define void @__ig_write_pointer_fields(ptr %context) {
  ret void
}

define ptr @__ig_prepare_replay(ptr %context, i64 %argument_bytes, ptr %slice) {
  ret ptr %context
}

define void @__ig_store_replay_result(ptr %slice, i64 %bits, i64 %high, i32 %kind) {
  ret void
}
