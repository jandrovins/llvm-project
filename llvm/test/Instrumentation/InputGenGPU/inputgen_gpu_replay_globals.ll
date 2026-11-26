; A program with input globals: the replay image's setup kernel passes the
; image's input globals to __ig_setup_globals, built on its own stack: each
; one's name hash, size and generic address, or no address for NVPTX constant
; memory, which the host writes by name. Nothing else changes: with what the
; pass added deleted again, the module prints exactly as the input does, and
; the program's function compiles to the same PTX. The generate image gets the
; setup kernel __ig_setup, which does the same.
; Both sides go through the same llvm-extract; the input gets a function for it
; to delete. The global holding the entry function's name is deleted with sed.
; RUN: sed -e '$a define void @__ig_replay_setup() { ret void }' %s > %t.input.ll
; RUN: llvm-extract --delete --rfunc='^__ig_' -S %t.input.ll | opt -passes=strip-dead-prototypes -S -o %t.original.ll
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-runtime-bitcode=%S/runtimes/inputgen_gpu_replay_rt.ll -inputgen-gpu-entry-function=entry -S %s -o %t.replay.ll
; RUN: FileCheck %s --check-prefix=REPLAY < %t.replay.ll
; RUN: llvm-extract --delete --rfunc='^(__ig_.*|find_slice.*)$' -S %t.replay.ll | opt -passes=strip-dead-prototypes -S -o %t.stripped.ll
; RUN: sed -e '/^; ModuleID/d' -e '/^source_filename/d' %t.original.ll > %t.expected
; RUN: sed -e '/^; ModuleID/d' -e '/^source_filename/d' -e '/^@__ig_entry_name = /d' -e '/^@__ig_byval_count = /d' -e '/^@__ig_byval_slots = /d' %t.stripped.ll | diff %t.expected -
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-entry-function=entry -S %s | FileCheck %s --check-prefix=GENERATE
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-entry-function=entry -S %s | FileCheck %s --check-prefix=GENERATE-AMDGPU
;
; REQUIRES: nvptx-registered-target
; RUN: llc -mtriple=nvptx64-nvidia-cuda -mcpu=sm_75 -filetype=asm %s -o %t.original.ptx
; RUN: llc -mtriple=nvptx64-nvidia-cuda -mcpu=sm_75 -filetype=asm %t.replay.ll -o %t.replay.ptx
; RUN: sed -n -e '/^\.visible \.func .* entry($/,/^}/p' %t.original.ptx | sed -e 's|[[:space:]]*//.*||' > %t.entry.original
; RUN: sed -n -e '/^\.visible \.func .* entry($/,/^}/p' %t.replay.ptx | sed -e 's|[[:space:]]*//.*||' > %t.entry.replay
; RUN: grep -q 'ld.global' %t.entry.original
; RUN: diff %t.entry.original %t.entry.replay

target triple = "nvptx64-nvidia-cuda"

@Config = addrspace(1) externally_initialized global i32 0, align 4
@Coeffs = addrspace(4) externally_initialized constant [4 x float] zeroinitializer, align 4
@llvm.compiler.used = appending global [2 x ptr] [ptr addrspacecast (ptr addrspace(1) @Config to ptr), ptr addrspacecast (ptr addrspace(4) @Coeffs to ptr)], section "llvm.metadata"

define float @entry(i32 %i) {
  %n = load i32, ptr addrspace(1) @Config, align 4
  %j = add i32 %i, %n
  %p = getelementptr [4 x float], ptr addrspace(4) @Coeffs, i32 0, i32 %j
  %c = load float, ptr addrspace(4) %p, align 4
  ret float %c
}

; The name hash of "Config" (FNV-1a 64), its size and generic address; then
; "Coeffs" with no address.
; REPLAY-LABEL: define ptx_kernel void @__ig_replay_setup(ptr %context)
; REPLAY: %inputgen.globals = alloca [2 x { i64, i64, ptr }]
; REPLAY: store i64 6948042165933075207, ptr
; REPLAY: store i64 4, ptr
; REPLAY: store ptr addrspacecast (ptr addrspace(1) @Config to ptr), ptr
; REPLAY: store i64 16, ptr
; REPLAY: store ptr null, ptr
; REPLAY: call void @__ig_setup_globals(ptr %context, ptr %{{.*}}, i32 2)
; REPLAY-NEXT: call void @__ig_write_pointer_fields(ptr %context)
; REPLAY: define protected void @__ig_setup_globals(

; GENERATE-LABEL: define ptx_kernel void @__ig_setup(ptr %context)
; GENERATE: call void @__ig_setup_globals(ptr %context, ptr %{{.*}}, i32 2)
; GENERATE-NEXT: ret void
; AMDGPU writes constant memory from the kernel like global memory.
; GENERATE-AMDGPU-LABEL: define amdgpu_kernel void @__ig_setup(ptr %context)
; GENERATE-AMDGPU: store ptr addrspacecast (ptr addrspace(4) @Coeffs to ptr), ptr addrspace(5)
; GENERATE-AMDGPU: call void @__ig_setup_globals(ptr %context, ptr %{{.*}}, i32 2)
