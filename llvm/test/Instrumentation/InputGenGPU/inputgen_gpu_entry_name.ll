; Both images hold the entry function's name, NUL-terminated and exported, for
; the host to print; a module that already uses the name is rejected.
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %s | FileCheck %s
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-image=replay -inputgen-gpu-runtime-bitcode=%S/runtimes/inputgen_gpu_replay_rt.ll -inputgen-gpu-entry-function=entry -S %s | FileCheck %s
; RUN: sed -e 's/^; NAME-TAKEN: //' %s | opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S 2>&1 | FileCheck %s --check-prefix=TAKEN
; RUN: sed -e 's/^; NAME-TAKEN: //' %s | opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-image=replay -inputgen-gpu-runtime-bitcode=%S/runtimes/inputgen_gpu_replay_rt.ll -inputgen-gpu-entry-function=entry -S 2>&1 | FileCheck %s --check-prefix=TAKEN

; CHECK: @__ig_entry_name = protected constant [6 x i8] c"entry\00"

; TAKEN: warning: {{.*}}inputgen entry point '__ig_entry_name' already exists
; TAKEN: @__ig_entry_name = global i32 0
; TAKEN-NOT: @__ig_entry_name =

; NAME-TAKEN: @__ig_entry_name = global i32 0

define i32 @entry(ptr %p) {
  %x = load i32, ptr %p, align 4
  ret i32 %x
}
