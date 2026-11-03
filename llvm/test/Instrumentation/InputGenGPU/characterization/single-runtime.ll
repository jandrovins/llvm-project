; RUN: llvm-link %S/../runtimes/inputgen_gpu_state_rt.ll %S/../runtimes/inputgen_gpu_callbacks_rt.ll -o %t.bc
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -inputgen-gpu-runtime-bitcode=%t.bc -S %s | FileCheck %s
; CHECK: define ptx_kernel void @__ig_entry(
; CHECK-DAG: define protected ptr @__ig_prepare_thread(
; CHECK-DAG: define protected void @__ig_store_result(
; CHECK-DAG: define protected ptr @__ig_pre_load(
define i32 @entry(ptr %p) {
  %x = load i32, ptr %p
  ret i32 %x
}
