; A 64-bit shared pointer read from generic memory may hold a pointer token's
; bits, as when a struct with such a field was copied from input as an integer,
; so it is checked once read: __ig_check_segment_cast, error 7 for a token,
; then the error check, before any use. The replay image reads it as it is.
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %s 2>&1 | FileCheck %s --implicit-check-not=warning:
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-image=replay -inputgen-gpu-runtime-bitcode=%S/runtimes/inputgen_gpu_replay_rt.ll -inputgen-gpu-entry-function=entry -S %s 2>&1 | FileCheck %s --check-prefix=REPLAY --implicit-check-not=warning:

; CHECK-LABEL: define i32 @entry(
; CHECK: %reloaded = load ptr addrspace(3), ptr {{%.*}}
; CHECK-NEXT: [[BITS:%.*]] = ptrtoint ptr addrspace(3) %reloaded to i64
; CHECK-NEXT: [[PTR:%.*]] = inttoptr i64 [[BITS]] to ptr
; CHECK-NEXT: call void @__ig_check_segment_cast(ptr [[PTR]])
; CHECK-NEXT: call i32 @__ig_error_pending()
; CHECK: %v = load i32, ptr addrspace(3) %reloaded
; CHECK-LABEL: define {{.*}} @__ig_entry(

; REPLAY-LABEL: define i32 @entry(
; REPLAY-NOT: __ig_
; REPLAY: %v = load i32, ptr addrspace(3) %reloaded

@smem = addrspace(3) global i32 0

define i32 @entry() {
  %slot = alloca ptr addrspace(3)
  store ptr addrspace(3) @smem, ptr %slot
  %reloaded = load ptr addrspace(3), ptr %slot
  %v = load i32, ptr addrspace(3) %reloaded
  ret i32 %v
}
