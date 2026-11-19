; A pointer token is aligned as its offset, while the object behind it is only
; 16-byte aligned, so in the generate image an access through a callback's
; result claims at most align 16. The callback still gets the original
; alignment, which the runtime checks on the offset. The same holds for an
; atomic and a memset. The replay image keeps every alignment.
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-entry-function=entry -S %s 2>&1 | FileCheck %s --implicit-check-not=warning:
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-runtime-bitcode=%S/runtimes/inputgen_gpu_replay_rt.ll -inputgen-gpu-entry-function=entry -S %s 2>&1 | FileCheck %s --check-prefix=REPLAY --implicit-check-not=warning:

; CHECK-LABEL: define i32 @entry(
; CHECK: [[L:%.*]] = call ptr @__ig_pre_load(ptr %p, i32 0, i64 4, i64 32, i32 1,
; CHECK: %x = load i32, ptr [[L]], align 16
; CHECK: [[S:%.*]] = call ptr @__ig_pre_store(ptr %p, i32 0, i64 4, i64 32, i32 1)
; CHECK: store i32 %x, ptr [[S]], align 16
; CHECK: [[A:%.*]] = call ptr @__ig_pre_load(ptr %p, i32 0, i64 4, i64 32, i32 1,
; CHECK: atomicrmw add ptr [[A]], i32 1 monotonic, align 16
; CHECK: [[Z:%.*]] = call ptr @__ig_pre_memset(ptr %p, i32 0, i64 8, i64 32)
; CHECK: call void @llvm.memset.p0.i64(ptr align 16 [[Z]], i8 0, i64 8, i1 false)
; CHECK: define {{.*}} @__ig_entry(

; REPLAY-LABEL: define i32 @entry(
; REPLAY: %x = load i32, ptr %p, align 32
; REPLAY: store i32 %x, ptr %p, align 32
; REPLAY: atomicrmw add ptr %p, i32 1 monotonic, align 32
; REPLAY: call void @llvm.memset.p0.i64(ptr align 32 %p, i8 0, i64 8, i1 false)

define i32 @entry(ptr %p) {
  %x = load i32, ptr %p, align 32
  store i32 %x, ptr %p, align 32
  %old = atomicrmw add ptr %p, i32 1 monotonic, align 32
  call void @llvm.memset.p0.i64(ptr align 32 %p, i8 0, i64 8, i1 false)
  ret i32 %old
}
