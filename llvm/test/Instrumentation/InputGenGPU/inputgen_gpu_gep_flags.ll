; In the generate image a pointer may be a token, which is no address: a GEP of
; one may cross what LLVM takes for an object's end, so inbounds, nusw and nuw
; go from every GEP of the instrumented functions and the entry kernel, the
; pass's own included. The replay image keeps every flag.
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %s 2>&1 | FileCheck %s
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %s 2>&1 | FileCheck %s
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-image=replay -inputgen-gpu-runtime-bitcode=%S/runtimes/inputgen_gpu_replay_rt.ll -inputgen-gpu-entry-function=entry -S %s 2>&1 | FileCheck %s --check-prefix=REPLAY
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu -inputgen-gpu-image=replay -inputgen-gpu-runtime-bitcode=%S/runtimes/inputgen_gpu_replay_rt.ll -inputgen-gpu-entry-function=entry -S %s 2>&1 | FileCheck %s --check-prefix=REPLAY

; CHECK-NOT: warning:
; CHECK-LABEL: define i32 @helper(
; CHECK: %q = getelementptr i32, ptr %p, i64 4
; CHECK-LABEL: define i32 @entry(
; CHECK: %a = getelementptr i32, ptr %p, i64 1
; CHECK: %b = getelementptr i32, ptr %p, i64 2
; CHECK: %c = getelementptr i32, ptr %p, i64 3
; CHECK-LABEL: define {{.*}} @__ig_entry(
; CHECK-NOT: getelementptr {{inbounds|nusw|nuw}}
; CHECK: ret void

; REPLAY-NOT: warning:
; REPLAY-LABEL: define i32 @helper(
; REPLAY: %q = getelementptr inbounds i32, ptr %p, i64 4
; REPLAY-LABEL: define i32 @entry(
; REPLAY: %a = getelementptr inbounds i32, ptr %p, i64 1
; REPLAY: %b = getelementptr nusw i32, ptr %p, i64 2
; REPLAY: %c = getelementptr nuw i32, ptr %p, i64 3

define i32 @helper(ptr %p) {
  %q = getelementptr inbounds i32, ptr %p, i64 4
  %v = load i32, ptr %q
  ret i32 %v
}

define i32 @entry(ptr %p) {
  %a = getelementptr inbounds i32, ptr %p, i64 1
  %b = getelementptr nusw i32, ptr %p, i64 2
  %c = getelementptr nuw i32, ptr %p, i64 3
  %x = load i32, ptr %a
  %y = load i32, ptr %b
  %z = load i32, ptr %c
  %h = call i32 @helper(ptr %p)
  %s1 = add i32 %x, %y
  %s2 = add i32 %s1, %z
  %s3 = add i32 %s2, %h
  ret i32 %s3
}
