; A musttail call must be followed at once by its ret, so the pass adds no
; error check after it; the caller's own caller checks instead. Plain calls to
; the same functions keep their checks. Both images verify on both targets.
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-entry-function=entry -S %s 2>&1 | FileCheck %s --implicit-check-not=warning:
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-entry-function=entry -S %s 2>&1 | FileCheck %s --implicit-check-not=warning:
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %s 2>&1 | FileCheck %s --check-prefix=REPLAY --implicit-check-not=warning:
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %s 2>&1 | FileCheck %s --check-prefix=REPLAY --implicit-check-not=warning:

define internal i32 @scalar(i32 %x) {
  ret i32 %x
}

define internal i32 @leaf(ptr %p) {
  %v = load i32, ptr %p, align 4
  ret i32 %v
}

; One musttail level.
define internal i32 @middle(ptr %p) {
  %r = musttail call i32 @leaf(ptr %p)
  ret i32 %r
}

; Two musttail levels.
define internal i32 @outer(ptr %p) {
  %r = musttail call i32 @middle(ptr %p)
  ret i32 %r
}

; A musttail call to a function with no access. Declarations are rejected.
define internal i32 @to_external(i32 %x) {
  %r = musttail call i32 @scalar(i32 %x)
  ret i32 %r
}

; The entry calls each helper normally, then ends with its own musttail call.
define i32 @entry(ptr %p) {
  %a = call i32 @middle(ptr %p)
  %b = call i32 @outer(ptr %p)
  %c = call i32 @to_external(i32 %a)
  %r = musttail call i32 @leaf(ptr %p)
  ret i32 %r
}

; CHECK-LABEL: define internal i32 @middle(
; CHECK-NEXT: %r = musttail call i32 @leaf(ptr %p)
; CHECK-NEXT: ret i32 %r
; CHECK-LABEL: define internal i32 @outer(
; CHECK-NEXT: %r = musttail call i32 @middle(ptr %p)
; CHECK-NEXT: ret i32 %r
; CHECK-LABEL: define internal i32 @to_external(
; CHECK-NEXT: %r = musttail call i32 @scalar(i32 %x)
; CHECK-NEXT: ret i32 %r
; CHECK-LABEL: define {{.*}}i32 @entry(
; CHECK: %a = call i32 @middle(ptr %p)
; CHECK-NEXT: call i32 @__ig_error_pending()
; CHECK: %b = call i32 @outer(ptr %p)
; CHECK-NEXT: call i32 @__ig_error_pending()
; CHECK: %c = call i32 @to_external(i32 %a)
; CHECK-NEXT: call i32 @__ig_error_pending()
; CHECK: %r = musttail call i32 @leaf(ptr %p)
; CHECK-NEXT: ret i32 %r
; CHECK: define {{(ptx_kernel|amdgpu_kernel)}} void @__ig_entry(
; CHECK: call i32 @entry(
; CHECK-NEXT: call i32 @__ig_error_pending()

; The replay image is the program's own code, musttail calls included.
; REPLAY-LABEL: define internal i32 @middle(
; REPLAY-NEXT: %r = musttail call i32 @leaf(ptr %p)
; REPLAY-NEXT: ret i32 %r
; REPLAY-LABEL: define {{.*}}i32 @entry(
; REPLAY: %r = musttail call i32 @leaf(ptr %p)
; REPLAY-NEXT: ret i32 %r
; REPLAY: define {{(ptx_kernel|amdgpu_kernel)}} void @__ig_replay_entry(
