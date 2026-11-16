; After an invoke of an instrumented function, the error check goes on the
; invoke's normal edge: a new block when the destination has other
; predecessors, which keep reaching it unchecked, with its PHIs updated; the
; unwind edge and the landing pad are left alone, since a failing function
; returns normally. A callbr can only call inline asm (asm goto), never an
; instrumented function: with a pointer operand it rejects the program like any
; call InputGen cannot see, and without one it is used directly.
; RUN: split-file %s %t
; RUN: opt -passes=inputgen-gpu,verify -inputgen-gpu-entry-function=entry -S %t/invoke.ll 2>&1 | FileCheck %s
; RUN: opt -passes=inputgen-gpu,verify -inputgen-gpu-entry-function=entry -S %t/callbr-pointer.ll 2>&1 | FileCheck %s --check-prefix=CALLBR-POINTER
; RUN: opt -passes=inputgen-gpu,verify -inputgen-gpu-entry-function=entry -S %t/callbr.ll 2>&1 | FileCheck %s --check-prefix=CALLBR
; CHECK-NOT: warning:
; CHECK-LABEL: define i32 @entry(
; CHECK: first:
; CHECK-NEXT: %a = invoke i32 @helper(ptr %p)
; CHECK-NEXT: to label %[[EDGE:.*]] unwind label %lpad
; CHECK: [[EDGE]]:
; CHECK-NEXT: [[E1:%.*]] = call i32 @__ig_error_pending()
; CHECK-NEXT: [[F1:%.*]] = icmp ne i32 [[E1]], 0
; CHECK-NEXT: br i1 [[F1]], label %inputgen.error, label %[[OK1:.*]]
; CHECK: [[OK1]]:
; CHECK-NEXT: br label %join
; CHECK: second:
; CHECK-NEXT: %b = invoke i32 @helper(ptr %p)
; CHECK-NEXT: to label %[[TOP:.*]] unwind label %lpad
; CHECK: [[TOP]]:
; CHECK-NEXT: [[E2:%.*]] = call i32 @__ig_error_pending()
; CHECK-NEXT: [[F2:%.*]] = icmp ne i32 [[E2]], 0
; CHECK-NEXT: br i1 [[F2]], label %inputgen.error, label %[[OK2:.*]]
; CHECK: [[OK2]]:
; CHECK-NEXT: br label %only
; CHECK: only:
; CHECK-NEXT: call void @observe(i32 %b)
; The other predecessor still reaches the join unchecked.
; CHECK: join:
; CHECK-NEXT: %r = phi i32 [ %a, %[[OK1]] ], [ %b, %only ]
; CHECK: lpad:
; CHECK-NEXT: %lp = landingpad { ptr, i32 }
; CHECK-NEXT: cleanup
; CHECK-NEXT: resume { ptr, i32 } %lp
; CHECK: inputgen.error:
; CHECK-NEXT: ret i32 0
; CHECK: define {{.*}} @__ig_entry
; CALLBR-POINTER: warning: InputGen GPU does not support passing pointer arguments to indirect or external calls in 'entry'
; CALLBR-POINTER-NOT: @__ig_entry
; CALLBR-NOT: warning:
; CALLBR: callbr void asm "", "r,!i"(i32 %n)
; CALLBR-NOT: __ig_error_pending
; CALLBR: define {{.*}} @__ig_entry

;--- invoke.ll
target triple = "nvptx64-nvidia-cuda"
declare i32 @personality(...)
declare void @observe(i32)
define internal i32 @helper(ptr %p) {
  %v = load i32, ptr %p, align 4
  ret i32 %v
}
define i32 @entry(ptr %p, i1 %c) personality ptr @personality {
entry:
  br i1 %c, label %first, label %second
first:
  %a = invoke i32 @helper(ptr %p) to label %join unwind label %lpad
second:
  %b = invoke i32 @helper(ptr %p) to label %only unwind label %lpad
only:
  call void @observe(i32 %b)
  br label %join
join:
  %r = phi i32 [ %a, %first ], [ %b, %only ]
  call void @observe(i32 %r)
  ret i32 %r
lpad:
  %lp = landingpad { ptr, i32 } cleanup
  resume { ptr, i32 } %lp
}

;--- callbr-pointer.ll
target triple = "nvptx64-nvidia-cuda"
define void @entry(ptr %p) {
  callbr void asm "", "r,!i"(ptr %p) to label %normal [label %other]
normal:
  ret void
other:
  ret void
}

;--- callbr.ll
target triple = "nvptx64-nvidia-cuda"
define void @entry(i32 %n) {
  callbr void asm "", "r,!i"(i32 %n) to label %normal [label %other]
normal:
  ret void
other:
  ret void
}
