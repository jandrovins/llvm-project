; Hint analysis must remain optional for programs whose conditions it cannot
; model. Check the public result (a verified entry kernel, with no warning),
; without constraining which instructions receive additional instrumentation.
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-entry-function=entry -S %s 2>&1 | FileCheck %s --implicit-check-not=warning:
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-entry-function=entry -S %s 2>&1 | FileCheck %s --implicit-check-not=warning:
; CHECK: define {{(ptx_kernel|amdgpu_kernel)}} void @__ig_entry(

define internal i32 @opaque_scalar(i32 %x) {
  %y = mul i32 %x, 3
  ret i32 %y
}

; Scalar calls of defined functions, including indirect calls, are accepted
; (a declaration is rejected since virtual-pointers-simple). An indirect
; call through a function pointer that may come from input, such as the
; helper's own %fn parameter, is rejected, so the callee comes from a constant
; table of functions (edit approved by the user).
@callees = internal constant [1 x ptr] [ptr @opaque_scalar]

define internal i32 @called_condition(ptr %fn, i32 %x) {
  %a = call i32 @opaque_scalar(i32 %x)
  %callee = load ptr, ptr @callees, align 8
  %b = call i32 %callee(i32 %a)
  %c = icmp slt i32 %b, %x
  br i1 %c, label %yes, label %no
yes:
  ret i32 1
no:
  ret i32 0
}

; A condition can depend on an effectful read, a PHI, and a second input.
define internal i32 @loop_condition(ptr %p, i32 %limit) {
start:
  br label %loop
loop:
  %i = phi i32 [ 0, %start ], [ %next, %loop ]
  %value = load volatile i32, ptr %p, align 4
  %next = add i32 %i, 1
  %below = icmp slt i32 %next, %limit
  %nonzero = icmp ne i32 %value, 0
  %again = and i1 %below, %nonzero
  br i1 %again, label %loop, label %exit
exit:
  ret i32 %value
}

; Irreducible control flow is accepted even when path analysis cannot model it.
define internal i32 @irreducible(i1 %choose, i1 %repeat) {
start:
  br i1 %choose, label %left, label %right
left:
  br label %right
right:
  br i1 %repeat, label %left, label %exit
exit:
  ret i32 0
}

define i32 @entry(ptr %p, ptr %fn, i32 %x, double %d) {
  %v = load atomic i32, ptr %p monotonic, align 4
  %null = icmp eq ptr %p, null
  %unordered = fcmp uno double %d, 0.0
  %choose = or i1 %null, %unordered
  %r = call i32 @irreducible(i1 %choose, i1 false)
  switch i32 %v, label %default [ i32 2, label %case
                                i32 17, label %case ]
case:
  %a = call i32 @loop_condition(ptr %p, i32 %x)
  br label %merge
default:
  %b = call i32 @called_condition(ptr %fn, i32 %x)
  br label %merge
merge:
  %value = phi i32 [ %a, %case ], [ %b, %default ]
  %result = select i1 %choose, i32 %value, i32 %r
  ret i32 %result
}
