; Calls to code outside the instrumented closure, even with scalar arguments
; only, are rejected since virtual-pointers-simple (the Judge's M1): such code
; may use any value as an address. Both image kinds and targets reject, with
; no entry kernel.
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-entry-function=entry -S %s 2>&1 | FileCheck %s
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-entry-function=entry -S %s 2>&1 | FileCheck %s
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %s 2>&1 | FileCheck %s
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %s 2>&1 | FileCheck %s
; CHECK: warning: InputGen GPU does not support calling '{{first|second}}', which it cannot instrument, in 'entry'
; CHECK-NOT: @__ig_entry(
; CHECK-NOT: @__ig_replay_entry(

@table = internal constant [2 x ptr] [ptr @first, ptr @second]
declare i32 @first(i32)
declare i32 @second(i32)
declare i32 @personality(...)

; A musttail call to an external scalar function.
define internal i32 @external_tail(i32 %x) {
  %r = musttail call i32 @first(i32 %x)
  ret i32 %r
}

define i32 @entry(i32 %x, i1 %choose) personality ptr @personality {
  %a = call i32 @external_tail(i32 %x)
  %fn = select i1 %choose, ptr @first, ptr @second
  %b = call i32 %fn(i32 %a)
  %index = zext i1 %choose to i64
  %slot = getelementptr [2 x ptr], ptr @table, i64 0, i64 %index
  %loaded = load ptr, ptr %slot, align 8
  %c = invoke i32 %loaded(i32 %b) to label %normal unwind label %unwind
normal:
  %d = tail call i32 @second(i32 %c)
  ret i32 %d
unwind:
  %lp = landingpad { ptr, i32 } cleanup
  resume { ptr, i32 } %lp
}
