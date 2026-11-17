; Scalar-only calls to code outside the instrumented closure remain usable.
; Keep this independent of calls through input-derived function pointers, whose
; acceptance is deliberately changing. Check both image kinds and targets.
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-entry-function=entry -S %s 2>&1 | FileCheck %s --check-prefix=GENERATE --implicit-check-not=warning:
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-entry-function=entry -S %s 2>&1 | FileCheck %s --check-prefix=GENERATE --implicit-check-not=warning:
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %s 2>&1 | FileCheck %s --check-prefix=REPLAY --implicit-check-not=warning:
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %s 2>&1 | FileCheck %s --check-prefix=REPLAY --implicit-check-not=warning:
; GENERATE: define {{(ptx_kernel|amdgpu_kernel)}} void @__ig_entry(
; REPLAY: define {{(ptx_kernel|amdgpu_kernel)}} void @__ig_replay_entry(

@table = internal constant [2 x ptr] [ptr @first, ptr @second]
declare i32 @first(i32)
declare i32 @second(i32)
declare i32 @personality(...)

; A musttail call to an external scalar function is already valid and must
; remain valid when musttail calls to instrumented helpers become supported.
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
