; By-value arguments in the generate image (plan Amendment 1): no copy is
; made. Object 0 holds each by-value argument's pointer, which __ig_entry
; loads with kind 8 (INPUTGEN_GPU_VALUE_BYVAL_POINTER), so the runtime makes
; the struct a by-value object: its values drawn in the shared object by the
; program's own loads, each thread's writes kept in its own slot. The exported
; table @__ig_byval_slots gives, per by-value argument, its offset in object 0,
; its slot's offset (a multiple of 16) and its size; __ig_entry hands it to
; the runtime first, and the host reads it to reserve the slots. The entry
; function loses byval and gets the token. The replay image keeps byval, so
; the call itself copies; it carries the same table as data, with the count
; @__ig_byval_count, for the host to check a record against before a native
; replay, and hands the runtime nothing.
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %s 2>&1 | FileCheck %s --implicit-check-not=warning:
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %s 2>&1 | FileCheck %s --check-prefix=REPLAY --implicit-check-not=warning:

; CHECK: @__ig_byval_slots = protected constant [2 x { i64, i64, i64 }] [{ i64, i64, i64 } { i64 0, i64 0, i64 16 }, { i64, i64, i64 } { i64 16, i64 16, i64 3 }], align 8
; CHECK-LABEL: define i32 @entry(ptr align 8 %a, i32 %n, ptr align 1 %b)
; CHECK-LABEL: define ptx_kernel void @__ig_entry(
; CHECK-NEXT: entry:
; CHECK-NEXT: call void @__ig_set_byval_slots(ptr @__ig_byval_slots, i32 2)
; CHECK: call ptr @__ig_pre_load(ptr %{{[0-9]+}}, i32 0, i64 8, i64 8, i32 8,
; CHECK: call ptr @__ig_pre_load(ptr %{{[0-9]+}}, i32 0, i64 4, i64 4, i32 1,
; CHECK: call ptr @__ig_pre_load(ptr %{{[0-9]+}}, i32 0, i64 8, i64 8, i32 8,
; CHECK-NOT: alloca
; CHECK: call i32 @entry(ptr %a, i32 %n, ptr %b)

; REPLAY: @__ig_byval_slots = protected constant [2 x { i64, i64, i64 }] [{ i64, i64, i64 } { i64 0, i64 0, i64 16 }, { i64, i64, i64 } { i64 16, i64 16, i64 3 }], align 8
; REPLAY: @__ig_byval_count = protected constant i32 2, align 8
; REPLAY-NOT: __ig_set_byval_slots
; REPLAY: define i32 @entry(ptr byval(%pair) align 8 %a, i32 %n, ptr byval([3 x i8]) align 1 %b)
; REPLAY-NOT: __ig_set_byval_slots

%pair = type { i32, ptr }

define i32 @entry(ptr byval(%pair) align 8 %a, i32 %n, ptr byval([3 x i8]) align 1 %b) {
  %x = load i32, ptr %a, align 8
  store i32 %n, ptr %a, align 8
  %f = load i8, ptr %b, align 1, !range !0
  %fz = zext i8 %f to i32
  %r = add i32 %x, %fz
  ret i32 %r
}

!0 = !{i8 0, i8 2}
