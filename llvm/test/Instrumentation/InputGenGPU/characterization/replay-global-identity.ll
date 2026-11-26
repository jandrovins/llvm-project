; Adding replay entry points must preserve globals and all original functions,
; including mutable definitions, address expressions and llvm.used entries.
; Both sides go through llvm-extract, which changes internal linkage to hidden.
; RUN: sed -e '$a define void @__ig_replay_setup() { ret void }' %s > %t.input.ll
; RUN: llvm-extract --delete --rfunc='^__ig_replay_(setup|entry)$' -S %t.input.ll | opt -passes=strip-dead-prototypes -S -o %t.original.ll
; RUN: opt -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %s -o %t.replay.ll
; RUN: llvm-extract --delete --rfunc='^__ig_replay_(setup|entry)$' -S %t.replay.ll | opt -passes=strip-dead-prototypes -S -o %t.stripped.ll
; RUN: sed -e '/^; ModuleID/d' -e '/^source_filename/d' %t.original.ll > %t.expected
; RUN: sed -e '/^; ModuleID/d' -e '/^source_filename/d' -e '/^@__ig_entry_name = /d' -e '/^@__ig_byval_count = /d' -e '/^@__ig_byval_slots = /d' %t.stripped.ll | diff %t.expected -

target triple = "nvptx64-nvidia-cuda"
target datalayout = "e-p:64:64-i64:64-n32:64"
@scalar = global i32 3
@array = internal addrspace(1) global [2 x i32] [i32 5, i32 7]
@aggregate = internal global { i8, i32 } { i8 1, i32 9 }
@bank = addrspace(4) externally_initialized constant i32 11
@fixed = internal addrspace(4) constant i32 13
@shared = internal addrspace(3) global i32 0
@interior = internal constant ptr addrspace(1) getelementptr ([2 x i32], ptr addrspace(1) @array, i64 0, i64 1)
@llvm.used = appending global [2 x ptr] [ptr @scalar, ptr addrspacecast (ptr addrspace(4) @bank to ptr)], section "llvm.metadata"

define i32 @entry() {
  %a = load volatile i32, ptr @scalar, align 4
  %b = load volatile i32, ptr addrspace(1) getelementptr ([2 x i32], ptr addrspace(1) @array, i64 0, i64 1), align 4
  %c = load volatile i32, ptr getelementptr ({ i8, i32 }, ptr @aggregate, i64 0, i32 1), align 4
  %d = load volatile i32, ptr addrspace(4) @bank, align 4
  %ab = add i32 %a, %b
  %cd = add i32 %c, %d
  %r = add i32 %ab, %cd
  ret i32 %r
}
