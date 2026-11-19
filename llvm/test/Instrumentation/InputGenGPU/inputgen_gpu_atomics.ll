; An atomicrmw or cmpxchg of memory that may be input gets __ig_pre_load, as a
; load of the value it reads, with its value kind, then the error check, and
; then accesses memory through the returned generic pointer, keeping its
; operation, ordering and alignment. Atomics of types without callbacks still
; reject the program.
; RUN: split-file %s %t
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/accepted.ll 2>&1 | FileCheck %s
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/vector.ll 2>&1 | FileCheck %s --check-prefix=VECTOR
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/wide.ll 2>&1 | FileCheck %s --check-prefix=WIDE
; CHECK-NOT: warning:
; CHECK-LABEL: define i32 @entry(
; CHECK: [[ADD:%.*]] = call ptr @__ig_pre_load(ptr %p, i32 0, i64 4, i64 4, i32 1, i64 -9223372036854775808, i64 9223372036854775807, ptr null, i32 0)
; CHECK-NEXT: call i32 @__ig_error_pending()
; CHECK: %old = atomicrmw add ptr [[ADD]], i32 1 monotonic, align 4
; CHECK: [[FADD:%.*]] = call ptr @__ig_pre_load(ptr %f, i32 0, i64 4, i64 4, i32 2,
; CHECK: %oldf = atomicrmw fadd ptr [[FADD]], float 1.000000e+00 monotonic, align 4
; CHECK: [[CAS:%.*]] = call ptr @__ig_pre_load(ptr %p, i32 0, i64 4, i64 4, i32 1,
; CHECK: %pair = cmpxchg ptr [[CAS]], i32 9, i32 10 monotonic monotonic, align 4
; CHECK: [[XCHG:%.*]] = call ptr @__ig_pre_load(ptr %pp, i32 0, i64 8, i64 8, i32 4,
; CHECK: %swapped = atomicrmw xchg ptr [[XCHG]], ptr %q seq_cst, align 8
; CHECK: [[G_REAL:%.*]] = addrspacecast ptr addrspace(1) %g to ptr
; CHECK-NEXT: [[G:%.*]] = select i1 {{%.*}}, ptr {{%.*}}, ptr [[G_REAL]]
; CHECK-NEXT: [[GADD:%.*]] = call ptr @__ig_pre_load(ptr [[G]], i32 1, i64 4, i64 4, i32 1,
; CHECK: %gold = atomicrmw add ptr [[GADD]], i32 2 monotonic, align 4
; CHECK: [[G2_REAL:%.*]] = addrspacecast ptr addrspace(1) %g to ptr
; CHECK-NEXT: [[G2:%.*]] = select i1 {{%.*}}, ptr {{%.*}}, ptr [[G2_REAL]]
; CHECK-NEXT: [[GCAS:%.*]] = call ptr @__ig_pre_load(ptr [[G2]], i32 1, i64 8, i64 8, i32 5,
; CHECK: %gpair = cmpxchg weak volatile ptr [[GCAS]], ptr addrspace(1) null, ptr addrspace(1) %g syncscope("block") acq_rel monotonic, align 8
; Shared memory is never input, so its atomics are used directly.
; CHECK-NOT: call ptr @__ig_pre_load
; CHECK: %sold = atomicrmw add ptr addrspace(3) @shared, i32 1 monotonic, align 4
; CHECK: define {{.*}} @__ig_entry
; VECTOR: warning: InputGen GPU does not support this atomicrmw of memory that may be input in 'entry'
; VECTOR-NOT: @__ig_entry
; WIDE: warning: InputGen GPU does not support this cmpxchg of memory that may be input in 'entry'
; WIDE-NOT: @__ig_entry

;--- accepted.ll
target triple = "nvptx64-nvidia-cuda"
@shared = addrspace(3) global i32 0
define i32 @entry(ptr %p, ptr addrspace(1) %g, ptr %pp, ptr %q) {
  %old = atomicrmw add ptr %p, i32 1 monotonic, align 4
  %f = getelementptr inbounds i8, ptr %p, i64 8
  %oldf = atomicrmw fadd ptr %f, float 1.0 monotonic, align 4
  %pair = cmpxchg ptr %p, i32 9, i32 10 monotonic monotonic, align 4
  %x = extractvalue { i32, i1 } %pair, 0
  %swapped = atomicrmw xchg ptr %pp, ptr %q seq_cst, align 8
  %gold = atomicrmw add ptr addrspace(1) %g, i32 2 monotonic, align 4
  %gpair = cmpxchg weak volatile ptr addrspace(1) %g, ptr addrspace(1) null, ptr addrspace(1) %g syncscope("block") acq_rel monotonic, align 8
  %sold = atomicrmw add ptr addrspace(3) @shared, i32 1 monotonic, align 4
  %s = add i32 %old, %x
  %t = add i32 %s, %gold
  %u = add i32 %t, %sold
  ret i32 %u
}

;--- vector.ll
target triple = "nvptx64-nvidia-cuda"
define <2 x half> @helper(ptr %p) {
  %old = atomicrmw fadd ptr %p, <2 x half> <half 1.0, half 1.0> monotonic, align 4
  ret <2 x half> %old
}
define void @entry(ptr %p) {
  %v = call <2 x half> @helper(ptr %p)
  ret void
}

;--- wide.ll
target triple = "nvptx64-nvidia-cuda"
define void @entry(ptr %p) {
  %pair = cmpxchg ptr %p, i128 0, i128 1 monotonic monotonic, align 16
  ret void
}
