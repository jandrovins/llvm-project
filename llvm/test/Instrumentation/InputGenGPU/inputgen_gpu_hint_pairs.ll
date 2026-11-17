; Two loop bounds read from consecutive elements of one array at a variable
; index, such as CSR row offsets A[i] and A[i + 1], pass the ascending kind
; (INPUTGEN_GPU_VALUE_INTEGER | INPUTGEN_GPU_VALUE_ASCENDING, 257); nothing else
; does.
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %s | FileCheck %s
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %s | FileCheck %s
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -inputgen-gpu-hints=0 -S %s | FileCheck %s --check-prefix=OFF
; OFF-NOT: i32 257,

define i32 @entry(ptr %a, ptr %b, i64 %i) {
  %r0 = call i32 @spilled(ptr %a, i64 %i)
  %r1 = call i32 @folded(ptr %a, i64 %i)
  %r2 = call i32 @reassigned(ptr %a, i64 %i)
  %r3 = call i32 @twoarrays(ptr %a, ptr %b, i64 %i)
  %r4 = call i32 @stridetwo(ptr %a, i64 %i)
  %r5 = call i32 @indices(ptr %a, ptr %b, i64 %i)
  %r6 = call i32 @notequal(ptr %a, i64 %i)
  %r7 = call i32 @inclusive(ptr %a, i64 %i)
  %r8 = call i32 @downward(ptr %a, i64 %i)
  ret i32 0
}

; The -O0 form: the array, the row and the loop variable live in locals, and
; the row is spilled once, so both index expressions start from its value.
; CHECK-LABEL: define internal i32 @spilled(
; CHECK: call ptr @__ig_pre_load(ptr %start.addr, i32 0, i64 4, i64 4, i32 257, i64 1, i64 8, ptr null, i32 0)
; CHECK: call ptr @__ig_pre_load(ptr %end.addr, i32 0, i64 4, i64 4, i32 257, i64 1, i64 8, ptr null, i32 0)
define internal i32 @spilled(ptr %a, i64 %i) #0 {
entry:
  %a.slot = alloca ptr, align 8, addrspace(5)
  %a.addr = addrspacecast ptr addrspace(5) %a.slot to ptr
  %i.slot = alloca i64, align 8, addrspace(5)
  %i.addr = addrspacecast ptr addrspace(5) %i.slot to ptr
  %j.slot = alloca i32, align 4, addrspace(5)
  %j.addr = addrspacecast ptr addrspace(5) %j.slot to ptr
  store ptr %a, ptr %a.addr, align 8
  store i64 %i, ptr %i.addr, align 8
  %a0 = load ptr, ptr %a.addr, align 8
  %i0 = load i64, ptr %i.addr, align 8
  %start.addr = getelementptr inbounds i32, ptr %a0, i64 %i0
  %start = load i32, ptr %start.addr, align 4
  store i32 %start, ptr %j.addr, align 4
  br label %cond
cond:
  %j = load i32, ptr %j.addr, align 4
  %a1 = load ptr, ptr %a.addr, align 8
  %i1 = load i64, ptr %i.addr, align 8
  %next = add nsw i64 %i1, 1
  %end.addr = getelementptr inbounds i32, ptr %a1, i64 %next
  %end = load i32, ptr %end.addr, align 4
  %c = icmp slt i32 %j, %end
  br i1 %c, label %body, label %exit
body:
  %inc = add nsw i32 %j, 1
  store i32 %inc, ptr %j.addr, align 4
  br label %cond
exit:
  ret i32 %j
}

; The -O2 form: the second element is a constant byte offset from the first.
; CHECK-LABEL: define internal i32 @folded(
; CHECK: call ptr @__ig_pre_load(ptr %start.addr, i32 0, i64 4, i64 4, i32 257,
; CHECK: call ptr @__ig_pre_load(ptr %end.addr, i32 0, i64 4, i64 4, i32 257,
define internal i32 @folded(ptr %a, i64 %i) {
entry:
  %start.addr = getelementptr inbounds i32, ptr %a, i64 %i
  %start = load i32, ptr %start.addr, align 4
  %end.addr = getelementptr inbounds i8, ptr %start.addr, i64 4
  %end = load i32, ptr %end.addr, align 4
  br label %cond
cond:
  %j = phi i32 [ %start, %entry ], [ %inc, %body ]
  %c = icmp slt i32 %j, %end
  br i1 %c, label %body, label %exit
body:
  %inc = add nsw i32 %j, 1
  br label %cond
exit:
  ret i32 %j
}

; A row variable stored twice is not one value, so its uses do not pair.
; CHECK-LABEL: define internal i32 @reassigned(
; CHECK-NOT: i32 257,
; CHECK: ret i32
define internal i32 @reassigned(ptr %a, i64 %i) #0 {
entry:
  %i.slot = alloca i64, align 8, addrspace(5)
  %i.addr = addrspacecast ptr addrspace(5) %i.slot to ptr
  store i64 %i, ptr %i.addr, align 8
  %i0 = load i64, ptr %i.addr, align 8
  %start.addr = getelementptr inbounds i32, ptr %a, i64 %i0
  %start = load i32, ptr %start.addr, align 4
  store i64 0, ptr %i.addr, align 8
  %i1 = load i64, ptr %i.addr, align 8
  %next = add nsw i64 %i1, 1
  %end.addr = getelementptr inbounds i32, ptr %a, i64 %next
  %end = load i32, ptr %end.addr, align 4
  br label %cond
cond:
  %j = phi i32 [ %start, %entry ], [ %inc, %body ]
  %c = icmp slt i32 %j, %end
  br i1 %c, label %body, label %exit
body:
  %inc = add nsw i32 %j, 1
  br label %cond
exit:
  ret i32 %j
}

; Bounds from two arrays do not pair.
; CHECK-LABEL: define internal i32 @twoarrays(
; CHECK-NOT: i32 257,
; CHECK: ret i32
define internal i32 @twoarrays(ptr %a, ptr %b, i64 %i) {
entry:
  %start.addr = getelementptr inbounds i32, ptr %a, i64 %i
  %start = load i32, ptr %start.addr, align 4
  %next = add nsw i64 %i, 1
  %end.addr = getelementptr inbounds i32, ptr %b, i64 %next
  %end = load i32, ptr %end.addr, align 4
  br label %cond
cond:
  %j = phi i32 [ %start, %entry ], [ %inc, %body ]
  %c = icmp slt i32 %j, %end
  br i1 %c, label %body, label %exit
body:
  %inc = add nsw i32 %j, 1
  br label %cond
exit:
  ret i32 %j
}

; Elements two apart do not pair.
; CHECK-LABEL: define internal i32 @stridetwo(
; CHECK-NOT: i32 257,
; CHECK: ret i32
define internal i32 @stridetwo(ptr %a, i64 %i) {
entry:
  %start.addr = getelementptr inbounds i32, ptr %a, i64 %i
  %start = load i32, ptr %start.addr, align 4
  %next = add nsw i64 %i, 2
  %end.addr = getelementptr inbounds i32, ptr %a, i64 %next
  %end = load i32, ptr %end.addr, align 4
  br label %cond
cond:
  %j = phi i32 [ %start, %entry ], [ %inc, %body ]
  %c = icmp slt i32 %j, %end
  br i1 %c, label %body, label %exit
body:
  %inc = add nsw i32 %j, 1
  br label %cond
exit:
  ret i32 %j
}

; Consecutive elements used as indices, not loop bounds, do not pair: an
; unrolled loop reads columns C[j] and C[j + 1] this way.
; CHECK-LABEL: define internal i32 @indices(
; CHECK-NOT: i32 257,
; CHECK: ret i32
define internal i32 @indices(ptr %a, ptr %b, i64 %i) {
entry:
  %first.addr = getelementptr inbounds i32, ptr %a, i64 %i
  %first = load i32, ptr %first.addr, align 4
  %second.addr = getelementptr inbounds i8, ptr %first.addr, i64 4
  %second = load i32, ptr %second.addr, align 4
  %f = sext i32 %first to i64
  %s = sext i32 %second to i64
  %x.addr = getelementptr inbounds i32, ptr %b, i64 %f
  %x = load i32, ptr %x.addr, align 4
  %y.addr = getelementptr inbounds i32, ptr %b, i64 %s
  %y = load i32, ptr %y.addr, align 4
  %sum = add i32 %x, %y
  ret i32 %sum
}

; Other forms of the same bound: for (j = start; j != end; ++j),
; CHECK-LABEL: define internal i32 @notequal(
; CHECK: call ptr @__ig_pre_load(ptr %start.addr, i32 0, i64 4, i64 4, i32 257,
; CHECK: call ptr @__ig_pre_load(ptr %end.addr, i32 0, i64 4, i64 4, i32 257,
define internal i32 @notequal(ptr %a, i64 %i) {
entry:
  %start.addr = getelementptr inbounds i32, ptr %a, i64 %i
  %start = load i32, ptr %start.addr, align 4
  %next = add nsw i64 %i, 1
  %end.addr = getelementptr inbounds i32, ptr %a, i64 %next
  %end = load i32, ptr %end.addr, align 4
  br label %cond
cond:
  %j = phi i32 [ %start, %entry ], [ %inc, %body ]
  %inc = add nsw i32 %j, 1
  %c = icmp ne i32 %j, %end
  br i1 %c, label %body, label %exit
body:
  br label %cond
exit:
  ret i32 %j
}

; for (j = start; j <= end - 1; ++j),
; CHECK-LABEL: define internal i32 @inclusive(
; CHECK: call ptr @__ig_pre_load(ptr %start.addr, i32 0, i64 4, i64 4, i32 257,
; CHECK: call ptr @__ig_pre_load(ptr %end.addr, i32 0, i64 4, i64 4, i32 257,
define internal i32 @inclusive(ptr %a, i64 %i) {
entry:
  %start.addr = getelementptr inbounds i32, ptr %a, i64 %i
  %start = load i32, ptr %start.addr, align 4
  %next = add nsw i64 %i, 1
  %end.addr = getelementptr inbounds i32, ptr %a, i64 %next
  %end = load i32, ptr %end.addr, align 4
  %last = sub nsw i32 %end, 1
  br label %cond
cond:
  %j = phi i32 [ %start, %entry ], [ %inc, %body ]
  %inc = add nsw i32 %j, 1
  %c = icmp sle i32 %j, %last
  br i1 %c, label %body, label %exit
body:
  br label %cond
exit:
  ret i32 %j
}

; and for (j = end; j > start; --j).
; CHECK-LABEL: define internal i32 @downward(
; CHECK: call ptr @__ig_pre_load(ptr %start.addr, i32 0, i64 4, i64 4, i32 257,
; CHECK: call ptr @__ig_pre_load(ptr %end.addr, i32 0, i64 4, i64 4, i32 257,
define internal i32 @downward(ptr %a, i64 %i) {
entry:
  %start.addr = getelementptr inbounds i32, ptr %a, i64 %i
  %start = load i32, ptr %start.addr, align 4
  %next = add nsw i64 %i, 1
  %end.addr = getelementptr inbounds i32, ptr %a, i64 %next
  %end = load i32, ptr %end.addr, align 4
  br label %cond
cond:
  %j = phi i32 [ %end, %entry ], [ %dec, %body ]
  %dec = sub nsw i32 %j, 1
  %c = icmp sgt i32 %j, %start
  br i1 %c, label %body, label %exit
body:
  br label %cond
exit:
  ret i32 %j
}

attributes #0 = { noinline optnone }
