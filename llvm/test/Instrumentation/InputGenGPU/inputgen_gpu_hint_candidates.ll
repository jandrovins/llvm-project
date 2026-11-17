; Constants too far apart for one interval become candidates: a private
; constant array of them in global memory, ascending and distinct, whose
; generic address and count __ig_pre_load takes, with the exact-hint kind (513)
; and no preferred range. Loads with the same constants share one array. More
; than 16 constants give no candidates and the load keeps the hint it would
; have without them. Closely spaced constants keep their interval, now exact.
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %s | FileCheck %s
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %s | FileCheck %s
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -inputgen-gpu-hints=0 -S %s | FileCheck %s --check-prefix=OFF

; The arrays, in the order the loads are instrumented. No array for the
; 17-case switch, and one for the two loads compared against 7 and 7000.
; CHECK-DAG: [[SWITCH:@inputgen.candidates[.0-9]*]] = private unnamed_addr addrspace(1) constant [3 x i64] [i64 3, i64 500, i64 9000], align 8
; CHECK-DAG: [[ORDER:@inputgen.candidates[.0-9]*]] = private unnamed_addr addrspace(1) constant [4 x i64] [i64 2, i64 999, i64 1000, i64 1001], align 8
; CHECK-DAG: [[NARROW:@inputgen.candidates[.0-9]*]] = private unnamed_addr addrspace(1) constant [2 x i64] [i64 -100, i64 100], align 8
; CHECK-DAG: [[SHARED:@inputgen.candidates[.0-9]*]] = private unnamed_addr addrspace(1) constant [2 x i64] [i64 7, i64 7000], align 8
; CHECK-DAG: [[EXTENDED:@inputgen.candidates[.0-9]*]] = private unnamed_addr addrspace(1) constant [2 x i64] [i64 -90, i64 90], align 8
; CHECK-NOT: = private unnamed_addr addrspace(1) constant [17 x i64]
; OFF-NOT: @inputgen.candidates

; CHECK-LABEL: define {{.*}} @__ig_entry(
; CHECK: [[P_switch:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 513, i64 -9223372036854775808, i64 9223372036854775807, ptr addrspacecast (ptr addrspace(1) [[SWITCH]] to ptr), i32 3)
; CHECK: %switch = load i32, ptr [[P_switch]]
; An order gives the constant and its neighbours.
; CHECK: [[P_order:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 513, i64 -9223372036854775808, i64 9223372036854775807, ptr addrspacecast (ptr addrspace(1) [[ORDER]] to ptr), i32 4)
; CHECK: %order = load i32, ptr [[P_order]]
; An i8 compared against 100 and -100.
; CHECK: [[P_narrow:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 1, i64 1, i32 513, i64 -9223372036854775808, i64 9223372036854775807, ptr addrspacecast (ptr addrspace(1) [[NARROW]] to ptr), i32 2)
; CHECK: %narrow = load i8, ptr [[P_narrow]]
; Two loads compared against the same constants share one array.
; CHECK: [[P_first:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 513, i64 -9223372036854775808, i64 9223372036854775807, ptr addrspacecast (ptr addrspace(1) [[SHARED]] to ptr), i32 2)
; CHECK: %first = load i32, ptr [[P_first]]
; CHECK: [[P_second:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 513, i64 -9223372036854775808, i64 9223372036854775807, ptr addrspacecast (ptr addrspace(1) [[SHARED]] to ptr), i32 2)
; CHECK: %second = load i32, ptr [[P_second]]
; 17 cases are too many: no candidates and no hint.
; CHECK: [[P_many:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 1, i64 -9223372036854775808, i64 9223372036854775807, ptr null, i32 0)
; CHECK: %many = load i32, ptr [[P_many]]
; 17 cases on a loop count: the count's hint, as without the cases.
; CHECK: [[P_manycount:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 1, i64 1, i64 8, ptr null, i32 0)
; CHECK: %manycount = load i32, ptr [[P_manycount]]
; Close constants keep an interval, now exact.
; CHECK: [[P_dense:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 513, i64 13, i64 15, ptr null, i32 0)
; CHECK: %dense = load i32, ptr [[P_dense]]
; Through a sign extension, the constants at the load's width.
; CHECK: [[P_extended:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 1, i64 1, i32 513, i64 -9223372036854775808, i64 9223372036854775807, ptr addrspacecast (ptr addrspace(1) [[EXTENDED]] to ptr), i32 2)
; CHECK: %extended = load i8, ptr [[P_extended]]

; Without hints, no load has candidates.
; OFF-LABEL: define {{.*}} @__ig_entry(
; OFF-NOT: addrspacecast

define void @entry(i32 %switch, i32 %order, i8 %narrow, i32 %first, i32 %second, i32 %many, i32 %manycount, i32 %dense, i8 %extended) {
  call void @three_cases(i32 %switch)
  call void @order(i32 %order)
  call void @narrow(i8 %narrow)
  call void @shared(i32 %first)
  call void @shared(i32 %second)
  call void @many_cases(i32 %many)
  call void @many_cases_count(i32 %manycount)
  call void @three_cases_dense(i32 %dense)
  call void @sign_extended(i8 %extended)
  ret void
}

define internal void @three_cases(i32 %x) {
entry:
  switch i32 %x, label %default [
    i32 3, label %a
    i32 500, label %b
    i32 9000, label %c
  ]
a:
  ret void
b:
  ret void
c:
  ret void
default:
  ret void
}

define internal void @order(i32 %x) {
entry:
  %small = icmp slt i32 %x, 1000
  %two = icmp eq i32 %x, 2
  %both = and i1 %small, %two
  br i1 %both, label %yes, label %no
yes:
  ret void
no:
  ret void
}

define internal void @narrow(i8 %x) {
entry:
  %a = icmp eq i8 %x, 100
  %b = icmp eq i8 %x, -100
  %either = or i1 %a, %b
  br i1 %either, label %yes, label %no
yes:
  ret void
no:
  ret void
}

define internal void @shared(i32 %x) {
entry:
  %a = icmp eq i32 %x, 7
  %b = icmp eq i32 %x, 7000
  %either = or i1 %a, %b
  br i1 %either, label %yes, label %no
yes:
  ret void
no:
  ret void
}

define internal void @many_cases(i32 %x) {
entry:
  switch i32 %x, label %done [
    i32 0, label %done
    i32 100, label %done
    i32 200, label %done
    i32 300, label %done
    i32 400, label %done
    i32 500, label %done
    i32 600, label %done
    i32 700, label %done
    i32 800, label %done
    i32 900, label %done
    i32 1000, label %done
    i32 1100, label %done
    i32 1200, label %done
    i32 1300, label %done
    i32 1400, label %done
    i32 1500, label %done
    i32 1600, label %done
  ]
done:
  ret void
}

define internal void @many_cases_count(i32 %n) {
entry:
  call void @many_cases(i32 %n)
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %next, %loop ]
  %next = add i32 %i, 1
  %more = icmp slt i32 %next, %n
  br i1 %more, label %loop, label %exit
exit:
  ret void
}

define internal void @three_cases_dense(i32 %x) {
entry:
  switch i32 %x, label %default [
    i32 13, label %a
    i32 14, label %a
    i32 15, label %a
  ]
a:
  ret void
default:
  ret void
}

define internal void @sign_extended(i8 %x) {
entry:
  %wide = sext i8 %x to i32
  %a = icmp eq i32 %wide, 90
  %b = icmp eq i32 %wide, -90
  %either = or i1 %a, %b
  br i1 %either, label %yes, label %no
yes:
  ret void
no:
  ret void
}
