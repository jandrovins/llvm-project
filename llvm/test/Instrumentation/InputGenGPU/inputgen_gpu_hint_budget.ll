; The hint analysis bounds the work it does for one load: users scanned, switch
; cases, uses of a local and callers of a function all count, not only the values
; it reaches. Past the budget the load gets no hint and the program is still
; instrumented; the statistic counts it.
; The cases have 80 users each; a budget of 60 cannot cover them, the default
; can.
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -inputgen-gpu-hint-budget=60 -S %s | FileCheck %s
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -inputgen-gpu-hint-budget=60 -S %s | FileCheck %s
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %s | FileCheck %s --check-prefix=WIDE
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -inputgen-gpu-hint-budget=60 -stats -disable-output %s 2>&1 | FileCheck %s --check-prefix=STATS
; REQUIRES: asserts

; STATS: 4 inputgen-gpu - Loads whose hint analysis ran out of budget and got no hint

; CHECK-LABEL: define {{.*}} @__ig_entry(
; WIDE-LABEL: define {{.*}} @__ig_entry(
; Comparisons with one constant.
; CHECK: [[P_fanout:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 1, i64 -9223372036854775808, i64 9223372036854775807, ptr null, i32 0)
; CHECK: %fanout = load i32, ptr [[P_fanout]]
; WIDE: [[P_fanout:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 513, i64 7, i64 8, ptr null, i32 0)
; WIDE: %fanout = load i32, ptr [[P_fanout]]
; A switch: with the default budget its span, 0 to 158, is still over 64.
; CHECK: [[P_cases:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 1, i64 -9223372036854775808, i64 9223372036854775807, ptr null, i32 0)
; CHECK: %cases = load i32, ptr [[P_cases]]
; WIDE: [[P_cases:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 1, i64 -9223372036854775808, i64 9223372036854775807, ptr null, i32 0)
; WIDE: %cases = load i32, ptr [[P_cases]]
; A spilled argument read 80 times.
; CHECK: [[P_slotuses:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 1, i64 -9223372036854775808, i64 9223372036854775807, ptr null, i32 0)
; CHECK: %slotuses = load i32, ptr [[P_slotuses]]
; WIDE: [[P_slotuses:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 513, i64 9, i64 10, ptr null, i32 0)
; WIDE: %slotuses = load i32, ptr [[P_slotuses]]
; A helper's result, where the helper has 81 callers.
; CHECK: [[P_callers:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 1, i64 -9223372036854775808, i64 9223372036854775807, ptr null, i32 0)
; CHECK: %callers = load i32, ptr [[P_callers]]
; WIDE: [[P_callers:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 1, i64 0, i64 8, ptr null, i32 0)
; WIDE: %callers = load i32, ptr [[P_callers]]
; A small analysis keeps its hint under the small budget too.
; CHECK: [[P_small:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 513, i64 7, i64 8, ptr null, i32 0)
; CHECK: %small = load i32, ptr [[P_small]]
; WIDE: [[P_small:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 513, i64 7, i64 8, ptr null, i32 0)
; WIDE: %small = load i32, ptr [[P_small]]

define i32 @entry(i32 %fanout, i32 %cases, i32 %slotuses, i32 %callers, i32 %small, ptr %t) {
entry:
  %r.fanout = call i32 @fanout(i32 %fanout)
  call void @cases(i32 %cases)
  %r.slotuses = call i32 @slotuses(i32 %slotuses)
  %r.callers = call i32 @callers(i32 %callers, ptr %t)
  %r.small = call i32 @small(i32 %small)
  ret i32 0
}

define internal i32 @fanout(i32 %x) {
entry:
  %c0 = icmp eq i32 %x, 7
  %c1 = icmp eq i32 %x, 7
  %c2 = icmp eq i32 %x, 7
  %c3 = icmp eq i32 %x, 7
  %c4 = icmp eq i32 %x, 7
  %c5 = icmp eq i32 %x, 7
  %c6 = icmp eq i32 %x, 7
  %c7 = icmp eq i32 %x, 7
  %c8 = icmp eq i32 %x, 7
  %c9 = icmp eq i32 %x, 7
  %c10 = icmp eq i32 %x, 7
  %c11 = icmp eq i32 %x, 7
  %c12 = icmp eq i32 %x, 7
  %c13 = icmp eq i32 %x, 7
  %c14 = icmp eq i32 %x, 7
  %c15 = icmp eq i32 %x, 7
  %c16 = icmp eq i32 %x, 7
  %c17 = icmp eq i32 %x, 7
  %c18 = icmp eq i32 %x, 7
  %c19 = icmp eq i32 %x, 7
  %c20 = icmp eq i32 %x, 7
  %c21 = icmp eq i32 %x, 7
  %c22 = icmp eq i32 %x, 7
  %c23 = icmp eq i32 %x, 7
  %c24 = icmp eq i32 %x, 7
  %c25 = icmp eq i32 %x, 7
  %c26 = icmp eq i32 %x, 7
  %c27 = icmp eq i32 %x, 7
  %c28 = icmp eq i32 %x, 7
  %c29 = icmp eq i32 %x, 7
  %c30 = icmp eq i32 %x, 7
  %c31 = icmp eq i32 %x, 7
  %c32 = icmp eq i32 %x, 7
  %c33 = icmp eq i32 %x, 7
  %c34 = icmp eq i32 %x, 7
  %c35 = icmp eq i32 %x, 7
  %c36 = icmp eq i32 %x, 7
  %c37 = icmp eq i32 %x, 7
  %c38 = icmp eq i32 %x, 7
  %c39 = icmp eq i32 %x, 7
  %c40 = icmp eq i32 %x, 7
  %c41 = icmp eq i32 %x, 7
  %c42 = icmp eq i32 %x, 7
  %c43 = icmp eq i32 %x, 7
  %c44 = icmp eq i32 %x, 7
  %c45 = icmp eq i32 %x, 7
  %c46 = icmp eq i32 %x, 7
  %c47 = icmp eq i32 %x, 7
  %c48 = icmp eq i32 %x, 7
  %c49 = icmp eq i32 %x, 7
  %c50 = icmp eq i32 %x, 7
  %c51 = icmp eq i32 %x, 7
  %c52 = icmp eq i32 %x, 7
  %c53 = icmp eq i32 %x, 7
  %c54 = icmp eq i32 %x, 7
  %c55 = icmp eq i32 %x, 7
  %c56 = icmp eq i32 %x, 7
  %c57 = icmp eq i32 %x, 7
  %c58 = icmp eq i32 %x, 7
  %c59 = icmp eq i32 %x, 7
  %c60 = icmp eq i32 %x, 7
  %c61 = icmp eq i32 %x, 7
  %c62 = icmp eq i32 %x, 7
  %c63 = icmp eq i32 %x, 7
  %c64 = icmp eq i32 %x, 7
  %c65 = icmp eq i32 %x, 7
  %c66 = icmp eq i32 %x, 7
  %c67 = icmp eq i32 %x, 7
  %c68 = icmp eq i32 %x, 7
  %c69 = icmp eq i32 %x, 7
  %c70 = icmp eq i32 %x, 7
  %c71 = icmp eq i32 %x, 7
  %c72 = icmp eq i32 %x, 7
  %c73 = icmp eq i32 %x, 7
  %c74 = icmp eq i32 %x, 7
  %c75 = icmp eq i32 %x, 7
  %c76 = icmp eq i32 %x, 7
  %c77 = icmp eq i32 %x, 7
  %c78 = icmp eq i32 %x, 7
  %c79 = icmp eq i32 %x, 7
  %r = zext i1 %c0 to i32
  ret i32 %r
}

define internal void @cases(i32 %x) {
entry:
  switch i32 %x, label %other [
    i32 0, label %some
    i32 2, label %some
    i32 4, label %some
    i32 6, label %some
    i32 8, label %some
    i32 10, label %some
    i32 12, label %some
    i32 14, label %some
    i32 16, label %some
    i32 18, label %some
    i32 20, label %some
    i32 22, label %some
    i32 24, label %some
    i32 26, label %some
    i32 28, label %some
    i32 30, label %some
    i32 32, label %some
    i32 34, label %some
    i32 36, label %some
    i32 38, label %some
    i32 40, label %some
    i32 42, label %some
    i32 44, label %some
    i32 46, label %some
    i32 48, label %some
    i32 50, label %some
    i32 52, label %some
    i32 54, label %some
    i32 56, label %some
    i32 58, label %some
    i32 60, label %some
    i32 62, label %some
    i32 64, label %some
    i32 66, label %some
    i32 68, label %some
    i32 70, label %some
    i32 72, label %some
    i32 74, label %some
    i32 76, label %some
    i32 78, label %some
    i32 80, label %some
    i32 82, label %some
    i32 84, label %some
    i32 86, label %some
    i32 88, label %some
    i32 90, label %some
    i32 92, label %some
    i32 94, label %some
    i32 96, label %some
    i32 98, label %some
    i32 100, label %some
    i32 102, label %some
    i32 104, label %some
    i32 106, label %some
    i32 108, label %some
    i32 110, label %some
    i32 112, label %some
    i32 114, label %some
    i32 116, label %some
    i32 118, label %some
    i32 120, label %some
    i32 122, label %some
    i32 124, label %some
    i32 126, label %some
    i32 128, label %some
    i32 130, label %some
    i32 132, label %some
    i32 134, label %some
    i32 136, label %some
    i32 138, label %some
    i32 140, label %some
    i32 142, label %some
    i32 144, label %some
    i32 146, label %some
    i32 148, label %some
    i32 150, label %some
    i32 152, label %some
    i32 154, label %some
    i32 156, label %some
    i32 158, label %some
  ]
some:
  ret void
other:
  ret void
}

define internal i32 @slotuses(i32 %x) #0 {
entry:
  %s = alloca i32, align 4, addrspace(5)
  %p = addrspacecast ptr addrspace(5) %s to ptr
  store i32 %x, ptr %p, align 4
  %v0 = load i32, ptr %p, align 4
  %v1 = load i32, ptr %p, align 4
  %v2 = load i32, ptr %p, align 4
  %v3 = load i32, ptr %p, align 4
  %v4 = load i32, ptr %p, align 4
  %v5 = load i32, ptr %p, align 4
  %v6 = load i32, ptr %p, align 4
  %v7 = load i32, ptr %p, align 4
  %v8 = load i32, ptr %p, align 4
  %v9 = load i32, ptr %p, align 4
  %v10 = load i32, ptr %p, align 4
  %v11 = load i32, ptr %p, align 4
  %v12 = load i32, ptr %p, align 4
  %v13 = load i32, ptr %p, align 4
  %v14 = load i32, ptr %p, align 4
  %v15 = load i32, ptr %p, align 4
  %v16 = load i32, ptr %p, align 4
  %v17 = load i32, ptr %p, align 4
  %v18 = load i32, ptr %p, align 4
  %v19 = load i32, ptr %p, align 4
  %v20 = load i32, ptr %p, align 4
  %v21 = load i32, ptr %p, align 4
  %v22 = load i32, ptr %p, align 4
  %v23 = load i32, ptr %p, align 4
  %v24 = load i32, ptr %p, align 4
  %v25 = load i32, ptr %p, align 4
  %v26 = load i32, ptr %p, align 4
  %v27 = load i32, ptr %p, align 4
  %v28 = load i32, ptr %p, align 4
  %v29 = load i32, ptr %p, align 4
  %v30 = load i32, ptr %p, align 4
  %v31 = load i32, ptr %p, align 4
  %v32 = load i32, ptr %p, align 4
  %v33 = load i32, ptr %p, align 4
  %v34 = load i32, ptr %p, align 4
  %v35 = load i32, ptr %p, align 4
  %v36 = load i32, ptr %p, align 4
  %v37 = load i32, ptr %p, align 4
  %v38 = load i32, ptr %p, align 4
  %v39 = load i32, ptr %p, align 4
  %v40 = load i32, ptr %p, align 4
  %v41 = load i32, ptr %p, align 4
  %v42 = load i32, ptr %p, align 4
  %v43 = load i32, ptr %p, align 4
  %v44 = load i32, ptr %p, align 4
  %v45 = load i32, ptr %p, align 4
  %v46 = load i32, ptr %p, align 4
  %v47 = load i32, ptr %p, align 4
  %v48 = load i32, ptr %p, align 4
  %v49 = load i32, ptr %p, align 4
  %v50 = load i32, ptr %p, align 4
  %v51 = load i32, ptr %p, align 4
  %v52 = load i32, ptr %p, align 4
  %v53 = load i32, ptr %p, align 4
  %v54 = load i32, ptr %p, align 4
  %v55 = load i32, ptr %p, align 4
  %v56 = load i32, ptr %p, align 4
  %v57 = load i32, ptr %p, align 4
  %v58 = load i32, ptr %p, align 4
  %v59 = load i32, ptr %p, align 4
  %v60 = load i32, ptr %p, align 4
  %v61 = load i32, ptr %p, align 4
  %v62 = load i32, ptr %p, align 4
  %v63 = load i32, ptr %p, align 4
  %v64 = load i32, ptr %p, align 4
  %v65 = load i32, ptr %p, align 4
  %v66 = load i32, ptr %p, align 4
  %v67 = load i32, ptr %p, align 4
  %v68 = load i32, ptr %p, align 4
  %v69 = load i32, ptr %p, align 4
  %v70 = load i32, ptr %p, align 4
  %v71 = load i32, ptr %p, align 4
  %v72 = load i32, ptr %p, align 4
  %v73 = load i32, ptr %p, align 4
  %v74 = load i32, ptr %p, align 4
  %v75 = load i32, ptr %p, align 4
  %v76 = load i32, ptr %p, align 4
  %v77 = load i32, ptr %p, align 4
  %v78 = load i32, ptr %p, align 4
  %v79 = load i32, ptr %p, align 4
  %c = icmp eq i32 %v0, 9
  %r = zext i1 %c to i32
  ret i32 %r
}

define internal i32 @ident(i32 %x) {
entry:
  ret i32 %x
}

define internal i32 @callers(i32 %x, ptr %t) {
entry:
  %first = call i32 @ident(i32 %x)
  %k0 = call i32 @ident(i32 0)
  %k1 = call i32 @ident(i32 0)
  %k2 = call i32 @ident(i32 0)
  %k3 = call i32 @ident(i32 0)
  %k4 = call i32 @ident(i32 0)
  %k5 = call i32 @ident(i32 0)
  %k6 = call i32 @ident(i32 0)
  %k7 = call i32 @ident(i32 0)
  %k8 = call i32 @ident(i32 0)
  %k9 = call i32 @ident(i32 0)
  %k10 = call i32 @ident(i32 0)
  %k11 = call i32 @ident(i32 0)
  %k12 = call i32 @ident(i32 0)
  %k13 = call i32 @ident(i32 0)
  %k14 = call i32 @ident(i32 0)
  %k15 = call i32 @ident(i32 0)
  %k16 = call i32 @ident(i32 0)
  %k17 = call i32 @ident(i32 0)
  %k18 = call i32 @ident(i32 0)
  %k19 = call i32 @ident(i32 0)
  %k20 = call i32 @ident(i32 0)
  %k21 = call i32 @ident(i32 0)
  %k22 = call i32 @ident(i32 0)
  %k23 = call i32 @ident(i32 0)
  %k24 = call i32 @ident(i32 0)
  %k25 = call i32 @ident(i32 0)
  %k26 = call i32 @ident(i32 0)
  %k27 = call i32 @ident(i32 0)
  %k28 = call i32 @ident(i32 0)
  %k29 = call i32 @ident(i32 0)
  %k30 = call i32 @ident(i32 0)
  %k31 = call i32 @ident(i32 0)
  %k32 = call i32 @ident(i32 0)
  %k33 = call i32 @ident(i32 0)
  %k34 = call i32 @ident(i32 0)
  %k35 = call i32 @ident(i32 0)
  %k36 = call i32 @ident(i32 0)
  %k37 = call i32 @ident(i32 0)
  %k38 = call i32 @ident(i32 0)
  %k39 = call i32 @ident(i32 0)
  %k40 = call i32 @ident(i32 0)
  %k41 = call i32 @ident(i32 0)
  %k42 = call i32 @ident(i32 0)
  %k43 = call i32 @ident(i32 0)
  %k44 = call i32 @ident(i32 0)
  %k45 = call i32 @ident(i32 0)
  %k46 = call i32 @ident(i32 0)
  %k47 = call i32 @ident(i32 0)
  %k48 = call i32 @ident(i32 0)
  %k49 = call i32 @ident(i32 0)
  %k50 = call i32 @ident(i32 0)
  %k51 = call i32 @ident(i32 0)
  %k52 = call i32 @ident(i32 0)
  %k53 = call i32 @ident(i32 0)
  %k54 = call i32 @ident(i32 0)
  %k55 = call i32 @ident(i32 0)
  %k56 = call i32 @ident(i32 0)
  %k57 = call i32 @ident(i32 0)
  %k58 = call i32 @ident(i32 0)
  %k59 = call i32 @ident(i32 0)
  %k60 = call i32 @ident(i32 0)
  %k61 = call i32 @ident(i32 0)
  %k62 = call i32 @ident(i32 0)
  %k63 = call i32 @ident(i32 0)
  %k64 = call i32 @ident(i32 0)
  %k65 = call i32 @ident(i32 0)
  %k66 = call i32 @ident(i32 0)
  %k67 = call i32 @ident(i32 0)
  %k68 = call i32 @ident(i32 0)
  %k69 = call i32 @ident(i32 0)
  %k70 = call i32 @ident(i32 0)
  %k71 = call i32 @ident(i32 0)
  %k72 = call i32 @ident(i32 0)
  %k73 = call i32 @ident(i32 0)
  %k74 = call i32 @ident(i32 0)
  %k75 = call i32 @ident(i32 0)
  %k76 = call i32 @ident(i32 0)
  %k77 = call i32 @ident(i32 0)
  %k78 = call i32 @ident(i32 0)
  %k79 = call i32 @ident(i32 0)
  %s = sext i32 %first to i64
  %g = getelementptr inbounds i32, ptr %t, i64 %s
  %v = load i32, ptr %g, align 4
  ret i32 %v
}

define internal i32 @small(i32 %x) {
entry:
  %c = icmp eq i32 %x, 7
  %r = zext i1 %c to i32
  ret i32 %r
}

attributes #0 = { noinline optnone }
