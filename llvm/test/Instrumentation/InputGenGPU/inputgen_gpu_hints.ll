; The hint each scalar argument load passes to __ig_pre_load, from how the
; selected function uses the argument. A hint from compared constants is exact:
; its load has kind 513, the integer kind plus 0x200, and the runtime takes its
; values even outside the integer range when none lies inside it. Size and
; index hints keep kind 1.
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %s | FileCheck %s
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %s | FileCheck %s
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -inputgen-gpu-hints=0 -S %s | FileCheck %s --check-prefix=OFF
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -inputgen-gpu-hint-max=4 -S %s | FileCheck %s --check-prefix=MAX4
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=objects -S %s | FileCheck %s --check-prefix=OBJECTS
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu -inputgen-gpu-entry-function=objects -S %s | FileCheck %s --check-prefix=OBJECTS

@table = internal global [64 x i32] zeroinitializer
@shared = internal addrspace(3) global [64 x i32] poison
@tableptr = internal global ptr null

; CHECK-LABEL: define {{.*}} @__ig_entry(
; One equality: the constant and the next value, so the branch can go either way.
; CHECK: [[P_eq1:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 513, i64 7, i64 8, ptr null, i32 0)
; CHECK: %eq1 = load i32, ptr [[P_eq1]]
; Several constants: their span.
; CHECK: [[P_eq3:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 513, i64 3, i64 5, ptr null, i32 0)
; CHECK: %eq3 = load i32, ptr [[P_eq3]]
; At the largest value of the width, the value before it instead.
; CHECK: [[P_maxi8:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 1, i64 1, i32 513, i64 126, i64 127, ptr null, i32 0)
; CHECK: %maxi8 = load i8, ptr [[P_maxi8]]
; CHECK: [[P_mini8:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 1, i64 1, i32 513, i64 -128, i64 -127, ptr null, i32 0)
; CHECK: %mini8 = load i8, ptr [[P_mini8]]
; CHECK: [[P_maxi16:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 2, i64 2, i32 513, i64 32766, i64 32767, ptr null, i32 0)
; CHECK: %maxi16 = load i16, ptr [[P_maxi16]]
; CHECK: [[P_mini16:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 2, i64 2, i32 513, i64 -32768, i64 -32767, ptr null, i32 0)
; CHECK: %mini16 = load i16, ptr [[P_mini16]]
; CHECK: [[P_maxi32:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 513, i64 2147483646, i64 2147483647, ptr null, i32 0)
; CHECK: %maxi32 = load i32, ptr [[P_maxi32]]
; CHECK: [[P_mini32:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 513, i64 -2147483648, i64 -2147483647, ptr null, i32 0)
; CHECK: %mini32 = load i32, ptr [[P_mini32]]
; CHECK: [[P_maxi64:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 8, i64 8, i32 513, i64 9223372036854775806, i64 9223372036854775807, ptr null, i32 0)
; CHECK: %maxi64 = load i64, ptr [[P_maxi64]]
; CHECK: [[P_mini64:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 8, i64 8, i32 513, i64 -9223372036854775808, i64 -9223372036854775807, ptr null, i32 0)
; CHECK: %mini64 = load i64, ptr [[P_mini64]]
; An unsigned constant above the signed maximum reads as the signed value of its bits.
; CHECK: [[P_unsignedbig:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 513, i64 -7, i64 -5, ptr null, i32 0)
; CHECK: %unsignedbig = load i32, ptr [[P_unsignedbig]]
; Switch cases.
; CHECK: [[P_switch:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 513, i64 13, i64 15, ptr null, i32 0)
; CHECK: %switch = load i32, ptr [[P_switch]]
; An order: the constant and its neighbours.
; CHECK: [[P_slt:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 513, i64 4, i64 6, ptr null, i32 0)
; CHECK: %slt = load i32, ptr [[P_slt]]
; CHECK: [[P_ult:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 513, i64 9, i64 11, ptr null, i32 0)
; CHECK: %ult = load i32, ptr [[P_ult]]
; No neighbour below the signed minimum or above the unsigned maximum.
; CHECK: [[P_sgtmin:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 513, i64 -2147483648, i64 -2147483647, ptr null, i32 0)
; CHECK: %sgtmin = load i32, ptr [[P_sgtmin]]
; CHECK: [[P_ultmax:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 513, i64 -2, i64 -1, ptr null, i32 0)
; CHECK: %ultmax = load i32, ptr [[P_ultmax]]
; 127, 128 and 129 unsigned are 127, -128 and -127 signed: a span over 64, so
; no interval but the three as candidates, ascending, with no preferred range.
; CHECK: [[P_signboundary:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 1, i64 1, i32 513, i64 -9223372036854775808, i64 9223372036854775807, ptr addrspacecast (ptr addrspace(1) [[SIGNBOUNDARY:@inputgen.candidates[.0-9]*]] to ptr), i32 3)
; CHECK: %signboundary = load i8, ptr [[P_signboundary]]
; Constants spanning more than 64 are candidates.
; CHECK: [[P_widespan:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 513, i64 -9223372036854775808, i64 9223372036854775807, ptr addrspacecast (ptr addrspace(1) [[WIDESPAN:@inputgen.candidates[.0-9]*]] to ptr), i32 2)
; CHECK: %widespan = load i32, ptr [[P_widespan]]
; -O0 parameter spills through two noinline calls, to private locals through
; address space casts as clang emits them for AMDGPU.
; CHECK: [[P_spill:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 513, i64 42, i64 43, ptr null, i32 0)
; CHECK: %spill = load i32, ptr [[P_spill]]
; Extensions that convert back: 300 is no i8, so only 100 counts.
; CHECK: [[P_sext:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 1, i64 1, i32 513, i64 100, i64 101, ptr null, i32 0)
; CHECK: %sext = load i8, ptr [[P_sext]]
; 200 as an i8 is -56.
; CHECK: [[P_zext:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 1, i64 1, i32 513, i64 -56, i64 -55, ptr null, i32 0)
; CHECK: %zext = load i8, ptr [[P_zext]]
; One argument reaching a callee through two extensions: each path converts the
; callee's constants back on its own, so 200 counts through the zext alone,
; whichever cast comes first.
; CHECK: [[P_twopaths:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 1, i64 1, i32 513, i64 -56, i64 -55, ptr null, i32 0)
; CHECK: %twopaths = load i8, ptr [[P_twopaths]]
; CHECK: [[P_twopathsrev:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 1, i64 1, i32 513, i64 -56, i64 -55, ptr null, i32 0)
; CHECK: %twopathsrev = load i8, ptr [[P_twopathsrev]]
; The constant belongs to x + 1, not x.
; CHECK: [[P_plusone:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 1, i64 -9223372036854775808, i64 9223372036854775807, ptr null, i32 0)
; CHECK: %plusone = load i32, ptr [[P_plusone]]
; A truncation stops the exact walk.
; CHECK: [[P_trunc:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 1, i64 -9223372036854775808, i64 9223372036854775807, ptr null, i32 0)
; CHECK: %trunc = load i32, ptr [[P_trunc]]
; So does a PHI.
; CHECK: [[P_phi:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 1, i64 -9223372036854775808, i64 9223372036854775807, ptr null, i32 0)
; CHECK: %phi = load i32, ptr [[P_phi]]
; An index, through arithmetic and an extension.
; CHECK: [[P_index:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 1, i64 0, i64 8, ptr null, i32 0)
; CHECK: %index = load i32, ptr [[P_index]]
; An index through a local stored twice.
; CHECK: [[P_slot:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 1, i64 0, i64 8, ptr null, i32 0)
; CHECK: %slot = load i32, ptr [[P_slot]]
; An index a helper computes and returns.
; CHECK: [[P_helper:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 1, i64 0, i64 8, ptr null, i32 0)
; CHECK: %helper = load i32, ptr [[P_helper]]
; An index that is the value minus a constant: the value is at least that
; constant, through spills and extensions (x - 1, spilled, then - 1).
; CHECK: [[P_lastindex:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 1, i64 2, i64 8, ptr null, i32 0)
; CHECK: %lastindex = load i32, ptr [[P_lastindex]]
; Through a PHI that may also take another value.
; CHECK: [[P_lastphi:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 1, i64 1, i64 8, ptr null, i32 0)
; CHECK: %lastphi = load i32, ptr [[P_lastphi]]
; Adding a constant needs nothing more.
; CHECK: [[P_plusoffset:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 1, i64 0, i64 8, ptr null, i32 0)
; CHECK: %plusoffset = load i32, ptr [[P_plusoffset]]
; A constant above K: the interval is that constant alone.
; CHECK: [[P_farbelow:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 1, i64 20, i64 20, ptr null, i32 0)
; CHECK: %farbelow = load i32, ptr [[P_farbelow]]
; A counter decremented in a loop has too many offsets, so none count:
; for (i = x - 1; i >= 0; --i) table[i].
; CHECK: [[P_decrement:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 1, i64 0, i64 8, ptr null, i32 0)
; CHECK: %decrement = load i32, ptr [[P_decrement]]
; A helper called twice: each call's result has the offsets of its own argument,
; so x - 2 is found, with no cycle through the helper.
; CHECK: [[P_twice:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 1, i64 2, i64 8, ptr null, i32 0)
; CHECK: %twice = load i32, ptr [[P_twice]]
; A PHI of x - 1 and x: whatever the order of the blocks, the walk spends the
; same budget and finds the same hint.
; CHECK: [[P_diamond:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 1, i64 1, i64 8, ptr null, i32 0)
; CHECK: %diamond = load i32, ptr [[P_diamond]]
; CHECK: [[P_diamondswapped:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 1, i64 1, i64 8, ptr null, i32 0)
; CHECK: %diamondswapped = load i32, ptr [[P_diamondswapped]]
; With 130 additions after the PHI, the budget runs out in either block order.
; CHECK: [[P_diamondlong:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 1, i64 -9223372036854775808, i64 9223372036854775807, ptr null, i32 0)
; CHECK: %diamondlong = load i32, ptr [[P_diamondlong]]
; CHECK: [[P_diamondlongswapped:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 1, i64 -9223372036854775808, i64 9223372036854775807, ptr null, i32 0)
; CHECK: %diamondlongswapped = load i32, ptr [[P_diamondlongswapped]]
; Indices into memory that is never input give no hint: a local array, a global
; array and a shared (address space 3) array.
; CHECK: [[P_localindex:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 1, i64 -9223372036854775808, i64 9223372036854775807, ptr null, i32 0)
; CHECK: %localindex = load i32, ptr [[P_localindex]]
; CHECK: [[P_globalindex:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 1, i64 -9223372036854775808, i64 9223372036854775807, ptr null, i32 0)
; CHECK: %globalindex = load i32, ptr [[P_globalindex]]
; CHECK: [[P_sharedindex:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 1, i64 -9223372036854775808, i64 9223372036854775807, ptr null, i32 0)
; CHECK: %sharedindex = load i32, ptr [[P_sharedindex]]
; The bound of a loop exit: at least one iteration.
; CHECK: [[P_count:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 1, i64 1, i64 8, ptr null, i32 0)
; CHECK: %count = load i32, ptr [[P_count]]
; A floating-point value that becomes an index: only its sign.
; CHECK: [[P_float:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 2, i64 0, i64 9223372036854775807, ptr null, i32 0)
; CHECK: %float = load float, ptr [[P_float]]
; Comparison constants take precedence over an index.
; CHECK: [[P_first:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 513, i64 3, i64 4, ptr null, i32 0)
; CHECK: %first = load i32, ptr [[P_first]]
; The index is past the budget of values one analysis visits.
; CHECK: [[P_budget:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 1, i64 -9223372036854775808, i64 9223372036854775807, ptr null, i32 0)
; CHECK: %budget = load i32, ptr [[P_budget]]
; A spill reached through 1,200 address space casts is past the budget too.
; CHECK: [[P_spillchain:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 1, i64 -9223372036854775808, i64 9223372036854775807, ptr null, i32 0)
; CHECK: %spillchain = load i32, ptr [[P_spillchain]]
; Recursion ends, and finds no use.
; CHECK: [[P_recursive:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 1, i64 -9223372036854775808, i64 9223372036854775807, ptr null, i32 0)
; CHECK: %recursive = load i32, ptr [[P_recursive]]
; An i1 is accepted, with no hint.
; An i1 argument is drawn as 0 or 1, an exact hint (kind 513).
; CHECK: [[P_flag:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 1, i64 1, i32 513, i64 0, i64 1, ptr null, i32 0)
; CHECK: %flag = load i1, ptr [[P_flag]]

; With hints off, every load passes no hint.
; OFF-LABEL: define {{.*}} @__ig_entry(
; OFF-NOT: @__ig_pre_load({{.*}}, i64 {{-?[0-9]+}}, i64 {{-?[0-9]+}}, ptr null, i32 0){{$}}
; OFF: ret void

; The largest preferred size or index follows the option.
; MAX4-LABEL: define {{.*}} @__ig_entry(
; MAX4: [[P_index:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 1, i64 0, i64 4, ptr null, i32 0)
; MAX4: %index = load i32, ptr [[P_index]]
; MAX4: [[P_slot:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 1, i64 0, i64 4, ptr null, i32 0)
; MAX4: %slot = load i32, ptr [[P_slot]]
; MAX4: [[P_helper:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 1, i64 0, i64 4, ptr null, i32 0)
; MAX4: %helper = load i32, ptr [[P_helper]]
; MAX4: [[P_lastindex:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 1, i64 2, i64 4, ptr null, i32 0)
; MAX4: %lastindex = load i32, ptr [[P_lastindex]]
; MAX4: [[P_lastphi:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 1, i64 1, i64 4, ptr null, i32 0)
; MAX4: %lastphi = load i32, ptr [[P_lastphi]]
; MAX4: [[P_plusoffset:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 1, i64 0, i64 4, ptr null, i32 0)
; MAX4: %plusoffset = load i32, ptr [[P_plusoffset]]
; MAX4: [[P_farbelow:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 1, i64 20, i64 20, ptr null, i32 0)
; MAX4: %farbelow = load i32, ptr [[P_farbelow]]
; MAX4: [[P_decrement:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 1, i64 0, i64 4, ptr null, i32 0)
; MAX4: %decrement = load i32, ptr [[P_decrement]]
; MAX4: [[P_twice:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 1, i64 2, i64 4, ptr null, i32 0)
; MAX4: %twice = load i32, ptr [[P_twice]]
; MAX4: [[P_diamond:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 1, i64 1, i64 4, ptr null, i32 0)
; MAX4: %diamond = load i32, ptr [[P_diamond]]
; MAX4: [[P_diamondswapped:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 1, i64 1, i64 4, ptr null, i32 0)
; MAX4: %diamondswapped = load i32, ptr [[P_diamondswapped]]
; MAX4: [[P_count:%.*]] = call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 1, i64 1, i64 4, ptr null, i32 0)
; MAX4: %count = load i32, ptr [[P_count]]

; Loads from the objects the arguments point to get hints the same way.
; OBJECTS-LABEL: define {{.*}} @objects(
; A table entry used as an index.
; OBJECTS: [[P_E:%.*]] = call ptr @__ig_pre_load(ptr %t, i32 0, i64 4, i64 4, i32 1, i64 0, i64 8, ptr null, i32 0)
; OBJECTS: %e = load i32, ptr [[P_E]]
; A value that is only summed and returned gets none.
; OBJECTS: [[P_V:%.*]] = call ptr @__ig_pre_load(ptr %g, i32 0, i64 4, i64 4, i32 1, i64 -9223372036854775808, i64 9223372036854775807, ptr null, i32 0)
; OBJECTS: %v = load i32, ptr [[P_V]]
; A count read from a structure field: for (i = 0; i < s->n; ++i).
; OBJECTS: [[P_N:%.*]] = call ptr @__ig_pre_load(ptr %s, i32 0, i64 8, i64 8, i32 1, i64 1, i64 8, ptr null, i32 0)
; OBJECTS: %n = load i64, ptr [[P_N]]
; Locals and globals are never input, so their loads get no hint.
; OBJECTS: [[P_L:%.*]] = call ptr @__ig_pre_load(ptr @table, i32 0, i64 4, i64 4, i32 1, i64 -9223372036854775808, i64 9223372036854775807, ptr null, i32 0)
; OBJECTS: %l = load i32, ptr [[P_L]]

define i32 @entry(i32 %eq1, i32 %eq3, i8 %maxi8, i8 %mini8, i16 %maxi16, i16 %mini16, i32 %maxi32, i32 %mini32, i64 %maxi64, i64 %mini64, i32 %unsignedbig, i32 %switch, i32 %slt, i32 %ult, i32 %sgtmin, i32 %ultmax, i8 %signboundary, i32 %widespan, i32 %spill, i8 %sext, i8 %zext, i8 %twopaths, i8 %twopathsrev, i32 %plusone, i32 %trunc, i32 %phi, i32 %index, i32 %slot, i32 %helper, i32 %lastindex, i32 %lastphi, i32 %plusoffset, i32 %farbelow, i32 %decrement, i32 %twice, i32 %diamond, i32 %diamondswapped, i32 %diamondlong, i32 %diamondlongswapped, i32 %localindex, i32 %globalindex, i32 %sharedindex, i32 %count, float %float, i32 %first, i32 %budget, i32 %spillchain, i32 %recursive, i1 %flag) {
entry:
  call void @eq1(i32 %eq1)
  call void @eq3(i32 %eq3)
  call void @maxi8(i8 %maxi8)
  call void @mini8(i8 %mini8)
  call void @maxi16(i16 %maxi16)
  call void @mini16(i16 %mini16)
  call void @maxi32(i32 %maxi32)
  call void @mini32(i32 %mini32)
  call void @maxi64(i64 %maxi64)
  call void @mini64(i64 %mini64)
  call void @unsignedbig(i32 %unsignedbig)
  call void @switch(i32 %switch)
  call void @slt(i32 %slt)
  call void @ult(i32 %ult)
  call void @sgtmin(i32 %sgtmin)
  call void @ultmax(i32 %ultmax)
  call void @signboundary(i8 %signboundary)
  call void @widespan(i32 %widespan)
  call void @spill(i32 %spill)
  call void @sext(i8 %sext)
  call void @zext(i8 %zext)
  %r.twopaths = call i32 @twopaths(i8 %twopaths)
  %r.twopathsrev = call i32 @twopathsrev(i8 %twopathsrev)
  call void @plusone(i32 %plusone)
  call void @trunc(i32 %trunc)
  call void @phi(i32 %phi)
  %r.index = call i32 @index(i32 %index)
  %r.slot = call i32 @slot(i32 %slot)
  %r.helper = call i32 @helper(i32 %helper)
  %r.lastindex = call i32 @lastindex(i32 %lastindex)
  %r.lastphi = call i32 @lastphi(i32 %lastphi, i1 %flag)
  %r.plusoffset = call i32 @plusoffset(i32 %plusoffset)
  %r.farbelow = call i32 @farbelow(i32 %farbelow)
  %r.decrement = call i32 @decrement(i32 %decrement)
  %r.twice = call i32 @twice(i32 %twice)
  %r.diamond = call i32 @diamond(i32 %diamond, i1 %flag)
  %r.diamondswapped = call i32 @diamondswapped(i32 %diamondswapped, i1 %flag)
  %r.diamondlong = call i32 @diamondlong(i32 %diamondlong, i1 %flag)
  %r.diamondlongswapped = call i32 @diamondlongswapped(i32 %diamondlongswapped, i1 %flag)
  %r.localindex = call i32 @localindex(i32 %localindex)
  %r.globalindex = call i32 @globalindex(i32 %globalindex)
  %r.sharedindex = call i32 @sharedindex(i32 %sharedindex)
  call void @count(i32 %count)
  %r.float = call i32 @float(float %float)
  %r.first = call i32 @first(i32 %first)
  %r.budget = call i32 @budget(i32 %budget)
  call void @spillchain(i32 %spillchain)
  call void @recursive(i32 %recursive)
  br i1 %flag, label %yes, label %no
yes:
  ret i32 1
no:
  ret i32 0
}

define internal void @eq1(i32 %x) {
entry:
  %c0 = icmp eq i32 %x, 7
  br i1 %c0, label %yes, label %no
yes:
  ret void
no:
  ret void
}

define internal void @eq3(i32 %x) {
entry:
  %c0 = icmp eq i32 %x, 3
  %c1 = icmp ne i32 %x, 5
  %c2 = icmp eq i32 4, %x
  br i1 %c0, label %yes, label %no
yes:
  ret void
no:
  ret void
}

define internal void @maxi8(i8 %x) {
entry:
  %c0 = icmp eq i8 %x, 127
  br i1 %c0, label %yes, label %no
yes:
  ret void
no:
  ret void
}

define internal void @mini8(i8 %x) {
entry:
  %c0 = icmp eq i8 %x, -128
  br i1 %c0, label %yes, label %no
yes:
  ret void
no:
  ret void
}

define internal void @maxi16(i16 %x) {
entry:
  %c0 = icmp eq i16 %x, 32767
  br i1 %c0, label %yes, label %no
yes:
  ret void
no:
  ret void
}

define internal void @mini16(i16 %x) {
entry:
  %c0 = icmp eq i16 %x, -32768
  br i1 %c0, label %yes, label %no
yes:
  ret void
no:
  ret void
}

define internal void @maxi32(i32 %x) {
entry:
  %c0 = icmp eq i32 %x, 2147483647
  br i1 %c0, label %yes, label %no
yes:
  ret void
no:
  ret void
}

define internal void @mini32(i32 %x) {
entry:
  %c0 = icmp eq i32 %x, -2147483648
  br i1 %c0, label %yes, label %no
yes:
  ret void
no:
  ret void
}

define internal void @maxi64(i64 %x) {
entry:
  %c0 = icmp eq i64 %x, 9223372036854775807
  br i1 %c0, label %yes, label %no
yes:
  ret void
no:
  ret void
}

define internal void @mini64(i64 %x) {
entry:
  %c0 = icmp eq i64 %x, -9223372036854775808
  br i1 %c0, label %yes, label %no
yes:
  ret void
no:
  ret void
}

define internal void @unsignedbig(i32 %x) {
entry:
  %c0 = icmp ugt i32 %x, 4294967290
  br i1 %c0, label %yes, label %no
yes:
  ret void
no:
  ret void
}

define internal void @switch(i32 %x) {
entry:
  switch i32 %x, label %other [
    i32 13, label %a
    i32 14, label %a
    i32 15, label %a
  ]
a:
  ret void
other:
  ret void
}

define internal void @slt(i32 %x) {
entry:
  %c0 = icmp slt i32 %x, 5
  br i1 %c0, label %yes, label %no
yes:
  ret void
no:
  ret void
}

define internal void @ult(i32 %x) {
entry:
  %c0 = icmp ult i32 %x, 10
  br i1 %c0, label %yes, label %no
yes:
  ret void
no:
  ret void
}

define internal void @sgtmin(i32 %x) {
entry:
  %c0 = icmp sgt i32 %x, -2147483648
  br i1 %c0, label %yes, label %no
yes:
  ret void
no:
  ret void
}

define internal void @ultmax(i32 %x) {
entry:
  %c0 = icmp ult i32 %x, 4294967295
  br i1 %c0, label %yes, label %no
yes:
  ret void
no:
  ret void
}

define internal void @signboundary(i8 %x) {
entry:
  %c0 = icmp ult i8 %x, 128
  br i1 %c0, label %yes, label %no
yes:
  ret void
no:
  ret void
}

define internal void @widespan(i32 %x) {
entry:
  %c0 = icmp eq i32 %x, 0
  %c1 = icmp eq i32 %x, 100
  br i1 %c0, label %yes, label %no
yes:
  ret void
no:
  ret void
}

define internal void @spill(i32 %x) #0 {
entry:
  %x.slot = alloca i32, align 4, addrspace(5)
  %x.addr = addrspacecast ptr addrspace(5) %x.slot to ptr
  store i32 %x, ptr %x.addr, align 4
  %v = load i32, ptr %x.addr, align 4
  call void @spill.inner(i32 %v)
  ret void
}

define internal void @spill.inner(i32 %y) #0 {
entry:
  %y.slot = alloca i32, align 4, addrspace(5)
  %y.addr = addrspacecast ptr addrspace(5) %y.slot to ptr
  store i32 %y, ptr %y.addr, align 4
  %v = load i32, ptr %y.addr, align 4
  %c = icmp eq i32 %v, 42
  br i1 %c, label %yes, label %no
yes:
  ret void
no:
  ret void
}

define internal void @sext(i8 %x) {
entry:
  %c0 = sext i8 %x to i32
  %c1 = icmp eq i32 %c0, 100
  %c2 = icmp eq i32 %c0, 300
  br i1 %c1, label %yes, label %no
yes:
  ret void
no:
  ret void
}

define internal void @zext(i8 %x) {
entry:
  %c0 = zext i8 %x to i32
  %c1 = icmp eq i32 %c0, 200
  br i1 %c1, label %yes, label %no
yes:
  ret void
no:
  ret void
}

define internal i32 @twopaths.compare(i32 %v) {
entry:
  %c = icmp eq i32 %v, 200
  %r = zext i1 %c to i32
  ret i32 %r
}

define internal i32 @twopaths(i8 %x) {
entry:
  %s = sext i8 %x to i32
  %z = zext i8 %x to i32
  %a = call i32 @twopaths.compare(i32 %s)
  %b = call i32 @twopaths.compare(i32 %z)
  %r = add i32 %a, %b
  ret i32 %r
}

define internal i32 @twopathsrev(i8 %x) {
entry:
  %z = zext i8 %x to i32
  %s = sext i8 %x to i32
  %a = call i32 @twopaths.compare(i32 %s)
  %b = call i32 @twopaths.compare(i32 %z)
  %r = add i32 %a, %b
  ret i32 %r
}

define internal void @plusone(i32 %x) {
entry:
  %c0 = add i32 %x, 1
  %c1 = icmp eq i32 %c0, 7
  br i1 %c1, label %yes, label %no
yes:
  ret void
no:
  ret void
}

define internal void @trunc(i32 %x) {
entry:
  %c0 = trunc i32 %x to i8
  %c1 = icmp eq i8 %c0, 5
  br i1 %c1, label %yes, label %no
yes:
  ret void
no:
  ret void
}

define internal void @phi(i32 %x) {
entry:
  br label %next
next:
  %p = phi i32 [ %x, %entry ]
  %c = icmp eq i32 %p, 5
  br i1 %c, label %yes, label %no
yes:
  ret void
no:
  ret void
}

define internal i32 @index(i32 %x) {
entry:
  %tp = load ptr, ptr @tableptr, align 8
  %m = mul nsw i32 %x, 30
  %a = add nsw i32 %m, 1
  %s = sext i32 %a to i64
  %g = getelementptr inbounds i32, ptr %tp, i64 %s
  %v = load i32, ptr %g, align 4
  ret i32 %v
}

define internal i32 @slot(i32 %x) #0 {
entry:
  %tp = load ptr, ptr @tableptr, align 8
  %bin.slot = alloca i64, align 8, addrspace(5)
  %bin = addrspacecast ptr addrspace(5) %bin.slot to ptr
  store i64 -1, ptr %bin, align 8
  %s = sext i32 %x to i64
  store i64 %s, ptr %bin, align 8
  %b = load i64, ptr %bin, align 8
  %g = getelementptr inbounds i32, ptr %tp, i64 %b
  %v = load i32, ptr %g, align 4
  ret i32 %v
}

define internal i64 @helper.offset(i32 %x) {
entry:
  %s = sext i32 %x to i64
  %a = add nsw i64 %s, 2
  ret i64 %a
}

define internal i32 @helper(i32 %x) {
entry:
  %tp = load ptr, ptr @tableptr, align 8
  %o = call i64 @helper.offset(i32 %x)
  %g = getelementptr inbounds i32, ptr %tp, i64 %o
  %v = load i32, ptr %g, align 4
  ret i32 %v
}

define internal i32 @lastindex(i32 %x) #0 {
entry:
  %tp = load ptr, ptr @tableptr, align 8
  %last.slot = alloca i32, align 4, addrspace(5)
  %last.addr = addrspacecast ptr addrspace(5) %last.slot to ptr
  %last = sub nsw i32 %x, 1
  store i32 %last, ptr %last.addr, align 4
  %l = load i32, ptr %last.addr, align 4
  %before = add nsw i32 %l, -1
  %s = sext i32 %before to i64
  %g = getelementptr inbounds i32, ptr %tp, i64 %s
  %v = load i32, ptr %g, align 4
  ret i32 %v
}

define internal i32 @lastphi(i32 %x, i1 %which) {
entry:
  %tp = load ptr, ptr @tableptr, align 8
  %last = sub i32 %x, 1
  br i1 %which, label %a, label %b
a:
  br label %join
b:
  br label %join
join:
  %i = phi i32 [ %last, %a ], [ 3, %b ]
  %s = sext i32 %i to i64
  %g = getelementptr inbounds i32, ptr %tp, i64 %s
  %v = load i32, ptr %g, align 4
  ret i32 %v
}

define internal i32 @plusoffset(i32 %x) {
entry:
  %tp = load ptr, ptr @tableptr, align 8
  %a = add i32 %x, 3
  %s = sext i32 %a to i64
  %g = getelementptr inbounds i32, ptr %tp, i64 %s
  %v = load i32, ptr %g, align 4
  ret i32 %v
}

define internal i32 @farbelow(i32 %x) {
entry:
  %tp = load ptr, ptr @tableptr, align 8
  %a = sub i32 %x, 20
  %s = sext i32 %a to i64
  %g = getelementptr inbounds i32, ptr %tp, i64 %s
  %v = load i32, ptr %g, align 4
  ret i32 %v
}

define internal i32 @decrement(i32 %x) #0 {
entry:
  %tp = load ptr, ptr @tableptr, align 8
  %i.slot = alloca i32, align 4, addrspace(5)
  %i = addrspacecast ptr addrspace(5) %i.slot to ptr
  %first = sub nsw i32 %x, 1
  store i32 %first, ptr %i, align 4
  br label %cond
cond:
  %v = load i32, ptr %i, align 4
  %c = icmp sge i32 %v, 0
  br i1 %c, label %body, label %end
body:
  %s = sext i32 %v to i64
  %g = getelementptr inbounds i32, ptr %tp, i64 %s
  %e = load i32, ptr %g, align 4
  %d = sub nsw i32 %v, 1
  store i32 %d, ptr %i, align 4
  br label %cond
end:
  ret i32 0
}

define internal i32 @previous(i32 %v) {
entry:
  %r = sub i32 %v, 1
  ret i32 %r
}

define internal i32 @twice(i32 %x) {
entry:
  %tp = load ptr, ptr @tableptr, align 8
  %a = call i32 @previous(i32 %x)
  %b = call i32 @previous(i32 %a)
  %s = sext i32 %b to i64
  %g = getelementptr inbounds i32, ptr %tp, i64 %s
  %v = load i32, ptr %g, align 4
  ret i32 %v
}

define internal i32 @diamond(i32 %x, i1 %which) {
entry:
  %tp = load ptr, ptr @tableptr, align 8
  %last = sub i32 %x, 1
  br i1 %which, label %left, label %right
left:
  br label %join
right:
  br label %join
join:
  %p = phi i32 [ %last, %left ], [ %x, %right ]
  %a0 = add i32 %p, 0
  %a1 = add i32 %a0, 0
  %a2 = add i32 %a1, 0
  %a3 = add i32 %a2, 0
  %a4 = add i32 %a3, 0
  %a5 = add i32 %a4, 0
  %a6 = add i32 %a5, 0
  %a7 = add i32 %a6, 0
  %a8 = add i32 %a7, 0
  %a9 = add i32 %a8, 0
  %a10 = add i32 %a9, 0
  %a11 = add i32 %a10, 0
  %a12 = add i32 %a11, 0
  %a13 = add i32 %a12, 0
  %a14 = add i32 %a13, 0
  %a15 = add i32 %a14, 0
  %a16 = add i32 %a15, 0
  %a17 = add i32 %a16, 0
  %a18 = add i32 %a17, 0
  %a19 = add i32 %a18, 0
  %s = sext i32 %a19 to i64
  %g = getelementptr inbounds i32, ptr %tp, i64 %s
  %v = load i32, ptr %g, align 4
  ret i32 %v
}

define internal i32 @diamondswapped(i32 %x, i1 %which) {
entry:
  %tp = load ptr, ptr @tableptr, align 8
  %last = sub i32 %x, 1
  br i1 %which, label %left, label %right
join:
  %p = phi i32 [ %last, %left ], [ %x, %right ]
  %a0 = add i32 %p, 0
  %a1 = add i32 %a0, 0
  %a2 = add i32 %a1, 0
  %a3 = add i32 %a2, 0
  %a4 = add i32 %a3, 0
  %a5 = add i32 %a4, 0
  %a6 = add i32 %a5, 0
  %a7 = add i32 %a6, 0
  %a8 = add i32 %a7, 0
  %a9 = add i32 %a8, 0
  %a10 = add i32 %a9, 0
  %a11 = add i32 %a10, 0
  %a12 = add i32 %a11, 0
  %a13 = add i32 %a12, 0
  %a14 = add i32 %a13, 0
  %a15 = add i32 %a14, 0
  %a16 = add i32 %a15, 0
  %a17 = add i32 %a16, 0
  %a18 = add i32 %a17, 0
  %a19 = add i32 %a18, 0
  %s = sext i32 %a19 to i64
  %g = getelementptr inbounds i32, ptr %tp, i64 %s
  %v = load i32, ptr %g, align 4
  ret i32 %v
left:
  br label %join
right:
  br label %join
}

define internal i32 @diamondlong(i32 %x, i1 %which) {
entry:
  %tp = load ptr, ptr @tableptr, align 8
  %last = sub i32 %x, 1
  br i1 %which, label %left, label %right
left:
  br label %join
right:
  br label %join
join:
  %p = phi i32 [ %last, %left ], [ %x, %right ]
  %a0 = add i32 %p, 0
  %a1 = add i32 %a0, 0
  %a2 = add i32 %a1, 0
  %a3 = add i32 %a2, 0
  %a4 = add i32 %a3, 0
  %a5 = add i32 %a4, 0
  %a6 = add i32 %a5, 0
  %a7 = add i32 %a6, 0
  %a8 = add i32 %a7, 0
  %a9 = add i32 %a8, 0
  %a10 = add i32 %a9, 0
  %a11 = add i32 %a10, 0
  %a12 = add i32 %a11, 0
  %a13 = add i32 %a12, 0
  %a14 = add i32 %a13, 0
  %a15 = add i32 %a14, 0
  %a16 = add i32 %a15, 0
  %a17 = add i32 %a16, 0
  %a18 = add i32 %a17, 0
  %a19 = add i32 %a18, 0
  %a20 = add i32 %a19, 0
  %a21 = add i32 %a20, 0
  %a22 = add i32 %a21, 0
  %a23 = add i32 %a22, 0
  %a24 = add i32 %a23, 0
  %a25 = add i32 %a24, 0
  %a26 = add i32 %a25, 0
  %a27 = add i32 %a26, 0
  %a28 = add i32 %a27, 0
  %a29 = add i32 %a28, 0
  %a30 = add i32 %a29, 0
  %a31 = add i32 %a30, 0
  %a32 = add i32 %a31, 0
  %a33 = add i32 %a32, 0
  %a34 = add i32 %a33, 0
  %a35 = add i32 %a34, 0
  %a36 = add i32 %a35, 0
  %a37 = add i32 %a36, 0
  %a38 = add i32 %a37, 0
  %a39 = add i32 %a38, 0
  %a40 = add i32 %a39, 0
  %a41 = add i32 %a40, 0
  %a42 = add i32 %a41, 0
  %a43 = add i32 %a42, 0
  %a44 = add i32 %a43, 0
  %a45 = add i32 %a44, 0
  %a46 = add i32 %a45, 0
  %a47 = add i32 %a46, 0
  %a48 = add i32 %a47, 0
  %a49 = add i32 %a48, 0
  %a50 = add i32 %a49, 0
  %a51 = add i32 %a50, 0
  %a52 = add i32 %a51, 0
  %a53 = add i32 %a52, 0
  %a54 = add i32 %a53, 0
  %a55 = add i32 %a54, 0
  %a56 = add i32 %a55, 0
  %a57 = add i32 %a56, 0
  %a58 = add i32 %a57, 0
  %a59 = add i32 %a58, 0
  %a60 = add i32 %a59, 0
  %a61 = add i32 %a60, 0
  %a62 = add i32 %a61, 0
  %a63 = add i32 %a62, 0
  %a64 = add i32 %a63, 0
  %a65 = add i32 %a64, 0
  %a66 = add i32 %a65, 0
  %a67 = add i32 %a66, 0
  %a68 = add i32 %a67, 0
  %a69 = add i32 %a68, 0
  %a70 = add i32 %a69, 0
  %a71 = add i32 %a70, 0
  %a72 = add i32 %a71, 0
  %a73 = add i32 %a72, 0
  %a74 = add i32 %a73, 0
  %a75 = add i32 %a74, 0
  %a76 = add i32 %a75, 0
  %a77 = add i32 %a76, 0
  %a78 = add i32 %a77, 0
  %a79 = add i32 %a78, 0
  %a80 = add i32 %a79, 0
  %a81 = add i32 %a80, 0
  %a82 = add i32 %a81, 0
  %a83 = add i32 %a82, 0
  %a84 = add i32 %a83, 0
  %a85 = add i32 %a84, 0
  %a86 = add i32 %a85, 0
  %a87 = add i32 %a86, 0
  %a88 = add i32 %a87, 0
  %a89 = add i32 %a88, 0
  %a90 = add i32 %a89, 0
  %a91 = add i32 %a90, 0
  %a92 = add i32 %a91, 0
  %a93 = add i32 %a92, 0
  %a94 = add i32 %a93, 0
  %a95 = add i32 %a94, 0
  %a96 = add i32 %a95, 0
  %a97 = add i32 %a96, 0
  %a98 = add i32 %a97, 0
  %a99 = add i32 %a98, 0
  %a100 = add i32 %a99, 0
  %a101 = add i32 %a100, 0
  %a102 = add i32 %a101, 0
  %a103 = add i32 %a102, 0
  %a104 = add i32 %a103, 0
  %a105 = add i32 %a104, 0
  %a106 = add i32 %a105, 0
  %a107 = add i32 %a106, 0
  %a108 = add i32 %a107, 0
  %a109 = add i32 %a108, 0
  %a110 = add i32 %a109, 0
  %a111 = add i32 %a110, 0
  %a112 = add i32 %a111, 0
  %a113 = add i32 %a112, 0
  %a114 = add i32 %a113, 0
  %a115 = add i32 %a114, 0
  %a116 = add i32 %a115, 0
  %a117 = add i32 %a116, 0
  %a118 = add i32 %a117, 0
  %a119 = add i32 %a118, 0
  %a120 = add i32 %a119, 0
  %a121 = add i32 %a120, 0
  %a122 = add i32 %a121, 0
  %a123 = add i32 %a122, 0
  %a124 = add i32 %a123, 0
  %a125 = add i32 %a124, 0
  %a126 = add i32 %a125, 0
  %a127 = add i32 %a126, 0
  %a128 = add i32 %a127, 0
  %a129 = add i32 %a128, 0
  %s = sext i32 %a129 to i64
  %g = getelementptr inbounds i32, ptr %tp, i64 %s
  %v = load i32, ptr %g, align 4
  ret i32 %v
}

define internal i32 @diamondlongswapped(i32 %x, i1 %which) {
entry:
  %tp = load ptr, ptr @tableptr, align 8
  %last = sub i32 %x, 1
  br i1 %which, label %left, label %right
join:
  %p = phi i32 [ %last, %left ], [ %x, %right ]
  %a0 = add i32 %p, 0
  %a1 = add i32 %a0, 0
  %a2 = add i32 %a1, 0
  %a3 = add i32 %a2, 0
  %a4 = add i32 %a3, 0
  %a5 = add i32 %a4, 0
  %a6 = add i32 %a5, 0
  %a7 = add i32 %a6, 0
  %a8 = add i32 %a7, 0
  %a9 = add i32 %a8, 0
  %a10 = add i32 %a9, 0
  %a11 = add i32 %a10, 0
  %a12 = add i32 %a11, 0
  %a13 = add i32 %a12, 0
  %a14 = add i32 %a13, 0
  %a15 = add i32 %a14, 0
  %a16 = add i32 %a15, 0
  %a17 = add i32 %a16, 0
  %a18 = add i32 %a17, 0
  %a19 = add i32 %a18, 0
  %a20 = add i32 %a19, 0
  %a21 = add i32 %a20, 0
  %a22 = add i32 %a21, 0
  %a23 = add i32 %a22, 0
  %a24 = add i32 %a23, 0
  %a25 = add i32 %a24, 0
  %a26 = add i32 %a25, 0
  %a27 = add i32 %a26, 0
  %a28 = add i32 %a27, 0
  %a29 = add i32 %a28, 0
  %a30 = add i32 %a29, 0
  %a31 = add i32 %a30, 0
  %a32 = add i32 %a31, 0
  %a33 = add i32 %a32, 0
  %a34 = add i32 %a33, 0
  %a35 = add i32 %a34, 0
  %a36 = add i32 %a35, 0
  %a37 = add i32 %a36, 0
  %a38 = add i32 %a37, 0
  %a39 = add i32 %a38, 0
  %a40 = add i32 %a39, 0
  %a41 = add i32 %a40, 0
  %a42 = add i32 %a41, 0
  %a43 = add i32 %a42, 0
  %a44 = add i32 %a43, 0
  %a45 = add i32 %a44, 0
  %a46 = add i32 %a45, 0
  %a47 = add i32 %a46, 0
  %a48 = add i32 %a47, 0
  %a49 = add i32 %a48, 0
  %a50 = add i32 %a49, 0
  %a51 = add i32 %a50, 0
  %a52 = add i32 %a51, 0
  %a53 = add i32 %a52, 0
  %a54 = add i32 %a53, 0
  %a55 = add i32 %a54, 0
  %a56 = add i32 %a55, 0
  %a57 = add i32 %a56, 0
  %a58 = add i32 %a57, 0
  %a59 = add i32 %a58, 0
  %a60 = add i32 %a59, 0
  %a61 = add i32 %a60, 0
  %a62 = add i32 %a61, 0
  %a63 = add i32 %a62, 0
  %a64 = add i32 %a63, 0
  %a65 = add i32 %a64, 0
  %a66 = add i32 %a65, 0
  %a67 = add i32 %a66, 0
  %a68 = add i32 %a67, 0
  %a69 = add i32 %a68, 0
  %a70 = add i32 %a69, 0
  %a71 = add i32 %a70, 0
  %a72 = add i32 %a71, 0
  %a73 = add i32 %a72, 0
  %a74 = add i32 %a73, 0
  %a75 = add i32 %a74, 0
  %a76 = add i32 %a75, 0
  %a77 = add i32 %a76, 0
  %a78 = add i32 %a77, 0
  %a79 = add i32 %a78, 0
  %a80 = add i32 %a79, 0
  %a81 = add i32 %a80, 0
  %a82 = add i32 %a81, 0
  %a83 = add i32 %a82, 0
  %a84 = add i32 %a83, 0
  %a85 = add i32 %a84, 0
  %a86 = add i32 %a85, 0
  %a87 = add i32 %a86, 0
  %a88 = add i32 %a87, 0
  %a89 = add i32 %a88, 0
  %a90 = add i32 %a89, 0
  %a91 = add i32 %a90, 0
  %a92 = add i32 %a91, 0
  %a93 = add i32 %a92, 0
  %a94 = add i32 %a93, 0
  %a95 = add i32 %a94, 0
  %a96 = add i32 %a95, 0
  %a97 = add i32 %a96, 0
  %a98 = add i32 %a97, 0
  %a99 = add i32 %a98, 0
  %a100 = add i32 %a99, 0
  %a101 = add i32 %a100, 0
  %a102 = add i32 %a101, 0
  %a103 = add i32 %a102, 0
  %a104 = add i32 %a103, 0
  %a105 = add i32 %a104, 0
  %a106 = add i32 %a105, 0
  %a107 = add i32 %a106, 0
  %a108 = add i32 %a107, 0
  %a109 = add i32 %a108, 0
  %a110 = add i32 %a109, 0
  %a111 = add i32 %a110, 0
  %a112 = add i32 %a111, 0
  %a113 = add i32 %a112, 0
  %a114 = add i32 %a113, 0
  %a115 = add i32 %a114, 0
  %a116 = add i32 %a115, 0
  %a117 = add i32 %a116, 0
  %a118 = add i32 %a117, 0
  %a119 = add i32 %a118, 0
  %a120 = add i32 %a119, 0
  %a121 = add i32 %a120, 0
  %a122 = add i32 %a121, 0
  %a123 = add i32 %a122, 0
  %a124 = add i32 %a123, 0
  %a125 = add i32 %a124, 0
  %a126 = add i32 %a125, 0
  %a127 = add i32 %a126, 0
  %a128 = add i32 %a127, 0
  %a129 = add i32 %a128, 0
  %s = sext i32 %a129 to i64
  %g = getelementptr inbounds i32, ptr %tp, i64 %s
  %v = load i32, ptr %g, align 4
  ret i32 %v
left:
  br label %join
right:
  br label %join
}

define internal i32 @localindex(i32 %x) {
entry:
  %bins = alloca [64 x i32], align 4, addrspace(5)
  %s = sext i32 %x to i64
  %g = getelementptr inbounds [64 x i32], ptr addrspace(5) %bins, i64 0, i64 %s
  %v = load i32, ptr addrspace(5) %g, align 4
  ret i32 %v
}

define internal i32 @globalindex(i32 %x) {
entry:
  %s = sext i32 %x to i64
  %g = getelementptr inbounds i32, ptr @table, i64 %s
  %v = load i32, ptr %g, align 4
  ret i32 %v
}

define internal i32 @sharedindex(i32 %x) {
entry:
  %s = sext i32 %x to i64
  %g = getelementptr inbounds i32, ptr addrspace(3) @shared, i64 %s
  %v = load i32, ptr addrspace(3) %g, align 4
  ret i32 %v
}

define internal void @count(i32 %n) {
entry:
  br label %cond
cond:
  %i = phi i32 [ 0, %entry ], [ %inc, %body ]
  %c = icmp slt i32 %i, %n
  br i1 %c, label %body, label %end
body:
  %inc = add i32 %i, 1
  br label %cond
end:
  ret void
}

define internal i32 @float(float %f) {
entry:
  %tp = load ptr, ptr @tableptr, align 8
  %m = fmul float %f, 2.0
  %i = fptosi float %m to i64
  %g = getelementptr inbounds i32, ptr %tp, i64 %i
  %v = load i32, ptr %g, align 4
  ret i32 %v
}

define internal i32 @first(i32 %x) {
entry:
  %tp = load ptr, ptr @tableptr, align 8
  %c = icmp eq i32 %x, 3
  %s = sext i32 %x to i64
  %g = getelementptr inbounds i32, ptr %tp, i64 %s
  %v = load i32, ptr %g, align 4
  ret i32 %v
}

define internal i32 @budget(i32 %x) {
entry:
  %tp = load ptr, ptr @tableptr, align 8
  %a0 = add i32 %x, 1
  %a1 = add i32 %a0, 1
  %a2 = add i32 %a1, 1
  %a3 = add i32 %a2, 1
  %a4 = add i32 %a3, 1
  %a5 = add i32 %a4, 1
  %a6 = add i32 %a5, 1
  %a7 = add i32 %a6, 1
  %a8 = add i32 %a7, 1
  %a9 = add i32 %a8, 1
  %a10 = add i32 %a9, 1
  %a11 = add i32 %a10, 1
  %a12 = add i32 %a11, 1
  %a13 = add i32 %a12, 1
  %a14 = add i32 %a13, 1
  %a15 = add i32 %a14, 1
  %a16 = add i32 %a15, 1
  %a17 = add i32 %a16, 1
  %a18 = add i32 %a17, 1
  %a19 = add i32 %a18, 1
  %a20 = add i32 %a19, 1
  %a21 = add i32 %a20, 1
  %a22 = add i32 %a21, 1
  %a23 = add i32 %a22, 1
  %a24 = add i32 %a23, 1
  %a25 = add i32 %a24, 1
  %a26 = add i32 %a25, 1
  %a27 = add i32 %a26, 1
  %a28 = add i32 %a27, 1
  %a29 = add i32 %a28, 1
  %a30 = add i32 %a29, 1
  %a31 = add i32 %a30, 1
  %a32 = add i32 %a31, 1
  %a33 = add i32 %a32, 1
  %a34 = add i32 %a33, 1
  %a35 = add i32 %a34, 1
  %a36 = add i32 %a35, 1
  %a37 = add i32 %a36, 1
  %a38 = add i32 %a37, 1
  %a39 = add i32 %a38, 1
  %a40 = add i32 %a39, 1
  %a41 = add i32 %a40, 1
  %a42 = add i32 %a41, 1
  %a43 = add i32 %a42, 1
  %a44 = add i32 %a43, 1
  %a45 = add i32 %a44, 1
  %a46 = add i32 %a45, 1
  %a47 = add i32 %a46, 1
  %a48 = add i32 %a47, 1
  %a49 = add i32 %a48, 1
  %a50 = add i32 %a49, 1
  %a51 = add i32 %a50, 1
  %a52 = add i32 %a51, 1
  %a53 = add i32 %a52, 1
  %a54 = add i32 %a53, 1
  %a55 = add i32 %a54, 1
  %a56 = add i32 %a55, 1
  %a57 = add i32 %a56, 1
  %a58 = add i32 %a57, 1
  %a59 = add i32 %a58, 1
  %a60 = add i32 %a59, 1
  %a61 = add i32 %a60, 1
  %a62 = add i32 %a61, 1
  %a63 = add i32 %a62, 1
  %a64 = add i32 %a63, 1
  %a65 = add i32 %a64, 1
  %a66 = add i32 %a65, 1
  %a67 = add i32 %a66, 1
  %a68 = add i32 %a67, 1
  %a69 = add i32 %a68, 1
  %a70 = add i32 %a69, 1
  %a71 = add i32 %a70, 1
  %a72 = add i32 %a71, 1
  %a73 = add i32 %a72, 1
  %a74 = add i32 %a73, 1
  %a75 = add i32 %a74, 1
  %a76 = add i32 %a75, 1
  %a77 = add i32 %a76, 1
  %a78 = add i32 %a77, 1
  %a79 = add i32 %a78, 1
  %a80 = add i32 %a79, 1
  %a81 = add i32 %a80, 1
  %a82 = add i32 %a81, 1
  %a83 = add i32 %a82, 1
  %a84 = add i32 %a83, 1
  %a85 = add i32 %a84, 1
  %a86 = add i32 %a85, 1
  %a87 = add i32 %a86, 1
  %a88 = add i32 %a87, 1
  %a89 = add i32 %a88, 1
  %a90 = add i32 %a89, 1
  %a91 = add i32 %a90, 1
  %a92 = add i32 %a91, 1
  %a93 = add i32 %a92, 1
  %a94 = add i32 %a93, 1
  %a95 = add i32 %a94, 1
  %a96 = add i32 %a95, 1
  %a97 = add i32 %a96, 1
  %a98 = add i32 %a97, 1
  %a99 = add i32 %a98, 1
  %a100 = add i32 %a99, 1
  %a101 = add i32 %a100, 1
  %a102 = add i32 %a101, 1
  %a103 = add i32 %a102, 1
  %a104 = add i32 %a103, 1
  %a105 = add i32 %a104, 1
  %a106 = add i32 %a105, 1
  %a107 = add i32 %a106, 1
  %a108 = add i32 %a107, 1
  %a109 = add i32 %a108, 1
  %a110 = add i32 %a109, 1
  %a111 = add i32 %a110, 1
  %a112 = add i32 %a111, 1
  %a113 = add i32 %a112, 1
  %a114 = add i32 %a113, 1
  %a115 = add i32 %a114, 1
  %a116 = add i32 %a115, 1
  %a117 = add i32 %a116, 1
  %a118 = add i32 %a117, 1
  %a119 = add i32 %a118, 1
  %a120 = add i32 %a119, 1
  %a121 = add i32 %a120, 1
  %a122 = add i32 %a121, 1
  %a123 = add i32 %a122, 1
  %a124 = add i32 %a123, 1
  %a125 = add i32 %a124, 1
  %a126 = add i32 %a125, 1
  %a127 = add i32 %a126, 1
  %a128 = add i32 %a127, 1
  %a129 = add i32 %a128, 1
  %a130 = add i32 %a129, 1
  %a131 = add i32 %a130, 1
  %a132 = add i32 %a131, 1
  %a133 = add i32 %a132, 1
  %a134 = add i32 %a133, 1
  %a135 = add i32 %a134, 1
  %a136 = add i32 %a135, 1
  %a137 = add i32 %a136, 1
  %a138 = add i32 %a137, 1
  %a139 = add i32 %a138, 1
  %a140 = add i32 %a139, 1
  %a141 = add i32 %a140, 1
  %a142 = add i32 %a141, 1
  %a143 = add i32 %a142, 1
  %a144 = add i32 %a143, 1
  %a145 = add i32 %a144, 1
  %a146 = add i32 %a145, 1
  %a147 = add i32 %a146, 1
  %a148 = add i32 %a147, 1
  %a149 = add i32 %a148, 1
  %a150 = add i32 %a149, 1
  %a151 = add i32 %a150, 1
  %a152 = add i32 %a151, 1
  %a153 = add i32 %a152, 1
  %a154 = add i32 %a153, 1
  %a155 = add i32 %a154, 1
  %a156 = add i32 %a155, 1
  %a157 = add i32 %a156, 1
  %a158 = add i32 %a157, 1
  %a159 = add i32 %a158, 1
  %a160 = add i32 %a159, 1
  %a161 = add i32 %a160, 1
  %a162 = add i32 %a161, 1
  %a163 = add i32 %a162, 1
  %a164 = add i32 %a163, 1
  %a165 = add i32 %a164, 1
  %a166 = add i32 %a165, 1
  %a167 = add i32 %a166, 1
  %a168 = add i32 %a167, 1
  %a169 = add i32 %a168, 1
  %a170 = add i32 %a169, 1
  %a171 = add i32 %a170, 1
  %a172 = add i32 %a171, 1
  %a173 = add i32 %a172, 1
  %a174 = add i32 %a173, 1
  %a175 = add i32 %a174, 1
  %a176 = add i32 %a175, 1
  %a177 = add i32 %a176, 1
  %a178 = add i32 %a177, 1
  %a179 = add i32 %a178, 1
  %a180 = add i32 %a179, 1
  %a181 = add i32 %a180, 1
  %a182 = add i32 %a181, 1
  %a183 = add i32 %a182, 1
  %a184 = add i32 %a183, 1
  %a185 = add i32 %a184, 1
  %a186 = add i32 %a185, 1
  %a187 = add i32 %a186, 1
  %a188 = add i32 %a187, 1
  %a189 = add i32 %a188, 1
  %a190 = add i32 %a189, 1
  %a191 = add i32 %a190, 1
  %a192 = add i32 %a191, 1
  %a193 = add i32 %a192, 1
  %a194 = add i32 %a193, 1
  %a195 = add i32 %a194, 1
  %a196 = add i32 %a195, 1
  %a197 = add i32 %a196, 1
  %a198 = add i32 %a197, 1
  %a199 = add i32 %a198, 1
  %a200 = add i32 %a199, 1
  %a201 = add i32 %a200, 1
  %a202 = add i32 %a201, 1
  %a203 = add i32 %a202, 1
  %a204 = add i32 %a203, 1
  %a205 = add i32 %a204, 1
  %a206 = add i32 %a205, 1
  %a207 = add i32 %a206, 1
  %a208 = add i32 %a207, 1
  %a209 = add i32 %a208, 1
  %a210 = add i32 %a209, 1
  %a211 = add i32 %a210, 1
  %a212 = add i32 %a211, 1
  %a213 = add i32 %a212, 1
  %a214 = add i32 %a213, 1
  %a215 = add i32 %a214, 1
  %a216 = add i32 %a215, 1
  %a217 = add i32 %a216, 1
  %a218 = add i32 %a217, 1
  %a219 = add i32 %a218, 1
  %a220 = add i32 %a219, 1
  %a221 = add i32 %a220, 1
  %a222 = add i32 %a221, 1
  %a223 = add i32 %a222, 1
  %a224 = add i32 %a223, 1
  %a225 = add i32 %a224, 1
  %a226 = add i32 %a225, 1
  %a227 = add i32 %a226, 1
  %a228 = add i32 %a227, 1
  %a229 = add i32 %a228, 1
  %a230 = add i32 %a229, 1
  %a231 = add i32 %a230, 1
  %a232 = add i32 %a231, 1
  %a233 = add i32 %a232, 1
  %a234 = add i32 %a233, 1
  %a235 = add i32 %a234, 1
  %a236 = add i32 %a235, 1
  %a237 = add i32 %a236, 1
  %a238 = add i32 %a237, 1
  %a239 = add i32 %a238, 1
  %a240 = add i32 %a239, 1
  %a241 = add i32 %a240, 1
  %a242 = add i32 %a241, 1
  %a243 = add i32 %a242, 1
  %a244 = add i32 %a243, 1
  %a245 = add i32 %a244, 1
  %a246 = add i32 %a245, 1
  %a247 = add i32 %a246, 1
  %a248 = add i32 %a247, 1
  %a249 = add i32 %a248, 1
  %a250 = add i32 %a249, 1
  %a251 = add i32 %a250, 1
  %a252 = add i32 %a251, 1
  %a253 = add i32 %a252, 1
  %a254 = add i32 %a253, 1
  %a255 = add i32 %a254, 1
  %a256 = add i32 %a255, 1
  %a257 = add i32 %a256, 1
  %a258 = add i32 %a257, 1
  %a259 = add i32 %a258, 1
  %a260 = add i32 %a259, 1
  %a261 = add i32 %a260, 1
  %a262 = add i32 %a261, 1
  %a263 = add i32 %a262, 1
  %a264 = add i32 %a263, 1
  %a265 = add i32 %a264, 1
  %a266 = add i32 %a265, 1
  %a267 = add i32 %a266, 1
  %a268 = add i32 %a267, 1
  %a269 = add i32 %a268, 1
  %a270 = add i32 %a269, 1
  %a271 = add i32 %a270, 1
  %a272 = add i32 %a271, 1
  %a273 = add i32 %a272, 1
  %a274 = add i32 %a273, 1
  %a275 = add i32 %a274, 1
  %a276 = add i32 %a275, 1
  %a277 = add i32 %a276, 1
  %a278 = add i32 %a277, 1
  %a279 = add i32 %a278, 1
  %a280 = add i32 %a279, 1
  %a281 = add i32 %a280, 1
  %a282 = add i32 %a281, 1
  %a283 = add i32 %a282, 1
  %a284 = add i32 %a283, 1
  %a285 = add i32 %a284, 1
  %a286 = add i32 %a285, 1
  %a287 = add i32 %a286, 1
  %a288 = add i32 %a287, 1
  %a289 = add i32 %a288, 1
  %a290 = add i32 %a289, 1
  %a291 = add i32 %a290, 1
  %a292 = add i32 %a291, 1
  %a293 = add i32 %a292, 1
  %a294 = add i32 %a293, 1
  %a295 = add i32 %a294, 1
  %a296 = add i32 %a295, 1
  %a297 = add i32 %a296, 1
  %a298 = add i32 %a297, 1
  %a299 = add i32 %a298, 1
  %s = sext i32 %a299 to i64
  %g = getelementptr inbounds i32, ptr %tp, i64 %s
  %v = load i32, ptr %g, align 4
  ret i32 %v
}

define internal void @spillchain(i32 %x) {
entry:
  %p0 = alloca i32, align 4, addrspace(5)
  %p1 = addrspacecast ptr addrspace(5) %p0 to ptr
  %p2 = addrspacecast ptr %p1 to ptr addrspace(5)
  %p3 = addrspacecast ptr addrspace(5) %p2 to ptr
  %p4 = addrspacecast ptr %p3 to ptr addrspace(5)
  %p5 = addrspacecast ptr addrspace(5) %p4 to ptr
  %p6 = addrspacecast ptr %p5 to ptr addrspace(5)
  %p7 = addrspacecast ptr addrspace(5) %p6 to ptr
  %p8 = addrspacecast ptr %p7 to ptr addrspace(5)
  %p9 = addrspacecast ptr addrspace(5) %p8 to ptr
  %p10 = addrspacecast ptr %p9 to ptr addrspace(5)
  %p11 = addrspacecast ptr addrspace(5) %p10 to ptr
  %p12 = addrspacecast ptr %p11 to ptr addrspace(5)
  %p13 = addrspacecast ptr addrspace(5) %p12 to ptr
  %p14 = addrspacecast ptr %p13 to ptr addrspace(5)
  %p15 = addrspacecast ptr addrspace(5) %p14 to ptr
  %p16 = addrspacecast ptr %p15 to ptr addrspace(5)
  %p17 = addrspacecast ptr addrspace(5) %p16 to ptr
  %p18 = addrspacecast ptr %p17 to ptr addrspace(5)
  %p19 = addrspacecast ptr addrspace(5) %p18 to ptr
  %p20 = addrspacecast ptr %p19 to ptr addrspace(5)
  %p21 = addrspacecast ptr addrspace(5) %p20 to ptr
  %p22 = addrspacecast ptr %p21 to ptr addrspace(5)
  %p23 = addrspacecast ptr addrspace(5) %p22 to ptr
  %p24 = addrspacecast ptr %p23 to ptr addrspace(5)
  %p25 = addrspacecast ptr addrspace(5) %p24 to ptr
  %p26 = addrspacecast ptr %p25 to ptr addrspace(5)
  %p27 = addrspacecast ptr addrspace(5) %p26 to ptr
  %p28 = addrspacecast ptr %p27 to ptr addrspace(5)
  %p29 = addrspacecast ptr addrspace(5) %p28 to ptr
  %p30 = addrspacecast ptr %p29 to ptr addrspace(5)
  %p31 = addrspacecast ptr addrspace(5) %p30 to ptr
  %p32 = addrspacecast ptr %p31 to ptr addrspace(5)
  %p33 = addrspacecast ptr addrspace(5) %p32 to ptr
  %p34 = addrspacecast ptr %p33 to ptr addrspace(5)
  %p35 = addrspacecast ptr addrspace(5) %p34 to ptr
  %p36 = addrspacecast ptr %p35 to ptr addrspace(5)
  %p37 = addrspacecast ptr addrspace(5) %p36 to ptr
  %p38 = addrspacecast ptr %p37 to ptr addrspace(5)
  %p39 = addrspacecast ptr addrspace(5) %p38 to ptr
  %p40 = addrspacecast ptr %p39 to ptr addrspace(5)
  %p41 = addrspacecast ptr addrspace(5) %p40 to ptr
  %p42 = addrspacecast ptr %p41 to ptr addrspace(5)
  %p43 = addrspacecast ptr addrspace(5) %p42 to ptr
  %p44 = addrspacecast ptr %p43 to ptr addrspace(5)
  %p45 = addrspacecast ptr addrspace(5) %p44 to ptr
  %p46 = addrspacecast ptr %p45 to ptr addrspace(5)
  %p47 = addrspacecast ptr addrspace(5) %p46 to ptr
  %p48 = addrspacecast ptr %p47 to ptr addrspace(5)
  %p49 = addrspacecast ptr addrspace(5) %p48 to ptr
  %p50 = addrspacecast ptr %p49 to ptr addrspace(5)
  %p51 = addrspacecast ptr addrspace(5) %p50 to ptr
  %p52 = addrspacecast ptr %p51 to ptr addrspace(5)
  %p53 = addrspacecast ptr addrspace(5) %p52 to ptr
  %p54 = addrspacecast ptr %p53 to ptr addrspace(5)
  %p55 = addrspacecast ptr addrspace(5) %p54 to ptr
  %p56 = addrspacecast ptr %p55 to ptr addrspace(5)
  %p57 = addrspacecast ptr addrspace(5) %p56 to ptr
  %p58 = addrspacecast ptr %p57 to ptr addrspace(5)
  %p59 = addrspacecast ptr addrspace(5) %p58 to ptr
  %p60 = addrspacecast ptr %p59 to ptr addrspace(5)
  %p61 = addrspacecast ptr addrspace(5) %p60 to ptr
  %p62 = addrspacecast ptr %p61 to ptr addrspace(5)
  %p63 = addrspacecast ptr addrspace(5) %p62 to ptr
  %p64 = addrspacecast ptr %p63 to ptr addrspace(5)
  %p65 = addrspacecast ptr addrspace(5) %p64 to ptr
  %p66 = addrspacecast ptr %p65 to ptr addrspace(5)
  %p67 = addrspacecast ptr addrspace(5) %p66 to ptr
  %p68 = addrspacecast ptr %p67 to ptr addrspace(5)
  %p69 = addrspacecast ptr addrspace(5) %p68 to ptr
  %p70 = addrspacecast ptr %p69 to ptr addrspace(5)
  %p71 = addrspacecast ptr addrspace(5) %p70 to ptr
  %p72 = addrspacecast ptr %p71 to ptr addrspace(5)
  %p73 = addrspacecast ptr addrspace(5) %p72 to ptr
  %p74 = addrspacecast ptr %p73 to ptr addrspace(5)
  %p75 = addrspacecast ptr addrspace(5) %p74 to ptr
  %p76 = addrspacecast ptr %p75 to ptr addrspace(5)
  %p77 = addrspacecast ptr addrspace(5) %p76 to ptr
  %p78 = addrspacecast ptr %p77 to ptr addrspace(5)
  %p79 = addrspacecast ptr addrspace(5) %p78 to ptr
  %p80 = addrspacecast ptr %p79 to ptr addrspace(5)
  %p81 = addrspacecast ptr addrspace(5) %p80 to ptr
  %p82 = addrspacecast ptr %p81 to ptr addrspace(5)
  %p83 = addrspacecast ptr addrspace(5) %p82 to ptr
  %p84 = addrspacecast ptr %p83 to ptr addrspace(5)
  %p85 = addrspacecast ptr addrspace(5) %p84 to ptr
  %p86 = addrspacecast ptr %p85 to ptr addrspace(5)
  %p87 = addrspacecast ptr addrspace(5) %p86 to ptr
  %p88 = addrspacecast ptr %p87 to ptr addrspace(5)
  %p89 = addrspacecast ptr addrspace(5) %p88 to ptr
  %p90 = addrspacecast ptr %p89 to ptr addrspace(5)
  %p91 = addrspacecast ptr addrspace(5) %p90 to ptr
  %p92 = addrspacecast ptr %p91 to ptr addrspace(5)
  %p93 = addrspacecast ptr addrspace(5) %p92 to ptr
  %p94 = addrspacecast ptr %p93 to ptr addrspace(5)
  %p95 = addrspacecast ptr addrspace(5) %p94 to ptr
  %p96 = addrspacecast ptr %p95 to ptr addrspace(5)
  %p97 = addrspacecast ptr addrspace(5) %p96 to ptr
  %p98 = addrspacecast ptr %p97 to ptr addrspace(5)
  %p99 = addrspacecast ptr addrspace(5) %p98 to ptr
  %p100 = addrspacecast ptr %p99 to ptr addrspace(5)
  %p101 = addrspacecast ptr addrspace(5) %p100 to ptr
  %p102 = addrspacecast ptr %p101 to ptr addrspace(5)
  %p103 = addrspacecast ptr addrspace(5) %p102 to ptr
  %p104 = addrspacecast ptr %p103 to ptr addrspace(5)
  %p105 = addrspacecast ptr addrspace(5) %p104 to ptr
  %p106 = addrspacecast ptr %p105 to ptr addrspace(5)
  %p107 = addrspacecast ptr addrspace(5) %p106 to ptr
  %p108 = addrspacecast ptr %p107 to ptr addrspace(5)
  %p109 = addrspacecast ptr addrspace(5) %p108 to ptr
  %p110 = addrspacecast ptr %p109 to ptr addrspace(5)
  %p111 = addrspacecast ptr addrspace(5) %p110 to ptr
  %p112 = addrspacecast ptr %p111 to ptr addrspace(5)
  %p113 = addrspacecast ptr addrspace(5) %p112 to ptr
  %p114 = addrspacecast ptr %p113 to ptr addrspace(5)
  %p115 = addrspacecast ptr addrspace(5) %p114 to ptr
  %p116 = addrspacecast ptr %p115 to ptr addrspace(5)
  %p117 = addrspacecast ptr addrspace(5) %p116 to ptr
  %p118 = addrspacecast ptr %p117 to ptr addrspace(5)
  %p119 = addrspacecast ptr addrspace(5) %p118 to ptr
  %p120 = addrspacecast ptr %p119 to ptr addrspace(5)
  %p121 = addrspacecast ptr addrspace(5) %p120 to ptr
  %p122 = addrspacecast ptr %p121 to ptr addrspace(5)
  %p123 = addrspacecast ptr addrspace(5) %p122 to ptr
  %p124 = addrspacecast ptr %p123 to ptr addrspace(5)
  %p125 = addrspacecast ptr addrspace(5) %p124 to ptr
  %p126 = addrspacecast ptr %p125 to ptr addrspace(5)
  %p127 = addrspacecast ptr addrspace(5) %p126 to ptr
  %p128 = addrspacecast ptr %p127 to ptr addrspace(5)
  %p129 = addrspacecast ptr addrspace(5) %p128 to ptr
  %p130 = addrspacecast ptr %p129 to ptr addrspace(5)
  %p131 = addrspacecast ptr addrspace(5) %p130 to ptr
  %p132 = addrspacecast ptr %p131 to ptr addrspace(5)
  %p133 = addrspacecast ptr addrspace(5) %p132 to ptr
  %p134 = addrspacecast ptr %p133 to ptr addrspace(5)
  %p135 = addrspacecast ptr addrspace(5) %p134 to ptr
  %p136 = addrspacecast ptr %p135 to ptr addrspace(5)
  %p137 = addrspacecast ptr addrspace(5) %p136 to ptr
  %p138 = addrspacecast ptr %p137 to ptr addrspace(5)
  %p139 = addrspacecast ptr addrspace(5) %p138 to ptr
  %p140 = addrspacecast ptr %p139 to ptr addrspace(5)
  %p141 = addrspacecast ptr addrspace(5) %p140 to ptr
  %p142 = addrspacecast ptr %p141 to ptr addrspace(5)
  %p143 = addrspacecast ptr addrspace(5) %p142 to ptr
  %p144 = addrspacecast ptr %p143 to ptr addrspace(5)
  %p145 = addrspacecast ptr addrspace(5) %p144 to ptr
  %p146 = addrspacecast ptr %p145 to ptr addrspace(5)
  %p147 = addrspacecast ptr addrspace(5) %p146 to ptr
  %p148 = addrspacecast ptr %p147 to ptr addrspace(5)
  %p149 = addrspacecast ptr addrspace(5) %p148 to ptr
  %p150 = addrspacecast ptr %p149 to ptr addrspace(5)
  %p151 = addrspacecast ptr addrspace(5) %p150 to ptr
  %p152 = addrspacecast ptr %p151 to ptr addrspace(5)
  %p153 = addrspacecast ptr addrspace(5) %p152 to ptr
  %p154 = addrspacecast ptr %p153 to ptr addrspace(5)
  %p155 = addrspacecast ptr addrspace(5) %p154 to ptr
  %p156 = addrspacecast ptr %p155 to ptr addrspace(5)
  %p157 = addrspacecast ptr addrspace(5) %p156 to ptr
  %p158 = addrspacecast ptr %p157 to ptr addrspace(5)
  %p159 = addrspacecast ptr addrspace(5) %p158 to ptr
  %p160 = addrspacecast ptr %p159 to ptr addrspace(5)
  %p161 = addrspacecast ptr addrspace(5) %p160 to ptr
  %p162 = addrspacecast ptr %p161 to ptr addrspace(5)
  %p163 = addrspacecast ptr addrspace(5) %p162 to ptr
  %p164 = addrspacecast ptr %p163 to ptr addrspace(5)
  %p165 = addrspacecast ptr addrspace(5) %p164 to ptr
  %p166 = addrspacecast ptr %p165 to ptr addrspace(5)
  %p167 = addrspacecast ptr addrspace(5) %p166 to ptr
  %p168 = addrspacecast ptr %p167 to ptr addrspace(5)
  %p169 = addrspacecast ptr addrspace(5) %p168 to ptr
  %p170 = addrspacecast ptr %p169 to ptr addrspace(5)
  %p171 = addrspacecast ptr addrspace(5) %p170 to ptr
  %p172 = addrspacecast ptr %p171 to ptr addrspace(5)
  %p173 = addrspacecast ptr addrspace(5) %p172 to ptr
  %p174 = addrspacecast ptr %p173 to ptr addrspace(5)
  %p175 = addrspacecast ptr addrspace(5) %p174 to ptr
  %p176 = addrspacecast ptr %p175 to ptr addrspace(5)
  %p177 = addrspacecast ptr addrspace(5) %p176 to ptr
  %p178 = addrspacecast ptr %p177 to ptr addrspace(5)
  %p179 = addrspacecast ptr addrspace(5) %p178 to ptr
  %p180 = addrspacecast ptr %p179 to ptr addrspace(5)
  %p181 = addrspacecast ptr addrspace(5) %p180 to ptr
  %p182 = addrspacecast ptr %p181 to ptr addrspace(5)
  %p183 = addrspacecast ptr addrspace(5) %p182 to ptr
  %p184 = addrspacecast ptr %p183 to ptr addrspace(5)
  %p185 = addrspacecast ptr addrspace(5) %p184 to ptr
  %p186 = addrspacecast ptr %p185 to ptr addrspace(5)
  %p187 = addrspacecast ptr addrspace(5) %p186 to ptr
  %p188 = addrspacecast ptr %p187 to ptr addrspace(5)
  %p189 = addrspacecast ptr addrspace(5) %p188 to ptr
  %p190 = addrspacecast ptr %p189 to ptr addrspace(5)
  %p191 = addrspacecast ptr addrspace(5) %p190 to ptr
  %p192 = addrspacecast ptr %p191 to ptr addrspace(5)
  %p193 = addrspacecast ptr addrspace(5) %p192 to ptr
  %p194 = addrspacecast ptr %p193 to ptr addrspace(5)
  %p195 = addrspacecast ptr addrspace(5) %p194 to ptr
  %p196 = addrspacecast ptr %p195 to ptr addrspace(5)
  %p197 = addrspacecast ptr addrspace(5) %p196 to ptr
  %p198 = addrspacecast ptr %p197 to ptr addrspace(5)
  %p199 = addrspacecast ptr addrspace(5) %p198 to ptr
  %p200 = addrspacecast ptr %p199 to ptr addrspace(5)
  %p201 = addrspacecast ptr addrspace(5) %p200 to ptr
  %p202 = addrspacecast ptr %p201 to ptr addrspace(5)
  %p203 = addrspacecast ptr addrspace(5) %p202 to ptr
  %p204 = addrspacecast ptr %p203 to ptr addrspace(5)
  %p205 = addrspacecast ptr addrspace(5) %p204 to ptr
  %p206 = addrspacecast ptr %p205 to ptr addrspace(5)
  %p207 = addrspacecast ptr addrspace(5) %p206 to ptr
  %p208 = addrspacecast ptr %p207 to ptr addrspace(5)
  %p209 = addrspacecast ptr addrspace(5) %p208 to ptr
  %p210 = addrspacecast ptr %p209 to ptr addrspace(5)
  %p211 = addrspacecast ptr addrspace(5) %p210 to ptr
  %p212 = addrspacecast ptr %p211 to ptr addrspace(5)
  %p213 = addrspacecast ptr addrspace(5) %p212 to ptr
  %p214 = addrspacecast ptr %p213 to ptr addrspace(5)
  %p215 = addrspacecast ptr addrspace(5) %p214 to ptr
  %p216 = addrspacecast ptr %p215 to ptr addrspace(5)
  %p217 = addrspacecast ptr addrspace(5) %p216 to ptr
  %p218 = addrspacecast ptr %p217 to ptr addrspace(5)
  %p219 = addrspacecast ptr addrspace(5) %p218 to ptr
  %p220 = addrspacecast ptr %p219 to ptr addrspace(5)
  %p221 = addrspacecast ptr addrspace(5) %p220 to ptr
  %p222 = addrspacecast ptr %p221 to ptr addrspace(5)
  %p223 = addrspacecast ptr addrspace(5) %p222 to ptr
  %p224 = addrspacecast ptr %p223 to ptr addrspace(5)
  %p225 = addrspacecast ptr addrspace(5) %p224 to ptr
  %p226 = addrspacecast ptr %p225 to ptr addrspace(5)
  %p227 = addrspacecast ptr addrspace(5) %p226 to ptr
  %p228 = addrspacecast ptr %p227 to ptr addrspace(5)
  %p229 = addrspacecast ptr addrspace(5) %p228 to ptr
  %p230 = addrspacecast ptr %p229 to ptr addrspace(5)
  %p231 = addrspacecast ptr addrspace(5) %p230 to ptr
  %p232 = addrspacecast ptr %p231 to ptr addrspace(5)
  %p233 = addrspacecast ptr addrspace(5) %p232 to ptr
  %p234 = addrspacecast ptr %p233 to ptr addrspace(5)
  %p235 = addrspacecast ptr addrspace(5) %p234 to ptr
  %p236 = addrspacecast ptr %p235 to ptr addrspace(5)
  %p237 = addrspacecast ptr addrspace(5) %p236 to ptr
  %p238 = addrspacecast ptr %p237 to ptr addrspace(5)
  %p239 = addrspacecast ptr addrspace(5) %p238 to ptr
  %p240 = addrspacecast ptr %p239 to ptr addrspace(5)
  %p241 = addrspacecast ptr addrspace(5) %p240 to ptr
  %p242 = addrspacecast ptr %p241 to ptr addrspace(5)
  %p243 = addrspacecast ptr addrspace(5) %p242 to ptr
  %p244 = addrspacecast ptr %p243 to ptr addrspace(5)
  %p245 = addrspacecast ptr addrspace(5) %p244 to ptr
  %p246 = addrspacecast ptr %p245 to ptr addrspace(5)
  %p247 = addrspacecast ptr addrspace(5) %p246 to ptr
  %p248 = addrspacecast ptr %p247 to ptr addrspace(5)
  %p249 = addrspacecast ptr addrspace(5) %p248 to ptr
  %p250 = addrspacecast ptr %p249 to ptr addrspace(5)
  %p251 = addrspacecast ptr addrspace(5) %p250 to ptr
  %p252 = addrspacecast ptr %p251 to ptr addrspace(5)
  %p253 = addrspacecast ptr addrspace(5) %p252 to ptr
  %p254 = addrspacecast ptr %p253 to ptr addrspace(5)
  %p255 = addrspacecast ptr addrspace(5) %p254 to ptr
  %p256 = addrspacecast ptr %p255 to ptr addrspace(5)
  %p257 = addrspacecast ptr addrspace(5) %p256 to ptr
  %p258 = addrspacecast ptr %p257 to ptr addrspace(5)
  %p259 = addrspacecast ptr addrspace(5) %p258 to ptr
  %p260 = addrspacecast ptr %p259 to ptr addrspace(5)
  %p261 = addrspacecast ptr addrspace(5) %p260 to ptr
  %p262 = addrspacecast ptr %p261 to ptr addrspace(5)
  %p263 = addrspacecast ptr addrspace(5) %p262 to ptr
  %p264 = addrspacecast ptr %p263 to ptr addrspace(5)
  %p265 = addrspacecast ptr addrspace(5) %p264 to ptr
  %p266 = addrspacecast ptr %p265 to ptr addrspace(5)
  %p267 = addrspacecast ptr addrspace(5) %p266 to ptr
  %p268 = addrspacecast ptr %p267 to ptr addrspace(5)
  %p269 = addrspacecast ptr addrspace(5) %p268 to ptr
  %p270 = addrspacecast ptr %p269 to ptr addrspace(5)
  %p271 = addrspacecast ptr addrspace(5) %p270 to ptr
  %p272 = addrspacecast ptr %p271 to ptr addrspace(5)
  %p273 = addrspacecast ptr addrspace(5) %p272 to ptr
  %p274 = addrspacecast ptr %p273 to ptr addrspace(5)
  %p275 = addrspacecast ptr addrspace(5) %p274 to ptr
  %p276 = addrspacecast ptr %p275 to ptr addrspace(5)
  %p277 = addrspacecast ptr addrspace(5) %p276 to ptr
  %p278 = addrspacecast ptr %p277 to ptr addrspace(5)
  %p279 = addrspacecast ptr addrspace(5) %p278 to ptr
  %p280 = addrspacecast ptr %p279 to ptr addrspace(5)
  %p281 = addrspacecast ptr addrspace(5) %p280 to ptr
  %p282 = addrspacecast ptr %p281 to ptr addrspace(5)
  %p283 = addrspacecast ptr addrspace(5) %p282 to ptr
  %p284 = addrspacecast ptr %p283 to ptr addrspace(5)
  %p285 = addrspacecast ptr addrspace(5) %p284 to ptr
  %p286 = addrspacecast ptr %p285 to ptr addrspace(5)
  %p287 = addrspacecast ptr addrspace(5) %p286 to ptr
  %p288 = addrspacecast ptr %p287 to ptr addrspace(5)
  %p289 = addrspacecast ptr addrspace(5) %p288 to ptr
  %p290 = addrspacecast ptr %p289 to ptr addrspace(5)
  %p291 = addrspacecast ptr addrspace(5) %p290 to ptr
  %p292 = addrspacecast ptr %p291 to ptr addrspace(5)
  %p293 = addrspacecast ptr addrspace(5) %p292 to ptr
  %p294 = addrspacecast ptr %p293 to ptr addrspace(5)
  %p295 = addrspacecast ptr addrspace(5) %p294 to ptr
  %p296 = addrspacecast ptr %p295 to ptr addrspace(5)
  %p297 = addrspacecast ptr addrspace(5) %p296 to ptr
  %p298 = addrspacecast ptr %p297 to ptr addrspace(5)
  %p299 = addrspacecast ptr addrspace(5) %p298 to ptr
  %p300 = addrspacecast ptr %p299 to ptr addrspace(5)
  %p301 = addrspacecast ptr addrspace(5) %p300 to ptr
  %p302 = addrspacecast ptr %p301 to ptr addrspace(5)
  %p303 = addrspacecast ptr addrspace(5) %p302 to ptr
  %p304 = addrspacecast ptr %p303 to ptr addrspace(5)
  %p305 = addrspacecast ptr addrspace(5) %p304 to ptr
  %p306 = addrspacecast ptr %p305 to ptr addrspace(5)
  %p307 = addrspacecast ptr addrspace(5) %p306 to ptr
  %p308 = addrspacecast ptr %p307 to ptr addrspace(5)
  %p309 = addrspacecast ptr addrspace(5) %p308 to ptr
  %p310 = addrspacecast ptr %p309 to ptr addrspace(5)
  %p311 = addrspacecast ptr addrspace(5) %p310 to ptr
  %p312 = addrspacecast ptr %p311 to ptr addrspace(5)
  %p313 = addrspacecast ptr addrspace(5) %p312 to ptr
  %p314 = addrspacecast ptr %p313 to ptr addrspace(5)
  %p315 = addrspacecast ptr addrspace(5) %p314 to ptr
  %p316 = addrspacecast ptr %p315 to ptr addrspace(5)
  %p317 = addrspacecast ptr addrspace(5) %p316 to ptr
  %p318 = addrspacecast ptr %p317 to ptr addrspace(5)
  %p319 = addrspacecast ptr addrspace(5) %p318 to ptr
  %p320 = addrspacecast ptr %p319 to ptr addrspace(5)
  %p321 = addrspacecast ptr addrspace(5) %p320 to ptr
  %p322 = addrspacecast ptr %p321 to ptr addrspace(5)
  %p323 = addrspacecast ptr addrspace(5) %p322 to ptr
  %p324 = addrspacecast ptr %p323 to ptr addrspace(5)
  %p325 = addrspacecast ptr addrspace(5) %p324 to ptr
  %p326 = addrspacecast ptr %p325 to ptr addrspace(5)
  %p327 = addrspacecast ptr addrspace(5) %p326 to ptr
  %p328 = addrspacecast ptr %p327 to ptr addrspace(5)
  %p329 = addrspacecast ptr addrspace(5) %p328 to ptr
  %p330 = addrspacecast ptr %p329 to ptr addrspace(5)
  %p331 = addrspacecast ptr addrspace(5) %p330 to ptr
  %p332 = addrspacecast ptr %p331 to ptr addrspace(5)
  %p333 = addrspacecast ptr addrspace(5) %p332 to ptr
  %p334 = addrspacecast ptr %p333 to ptr addrspace(5)
  %p335 = addrspacecast ptr addrspace(5) %p334 to ptr
  %p336 = addrspacecast ptr %p335 to ptr addrspace(5)
  %p337 = addrspacecast ptr addrspace(5) %p336 to ptr
  %p338 = addrspacecast ptr %p337 to ptr addrspace(5)
  %p339 = addrspacecast ptr addrspace(5) %p338 to ptr
  %p340 = addrspacecast ptr %p339 to ptr addrspace(5)
  %p341 = addrspacecast ptr addrspace(5) %p340 to ptr
  %p342 = addrspacecast ptr %p341 to ptr addrspace(5)
  %p343 = addrspacecast ptr addrspace(5) %p342 to ptr
  %p344 = addrspacecast ptr %p343 to ptr addrspace(5)
  %p345 = addrspacecast ptr addrspace(5) %p344 to ptr
  %p346 = addrspacecast ptr %p345 to ptr addrspace(5)
  %p347 = addrspacecast ptr addrspace(5) %p346 to ptr
  %p348 = addrspacecast ptr %p347 to ptr addrspace(5)
  %p349 = addrspacecast ptr addrspace(5) %p348 to ptr
  %p350 = addrspacecast ptr %p349 to ptr addrspace(5)
  %p351 = addrspacecast ptr addrspace(5) %p350 to ptr
  %p352 = addrspacecast ptr %p351 to ptr addrspace(5)
  %p353 = addrspacecast ptr addrspace(5) %p352 to ptr
  %p354 = addrspacecast ptr %p353 to ptr addrspace(5)
  %p355 = addrspacecast ptr addrspace(5) %p354 to ptr
  %p356 = addrspacecast ptr %p355 to ptr addrspace(5)
  %p357 = addrspacecast ptr addrspace(5) %p356 to ptr
  %p358 = addrspacecast ptr %p357 to ptr addrspace(5)
  %p359 = addrspacecast ptr addrspace(5) %p358 to ptr
  %p360 = addrspacecast ptr %p359 to ptr addrspace(5)
  %p361 = addrspacecast ptr addrspace(5) %p360 to ptr
  %p362 = addrspacecast ptr %p361 to ptr addrspace(5)
  %p363 = addrspacecast ptr addrspace(5) %p362 to ptr
  %p364 = addrspacecast ptr %p363 to ptr addrspace(5)
  %p365 = addrspacecast ptr addrspace(5) %p364 to ptr
  %p366 = addrspacecast ptr %p365 to ptr addrspace(5)
  %p367 = addrspacecast ptr addrspace(5) %p366 to ptr
  %p368 = addrspacecast ptr %p367 to ptr addrspace(5)
  %p369 = addrspacecast ptr addrspace(5) %p368 to ptr
  %p370 = addrspacecast ptr %p369 to ptr addrspace(5)
  %p371 = addrspacecast ptr addrspace(5) %p370 to ptr
  %p372 = addrspacecast ptr %p371 to ptr addrspace(5)
  %p373 = addrspacecast ptr addrspace(5) %p372 to ptr
  %p374 = addrspacecast ptr %p373 to ptr addrspace(5)
  %p375 = addrspacecast ptr addrspace(5) %p374 to ptr
  %p376 = addrspacecast ptr %p375 to ptr addrspace(5)
  %p377 = addrspacecast ptr addrspace(5) %p376 to ptr
  %p378 = addrspacecast ptr %p377 to ptr addrspace(5)
  %p379 = addrspacecast ptr addrspace(5) %p378 to ptr
  %p380 = addrspacecast ptr %p379 to ptr addrspace(5)
  %p381 = addrspacecast ptr addrspace(5) %p380 to ptr
  %p382 = addrspacecast ptr %p381 to ptr addrspace(5)
  %p383 = addrspacecast ptr addrspace(5) %p382 to ptr
  %p384 = addrspacecast ptr %p383 to ptr addrspace(5)
  %p385 = addrspacecast ptr addrspace(5) %p384 to ptr
  %p386 = addrspacecast ptr %p385 to ptr addrspace(5)
  %p387 = addrspacecast ptr addrspace(5) %p386 to ptr
  %p388 = addrspacecast ptr %p387 to ptr addrspace(5)
  %p389 = addrspacecast ptr addrspace(5) %p388 to ptr
  %p390 = addrspacecast ptr %p389 to ptr addrspace(5)
  %p391 = addrspacecast ptr addrspace(5) %p390 to ptr
  %p392 = addrspacecast ptr %p391 to ptr addrspace(5)
  %p393 = addrspacecast ptr addrspace(5) %p392 to ptr
  %p394 = addrspacecast ptr %p393 to ptr addrspace(5)
  %p395 = addrspacecast ptr addrspace(5) %p394 to ptr
  %p396 = addrspacecast ptr %p395 to ptr addrspace(5)
  %p397 = addrspacecast ptr addrspace(5) %p396 to ptr
  %p398 = addrspacecast ptr %p397 to ptr addrspace(5)
  %p399 = addrspacecast ptr addrspace(5) %p398 to ptr
  %p400 = addrspacecast ptr %p399 to ptr addrspace(5)
  %p401 = addrspacecast ptr addrspace(5) %p400 to ptr
  %p402 = addrspacecast ptr %p401 to ptr addrspace(5)
  %p403 = addrspacecast ptr addrspace(5) %p402 to ptr
  %p404 = addrspacecast ptr %p403 to ptr addrspace(5)
  %p405 = addrspacecast ptr addrspace(5) %p404 to ptr
  %p406 = addrspacecast ptr %p405 to ptr addrspace(5)
  %p407 = addrspacecast ptr addrspace(5) %p406 to ptr
  %p408 = addrspacecast ptr %p407 to ptr addrspace(5)
  %p409 = addrspacecast ptr addrspace(5) %p408 to ptr
  %p410 = addrspacecast ptr %p409 to ptr addrspace(5)
  %p411 = addrspacecast ptr addrspace(5) %p410 to ptr
  %p412 = addrspacecast ptr %p411 to ptr addrspace(5)
  %p413 = addrspacecast ptr addrspace(5) %p412 to ptr
  %p414 = addrspacecast ptr %p413 to ptr addrspace(5)
  %p415 = addrspacecast ptr addrspace(5) %p414 to ptr
  %p416 = addrspacecast ptr %p415 to ptr addrspace(5)
  %p417 = addrspacecast ptr addrspace(5) %p416 to ptr
  %p418 = addrspacecast ptr %p417 to ptr addrspace(5)
  %p419 = addrspacecast ptr addrspace(5) %p418 to ptr
  %p420 = addrspacecast ptr %p419 to ptr addrspace(5)
  %p421 = addrspacecast ptr addrspace(5) %p420 to ptr
  %p422 = addrspacecast ptr %p421 to ptr addrspace(5)
  %p423 = addrspacecast ptr addrspace(5) %p422 to ptr
  %p424 = addrspacecast ptr %p423 to ptr addrspace(5)
  %p425 = addrspacecast ptr addrspace(5) %p424 to ptr
  %p426 = addrspacecast ptr %p425 to ptr addrspace(5)
  %p427 = addrspacecast ptr addrspace(5) %p426 to ptr
  %p428 = addrspacecast ptr %p427 to ptr addrspace(5)
  %p429 = addrspacecast ptr addrspace(5) %p428 to ptr
  %p430 = addrspacecast ptr %p429 to ptr addrspace(5)
  %p431 = addrspacecast ptr addrspace(5) %p430 to ptr
  %p432 = addrspacecast ptr %p431 to ptr addrspace(5)
  %p433 = addrspacecast ptr addrspace(5) %p432 to ptr
  %p434 = addrspacecast ptr %p433 to ptr addrspace(5)
  %p435 = addrspacecast ptr addrspace(5) %p434 to ptr
  %p436 = addrspacecast ptr %p435 to ptr addrspace(5)
  %p437 = addrspacecast ptr addrspace(5) %p436 to ptr
  %p438 = addrspacecast ptr %p437 to ptr addrspace(5)
  %p439 = addrspacecast ptr addrspace(5) %p438 to ptr
  %p440 = addrspacecast ptr %p439 to ptr addrspace(5)
  %p441 = addrspacecast ptr addrspace(5) %p440 to ptr
  %p442 = addrspacecast ptr %p441 to ptr addrspace(5)
  %p443 = addrspacecast ptr addrspace(5) %p442 to ptr
  %p444 = addrspacecast ptr %p443 to ptr addrspace(5)
  %p445 = addrspacecast ptr addrspace(5) %p444 to ptr
  %p446 = addrspacecast ptr %p445 to ptr addrspace(5)
  %p447 = addrspacecast ptr addrspace(5) %p446 to ptr
  %p448 = addrspacecast ptr %p447 to ptr addrspace(5)
  %p449 = addrspacecast ptr addrspace(5) %p448 to ptr
  %p450 = addrspacecast ptr %p449 to ptr addrspace(5)
  %p451 = addrspacecast ptr addrspace(5) %p450 to ptr
  %p452 = addrspacecast ptr %p451 to ptr addrspace(5)
  %p453 = addrspacecast ptr addrspace(5) %p452 to ptr
  %p454 = addrspacecast ptr %p453 to ptr addrspace(5)
  %p455 = addrspacecast ptr addrspace(5) %p454 to ptr
  %p456 = addrspacecast ptr %p455 to ptr addrspace(5)
  %p457 = addrspacecast ptr addrspace(5) %p456 to ptr
  %p458 = addrspacecast ptr %p457 to ptr addrspace(5)
  %p459 = addrspacecast ptr addrspace(5) %p458 to ptr
  %p460 = addrspacecast ptr %p459 to ptr addrspace(5)
  %p461 = addrspacecast ptr addrspace(5) %p460 to ptr
  %p462 = addrspacecast ptr %p461 to ptr addrspace(5)
  %p463 = addrspacecast ptr addrspace(5) %p462 to ptr
  %p464 = addrspacecast ptr %p463 to ptr addrspace(5)
  %p465 = addrspacecast ptr addrspace(5) %p464 to ptr
  %p466 = addrspacecast ptr %p465 to ptr addrspace(5)
  %p467 = addrspacecast ptr addrspace(5) %p466 to ptr
  %p468 = addrspacecast ptr %p467 to ptr addrspace(5)
  %p469 = addrspacecast ptr addrspace(5) %p468 to ptr
  %p470 = addrspacecast ptr %p469 to ptr addrspace(5)
  %p471 = addrspacecast ptr addrspace(5) %p470 to ptr
  %p472 = addrspacecast ptr %p471 to ptr addrspace(5)
  %p473 = addrspacecast ptr addrspace(5) %p472 to ptr
  %p474 = addrspacecast ptr %p473 to ptr addrspace(5)
  %p475 = addrspacecast ptr addrspace(5) %p474 to ptr
  %p476 = addrspacecast ptr %p475 to ptr addrspace(5)
  %p477 = addrspacecast ptr addrspace(5) %p476 to ptr
  %p478 = addrspacecast ptr %p477 to ptr addrspace(5)
  %p479 = addrspacecast ptr addrspace(5) %p478 to ptr
  %p480 = addrspacecast ptr %p479 to ptr addrspace(5)
  %p481 = addrspacecast ptr addrspace(5) %p480 to ptr
  %p482 = addrspacecast ptr %p481 to ptr addrspace(5)
  %p483 = addrspacecast ptr addrspace(5) %p482 to ptr
  %p484 = addrspacecast ptr %p483 to ptr addrspace(5)
  %p485 = addrspacecast ptr addrspace(5) %p484 to ptr
  %p486 = addrspacecast ptr %p485 to ptr addrspace(5)
  %p487 = addrspacecast ptr addrspace(5) %p486 to ptr
  %p488 = addrspacecast ptr %p487 to ptr addrspace(5)
  %p489 = addrspacecast ptr addrspace(5) %p488 to ptr
  %p490 = addrspacecast ptr %p489 to ptr addrspace(5)
  %p491 = addrspacecast ptr addrspace(5) %p490 to ptr
  %p492 = addrspacecast ptr %p491 to ptr addrspace(5)
  %p493 = addrspacecast ptr addrspace(5) %p492 to ptr
  %p494 = addrspacecast ptr %p493 to ptr addrspace(5)
  %p495 = addrspacecast ptr addrspace(5) %p494 to ptr
  %p496 = addrspacecast ptr %p495 to ptr addrspace(5)
  %p497 = addrspacecast ptr addrspace(5) %p496 to ptr
  %p498 = addrspacecast ptr %p497 to ptr addrspace(5)
  %p499 = addrspacecast ptr addrspace(5) %p498 to ptr
  %p500 = addrspacecast ptr %p499 to ptr addrspace(5)
  %p501 = addrspacecast ptr addrspace(5) %p500 to ptr
  %p502 = addrspacecast ptr %p501 to ptr addrspace(5)
  %p503 = addrspacecast ptr addrspace(5) %p502 to ptr
  %p504 = addrspacecast ptr %p503 to ptr addrspace(5)
  %p505 = addrspacecast ptr addrspace(5) %p504 to ptr
  %p506 = addrspacecast ptr %p505 to ptr addrspace(5)
  %p507 = addrspacecast ptr addrspace(5) %p506 to ptr
  %p508 = addrspacecast ptr %p507 to ptr addrspace(5)
  %p509 = addrspacecast ptr addrspace(5) %p508 to ptr
  %p510 = addrspacecast ptr %p509 to ptr addrspace(5)
  %p511 = addrspacecast ptr addrspace(5) %p510 to ptr
  %p512 = addrspacecast ptr %p511 to ptr addrspace(5)
  %p513 = addrspacecast ptr addrspace(5) %p512 to ptr
  %p514 = addrspacecast ptr %p513 to ptr addrspace(5)
  %p515 = addrspacecast ptr addrspace(5) %p514 to ptr
  %p516 = addrspacecast ptr %p515 to ptr addrspace(5)
  %p517 = addrspacecast ptr addrspace(5) %p516 to ptr
  %p518 = addrspacecast ptr %p517 to ptr addrspace(5)
  %p519 = addrspacecast ptr addrspace(5) %p518 to ptr
  %p520 = addrspacecast ptr %p519 to ptr addrspace(5)
  %p521 = addrspacecast ptr addrspace(5) %p520 to ptr
  %p522 = addrspacecast ptr %p521 to ptr addrspace(5)
  %p523 = addrspacecast ptr addrspace(5) %p522 to ptr
  %p524 = addrspacecast ptr %p523 to ptr addrspace(5)
  %p525 = addrspacecast ptr addrspace(5) %p524 to ptr
  %p526 = addrspacecast ptr %p525 to ptr addrspace(5)
  %p527 = addrspacecast ptr addrspace(5) %p526 to ptr
  %p528 = addrspacecast ptr %p527 to ptr addrspace(5)
  %p529 = addrspacecast ptr addrspace(5) %p528 to ptr
  %p530 = addrspacecast ptr %p529 to ptr addrspace(5)
  %p531 = addrspacecast ptr addrspace(5) %p530 to ptr
  %p532 = addrspacecast ptr %p531 to ptr addrspace(5)
  %p533 = addrspacecast ptr addrspace(5) %p532 to ptr
  %p534 = addrspacecast ptr %p533 to ptr addrspace(5)
  %p535 = addrspacecast ptr addrspace(5) %p534 to ptr
  %p536 = addrspacecast ptr %p535 to ptr addrspace(5)
  %p537 = addrspacecast ptr addrspace(5) %p536 to ptr
  %p538 = addrspacecast ptr %p537 to ptr addrspace(5)
  %p539 = addrspacecast ptr addrspace(5) %p538 to ptr
  %p540 = addrspacecast ptr %p539 to ptr addrspace(5)
  %p541 = addrspacecast ptr addrspace(5) %p540 to ptr
  %p542 = addrspacecast ptr %p541 to ptr addrspace(5)
  %p543 = addrspacecast ptr addrspace(5) %p542 to ptr
  %p544 = addrspacecast ptr %p543 to ptr addrspace(5)
  %p545 = addrspacecast ptr addrspace(5) %p544 to ptr
  %p546 = addrspacecast ptr %p545 to ptr addrspace(5)
  %p547 = addrspacecast ptr addrspace(5) %p546 to ptr
  %p548 = addrspacecast ptr %p547 to ptr addrspace(5)
  %p549 = addrspacecast ptr addrspace(5) %p548 to ptr
  %p550 = addrspacecast ptr %p549 to ptr addrspace(5)
  %p551 = addrspacecast ptr addrspace(5) %p550 to ptr
  %p552 = addrspacecast ptr %p551 to ptr addrspace(5)
  %p553 = addrspacecast ptr addrspace(5) %p552 to ptr
  %p554 = addrspacecast ptr %p553 to ptr addrspace(5)
  %p555 = addrspacecast ptr addrspace(5) %p554 to ptr
  %p556 = addrspacecast ptr %p555 to ptr addrspace(5)
  %p557 = addrspacecast ptr addrspace(5) %p556 to ptr
  %p558 = addrspacecast ptr %p557 to ptr addrspace(5)
  %p559 = addrspacecast ptr addrspace(5) %p558 to ptr
  %p560 = addrspacecast ptr %p559 to ptr addrspace(5)
  %p561 = addrspacecast ptr addrspace(5) %p560 to ptr
  %p562 = addrspacecast ptr %p561 to ptr addrspace(5)
  %p563 = addrspacecast ptr addrspace(5) %p562 to ptr
  %p564 = addrspacecast ptr %p563 to ptr addrspace(5)
  %p565 = addrspacecast ptr addrspace(5) %p564 to ptr
  %p566 = addrspacecast ptr %p565 to ptr addrspace(5)
  %p567 = addrspacecast ptr addrspace(5) %p566 to ptr
  %p568 = addrspacecast ptr %p567 to ptr addrspace(5)
  %p569 = addrspacecast ptr addrspace(5) %p568 to ptr
  %p570 = addrspacecast ptr %p569 to ptr addrspace(5)
  %p571 = addrspacecast ptr addrspace(5) %p570 to ptr
  %p572 = addrspacecast ptr %p571 to ptr addrspace(5)
  %p573 = addrspacecast ptr addrspace(5) %p572 to ptr
  %p574 = addrspacecast ptr %p573 to ptr addrspace(5)
  %p575 = addrspacecast ptr addrspace(5) %p574 to ptr
  %p576 = addrspacecast ptr %p575 to ptr addrspace(5)
  %p577 = addrspacecast ptr addrspace(5) %p576 to ptr
  %p578 = addrspacecast ptr %p577 to ptr addrspace(5)
  %p579 = addrspacecast ptr addrspace(5) %p578 to ptr
  %p580 = addrspacecast ptr %p579 to ptr addrspace(5)
  %p581 = addrspacecast ptr addrspace(5) %p580 to ptr
  %p582 = addrspacecast ptr %p581 to ptr addrspace(5)
  %p583 = addrspacecast ptr addrspace(5) %p582 to ptr
  %p584 = addrspacecast ptr %p583 to ptr addrspace(5)
  %p585 = addrspacecast ptr addrspace(5) %p584 to ptr
  %p586 = addrspacecast ptr %p585 to ptr addrspace(5)
  %p587 = addrspacecast ptr addrspace(5) %p586 to ptr
  %p588 = addrspacecast ptr %p587 to ptr addrspace(5)
  %p589 = addrspacecast ptr addrspace(5) %p588 to ptr
  %p590 = addrspacecast ptr %p589 to ptr addrspace(5)
  %p591 = addrspacecast ptr addrspace(5) %p590 to ptr
  %p592 = addrspacecast ptr %p591 to ptr addrspace(5)
  %p593 = addrspacecast ptr addrspace(5) %p592 to ptr
  %p594 = addrspacecast ptr %p593 to ptr addrspace(5)
  %p595 = addrspacecast ptr addrspace(5) %p594 to ptr
  %p596 = addrspacecast ptr %p595 to ptr addrspace(5)
  %p597 = addrspacecast ptr addrspace(5) %p596 to ptr
  %p598 = addrspacecast ptr %p597 to ptr addrspace(5)
  %p599 = addrspacecast ptr addrspace(5) %p598 to ptr
  %p600 = addrspacecast ptr %p599 to ptr addrspace(5)
  %p601 = addrspacecast ptr addrspace(5) %p600 to ptr
  %p602 = addrspacecast ptr %p601 to ptr addrspace(5)
  %p603 = addrspacecast ptr addrspace(5) %p602 to ptr
  %p604 = addrspacecast ptr %p603 to ptr addrspace(5)
  %p605 = addrspacecast ptr addrspace(5) %p604 to ptr
  %p606 = addrspacecast ptr %p605 to ptr addrspace(5)
  %p607 = addrspacecast ptr addrspace(5) %p606 to ptr
  %p608 = addrspacecast ptr %p607 to ptr addrspace(5)
  %p609 = addrspacecast ptr addrspace(5) %p608 to ptr
  %p610 = addrspacecast ptr %p609 to ptr addrspace(5)
  %p611 = addrspacecast ptr addrspace(5) %p610 to ptr
  %p612 = addrspacecast ptr %p611 to ptr addrspace(5)
  %p613 = addrspacecast ptr addrspace(5) %p612 to ptr
  %p614 = addrspacecast ptr %p613 to ptr addrspace(5)
  %p615 = addrspacecast ptr addrspace(5) %p614 to ptr
  %p616 = addrspacecast ptr %p615 to ptr addrspace(5)
  %p617 = addrspacecast ptr addrspace(5) %p616 to ptr
  %p618 = addrspacecast ptr %p617 to ptr addrspace(5)
  %p619 = addrspacecast ptr addrspace(5) %p618 to ptr
  %p620 = addrspacecast ptr %p619 to ptr addrspace(5)
  %p621 = addrspacecast ptr addrspace(5) %p620 to ptr
  %p622 = addrspacecast ptr %p621 to ptr addrspace(5)
  %p623 = addrspacecast ptr addrspace(5) %p622 to ptr
  %p624 = addrspacecast ptr %p623 to ptr addrspace(5)
  %p625 = addrspacecast ptr addrspace(5) %p624 to ptr
  %p626 = addrspacecast ptr %p625 to ptr addrspace(5)
  %p627 = addrspacecast ptr addrspace(5) %p626 to ptr
  %p628 = addrspacecast ptr %p627 to ptr addrspace(5)
  %p629 = addrspacecast ptr addrspace(5) %p628 to ptr
  %p630 = addrspacecast ptr %p629 to ptr addrspace(5)
  %p631 = addrspacecast ptr addrspace(5) %p630 to ptr
  %p632 = addrspacecast ptr %p631 to ptr addrspace(5)
  %p633 = addrspacecast ptr addrspace(5) %p632 to ptr
  %p634 = addrspacecast ptr %p633 to ptr addrspace(5)
  %p635 = addrspacecast ptr addrspace(5) %p634 to ptr
  %p636 = addrspacecast ptr %p635 to ptr addrspace(5)
  %p637 = addrspacecast ptr addrspace(5) %p636 to ptr
  %p638 = addrspacecast ptr %p637 to ptr addrspace(5)
  %p639 = addrspacecast ptr addrspace(5) %p638 to ptr
  %p640 = addrspacecast ptr %p639 to ptr addrspace(5)
  %p641 = addrspacecast ptr addrspace(5) %p640 to ptr
  %p642 = addrspacecast ptr %p641 to ptr addrspace(5)
  %p643 = addrspacecast ptr addrspace(5) %p642 to ptr
  %p644 = addrspacecast ptr %p643 to ptr addrspace(5)
  %p645 = addrspacecast ptr addrspace(5) %p644 to ptr
  %p646 = addrspacecast ptr %p645 to ptr addrspace(5)
  %p647 = addrspacecast ptr addrspace(5) %p646 to ptr
  %p648 = addrspacecast ptr %p647 to ptr addrspace(5)
  %p649 = addrspacecast ptr addrspace(5) %p648 to ptr
  %p650 = addrspacecast ptr %p649 to ptr addrspace(5)
  %p651 = addrspacecast ptr addrspace(5) %p650 to ptr
  %p652 = addrspacecast ptr %p651 to ptr addrspace(5)
  %p653 = addrspacecast ptr addrspace(5) %p652 to ptr
  %p654 = addrspacecast ptr %p653 to ptr addrspace(5)
  %p655 = addrspacecast ptr addrspace(5) %p654 to ptr
  %p656 = addrspacecast ptr %p655 to ptr addrspace(5)
  %p657 = addrspacecast ptr addrspace(5) %p656 to ptr
  %p658 = addrspacecast ptr %p657 to ptr addrspace(5)
  %p659 = addrspacecast ptr addrspace(5) %p658 to ptr
  %p660 = addrspacecast ptr %p659 to ptr addrspace(5)
  %p661 = addrspacecast ptr addrspace(5) %p660 to ptr
  %p662 = addrspacecast ptr %p661 to ptr addrspace(5)
  %p663 = addrspacecast ptr addrspace(5) %p662 to ptr
  %p664 = addrspacecast ptr %p663 to ptr addrspace(5)
  %p665 = addrspacecast ptr addrspace(5) %p664 to ptr
  %p666 = addrspacecast ptr %p665 to ptr addrspace(5)
  %p667 = addrspacecast ptr addrspace(5) %p666 to ptr
  %p668 = addrspacecast ptr %p667 to ptr addrspace(5)
  %p669 = addrspacecast ptr addrspace(5) %p668 to ptr
  %p670 = addrspacecast ptr %p669 to ptr addrspace(5)
  %p671 = addrspacecast ptr addrspace(5) %p670 to ptr
  %p672 = addrspacecast ptr %p671 to ptr addrspace(5)
  %p673 = addrspacecast ptr addrspace(5) %p672 to ptr
  %p674 = addrspacecast ptr %p673 to ptr addrspace(5)
  %p675 = addrspacecast ptr addrspace(5) %p674 to ptr
  %p676 = addrspacecast ptr %p675 to ptr addrspace(5)
  %p677 = addrspacecast ptr addrspace(5) %p676 to ptr
  %p678 = addrspacecast ptr %p677 to ptr addrspace(5)
  %p679 = addrspacecast ptr addrspace(5) %p678 to ptr
  %p680 = addrspacecast ptr %p679 to ptr addrspace(5)
  %p681 = addrspacecast ptr addrspace(5) %p680 to ptr
  %p682 = addrspacecast ptr %p681 to ptr addrspace(5)
  %p683 = addrspacecast ptr addrspace(5) %p682 to ptr
  %p684 = addrspacecast ptr %p683 to ptr addrspace(5)
  %p685 = addrspacecast ptr addrspace(5) %p684 to ptr
  %p686 = addrspacecast ptr %p685 to ptr addrspace(5)
  %p687 = addrspacecast ptr addrspace(5) %p686 to ptr
  %p688 = addrspacecast ptr %p687 to ptr addrspace(5)
  %p689 = addrspacecast ptr addrspace(5) %p688 to ptr
  %p690 = addrspacecast ptr %p689 to ptr addrspace(5)
  %p691 = addrspacecast ptr addrspace(5) %p690 to ptr
  %p692 = addrspacecast ptr %p691 to ptr addrspace(5)
  %p693 = addrspacecast ptr addrspace(5) %p692 to ptr
  %p694 = addrspacecast ptr %p693 to ptr addrspace(5)
  %p695 = addrspacecast ptr addrspace(5) %p694 to ptr
  %p696 = addrspacecast ptr %p695 to ptr addrspace(5)
  %p697 = addrspacecast ptr addrspace(5) %p696 to ptr
  %p698 = addrspacecast ptr %p697 to ptr addrspace(5)
  %p699 = addrspacecast ptr addrspace(5) %p698 to ptr
  %p700 = addrspacecast ptr %p699 to ptr addrspace(5)
  %p701 = addrspacecast ptr addrspace(5) %p700 to ptr
  %p702 = addrspacecast ptr %p701 to ptr addrspace(5)
  %p703 = addrspacecast ptr addrspace(5) %p702 to ptr
  %p704 = addrspacecast ptr %p703 to ptr addrspace(5)
  %p705 = addrspacecast ptr addrspace(5) %p704 to ptr
  %p706 = addrspacecast ptr %p705 to ptr addrspace(5)
  %p707 = addrspacecast ptr addrspace(5) %p706 to ptr
  %p708 = addrspacecast ptr %p707 to ptr addrspace(5)
  %p709 = addrspacecast ptr addrspace(5) %p708 to ptr
  %p710 = addrspacecast ptr %p709 to ptr addrspace(5)
  %p711 = addrspacecast ptr addrspace(5) %p710 to ptr
  %p712 = addrspacecast ptr %p711 to ptr addrspace(5)
  %p713 = addrspacecast ptr addrspace(5) %p712 to ptr
  %p714 = addrspacecast ptr %p713 to ptr addrspace(5)
  %p715 = addrspacecast ptr addrspace(5) %p714 to ptr
  %p716 = addrspacecast ptr %p715 to ptr addrspace(5)
  %p717 = addrspacecast ptr addrspace(5) %p716 to ptr
  %p718 = addrspacecast ptr %p717 to ptr addrspace(5)
  %p719 = addrspacecast ptr addrspace(5) %p718 to ptr
  %p720 = addrspacecast ptr %p719 to ptr addrspace(5)
  %p721 = addrspacecast ptr addrspace(5) %p720 to ptr
  %p722 = addrspacecast ptr %p721 to ptr addrspace(5)
  %p723 = addrspacecast ptr addrspace(5) %p722 to ptr
  %p724 = addrspacecast ptr %p723 to ptr addrspace(5)
  %p725 = addrspacecast ptr addrspace(5) %p724 to ptr
  %p726 = addrspacecast ptr %p725 to ptr addrspace(5)
  %p727 = addrspacecast ptr addrspace(5) %p726 to ptr
  %p728 = addrspacecast ptr %p727 to ptr addrspace(5)
  %p729 = addrspacecast ptr addrspace(5) %p728 to ptr
  %p730 = addrspacecast ptr %p729 to ptr addrspace(5)
  %p731 = addrspacecast ptr addrspace(5) %p730 to ptr
  %p732 = addrspacecast ptr %p731 to ptr addrspace(5)
  %p733 = addrspacecast ptr addrspace(5) %p732 to ptr
  %p734 = addrspacecast ptr %p733 to ptr addrspace(5)
  %p735 = addrspacecast ptr addrspace(5) %p734 to ptr
  %p736 = addrspacecast ptr %p735 to ptr addrspace(5)
  %p737 = addrspacecast ptr addrspace(5) %p736 to ptr
  %p738 = addrspacecast ptr %p737 to ptr addrspace(5)
  %p739 = addrspacecast ptr addrspace(5) %p738 to ptr
  %p740 = addrspacecast ptr %p739 to ptr addrspace(5)
  %p741 = addrspacecast ptr addrspace(5) %p740 to ptr
  %p742 = addrspacecast ptr %p741 to ptr addrspace(5)
  %p743 = addrspacecast ptr addrspace(5) %p742 to ptr
  %p744 = addrspacecast ptr %p743 to ptr addrspace(5)
  %p745 = addrspacecast ptr addrspace(5) %p744 to ptr
  %p746 = addrspacecast ptr %p745 to ptr addrspace(5)
  %p747 = addrspacecast ptr addrspace(5) %p746 to ptr
  %p748 = addrspacecast ptr %p747 to ptr addrspace(5)
  %p749 = addrspacecast ptr addrspace(5) %p748 to ptr
  %p750 = addrspacecast ptr %p749 to ptr addrspace(5)
  %p751 = addrspacecast ptr addrspace(5) %p750 to ptr
  %p752 = addrspacecast ptr %p751 to ptr addrspace(5)
  %p753 = addrspacecast ptr addrspace(5) %p752 to ptr
  %p754 = addrspacecast ptr %p753 to ptr addrspace(5)
  %p755 = addrspacecast ptr addrspace(5) %p754 to ptr
  %p756 = addrspacecast ptr %p755 to ptr addrspace(5)
  %p757 = addrspacecast ptr addrspace(5) %p756 to ptr
  %p758 = addrspacecast ptr %p757 to ptr addrspace(5)
  %p759 = addrspacecast ptr addrspace(5) %p758 to ptr
  %p760 = addrspacecast ptr %p759 to ptr addrspace(5)
  %p761 = addrspacecast ptr addrspace(5) %p760 to ptr
  %p762 = addrspacecast ptr %p761 to ptr addrspace(5)
  %p763 = addrspacecast ptr addrspace(5) %p762 to ptr
  %p764 = addrspacecast ptr %p763 to ptr addrspace(5)
  %p765 = addrspacecast ptr addrspace(5) %p764 to ptr
  %p766 = addrspacecast ptr %p765 to ptr addrspace(5)
  %p767 = addrspacecast ptr addrspace(5) %p766 to ptr
  %p768 = addrspacecast ptr %p767 to ptr addrspace(5)
  %p769 = addrspacecast ptr addrspace(5) %p768 to ptr
  %p770 = addrspacecast ptr %p769 to ptr addrspace(5)
  %p771 = addrspacecast ptr addrspace(5) %p770 to ptr
  %p772 = addrspacecast ptr %p771 to ptr addrspace(5)
  %p773 = addrspacecast ptr addrspace(5) %p772 to ptr
  %p774 = addrspacecast ptr %p773 to ptr addrspace(5)
  %p775 = addrspacecast ptr addrspace(5) %p774 to ptr
  %p776 = addrspacecast ptr %p775 to ptr addrspace(5)
  %p777 = addrspacecast ptr addrspace(5) %p776 to ptr
  %p778 = addrspacecast ptr %p777 to ptr addrspace(5)
  %p779 = addrspacecast ptr addrspace(5) %p778 to ptr
  %p780 = addrspacecast ptr %p779 to ptr addrspace(5)
  %p781 = addrspacecast ptr addrspace(5) %p780 to ptr
  %p782 = addrspacecast ptr %p781 to ptr addrspace(5)
  %p783 = addrspacecast ptr addrspace(5) %p782 to ptr
  %p784 = addrspacecast ptr %p783 to ptr addrspace(5)
  %p785 = addrspacecast ptr addrspace(5) %p784 to ptr
  %p786 = addrspacecast ptr %p785 to ptr addrspace(5)
  %p787 = addrspacecast ptr addrspace(5) %p786 to ptr
  %p788 = addrspacecast ptr %p787 to ptr addrspace(5)
  %p789 = addrspacecast ptr addrspace(5) %p788 to ptr
  %p790 = addrspacecast ptr %p789 to ptr addrspace(5)
  %p791 = addrspacecast ptr addrspace(5) %p790 to ptr
  %p792 = addrspacecast ptr %p791 to ptr addrspace(5)
  %p793 = addrspacecast ptr addrspace(5) %p792 to ptr
  %p794 = addrspacecast ptr %p793 to ptr addrspace(5)
  %p795 = addrspacecast ptr addrspace(5) %p794 to ptr
  %p796 = addrspacecast ptr %p795 to ptr addrspace(5)
  %p797 = addrspacecast ptr addrspace(5) %p796 to ptr
  %p798 = addrspacecast ptr %p797 to ptr addrspace(5)
  %p799 = addrspacecast ptr addrspace(5) %p798 to ptr
  %p800 = addrspacecast ptr %p799 to ptr addrspace(5)
  %p801 = addrspacecast ptr addrspace(5) %p800 to ptr
  %p802 = addrspacecast ptr %p801 to ptr addrspace(5)
  %p803 = addrspacecast ptr addrspace(5) %p802 to ptr
  %p804 = addrspacecast ptr %p803 to ptr addrspace(5)
  %p805 = addrspacecast ptr addrspace(5) %p804 to ptr
  %p806 = addrspacecast ptr %p805 to ptr addrspace(5)
  %p807 = addrspacecast ptr addrspace(5) %p806 to ptr
  %p808 = addrspacecast ptr %p807 to ptr addrspace(5)
  %p809 = addrspacecast ptr addrspace(5) %p808 to ptr
  %p810 = addrspacecast ptr %p809 to ptr addrspace(5)
  %p811 = addrspacecast ptr addrspace(5) %p810 to ptr
  %p812 = addrspacecast ptr %p811 to ptr addrspace(5)
  %p813 = addrspacecast ptr addrspace(5) %p812 to ptr
  %p814 = addrspacecast ptr %p813 to ptr addrspace(5)
  %p815 = addrspacecast ptr addrspace(5) %p814 to ptr
  %p816 = addrspacecast ptr %p815 to ptr addrspace(5)
  %p817 = addrspacecast ptr addrspace(5) %p816 to ptr
  %p818 = addrspacecast ptr %p817 to ptr addrspace(5)
  %p819 = addrspacecast ptr addrspace(5) %p818 to ptr
  %p820 = addrspacecast ptr %p819 to ptr addrspace(5)
  %p821 = addrspacecast ptr addrspace(5) %p820 to ptr
  %p822 = addrspacecast ptr %p821 to ptr addrspace(5)
  %p823 = addrspacecast ptr addrspace(5) %p822 to ptr
  %p824 = addrspacecast ptr %p823 to ptr addrspace(5)
  %p825 = addrspacecast ptr addrspace(5) %p824 to ptr
  %p826 = addrspacecast ptr %p825 to ptr addrspace(5)
  %p827 = addrspacecast ptr addrspace(5) %p826 to ptr
  %p828 = addrspacecast ptr %p827 to ptr addrspace(5)
  %p829 = addrspacecast ptr addrspace(5) %p828 to ptr
  %p830 = addrspacecast ptr %p829 to ptr addrspace(5)
  %p831 = addrspacecast ptr addrspace(5) %p830 to ptr
  %p832 = addrspacecast ptr %p831 to ptr addrspace(5)
  %p833 = addrspacecast ptr addrspace(5) %p832 to ptr
  %p834 = addrspacecast ptr %p833 to ptr addrspace(5)
  %p835 = addrspacecast ptr addrspace(5) %p834 to ptr
  %p836 = addrspacecast ptr %p835 to ptr addrspace(5)
  %p837 = addrspacecast ptr addrspace(5) %p836 to ptr
  %p838 = addrspacecast ptr %p837 to ptr addrspace(5)
  %p839 = addrspacecast ptr addrspace(5) %p838 to ptr
  %p840 = addrspacecast ptr %p839 to ptr addrspace(5)
  %p841 = addrspacecast ptr addrspace(5) %p840 to ptr
  %p842 = addrspacecast ptr %p841 to ptr addrspace(5)
  %p843 = addrspacecast ptr addrspace(5) %p842 to ptr
  %p844 = addrspacecast ptr %p843 to ptr addrspace(5)
  %p845 = addrspacecast ptr addrspace(5) %p844 to ptr
  %p846 = addrspacecast ptr %p845 to ptr addrspace(5)
  %p847 = addrspacecast ptr addrspace(5) %p846 to ptr
  %p848 = addrspacecast ptr %p847 to ptr addrspace(5)
  %p849 = addrspacecast ptr addrspace(5) %p848 to ptr
  %p850 = addrspacecast ptr %p849 to ptr addrspace(5)
  %p851 = addrspacecast ptr addrspace(5) %p850 to ptr
  %p852 = addrspacecast ptr %p851 to ptr addrspace(5)
  %p853 = addrspacecast ptr addrspace(5) %p852 to ptr
  %p854 = addrspacecast ptr %p853 to ptr addrspace(5)
  %p855 = addrspacecast ptr addrspace(5) %p854 to ptr
  %p856 = addrspacecast ptr %p855 to ptr addrspace(5)
  %p857 = addrspacecast ptr addrspace(5) %p856 to ptr
  %p858 = addrspacecast ptr %p857 to ptr addrspace(5)
  %p859 = addrspacecast ptr addrspace(5) %p858 to ptr
  %p860 = addrspacecast ptr %p859 to ptr addrspace(5)
  %p861 = addrspacecast ptr addrspace(5) %p860 to ptr
  %p862 = addrspacecast ptr %p861 to ptr addrspace(5)
  %p863 = addrspacecast ptr addrspace(5) %p862 to ptr
  %p864 = addrspacecast ptr %p863 to ptr addrspace(5)
  %p865 = addrspacecast ptr addrspace(5) %p864 to ptr
  %p866 = addrspacecast ptr %p865 to ptr addrspace(5)
  %p867 = addrspacecast ptr addrspace(5) %p866 to ptr
  %p868 = addrspacecast ptr %p867 to ptr addrspace(5)
  %p869 = addrspacecast ptr addrspace(5) %p868 to ptr
  %p870 = addrspacecast ptr %p869 to ptr addrspace(5)
  %p871 = addrspacecast ptr addrspace(5) %p870 to ptr
  %p872 = addrspacecast ptr %p871 to ptr addrspace(5)
  %p873 = addrspacecast ptr addrspace(5) %p872 to ptr
  %p874 = addrspacecast ptr %p873 to ptr addrspace(5)
  %p875 = addrspacecast ptr addrspace(5) %p874 to ptr
  %p876 = addrspacecast ptr %p875 to ptr addrspace(5)
  %p877 = addrspacecast ptr addrspace(5) %p876 to ptr
  %p878 = addrspacecast ptr %p877 to ptr addrspace(5)
  %p879 = addrspacecast ptr addrspace(5) %p878 to ptr
  %p880 = addrspacecast ptr %p879 to ptr addrspace(5)
  %p881 = addrspacecast ptr addrspace(5) %p880 to ptr
  %p882 = addrspacecast ptr %p881 to ptr addrspace(5)
  %p883 = addrspacecast ptr addrspace(5) %p882 to ptr
  %p884 = addrspacecast ptr %p883 to ptr addrspace(5)
  %p885 = addrspacecast ptr addrspace(5) %p884 to ptr
  %p886 = addrspacecast ptr %p885 to ptr addrspace(5)
  %p887 = addrspacecast ptr addrspace(5) %p886 to ptr
  %p888 = addrspacecast ptr %p887 to ptr addrspace(5)
  %p889 = addrspacecast ptr addrspace(5) %p888 to ptr
  %p890 = addrspacecast ptr %p889 to ptr addrspace(5)
  %p891 = addrspacecast ptr addrspace(5) %p890 to ptr
  %p892 = addrspacecast ptr %p891 to ptr addrspace(5)
  %p893 = addrspacecast ptr addrspace(5) %p892 to ptr
  %p894 = addrspacecast ptr %p893 to ptr addrspace(5)
  %p895 = addrspacecast ptr addrspace(5) %p894 to ptr
  %p896 = addrspacecast ptr %p895 to ptr addrspace(5)
  %p897 = addrspacecast ptr addrspace(5) %p896 to ptr
  %p898 = addrspacecast ptr %p897 to ptr addrspace(5)
  %p899 = addrspacecast ptr addrspace(5) %p898 to ptr
  %p900 = addrspacecast ptr %p899 to ptr addrspace(5)
  %p901 = addrspacecast ptr addrspace(5) %p900 to ptr
  %p902 = addrspacecast ptr %p901 to ptr addrspace(5)
  %p903 = addrspacecast ptr addrspace(5) %p902 to ptr
  %p904 = addrspacecast ptr %p903 to ptr addrspace(5)
  %p905 = addrspacecast ptr addrspace(5) %p904 to ptr
  %p906 = addrspacecast ptr %p905 to ptr addrspace(5)
  %p907 = addrspacecast ptr addrspace(5) %p906 to ptr
  %p908 = addrspacecast ptr %p907 to ptr addrspace(5)
  %p909 = addrspacecast ptr addrspace(5) %p908 to ptr
  %p910 = addrspacecast ptr %p909 to ptr addrspace(5)
  %p911 = addrspacecast ptr addrspace(5) %p910 to ptr
  %p912 = addrspacecast ptr %p911 to ptr addrspace(5)
  %p913 = addrspacecast ptr addrspace(5) %p912 to ptr
  %p914 = addrspacecast ptr %p913 to ptr addrspace(5)
  %p915 = addrspacecast ptr addrspace(5) %p914 to ptr
  %p916 = addrspacecast ptr %p915 to ptr addrspace(5)
  %p917 = addrspacecast ptr addrspace(5) %p916 to ptr
  %p918 = addrspacecast ptr %p917 to ptr addrspace(5)
  %p919 = addrspacecast ptr addrspace(5) %p918 to ptr
  %p920 = addrspacecast ptr %p919 to ptr addrspace(5)
  %p921 = addrspacecast ptr addrspace(5) %p920 to ptr
  %p922 = addrspacecast ptr %p921 to ptr addrspace(5)
  %p923 = addrspacecast ptr addrspace(5) %p922 to ptr
  %p924 = addrspacecast ptr %p923 to ptr addrspace(5)
  %p925 = addrspacecast ptr addrspace(5) %p924 to ptr
  %p926 = addrspacecast ptr %p925 to ptr addrspace(5)
  %p927 = addrspacecast ptr addrspace(5) %p926 to ptr
  %p928 = addrspacecast ptr %p927 to ptr addrspace(5)
  %p929 = addrspacecast ptr addrspace(5) %p928 to ptr
  %p930 = addrspacecast ptr %p929 to ptr addrspace(5)
  %p931 = addrspacecast ptr addrspace(5) %p930 to ptr
  %p932 = addrspacecast ptr %p931 to ptr addrspace(5)
  %p933 = addrspacecast ptr addrspace(5) %p932 to ptr
  %p934 = addrspacecast ptr %p933 to ptr addrspace(5)
  %p935 = addrspacecast ptr addrspace(5) %p934 to ptr
  %p936 = addrspacecast ptr %p935 to ptr addrspace(5)
  %p937 = addrspacecast ptr addrspace(5) %p936 to ptr
  %p938 = addrspacecast ptr %p937 to ptr addrspace(5)
  %p939 = addrspacecast ptr addrspace(5) %p938 to ptr
  %p940 = addrspacecast ptr %p939 to ptr addrspace(5)
  %p941 = addrspacecast ptr addrspace(5) %p940 to ptr
  %p942 = addrspacecast ptr %p941 to ptr addrspace(5)
  %p943 = addrspacecast ptr addrspace(5) %p942 to ptr
  %p944 = addrspacecast ptr %p943 to ptr addrspace(5)
  %p945 = addrspacecast ptr addrspace(5) %p944 to ptr
  %p946 = addrspacecast ptr %p945 to ptr addrspace(5)
  %p947 = addrspacecast ptr addrspace(5) %p946 to ptr
  %p948 = addrspacecast ptr %p947 to ptr addrspace(5)
  %p949 = addrspacecast ptr addrspace(5) %p948 to ptr
  %p950 = addrspacecast ptr %p949 to ptr addrspace(5)
  %p951 = addrspacecast ptr addrspace(5) %p950 to ptr
  %p952 = addrspacecast ptr %p951 to ptr addrspace(5)
  %p953 = addrspacecast ptr addrspace(5) %p952 to ptr
  %p954 = addrspacecast ptr %p953 to ptr addrspace(5)
  %p955 = addrspacecast ptr addrspace(5) %p954 to ptr
  %p956 = addrspacecast ptr %p955 to ptr addrspace(5)
  %p957 = addrspacecast ptr addrspace(5) %p956 to ptr
  %p958 = addrspacecast ptr %p957 to ptr addrspace(5)
  %p959 = addrspacecast ptr addrspace(5) %p958 to ptr
  %p960 = addrspacecast ptr %p959 to ptr addrspace(5)
  %p961 = addrspacecast ptr addrspace(5) %p960 to ptr
  %p962 = addrspacecast ptr %p961 to ptr addrspace(5)
  %p963 = addrspacecast ptr addrspace(5) %p962 to ptr
  %p964 = addrspacecast ptr %p963 to ptr addrspace(5)
  %p965 = addrspacecast ptr addrspace(5) %p964 to ptr
  %p966 = addrspacecast ptr %p965 to ptr addrspace(5)
  %p967 = addrspacecast ptr addrspace(5) %p966 to ptr
  %p968 = addrspacecast ptr %p967 to ptr addrspace(5)
  %p969 = addrspacecast ptr addrspace(5) %p968 to ptr
  %p970 = addrspacecast ptr %p969 to ptr addrspace(5)
  %p971 = addrspacecast ptr addrspace(5) %p970 to ptr
  %p972 = addrspacecast ptr %p971 to ptr addrspace(5)
  %p973 = addrspacecast ptr addrspace(5) %p972 to ptr
  %p974 = addrspacecast ptr %p973 to ptr addrspace(5)
  %p975 = addrspacecast ptr addrspace(5) %p974 to ptr
  %p976 = addrspacecast ptr %p975 to ptr addrspace(5)
  %p977 = addrspacecast ptr addrspace(5) %p976 to ptr
  %p978 = addrspacecast ptr %p977 to ptr addrspace(5)
  %p979 = addrspacecast ptr addrspace(5) %p978 to ptr
  %p980 = addrspacecast ptr %p979 to ptr addrspace(5)
  %p981 = addrspacecast ptr addrspace(5) %p980 to ptr
  %p982 = addrspacecast ptr %p981 to ptr addrspace(5)
  %p983 = addrspacecast ptr addrspace(5) %p982 to ptr
  %p984 = addrspacecast ptr %p983 to ptr addrspace(5)
  %p985 = addrspacecast ptr addrspace(5) %p984 to ptr
  %p986 = addrspacecast ptr %p985 to ptr addrspace(5)
  %p987 = addrspacecast ptr addrspace(5) %p986 to ptr
  %p988 = addrspacecast ptr %p987 to ptr addrspace(5)
  %p989 = addrspacecast ptr addrspace(5) %p988 to ptr
  %p990 = addrspacecast ptr %p989 to ptr addrspace(5)
  %p991 = addrspacecast ptr addrspace(5) %p990 to ptr
  %p992 = addrspacecast ptr %p991 to ptr addrspace(5)
  %p993 = addrspacecast ptr addrspace(5) %p992 to ptr
  %p994 = addrspacecast ptr %p993 to ptr addrspace(5)
  %p995 = addrspacecast ptr addrspace(5) %p994 to ptr
  %p996 = addrspacecast ptr %p995 to ptr addrspace(5)
  %p997 = addrspacecast ptr addrspace(5) %p996 to ptr
  %p998 = addrspacecast ptr %p997 to ptr addrspace(5)
  %p999 = addrspacecast ptr addrspace(5) %p998 to ptr
  %p1000 = addrspacecast ptr %p999 to ptr addrspace(5)
  %p1001 = addrspacecast ptr addrspace(5) %p1000 to ptr
  %p1002 = addrspacecast ptr %p1001 to ptr addrspace(5)
  %p1003 = addrspacecast ptr addrspace(5) %p1002 to ptr
  %p1004 = addrspacecast ptr %p1003 to ptr addrspace(5)
  %p1005 = addrspacecast ptr addrspace(5) %p1004 to ptr
  %p1006 = addrspacecast ptr %p1005 to ptr addrspace(5)
  %p1007 = addrspacecast ptr addrspace(5) %p1006 to ptr
  %p1008 = addrspacecast ptr %p1007 to ptr addrspace(5)
  %p1009 = addrspacecast ptr addrspace(5) %p1008 to ptr
  %p1010 = addrspacecast ptr %p1009 to ptr addrspace(5)
  %p1011 = addrspacecast ptr addrspace(5) %p1010 to ptr
  %p1012 = addrspacecast ptr %p1011 to ptr addrspace(5)
  %p1013 = addrspacecast ptr addrspace(5) %p1012 to ptr
  %p1014 = addrspacecast ptr %p1013 to ptr addrspace(5)
  %p1015 = addrspacecast ptr addrspace(5) %p1014 to ptr
  %p1016 = addrspacecast ptr %p1015 to ptr addrspace(5)
  %p1017 = addrspacecast ptr addrspace(5) %p1016 to ptr
  %p1018 = addrspacecast ptr %p1017 to ptr addrspace(5)
  %p1019 = addrspacecast ptr addrspace(5) %p1018 to ptr
  %p1020 = addrspacecast ptr %p1019 to ptr addrspace(5)
  %p1021 = addrspacecast ptr addrspace(5) %p1020 to ptr
  %p1022 = addrspacecast ptr %p1021 to ptr addrspace(5)
  %p1023 = addrspacecast ptr addrspace(5) %p1022 to ptr
  %p1024 = addrspacecast ptr %p1023 to ptr addrspace(5)
  %p1025 = addrspacecast ptr addrspace(5) %p1024 to ptr
  %p1026 = addrspacecast ptr %p1025 to ptr addrspace(5)
  %p1027 = addrspacecast ptr addrspace(5) %p1026 to ptr
  %p1028 = addrspacecast ptr %p1027 to ptr addrspace(5)
  %p1029 = addrspacecast ptr addrspace(5) %p1028 to ptr
  %p1030 = addrspacecast ptr %p1029 to ptr addrspace(5)
  %p1031 = addrspacecast ptr addrspace(5) %p1030 to ptr
  %p1032 = addrspacecast ptr %p1031 to ptr addrspace(5)
  %p1033 = addrspacecast ptr addrspace(5) %p1032 to ptr
  %p1034 = addrspacecast ptr %p1033 to ptr addrspace(5)
  %p1035 = addrspacecast ptr addrspace(5) %p1034 to ptr
  %p1036 = addrspacecast ptr %p1035 to ptr addrspace(5)
  %p1037 = addrspacecast ptr addrspace(5) %p1036 to ptr
  %p1038 = addrspacecast ptr %p1037 to ptr addrspace(5)
  %p1039 = addrspacecast ptr addrspace(5) %p1038 to ptr
  %p1040 = addrspacecast ptr %p1039 to ptr addrspace(5)
  %p1041 = addrspacecast ptr addrspace(5) %p1040 to ptr
  %p1042 = addrspacecast ptr %p1041 to ptr addrspace(5)
  %p1043 = addrspacecast ptr addrspace(5) %p1042 to ptr
  %p1044 = addrspacecast ptr %p1043 to ptr addrspace(5)
  %p1045 = addrspacecast ptr addrspace(5) %p1044 to ptr
  %p1046 = addrspacecast ptr %p1045 to ptr addrspace(5)
  %p1047 = addrspacecast ptr addrspace(5) %p1046 to ptr
  %p1048 = addrspacecast ptr %p1047 to ptr addrspace(5)
  %p1049 = addrspacecast ptr addrspace(5) %p1048 to ptr
  %p1050 = addrspacecast ptr %p1049 to ptr addrspace(5)
  %p1051 = addrspacecast ptr addrspace(5) %p1050 to ptr
  %p1052 = addrspacecast ptr %p1051 to ptr addrspace(5)
  %p1053 = addrspacecast ptr addrspace(5) %p1052 to ptr
  %p1054 = addrspacecast ptr %p1053 to ptr addrspace(5)
  %p1055 = addrspacecast ptr addrspace(5) %p1054 to ptr
  %p1056 = addrspacecast ptr %p1055 to ptr addrspace(5)
  %p1057 = addrspacecast ptr addrspace(5) %p1056 to ptr
  %p1058 = addrspacecast ptr %p1057 to ptr addrspace(5)
  %p1059 = addrspacecast ptr addrspace(5) %p1058 to ptr
  %p1060 = addrspacecast ptr %p1059 to ptr addrspace(5)
  %p1061 = addrspacecast ptr addrspace(5) %p1060 to ptr
  %p1062 = addrspacecast ptr %p1061 to ptr addrspace(5)
  %p1063 = addrspacecast ptr addrspace(5) %p1062 to ptr
  %p1064 = addrspacecast ptr %p1063 to ptr addrspace(5)
  %p1065 = addrspacecast ptr addrspace(5) %p1064 to ptr
  %p1066 = addrspacecast ptr %p1065 to ptr addrspace(5)
  %p1067 = addrspacecast ptr addrspace(5) %p1066 to ptr
  %p1068 = addrspacecast ptr %p1067 to ptr addrspace(5)
  %p1069 = addrspacecast ptr addrspace(5) %p1068 to ptr
  %p1070 = addrspacecast ptr %p1069 to ptr addrspace(5)
  %p1071 = addrspacecast ptr addrspace(5) %p1070 to ptr
  %p1072 = addrspacecast ptr %p1071 to ptr addrspace(5)
  %p1073 = addrspacecast ptr addrspace(5) %p1072 to ptr
  %p1074 = addrspacecast ptr %p1073 to ptr addrspace(5)
  %p1075 = addrspacecast ptr addrspace(5) %p1074 to ptr
  %p1076 = addrspacecast ptr %p1075 to ptr addrspace(5)
  %p1077 = addrspacecast ptr addrspace(5) %p1076 to ptr
  %p1078 = addrspacecast ptr %p1077 to ptr addrspace(5)
  %p1079 = addrspacecast ptr addrspace(5) %p1078 to ptr
  %p1080 = addrspacecast ptr %p1079 to ptr addrspace(5)
  %p1081 = addrspacecast ptr addrspace(5) %p1080 to ptr
  %p1082 = addrspacecast ptr %p1081 to ptr addrspace(5)
  %p1083 = addrspacecast ptr addrspace(5) %p1082 to ptr
  %p1084 = addrspacecast ptr %p1083 to ptr addrspace(5)
  %p1085 = addrspacecast ptr addrspace(5) %p1084 to ptr
  %p1086 = addrspacecast ptr %p1085 to ptr addrspace(5)
  %p1087 = addrspacecast ptr addrspace(5) %p1086 to ptr
  %p1088 = addrspacecast ptr %p1087 to ptr addrspace(5)
  %p1089 = addrspacecast ptr addrspace(5) %p1088 to ptr
  %p1090 = addrspacecast ptr %p1089 to ptr addrspace(5)
  %p1091 = addrspacecast ptr addrspace(5) %p1090 to ptr
  %p1092 = addrspacecast ptr %p1091 to ptr addrspace(5)
  %p1093 = addrspacecast ptr addrspace(5) %p1092 to ptr
  %p1094 = addrspacecast ptr %p1093 to ptr addrspace(5)
  %p1095 = addrspacecast ptr addrspace(5) %p1094 to ptr
  %p1096 = addrspacecast ptr %p1095 to ptr addrspace(5)
  %p1097 = addrspacecast ptr addrspace(5) %p1096 to ptr
  %p1098 = addrspacecast ptr %p1097 to ptr addrspace(5)
  %p1099 = addrspacecast ptr addrspace(5) %p1098 to ptr
  %p1100 = addrspacecast ptr %p1099 to ptr addrspace(5)
  %p1101 = addrspacecast ptr addrspace(5) %p1100 to ptr
  %p1102 = addrspacecast ptr %p1101 to ptr addrspace(5)
  %p1103 = addrspacecast ptr addrspace(5) %p1102 to ptr
  %p1104 = addrspacecast ptr %p1103 to ptr addrspace(5)
  %p1105 = addrspacecast ptr addrspace(5) %p1104 to ptr
  %p1106 = addrspacecast ptr %p1105 to ptr addrspace(5)
  %p1107 = addrspacecast ptr addrspace(5) %p1106 to ptr
  %p1108 = addrspacecast ptr %p1107 to ptr addrspace(5)
  %p1109 = addrspacecast ptr addrspace(5) %p1108 to ptr
  %p1110 = addrspacecast ptr %p1109 to ptr addrspace(5)
  %p1111 = addrspacecast ptr addrspace(5) %p1110 to ptr
  %p1112 = addrspacecast ptr %p1111 to ptr addrspace(5)
  %p1113 = addrspacecast ptr addrspace(5) %p1112 to ptr
  %p1114 = addrspacecast ptr %p1113 to ptr addrspace(5)
  %p1115 = addrspacecast ptr addrspace(5) %p1114 to ptr
  %p1116 = addrspacecast ptr %p1115 to ptr addrspace(5)
  %p1117 = addrspacecast ptr addrspace(5) %p1116 to ptr
  %p1118 = addrspacecast ptr %p1117 to ptr addrspace(5)
  %p1119 = addrspacecast ptr addrspace(5) %p1118 to ptr
  %p1120 = addrspacecast ptr %p1119 to ptr addrspace(5)
  %p1121 = addrspacecast ptr addrspace(5) %p1120 to ptr
  %p1122 = addrspacecast ptr %p1121 to ptr addrspace(5)
  %p1123 = addrspacecast ptr addrspace(5) %p1122 to ptr
  %p1124 = addrspacecast ptr %p1123 to ptr addrspace(5)
  %p1125 = addrspacecast ptr addrspace(5) %p1124 to ptr
  %p1126 = addrspacecast ptr %p1125 to ptr addrspace(5)
  %p1127 = addrspacecast ptr addrspace(5) %p1126 to ptr
  %p1128 = addrspacecast ptr %p1127 to ptr addrspace(5)
  %p1129 = addrspacecast ptr addrspace(5) %p1128 to ptr
  %p1130 = addrspacecast ptr %p1129 to ptr addrspace(5)
  %p1131 = addrspacecast ptr addrspace(5) %p1130 to ptr
  %p1132 = addrspacecast ptr %p1131 to ptr addrspace(5)
  %p1133 = addrspacecast ptr addrspace(5) %p1132 to ptr
  %p1134 = addrspacecast ptr %p1133 to ptr addrspace(5)
  %p1135 = addrspacecast ptr addrspace(5) %p1134 to ptr
  %p1136 = addrspacecast ptr %p1135 to ptr addrspace(5)
  %p1137 = addrspacecast ptr addrspace(5) %p1136 to ptr
  %p1138 = addrspacecast ptr %p1137 to ptr addrspace(5)
  %p1139 = addrspacecast ptr addrspace(5) %p1138 to ptr
  %p1140 = addrspacecast ptr %p1139 to ptr addrspace(5)
  %p1141 = addrspacecast ptr addrspace(5) %p1140 to ptr
  %p1142 = addrspacecast ptr %p1141 to ptr addrspace(5)
  %p1143 = addrspacecast ptr addrspace(5) %p1142 to ptr
  %p1144 = addrspacecast ptr %p1143 to ptr addrspace(5)
  %p1145 = addrspacecast ptr addrspace(5) %p1144 to ptr
  %p1146 = addrspacecast ptr %p1145 to ptr addrspace(5)
  %p1147 = addrspacecast ptr addrspace(5) %p1146 to ptr
  %p1148 = addrspacecast ptr %p1147 to ptr addrspace(5)
  %p1149 = addrspacecast ptr addrspace(5) %p1148 to ptr
  %p1150 = addrspacecast ptr %p1149 to ptr addrspace(5)
  %p1151 = addrspacecast ptr addrspace(5) %p1150 to ptr
  %p1152 = addrspacecast ptr %p1151 to ptr addrspace(5)
  %p1153 = addrspacecast ptr addrspace(5) %p1152 to ptr
  %p1154 = addrspacecast ptr %p1153 to ptr addrspace(5)
  %p1155 = addrspacecast ptr addrspace(5) %p1154 to ptr
  %p1156 = addrspacecast ptr %p1155 to ptr addrspace(5)
  %p1157 = addrspacecast ptr addrspace(5) %p1156 to ptr
  %p1158 = addrspacecast ptr %p1157 to ptr addrspace(5)
  %p1159 = addrspacecast ptr addrspace(5) %p1158 to ptr
  %p1160 = addrspacecast ptr %p1159 to ptr addrspace(5)
  %p1161 = addrspacecast ptr addrspace(5) %p1160 to ptr
  %p1162 = addrspacecast ptr %p1161 to ptr addrspace(5)
  %p1163 = addrspacecast ptr addrspace(5) %p1162 to ptr
  %p1164 = addrspacecast ptr %p1163 to ptr addrspace(5)
  %p1165 = addrspacecast ptr addrspace(5) %p1164 to ptr
  %p1166 = addrspacecast ptr %p1165 to ptr addrspace(5)
  %p1167 = addrspacecast ptr addrspace(5) %p1166 to ptr
  %p1168 = addrspacecast ptr %p1167 to ptr addrspace(5)
  %p1169 = addrspacecast ptr addrspace(5) %p1168 to ptr
  %p1170 = addrspacecast ptr %p1169 to ptr addrspace(5)
  %p1171 = addrspacecast ptr addrspace(5) %p1170 to ptr
  %p1172 = addrspacecast ptr %p1171 to ptr addrspace(5)
  %p1173 = addrspacecast ptr addrspace(5) %p1172 to ptr
  %p1174 = addrspacecast ptr %p1173 to ptr addrspace(5)
  %p1175 = addrspacecast ptr addrspace(5) %p1174 to ptr
  %p1176 = addrspacecast ptr %p1175 to ptr addrspace(5)
  %p1177 = addrspacecast ptr addrspace(5) %p1176 to ptr
  %p1178 = addrspacecast ptr %p1177 to ptr addrspace(5)
  %p1179 = addrspacecast ptr addrspace(5) %p1178 to ptr
  %p1180 = addrspacecast ptr %p1179 to ptr addrspace(5)
  %p1181 = addrspacecast ptr addrspace(5) %p1180 to ptr
  %p1182 = addrspacecast ptr %p1181 to ptr addrspace(5)
  %p1183 = addrspacecast ptr addrspace(5) %p1182 to ptr
  %p1184 = addrspacecast ptr %p1183 to ptr addrspace(5)
  %p1185 = addrspacecast ptr addrspace(5) %p1184 to ptr
  %p1186 = addrspacecast ptr %p1185 to ptr addrspace(5)
  %p1187 = addrspacecast ptr addrspace(5) %p1186 to ptr
  %p1188 = addrspacecast ptr %p1187 to ptr addrspace(5)
  %p1189 = addrspacecast ptr addrspace(5) %p1188 to ptr
  %p1190 = addrspacecast ptr %p1189 to ptr addrspace(5)
  %p1191 = addrspacecast ptr addrspace(5) %p1190 to ptr
  %p1192 = addrspacecast ptr %p1191 to ptr addrspace(5)
  %p1193 = addrspacecast ptr addrspace(5) %p1192 to ptr
  %p1194 = addrspacecast ptr %p1193 to ptr addrspace(5)
  %p1195 = addrspacecast ptr addrspace(5) %p1194 to ptr
  %p1196 = addrspacecast ptr %p1195 to ptr addrspace(5)
  %p1197 = addrspacecast ptr addrspace(5) %p1196 to ptr
  %p1198 = addrspacecast ptr %p1197 to ptr addrspace(5)
  %p1199 = addrspacecast ptr addrspace(5) %p1198 to ptr
  %p1200 = addrspacecast ptr %p1199 to ptr addrspace(5)
  store i32 %x, ptr %p1199, align 4
  %v = load i32, ptr %p1199, align 4
  %c = icmp eq i32 %v, 7
  br i1 %c, label %yes, label %no
yes:
  ret void
no:
  ret void
}

define internal void @recursive(i32 %x) {
entry:
  call void @recursive(i32 %x)
  ret void
}

define i32 @objects(ptr %t, ptr %s) {
entry:
  %e = load i32, ptr %t, align 4
  %ei = sext i32 %e to i64
  %g = getelementptr inbounds i32, ptr %t, i64 %ei
  %v = load i32, ptr %g, align 4
  br label %cond
cond:
  %i = phi i64 [ 0, %entry ], [ %inc, %body ]
  %sum = phi i32 [ %v, %entry ], [ %add, %body ]
  %n = load i64, ptr %s, align 8
  %c = icmp slt i64 %i, %n
  br i1 %c, label %body, label %end
body:
  %add = add i32 %sum, %v
  %inc = add i64 %i, 1
  br label %cond
end:
  %l = load i32, ptr @table, align 4
  %li = sext i32 %l to i64
  %lg = getelementptr inbounds i32, ptr %t, i64 %li
  %r = add i32 %sum, %l
  ret i32 %r
}

attributes #0 = { noinline optnone }
