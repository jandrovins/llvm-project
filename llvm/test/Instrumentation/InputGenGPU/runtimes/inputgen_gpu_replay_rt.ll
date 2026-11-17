; A runtime fixture for the replay image, target-neutral, made awkward on
; purpose. The replay kernels' three functions are here with a helper two of
; them call and an intrinsic. Everything else must stay out of the program's
; module: the callbacks and their state, module flags that conflict with the
; program's or append to a tuple the program shares, debug info, other named
; metadata, and a declaration of a function the program defines.

@FactoryContextBits = internal global i64 0

declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
declare i32 @program_helper(ptr)

; The program has a function of this name too.
define internal ptr @find_slice(ptr %context) !dbg !9 {
  %slice = getelementptr i8, ptr %context, i64 88, !dbg !11
  ret ptr %slice, !dbg !11
}

define protected void @__ig_write_pointer_fields(ptr %context) {
  %slice = call ptr @find_slice(ptr %context)
  call void @llvm.memcpy.p0.p0.i64(ptr %slice, ptr %context, i64 8, i1 false)
  ret void
}

; Checks the image's input globals and gives their addresses; a stand-in.
define protected void @__ig_setup_globals(ptr %context, ptr %globals, i32 %count) {
  %slice = call ptr @find_slice(ptr %context)
  ret void
}

define protected ptr @__ig_prepare_replay(ptr %context, i64 %argument_bytes, ptr %slice) {
  %found = call ptr @find_slice(ptr %context)
  store ptr %found, ptr %slice, align 8
  ret ptr %found
}

define protected void @__ig_store_replay_result(ptr %slice, i64 %bits, i64 %high, i32 %kind) {
  store i64 %bits, ptr %slice, align 8
  ret void
}

define protected i32 @__ig_error_pending() {
  %bits = load i64, ptr @FactoryContextBits, align 8
  %pending = trunc i64 %bits to i32
  ret i32 %pending
}

define protected ptr @__ig_pre_load(ptr %pointer, i32 %pointer_as, i64 %value_size, i64 %alignment, i32 %value_kind, i64 %hint_min, i64 %hint_max) {
  %unused = call i32 @program_helper(ptr %pointer)
  ret ptr %pointer
}

define internal i32 @generatedBits() {
  ret i32 9
}

!llvm.module.flags = !{!0, !1, !2, !3}
!llvm.dbg.cu = !{!6}
!llvm.ident = !{!8}
!runtime.only = !{!8}

!0 = !{i32 1, !"frame-pointer", i32 2}
!1 = !{i32 5, !"shared", !4}
!2 = !{i32 2, !"Debug Info Version", i32 3}
!3 = !{i32 7, !"Dwarf Version", i32 5}
!4 = !{i32 2}
!6 = distinct !DICompileUnit(language: DW_LANG_C11, file: !7, producer: "runtime", isOptimized: true, runtimeVersion: 0, emissionKind: FullDebug)
!7 = !DIFile(filename: "runtime.c", directory: "/")
!8 = !{!"runtime compiler"}
!9 = distinct !DISubprogram(name: "find_slice", scope: !7, file: !7, line: 1, type: !10, unit: !6, spFlags: DISPFlagDefinition)
!10 = !DISubroutineType(types: !{})
!11 = !DILocation(line: 2, scope: !9)
