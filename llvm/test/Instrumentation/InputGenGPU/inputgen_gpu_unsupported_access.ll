; Every access that may reach input memory either gets a callback or rejects
; the program: atomicrmw and cmpxchg, loads and stores of types without a
; callback, and functions the Instrumentor does not instrument. Locals and
; globals are never input, so the same operations on them are accepted.
; RUN: split-file %s %t
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/rmw.ll 2>&1 | FileCheck %s --check-prefix=RMW
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/cmpxchg.ll 2>&1 | FileCheck %s --check-prefix=CMPXCHG
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/vector.ll 2>&1 | FileCheck %s --check-prefix=LOAD
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/volatile-vector.ll 2>&1 | FileCheck %s --check-prefix=LOAD
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/atomic-i128.ll 2>&1 | FileCheck %s --check-prefix=LOAD
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/half.ll 2>&1 | FileCheck %s --check-prefix=STORE
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/no-sanitize.ll 2>&1 | FileCheck %s --check-prefix=NO-SANITIZE
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/runtime-name.ll 2>&1 | FileCheck %s --check-prefix=RUNTIME-NAME
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/local-and-global.ll 2>&1 | FileCheck %s --check-prefix=ACCEPTED
; RMW: warning: InputGen GPU does not support this atomicrmw of memory that may be input in 'entry'
; RMW-NOT: @__ig_entry
; CMPXCHG: warning: InputGen GPU does not support this cmpxchg of memory that may be input in 'entry'
; CMPXCHG-NOT: @__ig_entry
; LOAD: warning: InputGen GPU does not support this load of memory that may be input in 'entry'
; LOAD-NOT: @__ig_entry
; STORE: warning: InputGen GPU does not support this store of memory that may be input in 'entry'
; STORE-NOT: @__ig_entry
; NO-SANITIZE: warning: InputGen GPU cannot instrument 'helper', reached from 'entry'
; NO-SANITIZE-NOT: @__ig_entry
; RUNTIME-NAME: warning: InputGen GPU cannot instrument '__ig_helper', reached from 'entry'
; RUNTIME-NAME-NOT: @__ig_entry
; ACCEPTED-NOT: warning
; ACCEPTED: define ptx_kernel void @__ig_entry(

;--- rmw.ll
target triple = "nvptx64-nvidia-cuda"
define i32 @entry(ptr %p) {
  %old = atomicrmw add ptr %p, i32 1 monotonic
  ret i32 %old
}

;--- cmpxchg.ll
target triple = "nvptx64-nvidia-cuda"
define i32 @entry(ptr %p) {
  %pair = cmpxchg ptr %p, i32 9, i32 10 monotonic monotonic
  %old = extractvalue { i32, i1 } %pair, 0
  ret i32 %old
}

;--- vector.ll
target triple = "nvptx64-nvidia-cuda"
define i32 @entry(ptr %p) {
  %v = load <2 x i32>, ptr %p, align 8
  %x = extractelement <2 x i32> %v, i32 0
  ret i32 %x
}

;--- volatile-vector.ll
target triple = "nvptx64-nvidia-cuda"
define i32 @entry(ptr %p) {
  %v = load volatile <2 x i32>, ptr %p, align 8
  %x = extractelement <2 x i32> %v, i32 0
  ret i32 %x
}

;--- atomic-i128.ll
target triple = "nvptx64-nvidia-cuda"
define i64 @entry(ptr %p) {
  %v = load atomic i128, ptr %p monotonic, align 16
  %x = trunc i128 %v to i64
  ret i64 %x
}

;--- half.ll
target triple = "nvptx64-nvidia-cuda"
define void @entry(ptr %p) {
  store half 1.0, ptr %p, align 2
  ret void
}

;--- no-sanitize.ll
target triple = "nvptx64-nvidia-cuda"
define i32 @helper(ptr %p) disable_sanitizer_instrumentation {
  %x = load i32, ptr %p, align 4
  ret i32 %x
}
define i32 @entry(ptr %p) {
  %x = call i32 @helper(ptr %p)
  ret i32 %x
}

;--- runtime-name.ll
target triple = "nvptx64-nvidia-cuda"
define i32 @__ig_helper(ptr %p) {
  %x = load i32, ptr %p, align 4
  ret i32 %x
}
define i32 @entry(ptr %p) {
  %x = call i32 @__ig_helper(ptr %p)
  ret i32 %x
}

;--- local-and-global.ll
target triple = "nvptx64-nvidia-cuda"
@counter = global i32 0
define i32 @entry(ptr %p) {
  %local = alloca <2 x i32>, align 8
  store <2 x i32> zeroinitializer, ptr %local, align 8
  %v = load <2 x i32>, ptr %local, align 8
  %old = atomicrmw add ptr @counter, i32 1 monotonic
  %pair = cmpxchg ptr %local, i32 0, i32 1 monotonic monotonic
  ret i32 %old
}
