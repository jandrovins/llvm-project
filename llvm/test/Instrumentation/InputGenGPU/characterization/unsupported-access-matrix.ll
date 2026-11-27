; Unsupported accesses must warn and leave the entry kernel absent, regardless
; of whether hints are enabled. Complement the existing vector-load, half-store,
; atomic-i128-load and unsupported-argument tests with the other access forms.
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=half_load -S %s 2>&1 | FileCheck %s --check-prefix=LOAD
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu -inputgen-gpu-entry-function=half_load -inputgen-gpu-hints=0 -S %s 2>&1 | FileCheck %s --check-prefix=LOAD
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=vector_store -S %s 2>&1 | FileCheck %s --check-prefix=SPLIT
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu -inputgen-gpu-entry-function=vector_store -inputgen-gpu-hints=0 -S %s 2>&1 | FileCheck %s --check-prefix=SPLIT
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=wide_store -S %s 2>&1 | FileCheck %s --check-prefix=STORE
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu -inputgen-gpu-entry-function=wide_store -inputgen-gpu-hints=0 -S %s 2>&1 | FileCheck %s --check-prefix=STORE
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=aggregate_load -S %s 2>&1 | FileCheck %s --check-prefix=LOAD
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu -inputgen-gpu-entry-function=aggregate_load -inputgen-gpu-hints=0 -S %s 2>&1 | FileCheck %s --check-prefix=LOAD
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=aggregate_store -S %s 2>&1 | FileCheck %s --check-prefix=STORE
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu -inputgen-gpu-entry-function=aggregate_store -inputgen-gpu-hints=0 -S %s 2>&1 | FileCheck %s --check-prefix=STORE
;
; LOAD: warning: InputGen GPU does not support this load of memory that may be input
; LOAD-NOT: @__ig_entry
; STORE: warning: InputGen GPU does not support this store of memory that may be input
; STORE-NOT: @__ig_entry
; Changed in amdgpu-vectors-byval, approved by the Judge (2026-11-27): the
; generate image splits a plain vector store of input into its elements.
; SPLIT-NOT: warning:
; SPLIT: define {{.*}}void @__ig_entry(

define void @half_load(ptr %p) {
  %x = load bfloat, ptr %p, align 2
  ret void
}

define void @vector_store(ptr %p) {
  store <2 x i32> zeroinitializer, ptr %p, align 8
  ret void
}

define void @wide_store(ptr %p) {
  store i256 0, ptr %p, align 16
  ret void
}

define void @aggregate_load(ptr %p) {
  %x = load {i32, i32}, ptr %p, align 4
  ret void
}

define void @aggregate_store(ptr %p) {
  store {i32, i32} zeroinitializer, ptr %p, align 4
  ret void
}
