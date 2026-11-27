; Vector stores with atomic ordering and vector loads of an unsupported
; element type are rejected even when the rest of the entry is supported.
; REQUIRES: amdgpu-registered-target || nvptx-registered-target
; DEFINE: %{pass} = opt -passes=inputgen-gpu,verify -S %s
; DEFINE: %{replay} = %{pass} -inputgen-gpu-image=replay
; DEFINE: %{reject} = FileCheck %s --implicit-check-not=@__ig_
; RUN: %if amdgpu-registered-target %{ %{pass} -mtriple=amdgcn-amd-amdhsa -inputgen-gpu-entry-function=atomic_vector_store 2>&1 | %{reject} --check-prefix=ATOMIC %}
; RUN: %if nvptx-registered-target %{ %{pass} -mtriple=nvptx64-nvidia-cuda -inputgen-gpu-entry-function=atomic_vector_store 2>&1 | %{reject} --check-prefix=ATOMIC %}
; RUN: %if amdgpu-registered-target %{ %{replay} -mtriple=amdgcn-amd-amdhsa -inputgen-gpu-entry-function=atomic_vector_store 2>&1 | %{reject} --check-prefix=ATOMIC %}
; RUN: %if nvptx-registered-target %{ %{replay} -mtriple=nvptx64-nvidia-cuda -inputgen-gpu-entry-function=atomic_vector_store 2>&1 | %{reject} --check-prefix=ATOMIC %}
; RUN: %if amdgpu-registered-target %{ %{pass} -mtriple=amdgcn-amd-amdhsa -inputgen-gpu-entry-function=bfloat_vector_load 2>&1 | %{reject} --check-prefix=BFLOAT %}
; RUN: %if nvptx-registered-target %{ %{pass} -mtriple=nvptx64-nvidia-cuda -inputgen-gpu-entry-function=bfloat_vector_load 2>&1 | %{reject} --check-prefix=BFLOAT %}
; RUN: %if amdgpu-registered-target %{ %{replay} -mtriple=amdgcn-amd-amdhsa -inputgen-gpu-entry-function=bfloat_vector_load 2>&1 | %{reject} --check-prefix=BFLOAT %}
; RUN: %if nvptx-registered-target %{ %{replay} -mtriple=nvptx64-nvidia-cuda -inputgen-gpu-entry-function=bfloat_vector_load 2>&1 | %{reject} --check-prefix=BFLOAT %}

; ATOMIC: warning: InputGen GPU {{.*}}'atomic_vector_store'
; BFLOAT: warning: InputGen GPU {{.*}}'bfloat_vector_load'

define void @atomic_vector_store(ptr %p) {
  store atomic <2 x i32> zeroinitializer, ptr %p monotonic, align 8
  ret void
}

define i1 @bfloat_vector_load(ptr addrspace(1) %p) {
  %v = load <2 x bfloat>, ptr addrspace(1) %p, align 4
  %x = extractelement <2 x bfloat> %v, i32 1
  %nonzero = fcmp une bfloat %x, 0.0
  ret i1 %nonzero
}
