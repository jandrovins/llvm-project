; Keep the vector operations on stack and shared memory in both images.
; Use the alloca address space from each target's inferred data layout.
; The native replay path must also preserve the program's vector access to
; input. That check allows the current admission diagnostic and works once
; the entry can be replayed.
; REQUIRES: amdgpu-registered-target || nvptx-registered-target
; DEFINE: %{pass} = opt -passes=inputgen-gpu,verify -S %s
; DEFINE: %{replay} = %{pass} -inputgen-gpu-image=replay
; RUN: %if amdgpu-registered-target %{ %{pass} -mtriple=amdgcn-amd-amdhsa -inputgen-gpu-entry-function=never_input 2>&1 | FileCheck %s --check-prefixes=NEVER,GENERATE --implicit-check-not=warning: %}
; RUN: %if nvptx-registered-target %{ %{pass} -mtriple=nvptx64-nvidia-cuda -inputgen-gpu-entry-function=never_input 2>&1 | FileCheck %s --check-prefixes=NEVER,GENERATE --implicit-check-not=warning: %}
; RUN: %if amdgpu-registered-target %{ %{replay} -mtriple=amdgcn-amd-amdhsa -inputgen-gpu-entry-function=never_input 2>&1 | FileCheck %s --check-prefixes=NEVER,REPLAY --implicit-check-not=warning: %}
; RUN: %if nvptx-registered-target %{ %{replay} -mtriple=nvptx64-nvidia-cuda -inputgen-gpu-entry-function=never_input 2>&1 | FileCheck %s --check-prefixes=NEVER,REPLAY --implicit-check-not=warning: %}
; RUN: %if amdgpu-registered-target %{ %{replay} -mtriple=amdgcn-amd-amdhsa -inputgen-gpu-entry-function=maybe_input | FileCheck %s --check-prefix=INPUT %}
; RUN: %if nvptx-registered-target %{ %{replay} -mtriple=nvptx64-nvidia-cuda -inputgen-gpu-entry-function=maybe_input | FileCheck %s --check-prefix=INPUT %}

@shared = internal addrspace(3) global <2 x i32> undef, align 8

define i32 @never_input(i32 %x) {
; NEVER-LABEL: define i32 @never_input(
; NEVER-NOT: call {{.*}} @__ig_pre_
; NEVER: store <2 x i32> %pair, ptr{{( addrspace\(5\))?}} %slot, align 8
; NEVER-NEXT: %local = load <2 x i32>, ptr{{( addrspace\(5\))?}} %slot, align 8
; NEVER-NEXT: store volatile <2 x i32> %local, ptr addrspace(3) @shared, align 8
; NEVER-NEXT: %value = load volatile <2 x i32>, ptr addrspace(3) @shared, align 8
; NEVER-NEXT: %result = extractelement <2 x i32> %value, i32 0
; NEVER-NEXT: ret i32 %result
  %slot = alloca <2 x i32>, align 8, addrspace("A")
  %pair = insertelement <2 x i32> zeroinitializer, i32 %x, i32 0
  store <2 x i32> %pair, ptr addrspace("A") %slot, align 8
  %local = load <2 x i32>, ptr addrspace("A") %slot, align 8
  store volatile <2 x i32> %local, ptr addrspace(3) @shared, align 8
  %value = load volatile <2 x i32>, ptr addrspace(3) @shared, align 8
  %result = extractelement <2 x i32> %value, i32 0
  ret i32 %result
}

define void @maybe_input(ptr %field) {
; INPUT-LABEL: define void @maybe_input(ptr %field) {
; INPUT-NEXT: %data = load ptr addrspace(1), ptr %field, align 8
; INPUT-NEXT: %value = load <2 x i32>, ptr addrspace(1) %data, align 8
; INPUT-NEXT: %updated = add <2 x i32> %value, splat (i32 1)
; INPUT-NEXT: store <2 x i32> %updated, ptr addrspace(1) %data, align 8
; INPUT-NEXT: ret void
  %data = load ptr addrspace(1), ptr %field, align 8
  %value = load <2 x i32>, ptr addrspace(1) %data, align 8
  %updated = add <2 x i32> %value, splat (i32 1)
  store <2 x i32> %updated, ptr addrspace(1) %data, align 8
  ret void
}

; GENERATE: define {{amdgpu_kernel|ptx_kernel}} void @__ig_entry(
; REPLAY: define {{amdgpu_kernel|ptx_kernel}} void @__ig_replay_entry(
