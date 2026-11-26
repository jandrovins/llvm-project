// The three memory callbacks serve a request through one loop: an unlocked
// attempt (tryUnlocked), again only when it says another thread is deciding a
// byte it needs (1), and the lock only when it says the request needs it (any
// result but 0 and 1). The attempt is a call: the loop's only way back is after
// it returns, so on hardware that runs a warp or wavefront in lockstep a lane
// never waits again while a lane of its own is masked off in the middle of an
// attempt, and the lanes that reach `locked` are the slow lanes, whatever the
// compiler does with the mask of active lanes inside it. On NVIDIA, the lanes
// that entered the callback (activemask) rejoin after it (bar.warp.sync), so
// the program's own access after the callback runs as its code would. Checked
// on the compiled runtime for NVIDIA before Volta (sm_60), sm_120 and AMDGPU's
// gfx90a; the loop is the `while` loop of dispatch. Both NVIDIA lines name a PTX version, which activemask needs, so that
// they pass where clang finds no CUDA installation to take a default from. The
// checks name values and blocks, which a compiler built without assertions
// drops unless told to keep them (-fno-discard-value-names).
// RUN: %inputgen-gpu-cc --target=nvptx64-nvidia-cuda -march=sm_60 -Xclang -target-feature -Xclang +ptx64 -std=gnu11 -O2 -ffreestanding -nogpulib -nostdlibinc -fconvergent-functions -fno-discard-value-names -S -emit-llvm %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o - | FileCheck %s --check-prefixes=IR,NV
// RUN: %inputgen-gpu-cc --target=nvptx64-nvidia-cuda -march=sm_120 -Xclang -target-feature -Xclang +ptx87 -std=gnu11 -O2 -ffreestanding -nogpulib -nostdlibinc -fconvergent-functions -fno-discard-value-names -S -emit-llvm %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o - | FileCheck %s --check-prefixes=IR,NV
// RUN: %inputgen-gpu-cc --target=amdgcn-amd-amdhsa -mcpu=gfx90a -std=gnu11 -O2 -ffreestanding -nogpulib -nostdlibinc -fconvergent-functions -fno-discard-value-names -S -emit-llvm %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o - | FileCheck %s --check-prefix=IR
// REQUIRES: inputgen-gpu-host-test

// IR-LABEL: define {{.*}}@__ig_pre_load(
// NV: [[LOAD_M:%[A-Za-z0-9.]+]] = tail call i32 @llvm.nvvm.activemask()
// IR: {{^}}[[LOAD_LOOP:while.cond[A-Za-z0-9.]*]]:{{ +}}; preds = {{.*}}%[[LOAD_LOOP]]{{(,|$)}}
// IR-NEXT: [[LOAD_R:%[A-Za-z0-9.]+]] = call {{.*}}@tryUnlocked(
// IR-NEXT: switch i32 [[LOAD_R]], label %[[LOAD_SLOW:[A-Za-z0-9.]+]] [
// IR-NEXT: i32 1, label %[[LOAD_LOOP]]
// IR-NEXT: i32 0, label %
// IR: [[LOAD_SLOW]]:
// IR-NEXT: call {{.*}}@locked(
// NV: call void @llvm.nvvm.bar.warp.sync(i32 [[LOAD_M]])

// IR-LABEL: define {{.*}}@__ig_pre_store(
// NV: [[STORE_M:%[A-Za-z0-9.]+]] = tail call i32 @llvm.nvvm.activemask()
// IR: {{^}}[[STORE_LOOP:while.cond[A-Za-z0-9.]*]]:{{ +}}; preds = {{.*}}%[[STORE_LOOP]]{{(,|$)}}
// IR-NEXT: [[STORE_R:%[A-Za-z0-9.]+]] = call {{.*}}@tryUnlocked(
// IR-NEXT: switch i32 [[STORE_R]], label %[[STORE_SLOW:[A-Za-z0-9.]+]] [
// IR-NEXT: i32 1, label %[[STORE_LOOP]]
// IR-NEXT: i32 0, label %
// IR: [[STORE_SLOW]]:
// IR-NEXT: call {{.*}}@locked(
// NV: call void @llvm.nvvm.bar.warp.sync(i32 [[STORE_M]])

// IR-LABEL: define {{.*}}@__ig_memset(
// NV: [[SET_M:%[A-Za-z0-9.]+]] = tail call i32 @llvm.nvvm.activemask()
// IR: {{^}}[[SET_LOOP:while.cond[A-Za-z0-9.]*]]:{{ +}}; preds = {{.*}}%[[SET_LOOP]]{{(,|$)}}
// IR-NEXT: [[SET_R:%[A-Za-z0-9.]+]] = call {{.*}}@tryUnlocked(
// IR-NEXT: switch i32 [[SET_R]], label %[[SET_SLOW:[A-Za-z0-9.]+]] [
// IR-NEXT: i32 1, label %[[SET_LOOP]]
// IR-NEXT: i32 0, label %
// IR: [[SET_SLOW]]:
// IR-NEXT: call {{.*}}@locked(
// NV: call void @llvm.nvvm.bar.warp.sync(i32 [[SET_M]])
