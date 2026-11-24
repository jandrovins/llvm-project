// The three memory callbacks take the lock only on the branch where tryDecided
// returned null: an access with every byte decided never reaches `locked`, so
// the lanes of a warp or wavefront that take it are the slow lanes, whatever the
// compiler does with the mask of active lanes inside it. Checked on the
// compiled runtime for NVIDIA before Volta (sm_60), sm_120 and AMDGPU's gfx90a.
// The checks name values and blocks, which a compiler built without assertions
// drops unless told to keep them (-fno-discard-value-names).
// RUN: %inputgen-gpu-cc --target=nvptx64-nvidia-cuda -march=sm_60 -Xclang -target-feature -Xclang +ptx64 -std=gnu11 -O2 -ffreestanding -nogpulib -nostdlibinc -fconvergent-functions -fno-discard-value-names -S -emit-llvm %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o - | FileCheck %s --check-prefix=IR
// RUN: %inputgen-gpu-cc --target=nvptx64-nvidia-cuda -march=sm_120 -std=gnu11 -O2 -ffreestanding -nogpulib -nostdlibinc -fconvergent-functions -fno-discard-value-names -S -emit-llvm %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o - | FileCheck %s --check-prefix=IR
// RUN: %inputgen-gpu-cc --target=amdgcn-amd-amdhsa -mcpu=gfx90a -std=gnu11 -O2 -ffreestanding -nogpulib -nostdlibinc -fconvergent-functions -fno-discard-value-names -S -emit-llvm %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o - | FileCheck %s --check-prefix=IR
// REQUIRES: inputgen-gpu-host-test

// IR-LABEL: define {{.*}}@__ig_pre_load(
// IR: call {{.*}}@tryDecided(
// IR: br i1 {{%[A-Za-z0-9.]+}}, label %[[LOAD_SLOW:[A-Za-z0-9.]+]], label
// IR: [[LOAD_SLOW]]:
// IR: call {{.*}}@locked(

// IR-LABEL: define {{.*}}@__ig_pre_store(
// IR: call {{.*}}@tryDecided(
// IR: br i1 {{%[A-Za-z0-9.]+}}, label %[[STORE_SLOW:[A-Za-z0-9.]+]], label
// IR: [[STORE_SLOW]]:
// IR: call {{.*}}@locked(

// IR-LABEL: define {{.*}}@__ig_pre_memset(
// IR: call {{.*}}@tryDecided(
// IR: br i1 {{%[A-Za-z0-9.]+}}, label %[[SET_SLOW:[A-Za-z0-9.]+]], label
// IR: [[SET_SLOW]]:
// IR: call {{.*}}@locked(
