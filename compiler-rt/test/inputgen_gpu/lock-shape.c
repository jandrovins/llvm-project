// The runtime's lock cannot hang a warp or wavefront that runs in lockstep:
// the lanes take turns (a loop over the active-lane mask, one lane at a time
// inside it), the turn's lane takes the lock alone with a device-scope
// acquire exchange, reading it while it is held and exchanging again once it
// is free, and it releases the lock before the turn loop's latch, so no lane
// leaves the turn loop holding it. Checked on the compiled runtime for NVIDIA before
// Volta (sm_60, lockstep warps, PTX 6.4 for activemask; its acquire is the
// exchange then a fence), sm_120 (PTX 8.7, its first version, so the check does
// not depend on the CUDA installation), and AMDGPU's gfx90a (wave64), whose IR
// any build can produce. The PTX checks need the NVPTX backend, which a build
// for AMDGPU alone lacks.
// In its turn, a lane first tries the unlocked path once more (tryUnlocked,
// which waits for nothing), and takes the lock only if that does not serve it.
// The unlocked first touch (claimOneWord) claims one mark word with a
// 64-bit, device-scope acquire-release compare-and-swap on its global address,
// and either publishes or gives back its bytes with a release xor of that word;
// between them it calls the draw and writes its own bytes, and never reads a
// mark word again, so it waits for nothing (the loops there write the access's
// bytes). On sm_60 the acquire and release are fences around the atomics; the
// one after the compare-and-swap is checked.
// The checks name blocks, whose names a compiler built without assertions
// drops unless told to keep them.
// RUN: %if inputgen-gpu-nvptx-backend %{ %inputgen-gpu-cc --target=nvptx64-nvidia-cuda -march=sm_60 -Xclang -target-feature -Xclang +ptx64 -std=gnu11 -O2 -ffreestanding -nogpulib -nostdlibinc -fconvergent-functions -fno-discard-value-names -S %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o - | FileCheck %s --check-prefixes=PTX,SM60 %}
// RUN: %if inputgen-gpu-nvptx-backend %{ %inputgen-gpu-cc --target=nvptx64-nvidia-cuda -march=sm_120 -Xclang -target-feature -Xclang +ptx87 -std=gnu11 -O2 -ffreestanding -nogpulib -nostdlibinc -fconvergent-functions -fno-discard-value-names -S %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o - | FileCheck %s --check-prefixes=PTX,SM120 %}
// RUN: %inputgen-gpu-cc --target=amdgcn-amd-amdhsa -mcpu=gfx90a -std=gnu11 -O2 -ffreestanding -nogpulib -nostdlibinc -fconvergent-functions -fno-discard-value-names -S -emit-llvm %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o - | FileCheck %s --check-prefix=AMDGPU
// RUN: %inputgen-gpu-cc --target=amdgcn-amd-amdhsa -mcpu=gfx90a -std=gnu11 -O2 -ffreestanding -nogpulib -nostdlibinc -fconvergent-functions -fno-discard-value-names -S -emit-llvm %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o - | FileCheck %s --check-prefix=AMDCLAIM
// REQUIRES: inputgen-gpu-host-test

// PTX-LABEL: .func{{.*}}locked(
// PTX: activemask.b32
// PTX: mov.u32 {{.*}}%laneid;
// PTX: // %serve.exit
// SM60-NEXT: // in Loop: Header=[[LOOP:BB[0-9_]+]] Depth=1
// SM60-NEXT: membar.gl;
// SM60-NEXT: st.volatile.global.b32 [{{%rd[0-9]+}}], 0;
// SM120-NEXT: // in Loop: Header=[[LOOP:BB[0-9_]+]] Depth=1
// SM120-NEXT: st.release.gpu.global.b32 [{{%rd[0-9]+}}], 0;
// PTX-NEXT: // %for.inc
// PTX-NEXT: // in Loop: Header=[[LOOP]] Depth=1
// PTX: // %for.body
// PTX-NEXT: // =>This Loop Header: Depth=1
// PTX-NEXT: // Child Loop [[SPIN:BB[0-9_]+]] Depth 2
// PTX: // %if.then
// PTX-NEXT: // in Loop: Header=[[LOOP]] Depth=1
// PTX: call.uni (retval0), tryUnlocked,
// PTX: // %if.else
// PTX-NEXT: // in Loop: Header=[[LOOP]] Depth=1
// SM60-NEXT: atom.gpu.global.exch.b32 {{%r[0-9]+}}, [{{%rd[0-9]+}}], 1;
// SM60-NEXT: membar.gl;
// SM120-NEXT: atom.acquire.gpu.global.exch.b32 {{%r[0-9]+}}, [{{%rd[0-9]+}}], 1;
// PTX: $L__[[SPIN]]:{{ +}}// %do.body.i
// PTX-NEXT: // Parent Loop [[LOOP]] Depth=1
// PTX-NEXT: // =>  This Inner Loop Header: Depth=2
// SM60-NEXT: ld.volatile.global.b32 {{%r[0-9]+}}, [{{%rd[0-9]+}}];
// SM120-NEXT: ld.relaxed.gpu.global.b32 {{%r[0-9]+}}, [{{%rd[0-9]+}}];
// PTX: // %do.end.i
// PTX-NEXT: // in Loop: Header=[[SPIN]] Depth=2
// SM60-NEXT: atom.gpu.global.exch.b32 {{%r[0-9]+}}, [{{%rd[0-9]+}}], 1;
// SM60-NEXT: membar.gl;
// SM120-NEXT: atom.acquire.gpu.global.exch.b32 {{%r[0-9]+}}, [{{%rd[0-9]+}}], 1;
// PTX: // %takeLock.exit

// AMDGPU-LABEL: define internal {{.*}}@locked(
// AMDGPU: call {{.*}}i64 @llvm.amdgcn.ballot.i64(i1 true)
// AMDGPU: call {{.*}}i32 @llvm.amdgcn.mbcnt.lo(
// AMDGPU: call {{.*}}i32 @llvm.amdgcn.mbcnt.hi(
// AMDGPU: {{^}}if.then:
// AMDGPU-NEXT: call fastcc i32 @tryUnlocked(
// AMDGPU: {{^}}if.else:
// AMDGPU-NEXT: atomicrmw xchg ptr addrspace(1) [[LOCK:%[A-Za-z0-9.]+]], i32 1 syncscope("agent") acquire
// AMDGPU: {{^}}do.body.i:
// AMDGPU-NEXT: load atomic i32, ptr addrspace(1) [[LOCK]] syncscope("agent") monotonic
// AMDGPU: {{^}}do.end.i:
// AMDGPU-NEXT: atomicrmw xchg ptr addrspace(1) [[LOCK]], i32 1 syncscope("agent") acquire
// AMDGPU: {{^}}serve.exit:
// AMDGPU-NOT: {{^[a-z.]+:}}
// AMDGPU: store atomic i32 0, ptr addrspace(1) [[LOCK]] syncscope("agent") release
// AMDGPU-NEXT: br label %for.inc

// PTX-LABEL: .func{{.*}}claimOneWord(
// SM60: atom.gpu.global.cas.b64 {{%rd[0-9]+}}, [[[WORD:%rd[0-9]+]]], {{%rd[0-9]+}}, {{%rd[0-9]+}};
// SM60: membar.gl;
// SM120: atom.acq_rel.gpu.global.cas.b64 {{%rd[0-9]+}}, [[[WORD:%rd[0-9]+]]], {{%rd[0-9]+}}, {{%rd[0-9]+}};
// PTX-NOT: ld.{{.*}}[[[WORD]]]
// PTX: call.uni (retval0), generatedBits,
// PTX-NOT: ld.{{.*}}[[[WORD]]]
// SM60: atom.gpu.global.xor.b64 {{%rd[0-9]+}}, [[[WORD]]], {{%rd[0-9]+}};
// SM120: atom.release.gpu.global.xor.b64 {{%rd[0-9]+}}, [[[WORD]]], {{%rd[0-9]+}};
// PTX-NOT: ld.{{.*}}[[[WORD]]]
// SM60: atom.gpu.global.xor.b64 {{%rd[0-9]+}}, [[[WORD]]], {{%rd[0-9]+}};
// SM120: atom.release.gpu.global.xor.b64 {{%rd[0-9]+}}, [[[WORD]]], {{%rd[0-9]+}};
// PTX: {{^}}}

// AMDCLAIM-LABEL: define internal {{.*}}@claimOneWord(
// AMDCLAIM: cmpxchg ptr addrspace(1) [[WORD:%[A-Za-z0-9.]+]], i64 %Value, i64 {{%[A-Za-z0-9.]+}} syncscope("agent") acq_rel acquire
// AMDCLAIM-NOT: load {{.*}}[[WORD]]
// AMDCLAIM: atomicrmw xor ptr addrspace(1) [[WORD]], i64 {{%[A-Za-z0-9.]+}} syncscope("agent") release
// AMDCLAIM-NOT: load {{.*}}[[WORD]]
// AMDCLAIM: {{^}}}
