// What the test kernels need of the GPU, for both targets: the team and thread
// IDs in the X dimension, for kernels that select their work the way CUDA code
// does with blockIdx.x * blockDim.x + threadIdx.x; the team size and count; the
// lane of a thread in its warp or wavefront and the width of one; a ballot and
// a shuffle across it; a fence for the whole device; and a barrier for the
// threads of a team.

#ifndef INPUTGEN_GPU_TEST_GPU_THREAD_ID_H
#define INPUTGEN_GPU_TEST_GPU_THREAD_ID_H

// GPU_TEAM_BARRIER() waits for every thread of the team, as __syncthreads(),
// and orders their memory accesses around it. GPU_BALLOT(P) gives a bit per
// lane where P holds, GPU_SHFL_IDX(V, L) the value V of lane L; every lane of
// the warp or wavefront must reach them, as with a full mask in CUDA. On NVIDIA
// they name the whole warp rather than the lanes active at the call, since the
// lanes may not have reconverged after a branch or the runtime's callbacks, and
// the .sync forms wait for the lanes they name.
#if defined(__AMDGCN__)
#define GPU_TEAM_ID() ((long)__builtin_amdgcn_workgroup_id_x())
#define GPU_THREAD_ID() ((long)__builtin_amdgcn_workitem_id_x())
#define GPU_TEAM_SIZE() ((long)__builtin_amdgcn_workgroup_size_x())
#define GPU_NUM_TEAMS()                                                        \
  ((long)(__builtin_amdgcn_grid_size_x() / __builtin_amdgcn_workgroup_size_x()))
#define GPU_LANE_ID()                                                          \
  ((int)__builtin_amdgcn_mbcnt_hi(~0u, __builtin_amdgcn_mbcnt_lo(~0u, 0u)))
#define GPU_WARP_SIZE() ((int)__builtin_amdgcn_wavefrontsize())
#define GPU_BALLOT(P) ((unsigned long long)__builtin_amdgcn_ballot_w64(P))
#define GPU_SHFL_IDX(V, L) __builtin_amdgcn_ds_bpermute((L) << 2, (V))
#define GPU_DEVICE_FENCE() __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "agent")
#define GPU_TEAM_BARRIER()                                                     \
  do {                                                                         \
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");                     \
    __builtin_amdgcn_s_barrier();                                              \
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");                     \
  } while (0)
#elif defined(__NVPTX__)
#define GPU_TEAM_ID() ((long)__nvvm_read_ptx_sreg_ctaid_x())
#define GPU_THREAD_ID() ((long)__nvvm_read_ptx_sreg_tid_x())
#define GPU_TEAM_SIZE() ((long)__nvvm_read_ptx_sreg_ntid_x())
#define GPU_NUM_TEAMS() ((long)__nvvm_read_ptx_sreg_nctaid_x())
#define GPU_LANE_ID() ((int)__nvvm_read_ptx_sreg_laneid())
#define GPU_WARP_SIZE() 32
#define GPU_BALLOT(P)                                                          \
  ((unsigned long long)__nvvm_vote_ballot_sync(0xffffffffu, (P)))
#define GPU_SHFL_IDX(V, L) __nvvm_shfl_sync_idx_i32(0xffffffffu, (V), (L), 31)
#define GPU_DEVICE_FENCE() __nvvm_membar_gl()
#define GPU_TEAM_BARRIER() __nvvm_bar_sync(0)
#else
#error "unsupported InputGen GPU test target"
#endif

#endif
