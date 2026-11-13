// The linear GPU thread index in the X dimension, for kernels that select their
// work the way CUDA code does with blockIdx.x * blockDim.x + threadIdx.x, and a
// barrier for the threads of a team.

#ifndef INPUTGEN_GPU_TEST_GPU_THREAD_ID_H
#define INPUTGEN_GPU_TEST_GPU_THREAD_ID_H

// GPU_TEAM_BARRIER() waits for every thread of the team, as __syncthreads().
#if defined(__AMDGCN__)
#define GPU_TEAM_ID() ((long)__builtin_amdgcn_workgroup_id_x())
#define GPU_THREAD_ID() ((long)__builtin_amdgcn_workitem_id_x())
#define GPU_TEAM_BARRIER() __builtin_amdgcn_s_barrier()
#elif defined(__NVPTX__)
#define GPU_TEAM_ID() ((long)__nvvm_read_ptx_sreg_ctaid_x())
#define GPU_THREAD_ID() ((long)__nvvm_read_ptx_sreg_tid_x())
#define GPU_TEAM_BARRIER() __nvvm_bar_sync(0)
#else
#error "unsupported InputGen GPU test target"
#endif

#endif
