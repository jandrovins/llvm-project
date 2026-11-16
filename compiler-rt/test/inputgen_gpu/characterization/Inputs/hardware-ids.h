// Substitute only the hardware register reads when compiling the real runtime
// for host execution. The test supplies IDs; the runtime maps them to slices.
#ifdef __cplusplus
extern "C" {
#endif
unsigned inputgen_test_team(void);
unsigned inputgen_test_thread(void);
#ifdef __cplusplus
}
#endif
#define __builtin_amdgcn_workgroup_id_x inputgen_test_team
#define __builtin_amdgcn_workitem_id_x inputgen_test_thread
#define __nvvm_read_ptx_sreg_ctaid_x inputgen_test_team
#define __nvvm_read_ptx_sreg_tid_x inputgen_test_thread
// The runtime reads all three dimensions; these tests launch in X only.
static inline unsigned inputgen_test_zero(void) { return 0; }
#define __builtin_amdgcn_workgroup_id_y inputgen_test_zero
#define __builtin_amdgcn_workgroup_id_z inputgen_test_zero
#define __builtin_amdgcn_workitem_id_y inputgen_test_zero
#define __builtin_amdgcn_workitem_id_z inputgen_test_zero
#define __nvvm_read_ptx_sreg_ctaid_y inputgen_test_zero
#define __nvvm_read_ptx_sreg_ctaid_z inputgen_test_zero
#define __nvvm_read_ptx_sreg_tid_y inputgen_test_zero
#define __nvvm_read_ptx_sreg_tid_z inputgen_test_zero
