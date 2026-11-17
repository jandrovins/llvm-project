// Observe the hardware launch dimensions, rather than inferring them only from
// a count of result lines. Also check every linear thread ID exactly once.
// RUN: %inputgen-gpu-build geometry -O2 %s %t
// RUN: %inputgen-gpu generate --seed=0 %t.generate --num-teams=3 --num-threads=4 --inputgen-data=%t.record > %t.generate.out
// RUN: FileCheck %s --check-prefix=GEN < %t.generate.out
// RUN: %inputgen-gpu replay-checked %t.generate --num-teams=1 --num-threads=1 --object-bytes=7 --objects-per-thread=0 --inputgen-data=%t.record > %t.replay.out
// RUN: FileCheck %s --check-prefix=REP < %t.replay.out
// REQUIRES: nvptx64-nvidia-cuda, inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
//
// GEN: serialized input = {{.*}}.record
// GEN-NEXT: result[0] = 0{{$}}
// GEN-NEXT: result[1] = 1{{$}}
// GEN-NEXT: result[2] = 2{{$}}
// GEN-NEXT: result[3] = 3{{$}}
// GEN-NEXT: result[4] = 4{{$}}
// GEN-NEXT: result[5] = 5{{$}}
// GEN-NEXT: result[6] = 6{{$}}
// GEN-NEXT: result[7] = 7{{$}}
// GEN-NEXT: result[8] = 8{{$}}
// GEN-NEXT: result[9] = 9{{$}}
// GEN-NEXT: result[10] = 10{{$}}
// GEN-NEXT: result[11] = 11{{$}}
// GEN-NOT: {{.}}
// REP: {{^}}replay result[0] = 0{{$}}
// REP-NEXT: replay result[1] = 1{{$}}
// REP-NEXT: replay result[2] = 2{{$}}
// REP-NEXT: replay result[3] = 3{{$}}
// REP-NEXT: replay result[4] = 4{{$}}
// REP-NEXT: replay result[5] = 5{{$}}
// REP-NEXT: replay result[6] = 6{{$}}
// REP-NEXT: replay result[7] = 7{{$}}
// REP-NEXT: replay result[8] = 8{{$}}
// REP-NEXT: replay result[9] = 9{{$}}
// REP-NEXT: replay result[10] = 10{{$}}
// REP-NEXT: replay result[11] = 11{{$}}
// REP-NOT: {{.}}

unsigned geometry(void) {
  if (__nvvm_read_ptx_sreg_nctaid_x() != 3 ||
      __nvvm_read_ptx_sreg_ntid_x() != 4 ||
      __nvvm_read_ptx_sreg_nctaid_y() != 1 ||
      __nvvm_read_ptx_sreg_nctaid_z() != 1 ||
      __nvvm_read_ptx_sreg_ntid_y() != 1 ||
      __nvvm_read_ptx_sreg_ntid_z() != 1 ||
      __nvvm_read_ptx_sreg_ctaid_y() != 0 ||
      __nvvm_read_ptx_sreg_ctaid_z() != 0 ||
      __nvvm_read_ptx_sreg_tid_y() != 0 ||
      __nvvm_read_ptx_sreg_tid_z() != 0)
    return 999;
  return 4 * __nvvm_read_ptx_sreg_ctaid_x() + __nvvm_read_ptx_sreg_tid_x();
}
