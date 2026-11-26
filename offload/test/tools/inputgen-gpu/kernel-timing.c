// --time-kernels prints each kernel launch's GPU time to standard error, one
// line per launch, naming the kernel and the entry function, and changes
// nothing else: standard output and the record are the same as without it,
// and without it standard error is empty. A program without input globals has
// no setup kernel in the generate image, so generate and replay-checked launch
// only __ig_entry; replay launches __ig_replay_setup and __ig_replay_entry.
//
// RUN: %inputgen-gpu-build read -O2 %s %t
// RUN: %inputgen-gpu-build grow -O2 %s %t.grow
//
// RUN: %inputgen-gpu --help | FileCheck %s --check-prefix=HELP
//
// RUN: %inputgen-gpu generate %t.generate --inputgen-data=%t.record > %t.plain.gen 2> %t.plain.gen.err
// RUN: count 0 < %t.plain.gen.err
// RUN: cp %t.record %t.plain.record
// RUN: %inputgen-gpu generate %t.generate --inputgen-data=%t.record --time-kernels > %t.timed.gen 2> %t.timed.gen.err
// RUN: cmp %t.plain.gen %t.timed.gen
// RUN: cmp %t.plain.record %t.record
// RUN: FileCheck %s --check-prefix=ENTRY --match-full-lines --implicit-check-not=llvm-inputgen-gpu < %t.timed.gen.err
//
// RUN: %inputgen-gpu replay %t.replay --inputgen-data=%t.record > %t.plain.rep 2> %t.plain.rep.err
// RUN: count 0 < %t.plain.rep.err
// RUN: %inputgen-gpu replay %t.replay --inputgen-data=%t.record --time-kernels > %t.timed.rep 2> %t.timed.rep.err
// RUN: cmp %t.plain.rep %t.timed.rep
// RUN: FileCheck %s --check-prefix=REPLAY --match-full-lines --implicit-check-not=llvm-inputgen-gpu < %t.timed.rep.err
//
// RUN: %inputgen-gpu replay-checked %t.generate --inputgen-data=%t.record > %t.plain.chk 2> %t.plain.chk.err
// RUN: count 0 < %t.plain.chk.err
// RUN: %inputgen-gpu replay-checked %t.generate --inputgen-data=%t.record --time-kernels > %t.timed.chk 2> %t.timed.chk.err
// RUN: cmp %t.plain.chk %t.timed.chk
// RUN: FileCheck %s --check-prefix=ENTRY --match-full-lines --implicit-check-not=llvm-inputgen-gpu < %t.timed.chk.err
//
// A run that runs out of memory says so on its line, and whether generation
// runs again; every launch of every run has a line, and a relaunched run's
// line says which relaunch it is and why, and no other line is printed.
// read's object does not fit a pool of one object that is also the largest
// (error 8), so the objects shrink; grow reads past its object's first piece,
// which grows in the launch, with no relaunch; straddle reads a packed field
// across two pieces of an object apart in the pool (error 9).
// RUN: %inputgen-gpu-build straddle -O2 %s %t.straddle
// RUN: %inputgen-gpu generate %t.generate --pool-bytes=1024 --max-pool-bytes=1024 --inputgen-data=%t.pool --time-kernels 2>&1 > /dev/null | FileCheck %s --check-prefix=POOL --match-full-lines --implicit-check-not=llvm-inputgen-gpu
// RUN: %inputgen-gpu generate %t.grow.generate --inputgen-data=%t.grow.record > %t.grow.plain 2> %t.grow.plain.err
// RUN: %inputgen-gpu generate %t.grow.generate --inputgen-data=%t.grow.record --time-kernels > %t.grow.timed 2> %t.grow.timed.err
// RUN: cmp %t.grow.plain %t.grow.timed
// RUN: FileCheck %s --check-prefix=GROWN --match-full-lines --implicit-check-not=llvm-inputgen-gpu < %t.grow.timed.err
// RUN: %inputgen-gpu generate %t.straddle.generate --inputgen-data=%t.straddle.record --time-kernels 2>&1 > /dev/null | FileCheck %s --check-prefix=OBJECTS --match-full-lines --implicit-check-not=llvm-inputgen-gpu
// A replay runs once, whatever the generation that made its record did.
// RUN: %inputgen-gpu replay %t.grow.replay --inputgen-data=%t.grow.record --time-kernels 2>&1 > /dev/null | FileCheck %s --check-prefix=REPLAY-GROW --match-full-lines --implicit-check-not=llvm-inputgen-gpu
// When nothing within the largest pool gets further, here a pool of 16 bytes
// that holds only the arguments' object, the run that runs out is not
// relaunched, and fails as without the option.
// RUN: %not %inputgen-gpu generate %t.generate --object-bytes=16 --pool-bytes=16 --max-pool-bytes=16 --inputgen-data=%t.limit --time-kernels 2>&1 | FileCheck %s --check-prefix=LIMIT --match-full-lines --implicit-check-not=llvm-inputgen-gpu
//
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
//
// HELP: --time-kernels {{.*}}GPU time
//
// ENTRY: llvm-inputgen-gpu: kernel '__ig_entry' of 'read' took {{[0-9]+[.][0-9][0-9][0-9]}} ms
//
// REPLAY:      llvm-inputgen-gpu: kernel '__ig_replay_setup' of 'read' took {{[0-9]+[.][0-9][0-9][0-9]}} ms
// REPLAY-NEXT: llvm-inputgen-gpu: kernel '__ig_replay_entry' of 'read' took {{[0-9]+[.][0-9][0-9][0-9]}} ms
//
// POOL:      llvm-inputgen-gpu: kernel '__ig_entry' of 'read' took {{[0-9]+[.][0-9][0-9][0-9]}} ms (out of memory: the pool ran out; relaunching)
// POOL-NEXT: llvm-inputgen-gpu: the pool of 1024 bytes ran out; generating again with objects of 64 bytes in a pool of 1024 bytes
// POOL-NEXT: llvm-inputgen-gpu: kernel '__ig_entry' of 'read' took {{[0-9]+[.][0-9][0-9][0-9]}} ms (relaunch 1: the pool ran out)
//
// GROWN: llvm-inputgen-gpu: kernel '__ig_entry' of 'grow' took {{[0-9]+[.][0-9][0-9][0-9]}} ms
//
// OBJECTS:      llvm-inputgen-gpu: kernel '__ig_entry' of 'straddle' took {{[0-9]+[.][0-9][0-9][0-9]}} ms (out of memory: an access across pieces; relaunching)
// OBJECTS-NEXT: llvm-inputgen-gpu: an access across two pieces needs objects of 1104 bytes; generating again with objects of 1048576 bytes in a pool of 16777216 bytes
// OBJECTS-NEXT: llvm-inputgen-gpu: kernel '__ig_entry' of 'straddle' took {{[0-9]+[.][0-9][0-9][0-9]}} ms (relaunch 1: an access across pieces)
//
// REPLAY-GROW:      llvm-inputgen-gpu: kernel '__ig_replay_setup' of 'grow' took {{[0-9]+[.][0-9][0-9][0-9]}} ms
// REPLAY-GROW-NEXT: llvm-inputgen-gpu: kernel '__ig_replay_entry' of 'grow' took {{[0-9]+[.][0-9][0-9][0-9]}} ms
//
// LIMIT:      llvm-inputgen-gpu: kernel '__ig_entry' of 'read' took {{[0-9]+[.][0-9][0-9][0-9]}} ms (out of memory: the pool ran out)
// LIMIT-NEXT: llvm-inputgen-gpu: error: device GPU thread 0 reported InputGen factory error 8: the objects need more than the largest pool, 16 bytes; raise --max-pool-bytes

int read(int *P) { return *P; }

int grow(int *P) { return P[300]; }

// A's field at 1023 is a packed short. B takes the pool after A's first piece,
// so the piece A grows by when it reads its byte at 1100 lies apart from it.
struct __attribute__((packed)) Packed {
  char Pad[1023];
  short Field;
  char Far[100];
};
int straddle(volatile struct Packed *A, volatile int *B) {
  int Value = B[0];
  Value += A->Far[77];
  return Value + A->Field;
}

