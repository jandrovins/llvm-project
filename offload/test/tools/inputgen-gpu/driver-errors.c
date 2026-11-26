// The driver's option handling, and a failed generate keeping any old record.
//
// RUN: %inputgen-gpu-build read -O0 %s %t
// RUN: %inputgen-gpu-build three_arguments -O0 %s %t.three
//
// RUN: %not %inputgen-gpu record %t.generate 2>&1 | FileCheck --check-prefix=MODE %s
// RUN: %not %inputgen-gpu generate --seed=0 %t.no-such-image 2>&1 | FileCheck --check-prefix=IMAGE %s
// RUN: %not %inputgen-gpu generate --seed=0 %t.generate --object-bytes=7 2>&1 | FileCheck --check-prefix=LAYOUT %s
// RUN: %not %inputgen-gpu generate --seed=0 %t.generate --object-bytes=24 2>&1 | FileCheck --check-prefix=LAYOUT %s
// RUN: %not %inputgen-gpu generate --seed=0 %t.generate --max-objects=0 2>&1 | FileCheck --check-prefix=LAYOUT %s
// The pool: a nonzero multiple of 16, at least one object, and room for every
// thread's arguments, one object each; read's object needs a second object's
// room (error 8 when the largest pool is the first), and gets it in a pool of
// two.
// RUN: %not %inputgen-gpu generate --seed=0 %t.generate --pool-bytes=0 2>&1 | FileCheck --check-prefix=POOL-ZERO %s
// RUN: %not %inputgen-gpu generate --seed=0 %t.generate --pool-bytes=1032 2>&1 | FileCheck --check-prefix=LAYOUT %s
// RUN: %not %inputgen-gpu generate --seed=0 %t.generate --pool-bytes=512 2>&1 | FileCheck --check-prefix=POOL-ARGUMENTS %s
// RUN: %inputgen-gpu generate --seed=0 %t.generate --pool-bytes=2048 --num-threads=4 --inputgen-data %t.four | FileCheck --check-prefix=FOUR-THREADS %s
// RUN: %inputgen-gpu generate --seed=0 %t.generate --inputgen-data %t.shrunk --pool-bytes=1024 --max-pool-bytes=1024 2>&1 | FileCheck --check-prefix=SHRINK %s
// RUN: %inputgen-gpu --help | FileCheck %s --check-prefix=HELP
// RUN: rm -f %t.nopool
// RUN: %not %inputgen-gpu generate --seed=0 %t.generate --inputgen-data %t.nopool --object-bytes=16 --pool-bytes=16 --max-pool-bytes=16 2>&1 | FileCheck --check-prefix=POOL %s
// RUN: not test -e %t.nopool
// RUN: %inputgen-gpu generate %t.generate --inputgen-data %t.pool --pool-bytes=2048 --int-min=1000 --int-max=1000 | FileCheck --check-prefix=THOUSAND %s
// A replay reads --max-pool-bytes as the most a record may make it allocate.
// RUN: %not %inputgen-gpu replay-checked %t.generate --inputgen-data %t.pool --max-pool-bytes=16 2>&1 | FileCheck --check-prefix=REPLAY-POOL %s
// RUN: %not %inputgen-gpu replay %t.replay --inputgen-data %t.pool --max-pool-bytes=24 2>&1 | FileCheck --check-prefix=MAX-ZERO %s
// RUN: %inputgen-gpu replay %t.replay --inputgen-data %t.pool --max-pool-bytes=1040 | FileCheck --check-prefix=REPLAY-THOUSAND %s
// The largest pool: a nonzero multiple of 16, at least the pool.
// RUN: %not %inputgen-gpu generate --seed=0 %t.generate --max-pool-bytes=0 2>&1 | FileCheck --check-prefix=MAX-ZERO %s
// RUN: %not %inputgen-gpu generate --seed=0 %t.generate --max-pool-bytes=8200 2>&1 | FileCheck --check-prefix=LAYOUT %s
// RUN: %not %inputgen-gpu generate --seed=0 %t.generate --pool-bytes=4096 --max-pool-bytes=2048 2>&1 | FileCheck --check-prefix=LAYOUT %s
//
// Invalid value ranges are rejected before the image is even read.
// RUN: %not %inputgen-gpu generate %t.no-such-image --int-min=5 --int-max=4 2>&1 | FileCheck --check-prefix=INT-RANGE %s
// RUN: %not %inputgen-gpu generate %t.no-such-image --float-min=1 --float-max=0 2>&1 | FileCheck --check-prefix=FLOAT-RANGE %s
// RUN: %not %inputgen-gpu generate %t.no-such-image --float-max=1e39 2>&1 | FileCheck --check-prefix=FLOAT-RANGE %s
// An integer range need not fit a byte; an int read gets its value.
// RUN: %inputgen-gpu generate %t.generate --inputgen-data %t.thousand --int-min=1000 --int-max=1000 | FileCheck --check-prefix=THOUSAND %s
//
// Zero teams and threads mean one of each.
// RUN: %inputgen-gpu generate --seed=0 %t.generate --inputgen-data %t.zero --num-teams=0 --num-threads=0 | FileCheck --check-prefix=ONE %s
// RUN: %inputgen-gpu generate --seed=0 %t.generate --inputgen-data %t.zero3 --num-teams=0,0,0 --num-threads=0,0 | FileCheck --check-prefix=ONE %s
// Replay ignores the geometry options, so they need not even parse.
// RUN: %inputgen-gpu replay %t.replay --inputgen-data %t.zero --num-teams=abc --num-threads=1,2,3,4 --num-threads=5 | FileCheck --check-prefix=REPLAY-ONE %s
//
// A geometry is one option of at most three extents.
// RUN: %not %inputgen-gpu generate --seed=0 %t.generate --num-teams=1,1,1,1 2>&1 | FileCheck --check-prefix=TEAMS %s
// RUN: %not %inputgen-gpu generate --seed=0 %t.generate --num-threads=1,x 2>&1 | FileCheck --check-prefix=THREADS %s
// RUN: %not %inputgen-gpu generate --seed=0 %t.generate --num-teams=2 --num-teams=3 2>&1 | FileCheck --check-prefix=REPEATED %s
//
// Arguments larger than an object: 24 bytes of arguments, 16-byte objects.
// RUN: %not %inputgen-gpu generate --seed=0 %t.three.generate --inputgen-data %t.small --object-bytes=16 2>&1 | FileCheck --check-prefix=SMALL %s
// RUN: not test -e %t.small
//
// Running out of objects: no record, and an existing one is kept.
// RUN: %not %inputgen-gpu generate --seed=0 %t.generate --inputgen-data %t.none --max-objects=1 2>&1 | FileCheck --check-prefix=CAPACITY %s
// RUN: not test -e %t.none
// RUN: echo keep > %t.kept
// RUN: %not %inputgen-gpu generate --seed=0 %t.generate --inputgen-data %t.kept --max-objects=1 2>&1 | FileCheck --check-prefix=CAPACITY %s
// RUN: FileCheck --check-prefix=KEPT %s < %t.kept
//
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
//
// MODE: invalid mode 'record'; expected 'generate', 'replay' or 'replay-checked'
// IMAGE: failed to read image file
// LAYOUT: invalid InputGen factory layout
// POOL-ZERO: --pool-bytes must be a nonzero multiple of 16
// POOL-ARGUMENTS: the pool of 512 bytes cannot hold the arguments' object of 1024 bytes
// Every thread shares the one argument object, so four threads fit a pool of two
// objects.
// FOUR-THREADS: serialized input
// REPLAY-POOL: its objects need a pool of 32 bytes, more than the largest pool, 16 bytes; raise --max-pool-bytes
// REPLAY-THOUSAND: replay result[0] = 1000
// HELP: --object-bytes=<ulong> {{.*}}an object grows in the launch, each new piece doubling what it holds; {{.*}}largest pool shared out among twice the most objects a run needed, at least 16, but with first pieces no smaller than any object needed
// The largest pool holds the arguments' object of 1024 bytes and nothing
// more: the objects shrink to a 16th of it, as they need no more.
// SHRINK: llvm-inputgen-gpu: the pool of 1024 bytes ran out; generating again with objects of 64 bytes in a pool of 1024 bytes
// SHRINK: result[0] = 2
// A largest pool of 16 bytes holds only the arguments' object, which cannot
// shrink below the arguments.
// POOL: device GPU thread 0 reported InputGen factory error 8: the objects need more than the largest pool, 16 bytes; raise --max-pool-bytes
// MAX-ZERO: --max-pool-bytes must be a nonzero multiple of 16
// INT-RANGE: invalid integer range: minimum 5 is above maximum 4
// FLOAT-RANGE: invalid floating-point range
// THOUSAND: result[0] = 1000
// ONE: result[0] = 2
// REPLAY-ONE: replay result[0] = 2
// TEAMS: --num-teams takes X[,Y[,Z]], not '1,1,1,1'
// THREADS: --num-threads takes X[,Y[,Z]], not '1,x'
// REPEATED: --num-teams may be given only once
// ONE-NOT: result[1]
// SMALL: device GPU thread 0 reported InputGen factory error 1
// CAPACITY: device GPU thread 0 reported InputGen factory error 2
// KEPT: keep

int read(int *P) { return *P; }

long three_arguments(long A, long B, long C) { return A + B + C; }
