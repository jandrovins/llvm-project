// Check successful instrumented replay of existing memory and geometry
// cases whose original tests only check native replay on these paths.
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
// RUN: %inputgen-gpu-build zeroed -O0 %S/../memset.c %t.memset
// RUN: %inputgen-gpu generate --seed=0 %t.memset.generate | FileCheck %S/../memset.c --check-prefix=GEN
// RUN: %inputgen-gpu replay-checked %t.memset.generate | FileCheck %S/../memset.c --check-prefix=REP
//
// RUN: %inputgen-gpu-build typed_copies -O2 %S/../typed-copies.c %t.copies
// RUN: %inputgen-gpu generate --seed=0 --objects-per-thread=12 %t.copies.generate | FileCheck %S/../typed-copies.c --check-prefix=GEN
// RUN: %inputgen-gpu replay-checked %t.copies.generate | FileCheck %S/../typed-copies.c --check-prefix=REP
//
// RUN: %inputgen-gpu-build integer_pointer_fields -O0 %S/../integer-pointer-fields.c %t.fields
// RUN: %inputgen-gpu generate --seed=0 %t.fields.generate | FileCheck %S/../integer-pointer-fields.c --check-prefix=GEN
// RUN: %inputgen-gpu replay-checked %t.fields.generate | FileCheck %S/../integer-pointer-fields.c --check-prefix=REP
// RUN: %inputgen-gpu-build integer_pointer_fields -O2 %S/../integer-pointer-fields.c %t.fields.o2
// RUN: %inputgen-gpu generate --seed=0 %t.fields.o2.generate | FileCheck %S/../integer-pointer-fields.c --check-prefix=GEN
// RUN: %inputgen-gpu replay-checked %t.fields.o2.generate | FileCheck %S/../integer-pointer-fields.c --check-prefix=REP
//
// RUN: %inputgen-gpu-build copied_pointer -O2 %S/../integer-pointer-fields.c %t.copy
// RUN: %inputgen-gpu generate --seed=0 %t.copy.generate | FileCheck %S/../integer-pointer-fields.c --check-prefix=COPY
// RUN: %inputgen-gpu replay-checked %t.copy.generate | FileCheck %S/../integer-pointer-fields.c --check-prefix=COPY-REP
//
// RUN: %inputgen-gpu-build ids -O2 %S/../geometry-3d.c %t.geometry
// RUN: %inputgen-gpu generate --seed=0 --num-teams=2,3,2 --num-threads=4,2,2 %t.geometry.generate --inputgen-data=%t.geometry.record > %t.geometry.gen
// RUN: FileCheck %S/../geometry-3d.c --check-prefix=GEN < %t.geometry.gen
// RUN: %inputgen-gpu replay-checked %t.geometry.generate --num-teams=1 --num-threads=1,1,1 --inputgen-data=%t.geometry.record > %t.geometry.checked
// RUN: sed '/^serialized input = /d' %t.geometry.gen > %t.geometry.gen.results
// RUN: sed 's/^replay //' %t.geometry.checked > %t.geometry.checked.results
// RUN: cmp %t.geometry.gen.results %t.geometry.checked.results
