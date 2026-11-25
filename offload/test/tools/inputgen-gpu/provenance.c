// Provenance: every access through a pointer is checked against the object
// the pointer came from, whatever the address it lands on. An index past an
// object makes generation run again with larger objects (IDX=256, 768); its
// own record replays it natively and checked. Past the record's capacity
// checked replay does not run again: the record of IDX=255 gives error 3 for
// 256 and 768, and stays as it is. Before the object (-1) is error 3 in
// generate and checked replay. At IDX=100000 an object needs 400016 bytes:
// generation runs again with objects that large; it is error 9, without
// running again, when the largest pool (401408 bytes) holds one such object
// but not the others, and error 3 when no object of the largest pool could
// hold it (6144 bytes); no error writes a record. A run that needed a larger pool records what one
// started with it records. The same through a pointer loaded from a field and
// a global pointer (running past the other target, which keeps its value), a
// select and a helper, and a pointer cast to global memory and back keeps its
// object: each runs again with larger objects at [300] and fails at [-1]. A
// pointer that leaves its object and comes back, past -O2, reads its object; a
// pointer rounded up to 32 bytes stays in its object, and what it stores reads
// back. (Which element it lands on may differ from native replay: a token is
// aligned as its offset, the object behind it only to 16 bytes.) Errors reach
// the host across what the optimizer knows of a helper: at -O2 the helper's
// parameter is marked returned, its error path returns null instead, and the
// generate image drops the attribute.
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
// RUN: %inputgen-gpu-build oob '-O0 -DIDX=255' %s %t.O0.255
// RUN: %inputgen-gpu generate --seed=0 %t.O0.255.generate --inputgen-data=%t.O0.record | FileCheck %s --check-prefix=GEN
// RUN: %inputgen-gpu replay %t.O0.255.replay --inputgen-data=%t.O0.record | FileCheck %s --check-prefix=REPLAY
// RUN: %inputgen-gpu replay-checked %t.O0.255.generate --inputgen-data=%t.O0.record | FileCheck %s --check-prefix=REPLAY
// RUN: cp %t.O0.record %t.O0.record.kept
// RUN: %inputgen-gpu-build oob '-O0 -DIDX=256' %s %t.O0.256
// RUN: %inputgen-gpu generate --seed=0 %t.O0.256.generate --inputgen-data=%t.O0.256.record | FileCheck %s --check-prefix=GEN
// RUN: %inputgen-gpu replay %t.O0.256.replay --inputgen-data=%t.O0.256.record | FileCheck %s --check-prefix=REPLAY
// RUN: %inputgen-gpu replay-checked %t.O0.256.generate --inputgen-data=%t.O0.256.record | FileCheck %s --check-prefix=REPLAY
// RUN: %not %inputgen-gpu replay-checked %t.O0.256.generate --inputgen-data=%t.O0.record 2>&1 | FileCheck %s --check-prefix=ACCESS
// RUN: cmp %t.O0.record %t.O0.record.kept
// RUN: %inputgen-gpu-build oob '-O0 -DIDX=768' %s %t.O0.768
// RUN: %inputgen-gpu generate --seed=0 %t.O0.768.generate --pool-bytes=8192 --inputgen-data=%t.O0.768.record | FileCheck %s --check-prefix=GEN
// RUN: %inputgen-gpu replay %t.O0.768.replay --inputgen-data=%t.O0.768.record | FileCheck %s --check-prefix=REPLAY
// RUN: %inputgen-gpu replay-checked %t.O0.768.generate --inputgen-data=%t.O0.768.record | FileCheck %s --check-prefix=REPLAY
// RUN: %not %inputgen-gpu replay-checked %t.O0.768.generate --inputgen-data=%t.O0.record 2>&1 | FileCheck %s --check-prefix=ACCESS
// RUN: cmp %t.O0.record %t.O0.record.kept
// RUN: %inputgen-gpu-build oob '-O0 -DIDX=-1' %s %t.O0.m1
// RUN: rm -f %t.O0.m1.record
// RUN: %not %inputgen-gpu generate --seed=0 %t.O0.m1.generate --inputgen-data=%t.O0.m1.record 2>&1 | FileCheck %s --check-prefix=ACCESS
// RUN: test ! -e %t.O0.m1.record
// RUN: %not %inputgen-gpu replay-checked %t.O0.m1.generate --inputgen-data=%t.O0.record 2>&1 | FileCheck %s --check-prefix=ACCESS
// RUN: cmp %t.O0.record %t.O0.record.kept
// RUN: %inputgen-gpu-build oob '-O0 -DIDX=100000' %s %t.O0.100000
// RUN: %inputgen-gpu generate --seed=0 %t.O0.100000.generate --inputgen-data=%t.O0.100000.record | FileCheck %s --check-prefix=GEN
// RUN: %inputgen-gpu replay %t.O0.100000.replay --inputgen-data=%t.O0.100000.record | FileCheck %s --check-prefix=REPLAY
// RUN: rm -f %t.O0.100000.none
// RUN: %not %inputgen-gpu generate --seed=0 %t.O0.100000.generate --max-pool-bytes=401408 --inputgen-data=%t.O0.100000.none 2>&1 | FileCheck %s --check-prefix=POOL
// RUN: test ! -e %t.O0.100000.none
// RUN: %not %inputgen-gpu generate --seed=0 %t.O0.100000.generate --max-pool-bytes=6144 --inputgen-data=%t.O0.100000.none 2>&1 | FileCheck %s --check-prefix=ACCESS
// RUN: test ! -e %t.O0.100000.none
// RUN: %not %inputgen-gpu replay-checked %t.O0.100000.generate --inputgen-data=%t.O0.record 2>&1 | FileCheck %s --check-prefix=ACCESS
// RUN: cmp %t.O0.record %t.O0.record.kept
// RUN: %inputgen-gpu-build oob '-O2 -DIDX=255' %s %t.O2.255
// RUN: %inputgen-gpu generate --seed=0 %t.O2.255.generate --inputgen-data=%t.O2.record | FileCheck %s --check-prefix=GEN
// RUN: %inputgen-gpu replay %t.O2.255.replay --inputgen-data=%t.O2.record | FileCheck %s --check-prefix=REPLAY
// RUN: %inputgen-gpu replay-checked %t.O2.255.generate --inputgen-data=%t.O2.record | FileCheck %s --check-prefix=REPLAY
// RUN: cp %t.O2.record %t.O2.record.kept
// RUN: %inputgen-gpu-build oob '-O2 -DIDX=256' %s %t.O2.256
// RUN: %inputgen-gpu generate --seed=0 %t.O2.256.generate --inputgen-data=%t.O2.256.record | FileCheck %s --check-prefix=GEN
// RUN: %inputgen-gpu replay %t.O2.256.replay --inputgen-data=%t.O2.256.record | FileCheck %s --check-prefix=REPLAY
// RUN: %inputgen-gpu replay-checked %t.O2.256.generate --inputgen-data=%t.O2.256.record | FileCheck %s --check-prefix=REPLAY
// RUN: %not %inputgen-gpu replay-checked %t.O2.256.generate --inputgen-data=%t.O2.record 2>&1 | FileCheck %s --check-prefix=ACCESS
// RUN: cmp %t.O2.record %t.O2.record.kept
// RUN: %inputgen-gpu-build oob '-O2 -DIDX=768' %s %t.O2.768
// RUN: %inputgen-gpu generate --seed=0 %t.O2.768.generate --pool-bytes=8192 --inputgen-data=%t.O2.768.record | FileCheck %s --check-prefix=GEN
// RUN: %inputgen-gpu replay %t.O2.768.replay --inputgen-data=%t.O2.768.record | FileCheck %s --check-prefix=REPLAY
// RUN: %inputgen-gpu replay-checked %t.O2.768.generate --inputgen-data=%t.O2.768.record | FileCheck %s --check-prefix=REPLAY
// RUN: %not %inputgen-gpu replay-checked %t.O2.768.generate --inputgen-data=%t.O2.record 2>&1 | FileCheck %s --check-prefix=ACCESS
// RUN: cmp %t.O2.record %t.O2.record.kept
// RUN: %inputgen-gpu-build oob '-O2 -DIDX=-1' %s %t.O2.m1
// RUN: rm -f %t.O2.m1.record
// RUN: %not %inputgen-gpu generate --seed=0 %t.O2.m1.generate --inputgen-data=%t.O2.m1.record 2>&1 | FileCheck %s --check-prefix=ACCESS
// RUN: test ! -e %t.O2.m1.record
// RUN: %not %inputgen-gpu replay-checked %t.O2.m1.generate --inputgen-data=%t.O2.record 2>&1 | FileCheck %s --check-prefix=ACCESS
// RUN: cmp %t.O2.record %t.O2.record.kept
// RUN: %inputgen-gpu-build oob '-O2 -DIDX=100000' %s %t.O2.100000
// RUN: %inputgen-gpu generate --seed=0 %t.O2.100000.generate --inputgen-data=%t.O2.100000.record | FileCheck %s --check-prefix=GEN
// RUN: %inputgen-gpu replay %t.O2.100000.replay --inputgen-data=%t.O2.100000.record | FileCheck %s --check-prefix=REPLAY
// RUN: rm -f %t.O2.100000.none
// RUN: %not %inputgen-gpu generate --seed=0 %t.O2.100000.generate --max-pool-bytes=401408 --inputgen-data=%t.O2.100000.none 2>&1 | FileCheck %s --check-prefix=POOL
// RUN: test ! -e %t.O2.100000.none
// RUN: %not %inputgen-gpu generate --seed=0 %t.O2.100000.generate --max-pool-bytes=6144 --inputgen-data=%t.O2.100000.none 2>&1 | FileCheck %s --check-prefix=ACCESS
// RUN: test ! -e %t.O2.100000.none
// RUN: %not %inputgen-gpu replay-checked %t.O2.100000.generate --inputgen-data=%t.O2.record 2>&1 | FileCheck %s --check-prefix=ACCESS
// RUN: cmp %t.O2.record %t.O2.record.kept
// RUN: %inputgen-gpu-build through_field '-O0 -DOFF=300' %s %t.through_field.O0.300
// RUN: %inputgen-gpu generate --seed=0 %t.through_field.O0.300.generate --inputgen-data=%t.through_field.O0.300.record | FileCheck %s --check-prefix=VALUE
// RUN: %inputgen-gpu replay %t.through_field.O0.300.replay --inputgen-data=%t.through_field.O0.300.record | FileCheck %s --check-prefix=VALUE-REPLAY
// RUN: %inputgen-gpu replay-checked %t.through_field.O0.300.generate --inputgen-data=%t.through_field.O0.300.record | FileCheck %s --check-prefix=VALUE-REPLAY
// RUN: %inputgen-gpu-build through_field '-O0 -DOFF=-1' %s %t.through_field.O0.m1
// RUN: %not %inputgen-gpu generate --seed=0 %t.through_field.O0.m1.generate --inputgen-data=%t.through_field.O0.m1.record 2>&1 | FileCheck %s --check-prefix=ACCESS
// RUN: %inputgen-gpu-build through_field '-O2 -DOFF=300' %s %t.through_field.O2.300
// RUN: %inputgen-gpu generate --seed=0 %t.through_field.O2.300.generate --inputgen-data=%t.through_field.O2.300.record | FileCheck %s --check-prefix=VALUE
// RUN: %inputgen-gpu replay %t.through_field.O2.300.replay --inputgen-data=%t.through_field.O2.300.record | FileCheck %s --check-prefix=VALUE-REPLAY
// RUN: %inputgen-gpu replay-checked %t.through_field.O2.300.generate --inputgen-data=%t.through_field.O2.300.record | FileCheck %s --check-prefix=VALUE-REPLAY
// RUN: %inputgen-gpu-build through_field '-O2 -DOFF=-1' %s %t.through_field.O2.m1
// RUN: %not %inputgen-gpu generate --seed=0 %t.through_field.O2.m1.generate --inputgen-data=%t.through_field.O2.m1.record 2>&1 | FileCheck %s --check-prefix=ACCESS
// RUN: %inputgen-gpu-build through_global '-O0 -DOFF=300' %s %t.through_global.O0.300
// RUN: %inputgen-gpu generate --seed=0 %t.through_global.O0.300.generate --inputgen-data=%t.through_global.O0.300.record | FileCheck %s --check-prefix=VALUE
// RUN: %inputgen-gpu replay %t.through_global.O0.300.replay --inputgen-data=%t.through_global.O0.300.record | FileCheck %s --check-prefix=VALUE-REPLAY
// RUN: %inputgen-gpu replay-checked %t.through_global.O0.300.generate --inputgen-data=%t.through_global.O0.300.record | FileCheck %s --check-prefix=VALUE-REPLAY
// RUN: %inputgen-gpu-build through_global '-O0 -DOFF=-1' %s %t.through_global.O0.m1
// RUN: %not %inputgen-gpu generate --seed=0 %t.through_global.O0.m1.generate --inputgen-data=%t.through_global.O0.m1.record 2>&1 | FileCheck %s --check-prefix=ACCESS
// RUN: %inputgen-gpu-build through_global '-O2 -DOFF=300' %s %t.through_global.O2.300
// RUN: %inputgen-gpu generate --seed=0 %t.through_global.O2.300.generate --inputgen-data=%t.through_global.O2.300.record | FileCheck %s --check-prefix=VALUE
// RUN: %inputgen-gpu replay %t.through_global.O2.300.replay --inputgen-data=%t.through_global.O2.300.record | FileCheck %s --check-prefix=VALUE-REPLAY
// RUN: %inputgen-gpu replay-checked %t.through_global.O2.300.generate --inputgen-data=%t.through_global.O2.300.record | FileCheck %s --check-prefix=VALUE-REPLAY
// RUN: %inputgen-gpu-build through_global '-O2 -DOFF=-1' %s %t.through_global.O2.m1
// RUN: %not %inputgen-gpu generate --seed=0 %t.through_global.O2.m1.generate --inputgen-data=%t.through_global.O2.m1.record 2>&1 | FileCheck %s --check-prefix=ACCESS
// RUN: %inputgen-gpu-build through_select '-O0 -DOFF=300' %s %t.through_select.O0.300
// RUN: %inputgen-gpu generate --seed=0 %t.through_select.O0.300.generate --inputgen-data=%t.through_select.O0.300.record | FileCheck %s --check-prefix=VALUE
// RUN: %inputgen-gpu replay %t.through_select.O0.300.replay --inputgen-data=%t.through_select.O0.300.record | FileCheck %s --check-prefix=VALUE-REPLAY
// RUN: %inputgen-gpu replay-checked %t.through_select.O0.300.generate --inputgen-data=%t.through_select.O0.300.record | FileCheck %s --check-prefix=VALUE-REPLAY
// RUN: %inputgen-gpu-build through_select '-O0 -DOFF=-1' %s %t.through_select.O0.m1
// RUN: %not %inputgen-gpu generate --seed=0 %t.through_select.O0.m1.generate --inputgen-data=%t.through_select.O0.m1.record 2>&1 | FileCheck %s --check-prefix=ACCESS
// RUN: %inputgen-gpu-build through_select '-O2 -DOFF=300' %s %t.through_select.O2.300
// RUN: %inputgen-gpu generate --seed=0 %t.through_select.O2.300.generate --inputgen-data=%t.through_select.O2.300.record | FileCheck %s --check-prefix=VALUE
// RUN: %inputgen-gpu replay %t.through_select.O2.300.replay --inputgen-data=%t.through_select.O2.300.record | FileCheck %s --check-prefix=VALUE-REPLAY
// RUN: %inputgen-gpu replay-checked %t.through_select.O2.300.generate --inputgen-data=%t.through_select.O2.300.record | FileCheck %s --check-prefix=VALUE-REPLAY
// RUN: %inputgen-gpu-build through_select '-O2 -DOFF=-1' %s %t.through_select.O2.m1
// RUN: %not %inputgen-gpu generate --seed=0 %t.through_select.O2.m1.generate --inputgen-data=%t.through_select.O2.m1.record 2>&1 | FileCheck %s --check-prefix=ACCESS
// RUN: %inputgen-gpu-build through_helper '-O0 -DOFF=300' %s %t.through_helper.O0.300
// RUN: %inputgen-gpu generate --seed=0 %t.through_helper.O0.300.generate --inputgen-data=%t.through_helper.O0.300.record | FileCheck %s --check-prefix=VALUE
// RUN: %inputgen-gpu replay %t.through_helper.O0.300.replay --inputgen-data=%t.through_helper.O0.300.record | FileCheck %s --check-prefix=VALUE-REPLAY
// RUN: %inputgen-gpu replay-checked %t.through_helper.O0.300.generate --inputgen-data=%t.through_helper.O0.300.record | FileCheck %s --check-prefix=VALUE-REPLAY
// RUN: %inputgen-gpu-build through_helper '-O0 -DOFF=-1' %s %t.through_helper.O0.m1
// RUN: %not %inputgen-gpu generate --seed=0 %t.through_helper.O0.m1.generate --inputgen-data=%t.through_helper.O0.m1.record 2>&1 | FileCheck %s --check-prefix=ACCESS
// RUN: %inputgen-gpu-build through_helper '-O2 -DOFF=300' %s %t.through_helper.O2.300
// RUN: %inputgen-gpu generate --seed=0 %t.through_helper.O2.300.generate --inputgen-data=%t.through_helper.O2.300.record | FileCheck %s --check-prefix=VALUE
// RUN: %inputgen-gpu replay %t.through_helper.O2.300.replay --inputgen-data=%t.through_helper.O2.300.record | FileCheck %s --check-prefix=VALUE-REPLAY
// RUN: %inputgen-gpu replay-checked %t.through_helper.O2.300.generate --inputgen-data=%t.through_helper.O2.300.record | FileCheck %s --check-prefix=VALUE-REPLAY
// RUN: %inputgen-gpu-build through_helper '-O2 -DOFF=-1' %s %t.through_helper.O2.m1
// RUN: %not %inputgen-gpu generate --seed=0 %t.through_helper.O2.m1.generate --inputgen-data=%t.through_helper.O2.m1.record 2>&1 | FileCheck %s --check-prefix=ACCESS
// RUN: %inputgen-gpu-build cast_overrun '-O0 -DOFF=300' %s %t.cast_overrun.O0.300
// RUN: %inputgen-gpu generate --seed=0 %t.cast_overrun.O0.300.generate --inputgen-data=%t.cast_overrun.O0.300.record | FileCheck %s --check-prefix=VALUE
// RUN: %inputgen-gpu replay %t.cast_overrun.O0.300.replay --inputgen-data=%t.cast_overrun.O0.300.record | FileCheck %s --check-prefix=VALUE-REPLAY
// RUN: %inputgen-gpu replay-checked %t.cast_overrun.O0.300.generate --inputgen-data=%t.cast_overrun.O0.300.record | FileCheck %s --check-prefix=VALUE-REPLAY
// RUN: %inputgen-gpu-build cast_overrun '-O0 -DOFF=-1' %s %t.cast_overrun.O0.m1
// RUN: %not %inputgen-gpu generate --seed=0 %t.cast_overrun.O0.m1.generate --inputgen-data=%t.cast_overrun.O0.m1.record 2>&1 | FileCheck %s --check-prefix=ACCESS
// RUN: %inputgen-gpu-build cast_overrun '-O2 -DOFF=300' %s %t.cast_overrun.O2.300
// RUN: %inputgen-gpu generate --seed=0 %t.cast_overrun.O2.300.generate --inputgen-data=%t.cast_overrun.O2.300.record | FileCheck %s --check-prefix=VALUE
// RUN: %inputgen-gpu replay %t.cast_overrun.O2.300.replay --inputgen-data=%t.cast_overrun.O2.300.record | FileCheck %s --check-prefix=VALUE-REPLAY
// RUN: %inputgen-gpu replay-checked %t.cast_overrun.O2.300.generate --inputgen-data=%t.cast_overrun.O2.300.record | FileCheck %s --check-prefix=VALUE-REPLAY
// RUN: %inputgen-gpu-build cast_overrun '-O2 -DOFF=-1' %s %t.cast_overrun.O2.m1
// RUN: %not %inputgen-gpu generate --seed=0 %t.cast_overrun.O2.m1.generate --inputgen-data=%t.cast_overrun.O2.m1.record 2>&1 | FileCheck %s --check-prefix=ACCESS
// RUN: %inputgen-gpu-build cast_round_trip -O0 %s %t.cast_round_trip.O0
// RUN: %inputgen-gpu generate --seed=0 %t.cast_round_trip.O0.generate --inputgen-data=%t.cast_round_trip.O0.record | FileCheck %s --check-prefix=CAST
// RUN: %inputgen-gpu replay %t.cast_round_trip.O0.replay --inputgen-data=%t.cast_round_trip.O0.record | FileCheck %s --check-prefix=CAST-REPLAY
// RUN: %inputgen-gpu replay-checked %t.cast_round_trip.O0.generate --inputgen-data=%t.cast_round_trip.O0.record | FileCheck %s --check-prefix=CAST-REPLAY
// RUN: %inputgen-gpu-build cast_round_trip -O2 %s %t.cast_round_trip.O2
// RUN: %inputgen-gpu generate --seed=0 %t.cast_round_trip.O2.generate --inputgen-data=%t.cast_round_trip.O2.record | FileCheck %s --check-prefix=CAST
// RUN: %inputgen-gpu replay %t.cast_round_trip.O2.replay --inputgen-data=%t.cast_round_trip.O2.record | FileCheck %s --check-prefix=CAST-REPLAY
// RUN: %inputgen-gpu replay-checked %t.cast_round_trip.O2.generate --inputgen-data=%t.cast_round_trip.O2.record | FileCheck %s --check-prefix=CAST-REPLAY
// RUN: %inputgen-gpu-build excursion -O0 %s %t.excursion.O0
// RUN: %inputgen-gpu generate --seed=0 %t.excursion.O0.generate --inputgen-data=%t.excursion.O0.record | FileCheck %s --check-prefix=EXCURSION
// RUN: %inputgen-gpu replay %t.excursion.O0.replay --inputgen-data=%t.excursion.O0.record | FileCheck %s --check-prefix=EXCURSION-REPLAY
// RUN: %inputgen-gpu replay-checked %t.excursion.O0.generate --inputgen-data=%t.excursion.O0.record | FileCheck %s --check-prefix=EXCURSION-REPLAY
// RUN: %inputgen-gpu-build excursion -O2 %s %t.excursion.O2
// RUN: %inputgen-gpu generate --seed=0 %t.excursion.O2.generate --inputgen-data=%t.excursion.O2.record | FileCheck %s --check-prefix=EXCURSION
// RUN: %inputgen-gpu replay %t.excursion.O2.replay --inputgen-data=%t.excursion.O2.record | FileCheck %s --check-prefix=EXCURSION-REPLAY
// RUN: %inputgen-gpu replay-checked %t.excursion.O2.generate --inputgen-data=%t.excursion.O2.record | FileCheck %s --check-prefix=EXCURSION-REPLAY
// RUN: %inputgen-gpu-build align_round -O0 %s %t.align_round.O0
// RUN: %inputgen-gpu generate --seed=0 %t.align_round.O0.generate --inputgen-data=%t.align_round.O0.record | FileCheck %s --check-prefix=ALIGN
// RUN: %inputgen-gpu replay %t.align_round.O0.replay --inputgen-data=%t.align_round.O0.record | FileCheck %s --check-prefix=ALIGN-REPLAY
// RUN: %inputgen-gpu replay-checked %t.align_round.O0.generate --inputgen-data=%t.align_round.O0.record | FileCheck %s --check-prefix=ALIGN-REPLAY
// RUN: %inputgen-gpu-build align_round -O2 %s %t.align_round.O2
// RUN: %inputgen-gpu generate --seed=0 %t.align_round.O2.generate --inputgen-data=%t.align_round.O2.record | FileCheck %s --check-prefix=ALIGN
// RUN: %inputgen-gpu replay %t.align_round.O2.replay --inputgen-data=%t.align_round.O2.record | FileCheck %s --check-prefix=ALIGN-REPLAY
// RUN: %inputgen-gpu replay-checked %t.align_round.O2.generate --inputgen-data=%t.align_round.O2.record | FileCheck %s --check-prefix=ALIGN-REPLAY
// RUN: llvm-dis %t.excursion.O2.generate.bc -o - | FileCheck %s --check-prefix=EXCURSION-IR
// RUN: %inputgen-gpu-build returned_helper -O2 %s %t.returned
// RUN: rm -f %t.returned.record
// RUN: %not %inputgen-gpu generate %t.returned.generate --inputgen-data=%t.returned.record 2>&1 | FileCheck %s --check-prefix=ACCESS
// RUN: test ! -e %t.returned.record
// RUN: %inputgen-gpu-build field_index '-O0 -DIDX=255' %s %t.field_index.O0.255
// RUN: %inputgen-gpu generate --seed=0 %t.field_index.O0.255.generate --max-objects=5 --inputgen-data=%t.field_index.O0.record | FileCheck %s --check-prefix=FIELD
// RUN: %inputgen-gpu replay-checked %t.field_index.O0.255.generate --inputgen-data=%t.field_index.O0.record | FileCheck %s --check-prefix=FIELD-REPLAY
// RUN: cp %t.field_index.O0.record %t.field_index.O0.record.kept
// RUN: %inputgen-gpu-build field_index '-O0 -DIDX=768' %s %t.field_index.O0.768
// RUN: %inputgen-gpu generate --seed=0 %t.field_index.O0.768.generate --max-objects=5 --pool-bytes=16384 --inputgen-data=%t.field_index.O0.768.record | FileCheck %s --check-prefix=FIELD
// RUN: %inputgen-gpu replay %t.field_index.O0.768.replay --inputgen-data=%t.field_index.O0.768.record | FileCheck %s --check-prefix=FIELD-REPLAY
// RUN: %inputgen-gpu replay-checked %t.field_index.O0.768.generate --inputgen-data=%t.field_index.O0.768.record | FileCheck %s --check-prefix=FIELD-REPLAY
// RUN: %inputgen-gpu generate --seed=0 %t.field_index.O0.768.generate --max-objects=5 --inputgen-data=%t.field_index.O0.768.retried | FileCheck %s --check-prefix=FIELD
// RUN: cmp %t.field_index.O0.768.record %t.field_index.O0.768.retried
// RUN: %not %inputgen-gpu replay-checked %t.field_index.O0.768.generate --inputgen-data=%t.field_index.O0.record 2>&1 | FileCheck %s --check-prefix=ACCESS
// RUN: cmp %t.field_index.O0.record %t.field_index.O0.record.kept
// RUN: %inputgen-gpu-build field_index '-O2 -DIDX=255' %s %t.field_index.O2.255
// RUN: %inputgen-gpu generate --seed=0 %t.field_index.O2.255.generate --max-objects=5 --inputgen-data=%t.field_index.O2.record | FileCheck %s --check-prefix=FIELD
// RUN: %inputgen-gpu replay-checked %t.field_index.O2.255.generate --inputgen-data=%t.field_index.O2.record | FileCheck %s --check-prefix=FIELD-REPLAY
// RUN: cp %t.field_index.O2.record %t.field_index.O2.record.kept
// RUN: %inputgen-gpu-build field_index '-O2 -DIDX=768' %s %t.field_index.O2.768
// RUN: %inputgen-gpu generate --seed=0 %t.field_index.O2.768.generate --max-objects=5 --pool-bytes=16384 --inputgen-data=%t.field_index.O2.768.record | FileCheck %s --check-prefix=FIELD
// RUN: %inputgen-gpu replay %t.field_index.O2.768.replay --inputgen-data=%t.field_index.O2.768.record | FileCheck %s --check-prefix=FIELD-REPLAY
// RUN: %inputgen-gpu replay-checked %t.field_index.O2.768.generate --inputgen-data=%t.field_index.O2.768.record | FileCheck %s --check-prefix=FIELD-REPLAY
// RUN: %inputgen-gpu generate --seed=0 %t.field_index.O2.768.generate --max-objects=5 --inputgen-data=%t.field_index.O2.768.retried | FileCheck %s --check-prefix=FIELD
// RUN: cmp %t.field_index.O2.768.record %t.field_index.O2.768.retried
// RUN: %not %inputgen-gpu replay-checked %t.field_index.O2.768.generate --inputgen-data=%t.field_index.O2.record 2>&1 | FileCheck %s --check-prefix=ACCESS
// RUN: cmp %t.field_index.O2.record %t.field_index.O2.record.kept
// RUN: %inputgen-gpu-build global_index '-O0 -DIDX=255' %s %t.global_index.O0.255
// RUN: %inputgen-gpu generate --seed=0 %t.global_index.O0.255.generate --max-objects=5 --inputgen-data=%t.global_index.O0.record | FileCheck %s --check-prefix=FIELD
// RUN: %inputgen-gpu replay-checked %t.global_index.O0.255.generate --inputgen-data=%t.global_index.O0.record | FileCheck %s --check-prefix=FIELD-REPLAY
// RUN: cp %t.global_index.O0.record %t.global_index.O0.record.kept
// RUN: %inputgen-gpu-build global_index '-O0 -DIDX=768' %s %t.global_index.O0.768
// RUN: %inputgen-gpu generate --seed=0 %t.global_index.O0.768.generate --max-objects=5 --pool-bytes=16384 --inputgen-data=%t.global_index.O0.768.record | FileCheck %s --check-prefix=FIELD
// RUN: %inputgen-gpu replay %t.global_index.O0.768.replay --inputgen-data=%t.global_index.O0.768.record | FileCheck %s --check-prefix=FIELD-REPLAY
// RUN: %inputgen-gpu replay-checked %t.global_index.O0.768.generate --inputgen-data=%t.global_index.O0.768.record | FileCheck %s --check-prefix=FIELD-REPLAY
// RUN: %inputgen-gpu generate --seed=0 %t.global_index.O0.768.generate --max-objects=5 --inputgen-data=%t.global_index.O0.768.retried | FileCheck %s --check-prefix=FIELD
// RUN: cmp %t.global_index.O0.768.record %t.global_index.O0.768.retried
// RUN: %not %inputgen-gpu replay-checked %t.global_index.O0.768.generate --inputgen-data=%t.global_index.O0.record 2>&1 | FileCheck %s --check-prefix=ACCESS
// RUN: cmp %t.global_index.O0.record %t.global_index.O0.record.kept
// RUN: %inputgen-gpu-build global_index '-O2 -DIDX=255' %s %t.global_index.O2.255
// RUN: %inputgen-gpu generate --seed=0 %t.global_index.O2.255.generate --max-objects=5 --inputgen-data=%t.global_index.O2.record | FileCheck %s --check-prefix=FIELD
// RUN: %inputgen-gpu replay-checked %t.global_index.O2.255.generate --inputgen-data=%t.global_index.O2.record | FileCheck %s --check-prefix=FIELD-REPLAY
// RUN: cp %t.global_index.O2.record %t.global_index.O2.record.kept
// RUN: %inputgen-gpu-build global_index '-O2 -DIDX=768' %s %t.global_index.O2.768
// RUN: %inputgen-gpu generate --seed=0 %t.global_index.O2.768.generate --max-objects=5 --pool-bytes=16384 --inputgen-data=%t.global_index.O2.768.record | FileCheck %s --check-prefix=FIELD
// RUN: %inputgen-gpu replay %t.global_index.O2.768.replay --inputgen-data=%t.global_index.O2.768.record | FileCheck %s --check-prefix=FIELD-REPLAY
// RUN: %inputgen-gpu replay-checked %t.global_index.O2.768.generate --inputgen-data=%t.global_index.O2.768.record | FileCheck %s --check-prefix=FIELD-REPLAY
// RUN: %inputgen-gpu generate --seed=0 %t.global_index.O2.768.generate --max-objects=5 --inputgen-data=%t.global_index.O2.768.retried | FileCheck %s --check-prefix=FIELD
// RUN: cmp %t.global_index.O2.768.record %t.global_index.O2.768.retried
// RUN: %not %inputgen-gpu replay-checked %t.global_index.O2.768.generate --inputgen-data=%t.global_index.O2.record 2>&1 | FileCheck %s --check-prefix=ACCESS
// RUN: cmp %t.global_index.O2.record %t.global_index.O2.record.kept
// GEN: {{^}}result[0] = 5005{{$}}
// REPLAY: {{^}}replay result[0] = 5005{{$}}
// VALUE: {{^}}result[0] = {{[0-9]+}}{{$}}
// VALUE-REPLAY: {{^}}replay result[0] = {{[0-9]+}}{{$}}
// ACCESS: device GPU thread 0 reported InputGen factory error 3
// POOL-NOT: generating again
// POOL: device GPU thread 0 reported InputGen factory error 9: the objects need more than the largest pool, 401408 bytes; raise --max-pool-bytes
// CAST: {{^}}result[0] = 18{{$}}
// CAST-REPLAY: {{^}}replay result[0] = 18{{$}}
// EXCURSION: {{^}}result[0] = 3{{$}}
// EXCURSION-REPLAY: {{^}}replay result[0] = 3{{$}}
// ALIGN: {{^}}result[0] = 7{{$}}
// ALIGN-REPLAY: {{^}}replay result[0] = 7{{$}}
// FIELD: {{^}}result[0] = 1{{$}}
// FIELD-REPLAY: {{^}}replay result[0] = 1{{$}}
// The excursion's pointer before the object survives -O2 as a call argument.
// EXCURSION-IR: [[BEFORE:%.*]] = {{.*}}call {{.*}} @shift(ptr {{.*}}, i64 noundef -64)
// EXCURSION-IR: call {{.*}} @shift(ptr {{.*}}[[BEFORE]], i64 noundef 64)

#ifndef IDX
#define IDX 255
#endif
#ifndef OFF
#define OFF 300
#endif

typedef __attribute__((address_space(1))) int GlobalInt;

int oob(int *P, int *Q) {
  int X = Q[0];
  P[IDX] = 5;
  return X * 1000 + Q[0];
}

// 300 ints are 1200 bytes, past a 1024-byte object.
int through_field(int **Field) {
  int *P = *Field;
  return P[OFF];
}

int through_global(GlobalInt *P) { return P[OFF]; }

// Through a pointer loaded from a field, and a global one: objects 3 and 4 hold
// the two targets. With fixed slots IDX=768 landed on the second target's
// first element; now the first target grows past it, which keeps its 1.
int field_index(int **Field, int **Other) {
  int *P = *Field, *Q = *Other;
  Q[0] = 1;
  P[0] = 0;
  P[IDX] = 2;
  return Q[0];
}

int global_index(GlobalInt **Field, GlobalInt **Other) {
  GlobalInt *P = *Field, *Q = *Other;
  Q[0] = 1;
  P[0] = 0;
  P[IDX] = 2;
  return Q[0];
}

int through_select(int *P, int *Q, int C) {
  int *R = (C & 1) ? P : Q;
  return R[OFF];
}

__attribute__((noinline)) static int at(int *P, int I) { return P[I]; }

int through_helper(int *P) { return at(P, OFF); }

int cast_round_trip(int *P) {
  P[1] = 9;
  GlobalInt *G = (GlobalInt *)P;
  int V = G[1];
  int *Back = (int *)G;
  return V + Back[1];
}

int cast_overrun(int *P) {
  GlobalInt *G = (GlobalInt *)P;
  return G[OFF];
}

// Unsigned address arithmetic for the excursion before the object, where C
// pointer arithmetic would be undefined. Out of line, so -O2 keeps it.
__attribute__((noinline)) static int *shift(int *P, long N) {
  return (int *)((__UINTPTR_TYPE__)P + N);
}

int excursion(int *P) {
  P[0] = 3;
  int *Before = shift(P, -64);
  int *Again = shift(Before, 64);
  return *Again;
}

int align_round(int *P) {
  int *Q = (int *)(((__UINTPTR_TYPE__)P + 31) & -(__UINTPTR_TYPE__)32);
  Q = __builtin_assume_aligned(Q, 32);
  *Q = 7;
  return *Q;
}

__attribute__((noinline)) static int *touch(int *P, int I) {
  P[I] = 1;
  return P;
}

int returned_helper(int *P) { return *touch(P, -1) + 1; }
