// Cover optimized app acceptance and replay agreement. Exact generated values
// may change when previously unchecked AS1 accesses become input, so do not
// freeze those values here. Existing app tests check their reference results.
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
// CHECK: {{^}}result[0] =

// RUN: %inputgen-gpu-build spmv -O1 %S/../apps/csr-spmv.c %t.csr-spmv.o1
// RUN: %inputgen-gpu generate --seed=0 --num-teams=2 --num-threads=4 --objects-per-thread=7 %t.csr-spmv.o1.generate --inputgen-data=%t.csr-spmv.o1.record > %t.csr-spmv.o1.gen
// RUN: FileCheck %s < %t.csr-spmv.o1.gen
// RUN: %inputgen-gpu replay-checked %t.csr-spmv.o1.generate --inputgen-data=%t.csr-spmv.o1.record > %t.csr-spmv.o1.replay
// RUN: sed 's/^replay //' %t.csr-spmv.o1.replay > %t.csr-spmv.o1.normalized
// RUN: sed '/^serialized input = /d' %t.csr-spmv.o1.gen > %t.csr-spmv.o1.gen.results
// RUN: cmp %t.csr-spmv.o1.gen.results %t.csr-spmv.o1.normalized

// RUN: %inputgen-gpu-build spmv -O2 %S/../apps/csr-spmv.c %t.csr-spmv.o2
// RUN: %inputgen-gpu generate --seed=0 --num-teams=2 --num-threads=4 --objects-per-thread=7 %t.csr-spmv.o2.generate --inputgen-data=%t.csr-spmv.o2.record > %t.csr-spmv.o2.gen
// RUN: FileCheck %s < %t.csr-spmv.o2.gen
// RUN: %inputgen-gpu replay-checked %t.csr-spmv.o2.generate --inputgen-data=%t.csr-spmv.o2.record > %t.csr-spmv.o2.replay
// RUN: sed 's/^replay //' %t.csr-spmv.o2.replay > %t.csr-spmv.o2.normalized
// RUN: sed '/^serialized input = /d' %t.csr-spmv.o2.gen > %t.csr-spmv.o2.gen.results
// RUN: cmp %t.csr-spmv.o2.gen.results %t.csr-spmv.o2.normalized

// RUN: %inputgen-gpu-build spmv -O3 %S/../apps/csr-spmv.c %t.csr-spmv.o3
// RUN: %inputgen-gpu generate --seed=0 --num-teams=2 --num-threads=4 --objects-per-thread=7 %t.csr-spmv.o3.generate --inputgen-data=%t.csr-spmv.o3.record > %t.csr-spmv.o3.gen
// RUN: FileCheck %s < %t.csr-spmv.o3.gen
// RUN: %inputgen-gpu replay-checked %t.csr-spmv.o3.generate --inputgen-data=%t.csr-spmv.o3.record > %t.csr-spmv.o3.replay
// RUN: sed 's/^replay //' %t.csr-spmv.o3.replay > %t.csr-spmv.o3.normalized
// RUN: sed '/^serialized input = /d' %t.csr-spmv.o3.gen > %t.csr-spmv.o3.gen.results
// RUN: cmp %t.csr-spmv.o3.gen.results %t.csr-spmv.o3.normalized

// RUN: %inputgen-gpu-build pagerank -O1 %S/../apps/pagerank-pull.c %t.pagerank-pull.o1
// RUN: %inputgen-gpu generate --seed=0 --num-teams=2 --num-threads=4 --objects-per-thread=6 %t.pagerank-pull.o1.generate --inputgen-data=%t.pagerank-pull.o1.record > %t.pagerank-pull.o1.gen
// RUN: FileCheck %s < %t.pagerank-pull.o1.gen
// RUN: %inputgen-gpu replay-checked %t.pagerank-pull.o1.generate --inputgen-data=%t.pagerank-pull.o1.record > %t.pagerank-pull.o1.replay
// RUN: sed 's/^replay //' %t.pagerank-pull.o1.replay > %t.pagerank-pull.o1.normalized
// RUN: sed '/^serialized input = /d' %t.pagerank-pull.o1.gen > %t.pagerank-pull.o1.gen.results
// RUN: cmp %t.pagerank-pull.o1.gen.results %t.pagerank-pull.o1.normalized

// RUN: %inputgen-gpu-build pagerank -O2 %S/../apps/pagerank-pull.c %t.pagerank-pull.o2
// RUN: %inputgen-gpu generate --seed=0 --num-teams=2 --num-threads=4 --objects-per-thread=6 %t.pagerank-pull.o2.generate --inputgen-data=%t.pagerank-pull.o2.record > %t.pagerank-pull.o2.gen
// RUN: FileCheck %s < %t.pagerank-pull.o2.gen
// RUN: %inputgen-gpu replay-checked %t.pagerank-pull.o2.generate --inputgen-data=%t.pagerank-pull.o2.record > %t.pagerank-pull.o2.replay
// RUN: sed 's/^replay //' %t.pagerank-pull.o2.replay > %t.pagerank-pull.o2.normalized
// RUN: sed '/^serialized input = /d' %t.pagerank-pull.o2.gen > %t.pagerank-pull.o2.gen.results
// RUN: cmp %t.pagerank-pull.o2.gen.results %t.pagerank-pull.o2.normalized

// RUN: %inputgen-gpu-build pagerank -O3 %S/../apps/pagerank-pull.c %t.pagerank-pull.o3
// RUN: %inputgen-gpu generate --seed=0 --num-teams=2 --num-threads=4 --objects-per-thread=6 %t.pagerank-pull.o3.generate --inputgen-data=%t.pagerank-pull.o3.record > %t.pagerank-pull.o3.gen
// RUN: FileCheck %s < %t.pagerank-pull.o3.gen
// RUN: %inputgen-gpu replay-checked %t.pagerank-pull.o3.generate --inputgen-data=%t.pagerank-pull.o3.record > %t.pagerank-pull.o3.replay
// RUN: sed 's/^replay //' %t.pagerank-pull.o3.replay > %t.pagerank-pull.o3.normalized
// RUN: sed '/^serialized input = /d' %t.pagerank-pull.o3.gen > %t.pagerank-pull.o3.gen.results
// RUN: cmp %t.pagerank-pull.o3.gen.results %t.pagerank-pull.o3.normalized

// RUN: %inputgen-gpu-build multiply -O1 %S/../apps/sparse-matrix-vector.c %t.sparse-matrix-vector.o1
// RUN: %inputgen-gpu generate --seed=0 --num-teams=1 --num-threads=1 --objects-per-thread=21 %t.sparse-matrix-vector.o1.generate --inputgen-data=%t.sparse-matrix-vector.o1.record > %t.sparse-matrix-vector.o1.gen
// RUN: FileCheck %s < %t.sparse-matrix-vector.o1.gen
// RUN: %inputgen-gpu replay-checked %t.sparse-matrix-vector.o1.generate --inputgen-data=%t.sparse-matrix-vector.o1.record > %t.sparse-matrix-vector.o1.replay
// RUN: sed 's/^replay //' %t.sparse-matrix-vector.o1.replay > %t.sparse-matrix-vector.o1.normalized
// RUN: sed '/^serialized input = /d' %t.sparse-matrix-vector.o1.gen > %t.sparse-matrix-vector.o1.gen.results
// RUN: cmp %t.sparse-matrix-vector.o1.gen.results %t.sparse-matrix-vector.o1.normalized

// RUN: %inputgen-gpu-build multiply -O2 %S/../apps/sparse-matrix-vector.c %t.sparse-matrix-vector.o2
// RUN: %inputgen-gpu generate --seed=0 --num-teams=1 --num-threads=1 --objects-per-thread=21 %t.sparse-matrix-vector.o2.generate --inputgen-data=%t.sparse-matrix-vector.o2.record > %t.sparse-matrix-vector.o2.gen
// RUN: FileCheck %s < %t.sparse-matrix-vector.o2.gen
// RUN: %inputgen-gpu replay-checked %t.sparse-matrix-vector.o2.generate --inputgen-data=%t.sparse-matrix-vector.o2.record > %t.sparse-matrix-vector.o2.replay
// RUN: sed 's/^replay //' %t.sparse-matrix-vector.o2.replay > %t.sparse-matrix-vector.o2.normalized
// RUN: sed '/^serialized input = /d' %t.sparse-matrix-vector.o2.gen > %t.sparse-matrix-vector.o2.gen.results
// RUN: cmp %t.sparse-matrix-vector.o2.gen.results %t.sparse-matrix-vector.o2.normalized

// RUN: %inputgen-gpu-build multiply -O3 %S/../apps/sparse-matrix-vector.c %t.sparse-matrix-vector.o3
// RUN: %inputgen-gpu generate --seed=0 --num-teams=1 --num-threads=1 --objects-per-thread=21 %t.sparse-matrix-vector.o3.generate --inputgen-data=%t.sparse-matrix-vector.o3.record > %t.sparse-matrix-vector.o3.gen
// RUN: FileCheck %s < %t.sparse-matrix-vector.o3.gen
// RUN: %inputgen-gpu replay-checked %t.sparse-matrix-vector.o3.generate --inputgen-data=%t.sparse-matrix-vector.o3.record > %t.sparse-matrix-vector.o3.replay
// RUN: sed 's/^replay //' %t.sparse-matrix-vector.o3.replay > %t.sparse-matrix-vector.o3.normalized
// RUN: sed '/^serialized input = /d' %t.sparse-matrix-vector.o3.gen > %t.sparse-matrix-vector.o3.gen.results
// RUN: cmp %t.sparse-matrix-vector.o3.gen.results %t.sparse-matrix-vector.o3.normalized

// RUN: %inputgen-gpu-build stencil -O1 %S/../apps/stencil-2d.c %t.stencil-2d.o1
// RUN: %inputgen-gpu generate --seed=0 --num-teams=2 --num-threads=4 %t.stencil-2d.o1.generate --inputgen-data=%t.stencil-2d.o1.record > %t.stencil-2d.o1.gen
// RUN: FileCheck %s < %t.stencil-2d.o1.gen
// RUN: %inputgen-gpu replay-checked %t.stencil-2d.o1.generate --inputgen-data=%t.stencil-2d.o1.record > %t.stencil-2d.o1.replay
// RUN: sed 's/^replay //' %t.stencil-2d.o1.replay > %t.stencil-2d.o1.normalized
// RUN: sed '/^serialized input = /d' %t.stencil-2d.o1.gen > %t.stencil-2d.o1.gen.results
// RUN: cmp %t.stencil-2d.o1.gen.results %t.stencil-2d.o1.normalized

// RUN: %inputgen-gpu-build stencil -O2 %S/../apps/stencil-2d.c %t.stencil-2d.o2
// RUN: %inputgen-gpu generate --seed=0 --num-teams=2 --num-threads=4 %t.stencil-2d.o2.generate --inputgen-data=%t.stencil-2d.o2.record > %t.stencil-2d.o2.gen
// RUN: FileCheck %s < %t.stencil-2d.o2.gen
// RUN: %inputgen-gpu replay-checked %t.stencil-2d.o2.generate --inputgen-data=%t.stencil-2d.o2.record > %t.stencil-2d.o2.replay
// RUN: sed 's/^replay //' %t.stencil-2d.o2.replay > %t.stencil-2d.o2.normalized
// RUN: sed '/^serialized input = /d' %t.stencil-2d.o2.gen > %t.stencil-2d.o2.gen.results
// RUN: cmp %t.stencil-2d.o2.gen.results %t.stencil-2d.o2.normalized

// RUN: %inputgen-gpu-build stencil -O3 %S/../apps/stencil-2d.c %t.stencil-2d.o3
// RUN: %inputgen-gpu generate --seed=0 --num-teams=2 --num-threads=4 %t.stencil-2d.o3.generate --inputgen-data=%t.stencil-2d.o3.record > %t.stencil-2d.o3.gen
// RUN: FileCheck %s < %t.stencil-2d.o3.gen
// RUN: %inputgen-gpu replay-checked %t.stencil-2d.o3.generate --inputgen-data=%t.stencil-2d.o3.record > %t.stencil-2d.o3.replay
// RUN: sed 's/^replay //' %t.stencil-2d.o3.replay > %t.stencil-2d.o3.normalized
// RUN: sed '/^serialized input = /d' %t.stencil-2d.o3.gen > %t.stencil-2d.o3.gen.results
// RUN: cmp %t.stencil-2d.o3.gen.results %t.stencil-2d.o3.normalized

// RUN: %inputgen-gpu-build histogram -O1 %S/../apps/histogram-bytes.c %t.histogram-bytes.o1
// RUN: %inputgen-gpu generate --seed=0 --num-teams=2 --num-threads=4 --object-bytes=2048 %t.histogram-bytes.o1.generate --inputgen-data=%t.histogram-bytes.o1.record > %t.histogram-bytes.o1.gen
// RUN: FileCheck %s < %t.histogram-bytes.o1.gen
// RUN: %inputgen-gpu replay-checked %t.histogram-bytes.o1.generate --inputgen-data=%t.histogram-bytes.o1.record > %t.histogram-bytes.o1.replay
// RUN: sed 's/^replay //' %t.histogram-bytes.o1.replay > %t.histogram-bytes.o1.normalized
// RUN: sed '/^serialized input = /d' %t.histogram-bytes.o1.gen > %t.histogram-bytes.o1.gen.results
// RUN: cmp %t.histogram-bytes.o1.gen.results %t.histogram-bytes.o1.normalized

// RUN: %inputgen-gpu-build histogram -O2 %S/../apps/histogram-bytes.c %t.histogram-bytes.o2
// RUN: %inputgen-gpu generate --seed=0 --num-teams=2 --num-threads=4 --object-bytes=2048 %t.histogram-bytes.o2.generate --inputgen-data=%t.histogram-bytes.o2.record > %t.histogram-bytes.o2.gen
// RUN: FileCheck %s < %t.histogram-bytes.o2.gen
// RUN: %inputgen-gpu replay-checked %t.histogram-bytes.o2.generate --inputgen-data=%t.histogram-bytes.o2.record > %t.histogram-bytes.o2.replay
// RUN: sed 's/^replay //' %t.histogram-bytes.o2.replay > %t.histogram-bytes.o2.normalized
// RUN: sed '/^serialized input = /d' %t.histogram-bytes.o2.gen > %t.histogram-bytes.o2.gen.results
// RUN: cmp %t.histogram-bytes.o2.gen.results %t.histogram-bytes.o2.normalized

// RUN: %inputgen-gpu-build histogram -O3 %S/../apps/histogram-bytes.c %t.histogram-bytes.o3
// RUN: %inputgen-gpu generate --seed=0 --num-teams=2 --num-threads=4 --object-bytes=2048 %t.histogram-bytes.o3.generate --inputgen-data=%t.histogram-bytes.o3.record > %t.histogram-bytes.o3.gen
// RUN: FileCheck %s < %t.histogram-bytes.o3.gen
// RUN: %inputgen-gpu replay-checked %t.histogram-bytes.o3.generate --inputgen-data=%t.histogram-bytes.o3.record > %t.histogram-bytes.o3.replay
// RUN: sed 's/^replay //' %t.histogram-bytes.o3.replay > %t.histogram-bytes.o3.normalized
// RUN: sed '/^serialized input = /d' %t.histogram-bytes.o3.gen > %t.histogram-bytes.o3.gen.results
// RUN: cmp %t.histogram-bytes.o3.gen.results %t.histogram-bytes.o3.normalized

// RUN: %inputgen-gpu-build accumulate -O1 %S/../apps/nodal-accumulation.c %t.nodal-accumulation.o1
// RUN: %inputgen-gpu generate --seed=0 --num-teams=3 --num-threads=4 %t.nodal-accumulation.o1.generate --inputgen-data=%t.nodal-accumulation.o1.record > %t.nodal-accumulation.o1.gen
// RUN: FileCheck %s < %t.nodal-accumulation.o1.gen
// RUN: %inputgen-gpu replay-checked %t.nodal-accumulation.o1.generate --inputgen-data=%t.nodal-accumulation.o1.record > %t.nodal-accumulation.o1.replay
// RUN: sed 's/^replay //' %t.nodal-accumulation.o1.replay > %t.nodal-accumulation.o1.normalized
// RUN: sed '/^serialized input = /d' %t.nodal-accumulation.o1.gen > %t.nodal-accumulation.o1.gen.results
// RUN: cmp %t.nodal-accumulation.o1.gen.results %t.nodal-accumulation.o1.normalized

// RUN: %inputgen-gpu-build accumulate -O2 %S/../apps/nodal-accumulation.c %t.nodal-accumulation.o2
// RUN: %inputgen-gpu generate --seed=0 --num-teams=3 --num-threads=4 %t.nodal-accumulation.o2.generate --inputgen-data=%t.nodal-accumulation.o2.record > %t.nodal-accumulation.o2.gen
// RUN: FileCheck %s < %t.nodal-accumulation.o2.gen
// RUN: %inputgen-gpu replay-checked %t.nodal-accumulation.o2.generate --inputgen-data=%t.nodal-accumulation.o2.record > %t.nodal-accumulation.o2.replay
// RUN: sed 's/^replay //' %t.nodal-accumulation.o2.replay > %t.nodal-accumulation.o2.normalized
// RUN: sed '/^serialized input = /d' %t.nodal-accumulation.o2.gen > %t.nodal-accumulation.o2.gen.results
// RUN: cmp %t.nodal-accumulation.o2.gen.results %t.nodal-accumulation.o2.normalized

// RUN: %inputgen-gpu-build accumulate -O3 %S/../apps/nodal-accumulation.c %t.nodal-accumulation.o3
// RUN: %inputgen-gpu generate --seed=0 --num-teams=3 --num-threads=4 %t.nodal-accumulation.o3.generate --inputgen-data=%t.nodal-accumulation.o3.record > %t.nodal-accumulation.o3.gen
// RUN: FileCheck %s < %t.nodal-accumulation.o3.gen
// RUN: %inputgen-gpu replay-checked %t.nodal-accumulation.o3.generate --inputgen-data=%t.nodal-accumulation.o3.record > %t.nodal-accumulation.o3.replay
// RUN: sed 's/^replay //' %t.nodal-accumulation.o3.replay > %t.nodal-accumulation.o3.normalized
// RUN: sed '/^serialized input = /d' %t.nodal-accumulation.o3.gen > %t.nodal-accumulation.o3.gen.results
// RUN: cmp %t.nodal-accumulation.o3.gen.results %t.nodal-accumulation.o3.normalized

// RUN: %inputgen-gpu-build lookup -O1 %S/../apps/cross-section-lookup.c %t.cross-section-lookup.o1
// RUN: %inputgen-gpu generate --seed=0 --num-teams=1 --num-threads=1 --objects-per-thread=7 --object-bytes=8192 --int-min=1 --int-max=3 --float-min=0 %t.cross-section-lookup.o1.generate --inputgen-data=%t.cross-section-lookup.o1.record > %t.cross-section-lookup.o1.gen
// RUN: FileCheck %s < %t.cross-section-lookup.o1.gen
// RUN: %inputgen-gpu replay-checked %t.cross-section-lookup.o1.generate --inputgen-data=%t.cross-section-lookup.o1.record > %t.cross-section-lookup.o1.replay
// RUN: sed 's/^replay //' %t.cross-section-lookup.o1.replay > %t.cross-section-lookup.o1.normalized
// RUN: sed '/^serialized input = /d' %t.cross-section-lookup.o1.gen > %t.cross-section-lookup.o1.gen.results
// RUN: cmp %t.cross-section-lookup.o1.gen.results %t.cross-section-lookup.o1.normalized

// RUN: %inputgen-gpu-build lookup -O2 %S/../apps/cross-section-lookup.c %t.cross-section-lookup.o2
// RUN: %inputgen-gpu generate --seed=0 --num-teams=1 --num-threads=1 --objects-per-thread=7 --object-bytes=8192 --int-min=1 --int-max=3 --float-min=0 %t.cross-section-lookup.o2.generate --inputgen-data=%t.cross-section-lookup.o2.record > %t.cross-section-lookup.o2.gen
// RUN: FileCheck %s < %t.cross-section-lookup.o2.gen
// RUN: %inputgen-gpu replay-checked %t.cross-section-lookup.o2.generate --inputgen-data=%t.cross-section-lookup.o2.record > %t.cross-section-lookup.o2.replay
// RUN: sed 's/^replay //' %t.cross-section-lookup.o2.replay > %t.cross-section-lookup.o2.normalized
// RUN: sed '/^serialized input = /d' %t.cross-section-lookup.o2.gen > %t.cross-section-lookup.o2.gen.results
// RUN: cmp %t.cross-section-lookup.o2.gen.results %t.cross-section-lookup.o2.normalized

// RUN: %inputgen-gpu-build lookup -O3 %S/../apps/cross-section-lookup.c %t.cross-section-lookup.o3
// RUN: %inputgen-gpu generate --seed=0 --num-teams=1 --num-threads=1 --objects-per-thread=7 --object-bytes=8192 --int-min=1 --int-max=3 --float-min=0 %t.cross-section-lookup.o3.generate --inputgen-data=%t.cross-section-lookup.o3.record > %t.cross-section-lookup.o3.gen
// RUN: FileCheck %s < %t.cross-section-lookup.o3.gen
// RUN: %inputgen-gpu replay-checked %t.cross-section-lookup.o3.generate --inputgen-data=%t.cross-section-lookup.o3.record > %t.cross-section-lookup.o3.replay
// RUN: sed 's/^replay //' %t.cross-section-lookup.o3.replay > %t.cross-section-lookup.o3.normalized
// RUN: sed '/^serialized input = /d' %t.cross-section-lookup.o3.gen > %t.cross-section-lookup.o3.gen.results
// RUN: cmp %t.cross-section-lookup.o3.gen.results %t.cross-section-lookup.o3.normalized
