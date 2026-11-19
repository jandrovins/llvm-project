// The optimized apps already exercise checked replay; fill out the -O0
// matrix using the same launches and results as the original app tests.
// Sparse matrix-vector multiply already checks this path at -O0.
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
// RUN: %inputgen-gpu-build lookup -O0 %S/../apps/cross-section-lookup.c %t.lookup
// RUN: %inputgen-gpu generate --seed=0 --int-min=1 --int-max=3 --float-min=0 --num-teams=1 --num-threads=1 --objects-per-thread=7 --object-bytes=8192 %t.lookup.generate | FileCheck %S/../apps/cross-section-lookup.c --check-prefix=GENERATE
// RUN: %inputgen-gpu replay-checked %t.lookup.generate | FileCheck %S/../apps/cross-section-lookup.c --check-prefix=REPLAY
//
// RUN: %inputgen-gpu-build spmv -O0 %S/../apps/csr-spmv.c %t.spmv
// RUN: %inputgen-gpu generate --seed=0 --num-teams=2 --num-threads=4 --objects-per-thread=7 %t.spmv.generate | FileCheck %S/../apps/csr-spmv.c --check-prefix=GENERATE
// RUN: %inputgen-gpu replay-checked %t.spmv.generate | FileCheck %S/../apps/csr-spmv.c --check-prefix=REPLAY
//
// RUN: %inputgen-gpu-build histogram -O0 %S/../apps/histogram-bytes.c %t.histogram
// RUN: %inputgen-gpu generate --seed=0 --num-teams=2 --num-threads=4 --object-bytes=2048 %t.histogram.generate | FileCheck %S/../apps/histogram-bytes.c --check-prefix=GENERATE
// RUN: %inputgen-gpu replay-checked %t.histogram.generate | FileCheck %S/../apps/histogram-bytes.c --check-prefix=REPLAY
//
// RUN: %inputgen-gpu-build accumulate -O0 %S/../apps/nodal-accumulation.c %t.accumulate
// RUN: %inputgen-gpu generate --seed=0 --num-teams=3 --num-threads=4 %t.accumulate.generate | FileCheck %S/../apps/nodal-accumulation.c --check-prefix=GENERATE
// RUN: %inputgen-gpu replay-checked %t.accumulate.generate | FileCheck %S/../apps/nodal-accumulation.c --check-prefix=REPLAY
//
// RUN: %inputgen-gpu-build pagerank -O0 %S/../apps/pagerank-pull.c %t.pagerank
// RUN: %inputgen-gpu generate --seed=0 --num-teams=2 --num-threads=4 --objects-per-thread=6 %t.pagerank.generate | FileCheck %S/../apps/pagerank-pull.c --check-prefix=GENERATE
// RUN: %inputgen-gpu replay-checked %t.pagerank.generate | FileCheck %S/../apps/pagerank-pull.c --check-prefix=REPLAY
//
// RUN: %inputgen-gpu-build stencil -O0 %S/../apps/stencil-2d.c %t.stencil
// RUN: %inputgen-gpu generate --seed=0 --num-teams=2 --num-threads=4 %t.stencil.generate | FileCheck %S/../apps/stencil-2d.c --check-prefix=GENERATE
// RUN: %inputgen-gpu replay-checked %t.stencil.generate | FileCheck %S/../apps/stencil-2d.c --check-prefix=REPLAY
