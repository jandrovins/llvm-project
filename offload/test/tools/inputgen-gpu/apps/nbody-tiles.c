// All-pairs n-body, as in the nbody sample of the CUDA Samples: two teams of
// 128 threads, one body each, every thread sharing all 256 bodies. Each team
// loads the bodies a tile of 128 at a time into __shared__ memory between
// barriers, and each thread sums the acceleration on its body and updates its
// velocity in place; then the threads' kinetic energies are reduced in
// __shared__ memory, and the last team to finish (a fence and a counter
// starting at 0) adds the teams' partials into the total energy. The counter
// is the only integer input (--int-min=0 --int-max=0); positions, masses and
// velocities are at least 1.
//
// Observables: every thread also sums the acceleration on its neighbour's body
// and reads the neighbour's velocity back from memory after a barrier,
// returning -12345.5 if it differs from what it computed, so the in-place
// writes are checked; thread 0 of each team returns its team's energy, nonzero,
// and thread 1 of the last team the total, which must be their sum
// (Inputs/last-team.awk). Written from scratch for this test.
// The CUDA Samples: BSD 3-Clause license, which allows a rewrite.
// RUN: %inputgen-gpu-build nbody -O0 %s %t.O0
// RUN: %inputgen-gpu generate --seed=0 --int-min=0 --int-max=0 --float-min=1 --num-teams=2 --num-threads=128 --object-bytes=4096 %t.O0.generate --inputgen-data=%t.O0.record 2>/dev/null | grep -v '^serialized' > %t.O0.gen
// RUN: %inputgen-gpu replay %t.O0.replay --inputgen-data=%t.O0.record | sed -e 's/^replay //' > %t.O0.rep
// RUN: %inputgen-gpu replay-checked %t.O0.generate --inputgen-data=%t.O0.record | sed -e 's/^replay //' > %t.O0.chk
// RUN: %inputgen-gpu-build nbody -O2 %s %t.O2
// RUN: %inputgen-gpu generate --seed=0 --int-min=0 --int-max=0 --float-min=1 --num-teams=2 --num-threads=128 --object-bytes=4096 %t.O2.generate --inputgen-data=%t.O2.record 2>/dev/null | grep -v '^serialized' > %t.O2.gen
// RUN: %inputgen-gpu replay %t.O2.replay --inputgen-data=%t.O2.record | sed -e 's/^replay //' > %t.O2.rep
// RUN: %inputgen-gpu replay-checked %t.O2.generate --inputgen-data=%t.O2.record | sed -e 's/^replay //' > %t.O2.chk
// RUN: awk -v Partials="0 128" -v Totals="1 129" -f %S/../Inputs/last-team.awk %t.O0.gen > %t.O0.gen.f
// RUN: awk -v Partials="0 128" -v Totals="1 129" -f %S/../Inputs/last-team.awk %t.O0.rep > %t.O0.rep.f
// RUN: awk -v Partials="0 128" -v Totals="1 129" -f %S/../Inputs/last-team.awk %t.O0.chk > %t.O0.chk.f
// RUN: awk -v Partials="0 128" -v Totals="1 129" -f %S/../Inputs/last-team.awk %t.O2.gen > %t.O2.gen.f
// RUN: awk -v Partials="0 128" -v Totals="1 129" -f %S/../Inputs/last-team.awk %t.O2.rep > %t.O2.rep.f
// RUN: awk -v Partials="0 128" -v Totals="1 129" -f %S/../Inputs/last-team.awk %t.O2.chk > %t.O2.chk.f
// RUN: cmp %t.O0.gen.f %t.O0.rep.f
// RUN: cmp %t.O0.gen.f %t.O0.chk.f
// RUN: cmp %t.O2.gen.f %t.O2.rep.f
// RUN: cmp %t.O2.gen.f %t.O2.chk.f
// RUN: not grep -- '= -12345.5$' %t.O0.gen %t.O2.gen
// RUN: FileCheck %s < %t.O0.gen.f
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
//
// CHECK: {{^}}object args+0 = 0x{{[0-9a-f]+}}{{$}}
// CHECK-NEXT: {{^}}object args+8 = 0x{{[0-9a-f]+}}{{$}}
// CHECK-NEXT: {{^}}object args+16 = 0x{{[0-9a-f]+}}{{$}}
// CHECK-NEXT: {{^}}object args+24 = 0x{{[0-9a-f]+}}{{$}}
// CHECK-NEXT: {{^}}object args+32 = 0x{{[0-9a-f]+}}{{$}}
// CHECK-NEXT: {{^}}total = {{[0-9.e+-]+}}{{$}}

#include "gpu-thread-id.h"

#define TEAM 128
#define FAILED -12345.5

struct Body {
  float X, Y, Z, Mass;
};

static __attribute__((address_space(3), loader_uninitialized)) struct Body
    Tile[TEAM];
static __attribute__((address_space(3), loader_uninitialized)) double
    Energy[TEAM];
static __attribute__((address_space(3), loader_uninitialized)) unsigned Last;

static void pull(float *Acc, const struct Body *On,
                 const __attribute__((address_space(3))) struct Body *By) {
  float Dx = By->X - On->X, Dy = By->Y - On->Y, Dz = By->Z - On->Z;
  float D2 = Dx * Dx + Dy * Dy + Dz * Dz + 0.01f;
  float Inv = By->Mass / (D2 * __builtin_sqrtf(D2));
  Acc[0] += Dx * Inv;
  Acc[1] += Dy * Inv;
  Acc[2] += Dz * Inv;
}

static float step(float V, float Acc) { return V + 0.01f * Acc; }

double nbody(const struct Body *Bodies, float *Velocities, double *Partials,
             unsigned *Done, double *Total) {
  long Thread = GPU_THREAD_ID(), Team = GPU_TEAM_ID();
  long Teams = GPU_NUM_TEAMS(), I = Team * TEAM + Thread;
  const struct Body *Me = &Bodies[I], *Other = &Bodies[I ^ 1];
  float Mine[3] = {0, 0, 0}, Theirs[3] = {0, 0, 0};
  for (long Start = 0; Start < Teams * TEAM; Start += TEAM) {
    // Field by field: a struct copy at -O0 is a memcpy without field types,
    // which InputGen GPU cannot generate inputs for.
    const struct Body *From = &Bodies[Start + Thread];
    Tile[Thread].X = From->X;
    Tile[Thread].Y = From->Y;
    Tile[Thread].Z = From->Z;
    Tile[Thread].Mass = From->Mass;
    GPU_TEAM_BARRIER();
    for (int J = 0; J < TEAM; ++J) {
      pull(Mine, Me, &Tile[J]);
      pull(Theirs, Other, &Tile[J]);
    }
    GPU_TEAM_BARRIER();
  }
  float *V = Velocities + 3 * I, *W = Velocities + 3 * (I ^ 1);
  float Expected[3];
  for (int K = 0; K < 3; ++K)
    Expected[K] = step(W[K], Theirs[K]);
  GPU_TEAM_BARRIER();
  for (int K = 0; K < 3; ++K)
    V[K] = step(V[K], Mine[K]);
  GPU_TEAM_BARRIER();
  int Ok = W[0] == Expected[0] && W[1] == Expected[1] && W[2] == Expected[2];
  Energy[Thread] = 0.5 * Me->Mass * (V[0] * V[0] + V[1] * V[1] + V[2] * V[2]);
  GPU_TEAM_BARRIER();
  for (long Half = TEAM / 2; Half; Half /= 2) {
    if (Thread < Half)
      Energy[Thread] += Energy[Thread + Half];
    GPU_TEAM_BARRIER();
  }
  if (Thread == 0) {
    Partials[Team] = Energy[0];
    GPU_DEVICE_FENCE();
    Last = __atomic_fetch_add(Done, 1, __ATOMIC_ACQ_REL) == Teams - 1;
  }
  GPU_TEAM_BARRIER();
  if (!Ok)
    return FAILED;
  if (Thread == 0)
    return Energy[0];
  if (Thread != 1)
    return 1;
  if (!Last)
    return 0;
  GPU_DEVICE_FENCE();
  double Sum = 0;
  for (long T = 0; T < Teams; ++T)
    Sum += Partials[T];
  *Total = Sum;
  return Sum;
}
