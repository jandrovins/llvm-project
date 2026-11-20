// A nuclear cross-section lookup, the core computation of Monte Carlo neutron
// transport proxy applications such as XSBench: flattened two-dimensional
// indexing into an array of structs, through nested helper calls. Written from
// scratch for this test.
//
// RUN: %inputgen-gpu-build lookup -O0 %s %t
// RUN: %inputgen-gpu generate --seed=0 --int-min=1 --int-max=3 --float-min=0 %t.generate --num-teams=1 --num-threads=1 --objects-per-thread=7 --object-bytes=8192 | FileCheck --check-prefix=GENERATE %s
// RUN: %inputgen-gpu replay %t.replay --objects-per-thread=2 | FileCheck --check-prefix=REPLAY %s
//
// The result is a weak oracle, so also check the record is reproducible.
// RUN: %inputgen-gpu generate --seed=0 --int-min=1 --int-max=3 --float-min=0 %t.generate --inputgen-data %t.again --num-teams=1 --num-threads=1 --objects-per-thread=7 --object-bytes=8192
// RUN: cmp %t.inputgen %t.again
//
// RUN: %inputgen-gpu generate --seed=0 --int-min=1 --int-max=3 --float-min=0 %t.generate --inputgen-data %t.threads --num-teams=2 --num-threads=2 --objects-per-thread=7 --object-bytes=8192 | FileCheck --check-prefix=GENERATE-THREADS %s
// RUN: %inputgen-gpu replay %t.replay --inputgen-data %t.threads --num-threads=1 | FileCheck --check-prefix=REPLAY-THREADS %s
//
// RUN: %not %inputgen-gpu generate --seed=0 --int-min=1 --int-max=3 --float-min=0 %t.generate --inputgen-data %t.capacity --num-teams=1 --num-threads=1 --objects-per-thread=6 --object-bytes=8192 2>&1 | FileCheck --check-prefix=CAPACITY %s
// RUN: %inputgen-gpu generate --seed=0 --int-min=1 --int-max=3 --float-min=0 %t.generate --inputgen-data %t.grown --num-teams=1 --num-threads=1 --objects-per-thread=7 --object-bytes=256 2>&1 | FileCheck --check-prefix=GROWN %s
//
// At -O1 the local arrays get lifetime markers, which the pass accepts.
// RUN: %inputgen-gpu-build lookup -O1 %s %t.o1
// RUN: %inputgen-gpu generate --seed=0 --int-min=1 --int-max=3 --float-min=0 %t.o1.generate --num-teams=1 --num-threads=1 --objects-per-thread=7 --object-bytes=8192 | FileCheck --check-prefix=GENERATE %s
// RUN: %inputgen-gpu replay %t.o1.replay --objects-per-thread=2 | FileCheck --check-prefix=REPLAY %s
//
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher

// The kernel needs GridKind in {0, 1, 2}, a non-negative Energy, and sizes
// whose products fit an object; with the default ranges most seeds break one of
// these and get error 3. Integers 1 to 3 and floating-point values from 0 keep
// all four threads of the launches below inside their objects with seed 0, and
// no channel is NaN.
//
// GENERATE: {{^}}result[0] = 0{{$}}
// REPLAY: {{^}}replay result[0] = 0{{$}}
//
// GENERATE-THREADS:      {{^}}result[0] = 0{{$}}
// GENERATE-THREADS-NEXT: {{^}}result[1] = 0{{$}}
// GENERATE-THREADS-NEXT: {{^}}result[2] = 0{{$}}
// GENERATE-THREADS-NEXT: {{^}}result[3] = 0{{$}}
//
// REPLAY-THREADS:      {{^}}replay result[0] = 0{{$}}
// REPLAY-THREADS-NEXT: {{^}}replay result[1] = 0{{$}}
// REPLAY-THREADS-NEXT: {{^}}replay result[2] = 0{{$}}
// REPLAY-THREADS-NEXT: {{^}}replay result[3] = 0{{$}}
//
// The 7 objects are the arguments and the 6 pointer arguments, including
// UnifiedEnergies, which this path never dereferences.
// CAPACITY: device GPU thread 0 reported InputGen factory error 2
//
// With these values the lookup reaches past the end of a 256-byte object, and
// growing it needs more than the default pool of seven 256-byte objects:
// generation runs again with twice the pool.
// GROWN: the pool of 1792 bytes ran out; generating again with 3584
// GROWN: {{^}}result[0] = 0{{$}}

#define NUM_CHANNELS 5

enum { UnifiedGrid = 0, IsotopeGrid = 1, BinnedGrid = 2 };

struct GridPoint {
  double Energy;
  double Channels[NUM_CHANNELS];
};

// The last index in [Low, High] whose energy does not exceed Energy.
static long bisectEnergies(const double *Energies, long Low, long High,
                           double Energy) {
  while (High - Low > 1) {
    long Middle = Low + (High - Low) / 2;
    if (Energies[Middle] > Energy)
      High = Middle;
    else
      Low = Middle;
  }
  return Low;
}

static long bisectPoints(const struct GridPoint *Points, long Low, long High,
                         double Energy) {
  while (High - Low > 1) {
    long Middle = Low + (High - Low) / 2;
    if (Points[Middle].Energy > Energy)
      High = Middle;
    else
      Low = Middle;
  }
  return Low;
}

// Finds the point below Energy within one isotope's PointsPerIsotope points.
static const struct GridPoint *
findLowerPoint(const struct GridPoint *IsotopePoints, const int *BinTable,
               long NumIsotopes, long PointsPerIsotope, long NumBins,
               int GridKind, int Isotope, long Bin, double Energy) {
  long Last = PointsPerIsotope - 1;
  long Lower;
  if (GridKind == IsotopeGrid) {
    Lower = bisectPoints(IsotopePoints, 0, Last, Energy);
  } else if (GridKind == UnifiedGrid) {
    Lower = BinTable[Bin * NumIsotopes + Isotope];
  } else {
    long First = BinTable[Bin * NumIsotopes + Isotope];
    long Next = Bin == NumBins - 1
                    ? Last
                    : BinTable[(Bin + 1) * NumIsotopes + Isotope] + 1;
    if (Energy <= IsotopePoints[First].Energy)
      Lower = 0;
    else if (Energy >= IsotopePoints[Next].Energy)
      Lower = Last;
    else
      Lower = bisectPoints(IsotopePoints, First, Next, Energy);
  }
  // The point above must exist too.
  return &IsotopePoints[Lower == Last ? Last - 1 : Lower];
}

// Adds one isotope's interpolated cross sections, scaled by its density.
static void addIsotope(const struct GridPoint *Below, double Energy,
                       double Density, double *Total) {
  const struct GridPoint *Above = Below + 1;
  double Weight = (Above->Energy - Energy) / (Above->Energy - Below->Energy);
  for (int C = 0; C < NUM_CHANNELS; ++C) {
    double Span = Above->Channels[C] - Below->Channels[C];
    Total[C] += (Above->Channels[C] - Weight * Span) * Density;
  }
}

static void lookupMaterial(double Energy, int Material, long NumIsotopes,
                           long PointsPerIsotope, const int *IsotopeCounts,
                           const double *Densities,
                           const double *UnifiedEnergies, const int *BinTable,
                           const struct GridPoint *Points,
                           const int *MaterialIsotopes, double *Total,
                           int GridKind, int NumBins, int MaxIsotopes) {
  for (int C = 0; C < NUM_CHANNELS; ++C)
    Total[C] = 0.0;

  long Bin = -1;
  if (GridKind == UnifiedGrid)
    Bin = bisectEnergies(UnifiedEnergies, 0, NumIsotopes * PointsPerIsotope - 1,
                         Energy);
  else if (GridKind == BinnedGrid)
    Bin = (long)(Energy * NumBins);

  long Row = (long)Material * MaxIsotopes;
  for (int N = 0; N < IsotopeCounts[Material]; ++N) {
    int Isotope = MaterialIsotopes[Row + N];
    const struct GridPoint *Below =
        findLowerPoint(&Points[Isotope * PointsPerIsotope], BinTable,
                       NumIsotopes, PointsPerIsotope, NumBins, GridKind,
                       Isotope, Bin, Energy);
    addIsotope(Below, Energy, Densities[Row + N], Total);
  }
}

// The entry function: owns the output and reports how many channels are NaN.
long lookup(double Energy, int Material, long NumIsotopes,
            long PointsPerIsotope, const int *IsotopeCounts,
            const double *Densities, const double *UnifiedEnergies,
            const int *BinTable, const struct GridPoint *Points,
            const int *MaterialIsotopes, int GridKind, int NumBins,
            int MaxIsotopes) {
  double Total[NUM_CHANNELS];
  lookupMaterial(Energy, Material, NumIsotopes, PointsPerIsotope, IsotopeCounts,
                 Densities, UnifiedEnergies, BinTable, Points, MaterialIsotopes,
                 Total, GridKind, NumBins, MaxIsotopes);
  long NaNChannels = 0;
  for (int C = 0; C < NUM_CHANNELS; ++C)
    if (Total[C] != Total[C])
      ++NaNChannels;
  return NaNChannels;
}
