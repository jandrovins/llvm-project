// A sparse matrix-vector product, the dominant kernel of conjugate gradient
// benchmarks such as HPCG, with a matrix that holds one column array and one
// value array per row: a struct of pointers with row arrays reached through
// double pointers, so one generated object per pointer field. Written from
// scratch for this test.
//
// RUN: %inputgen-gpu-build multiply -O0 %s %t
// RUN: %inputgen-gpu generate --seed=0 %t.generate --num-teams=1 --num-threads=1 --objects-per-thread=21 | FileCheck --check-prefix=GENERATE %s
// RUN: %inputgen-gpu replay %t.replay --objects-per-thread=2 | FileCheck --check-prefix=REPLAY %s
// RUN: %inputgen-gpu replay-checked %t.generate --objects-per-thread=2 | FileCheck --check-prefix=REPLAY %s
// RUN: %not %inputgen-gpu generate --seed=0 %t.generate --inputgen-data %t.capacity --num-teams=1 --num-threads=1 --objects-per-thread=20 2>&1 | FileCheck --check-prefix=CAPACITY %s
//
// RUN: %inputgen-gpu-build multiply -O2 %s %t.o2
// RUN: %inputgen-gpu generate --seed=19 %t.o2.generate --num-teams=1 --num-threads=1 --objects-per-thread=21 | FileCheck --check-prefix=GENERATE-O2 %s
// RUN: %inputgen-gpu replay %t.o2.replay --objects-per-thread=2 | FileCheck --check-prefix=REPLAY-O2 %s
// RUN: %inputgen-gpu replay-checked %t.o2.generate --objects-per-thread=2 | FileCheck --check-prefix=REPLAY-O2 %s
//
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher

// The row count bounds a loop and row lengths bound loops, so they are 1 to 8.
// With seed 0 the -O0 build's matrix has 6 rows. That needs 21 objects: the
// arguments, 3 structs, 5 field arrays, and 2 arrays per row. A value depends
// on the object it is in, and -O0 and -O2 first reach the objects in different
// orders, so the two builds read different values. At -O2 a guard compares
// each row length with 0, and its hint, 0 or 1, wins over the loop's: seed 19
// gives that build 4 rows of one entry each, where seed 0 gives one row.
//
// GENERATE: {{^}}result[0] = -44{{$}}
// REPLAY: {{^}}replay result[0] = -44{{$}}
// GENERATE-O2: {{^}}result[0] = 42{{$}}
// REPLAY-O2: {{^}}replay result[0] = 42{{$}}
// CAPACITY: device GPU thread 0 reported InputGen factory error 2

struct RowMatrix {
  int NumRows;
  char *RowLengths;
  int **RowColumns;
  double **RowValues;
};

struct DenseVector {
  int Length;
  double *Elements;
};

static double rowProduct(const double *Values, const int *Columns, int Length,
                         const double *Input) {
  double Product = 0.0;
  for (int Entry = 0; Entry < Length; ++Entry)
    Product += Values[Entry] * Input[Columns[Entry]];
  return Product;
}

// The entry function: reports the sum of Output, the product's only result.
long multiply(const struct RowMatrix *Matrix, const struct DenseVector *In,
              struct DenseVector *Out) {
  const double *Input = In->Elements;
  double *Output = Out->Elements;
  int NumRows = Matrix->NumRows;
  for (int Row = 0; Row < NumRows; ++Row) {
    const double *Values = Matrix->RowValues[Row];
    const int *Columns = Matrix->RowColumns[Row];
    Output[Row] = rowProduct(Values, Columns, Matrix->RowLengths[Row], Input);
  }

  double Total = 0.0;
  for (int Row = 0; Row < NumRows; ++Row)
    Total += Output[Row];
  return (long)Total;
}
