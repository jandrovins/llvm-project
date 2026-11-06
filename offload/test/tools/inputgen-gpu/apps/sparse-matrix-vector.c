// A sparse matrix-vector product, the dominant kernel of conjugate gradient
// benchmarks such as HPCG, with a matrix that holds one column array and one
// value array per row: a struct of pointers with row arrays reached through
// double pointers, so one generated object per pointer field. Written from
// scratch for this test.
//
// RUN: %inputgen-gpu-build multiply -O0 %s %t
// RUN: %inputgen-gpu generate %t.image --num-teams=1 --num-threads=1 --objects-per-thread=27 | FileCheck --check-prefix=GENERATE %s
// RUN: %inputgen-gpu replay %t.image --objects-per-thread=2 | FileCheck --check-prefix=REPLAY %s
// RUN: %not %inputgen-gpu generate %t.image --inputgen-data %t.capacity --num-teams=1 --num-threads=1 --objects-per-thread=26 2>&1 | FileCheck --check-prefix=CAPACITY %s
//
// RUN: %inputgen-gpu-build multiply -O2 %s %t.o2
// RUN: %inputgen-gpu generate %t.o2.image --num-teams=1 --num-threads=1 --objects-per-thread=27 | FileCheck --check-prefix=GENERATE %s
// RUN: %inputgen-gpu replay %t.o2.image --objects-per-thread=2 | FileCheck --check-prefix=REPLAY %s
//
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher

// Every generated scalar is 9, so there are 9 rows of 9 entries. That needs 27
// objects: the arguments, 3 structs, 5 field arrays, and 2 arrays per row. Each
// row sums to 9 * (9.0 * 9.0) = 729, and the 9 rows sum to 6561.
//
// GENERATE: {{^}}result[0] = 6561{{$}}
// REPLAY: {{^}}replay result[0] = 6561{{$}}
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
