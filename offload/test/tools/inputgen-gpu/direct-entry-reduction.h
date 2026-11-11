// MISSING-DATA: error: failed to open replay data file
// GENERATE: serialized input =
// With seed 0, Count is 8 and the 8 values sum to 41.
// GENERATE: result[0] = 41
// REPLAY: replay result[0] = 41
// OUTPUT-ERROR: error: failed to open generated data file

struct Inputs {
  int *Values;
  int Count;
};

__attribute__((noinline)) int reduce(int *Values, int Count) {
  int Sum = 0;
  for (int I = 0; I < Count; ++I)
    Sum += Values[I];
  return Sum;
}

int vvv_foo(struct Inputs *Input) {
  return reduce(Input->Values, Input->Count);
}
