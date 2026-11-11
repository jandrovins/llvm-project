// MISSING-DATA: error: failed to open replay data file
// GENERATE: serialized input =
// With seed 0, Count is 6 and the 6 values sum to 52.
// GENERATE: result[0] = 52
// REPLAY: replay result[0] = 52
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
