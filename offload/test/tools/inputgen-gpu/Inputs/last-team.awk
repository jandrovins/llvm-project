# For kernels whose last team to finish adds every team's partial into a
# total: which team that is differs from run to run, and so does the thread
# that returns the total. Run with -v Partials="<indices>" -v Totals="<indices>"
# on a run's output. Prints the output without the lines of the threads in
# Totals, then "total = T", so that two runs can be compared. Fails unless
# exactly one of those threads returned a nonzero total, every thread in
# Partials returned a nonzero partial, and the total is their sum, added in
# the order of Partials as the kernel adds them. With -v DropPartials=1, for
# partials that vary from run to run while their sum does not, the lines of
# the threads in Partials are left out too. With -v AllowZero=1 a partial may
# be 0, for work a team may have found none of.
BEGIN {
  split(Partials, P, " ")
  split(Totals, T, " ")
  for (i in T)
    IsTotal[T[i]] = 1
  for (i in P)
    IsPartial[P[i]] = 1
}
/^result\[[0-9]+\] = / {
  Index = substr($0, 8, index($0, "]") - 8)
  Value = substr($0, index($0, " = ") + 3)
  Results[Index] = Value
  if (DropPartials && (Index in IsPartial))
    next
  if (Index in IsTotal) {
    if (Value + 0 != 0) {
      Total = Value
      ++Count
    }
    next
  }
}
{ print }
END {
  Sum = 0
  for (i = 1; i in P; ++i) {
    if (!(P[i] in Results) || (!AllowZero && Results[P[i]] + 0 == 0))
      exit 1
    Sum += Results[P[i]]
  }
  if (Count != 1 || Total + 0 != Sum)
    exit 1
  print "total = " Total
}
