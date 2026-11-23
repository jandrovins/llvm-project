# For kernels in which which thread or team gets a piece of work varies from
# run to run, while the totals do not. Run on a run's output with
#   -v Sums="<indices>;<indices>..."  groups of threads whose results vary
#                                     while each group's sum does not;
#   -v Objects="<path> <path>..."     objects whose final bytes vary.
# Prints the output without those results and objects, then
# "sum <indices> = S" for each group. Fails if a group's sum is 0.
BEGIN {
  Groups = split(Sums, G, ";")
  for (g = 1; g <= Groups; ++g) {
    split(G[g], Members, " ")
    for (i in Members)
      GroupOf[Members[i]] = g
  }
  split(Objects, O, " ")
  for (i in O)
    Dropped[O[i]] = 1
}
/^result\[[0-9]+\] = / {
  Index = substr($0, 8, index($0, "]") - 8)
  if (Index in GroupOf) {
    Sum[GroupOf[Index]] += substr($0, index($0, " = ") + 3)
    next
  }
}
/^object / && ($2 in Dropped) { next }
{ print }
END {
  for (g = 1; g <= Groups; ++g) {
    if (Sum[g] == 0)
      exit 1
    print "sum " G[g] " = " Sum[g]
  }
}
