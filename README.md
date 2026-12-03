# Nonogram solver

Exact line propagation by dynamic programming over placements (counts how
many placements put each cell filled or empty, and forces the cells that
agree in all of them), iterated to a fixed point; then probing (try a cell
both ways, propagate, keep the forced conclusions); then depth-first
backtracking with a most-constrained-line branch choice and a combined
row+column marginal for value ordering. Fixed work budgets only (counted
line solves) — no clock, no randomness — so two runs are byte-identical.

Node 22, stdlib only. Reads `/input/<id>/puzzle.txt`, writes
`/output/<id>/solution.txt` (`#` filled, `.` empty).
