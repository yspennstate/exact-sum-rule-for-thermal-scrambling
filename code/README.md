# Programs

Numerical checks and figures for "An exact sum rule for thermal scrambling"
(https://doi.org/10.5281/zenodo.25678179). No proof depends on them. They generate their own
random Hamiltonians with fixed seeds and read no data.

- `figures.py` - the computed figures of the paper (`out/fig_d01.pdf` to `out/fig_d16.pdf`) and
  the numbers behind them (`out/checks.txt`). `--quick` runs smaller sizes. In the paper the
  eleventh of these is typeset in TikZ from the same values.
- `checks/sumrule_check.py`, `checks/static_check.py`, `checks/pair_check.py` - both sides of the
  sum rule, the static formula and the two-probe formula on small systems.
- `checks/defect_check.py` - the bound on the defect and the commutator envelope.
- `checks/check_inequality.py` - the inequality chain on small systems (optional argument: seed).
- `checks/bound_core.py` - functions shared by the checks.
- `echo_check.py` - the echo circuit for the two-sided measurement and its error constants.
- `holder_check.py`, `pulse_check.py`, `size_check.py`, `size_check_qudit.py`, `skew_check.py`,
  `star_size.py` - small checks of the inequalities, the pulse construction, the size bounds, the
  skewed version and the star example.

Run `python3 figures.py` from this folder, and each check from its own folder. Needs numpy and
matplotlib (tested with Python 3.9.6, numpy 2.0.2, matplotlib 3.9.4). The full figure run takes a
few minutes. Some numpy builds on macOS print "divide by zero encountered in matmul" warnings;
the results are not affected.

The last one or two points of the lower curve in the figure for two commuting probes on a chain
(`fig_d09`, inverse temperature 0.5, distances 7 and 8) are near or below double precision
rounding and differ from one machine to another.
