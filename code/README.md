Programs for the remarks of main.tex. Each prints to stdout; the outputs are saved in ../data/<name>.txt
(wall times in ../data/<name>.time). They need numpy, scipy and sympy and limit themselves to two threads.

- deletion_check.py     Remark 3.3: tests the deletion estimate (3.2) on 2000 random polygonal configurations
                        (exact discrete p- and q-variation by dynamic programming over all sample points).
- k0_laplace_symbolic.py Remark 7.2: symbolic check of the resolvent computation giving K0 = 3 sqrt(2 pi)/64
                        and of K0/(3 pi) = 1/(32 sqrt(2 pi)).
- k0_quad.py            Remark 7.2: quadrature of int_0^1 E[Y_u^2 max Y] du from the law of max Y given Y_u.
- k0_mc2.py             Remark 7.2: Monte Carlo for E[A^2 R_y] (3e5 bridges, 1024 steps, exact piece extrema).
- var_segment_mc.py     Remark 7.2: end-to-end Campbell-formula Monte Carlo for Var(S_eps)/eps^{3/2}, c = L = 1,
                        eps = 1e-4, hits decided geometrically on 1500-step bridges.

Run, e.g.:  OMP_NUM_THREADS=2 python3 -I deletion_check.py > ../data/deletion_check.txt
All five programs were rerun on 8 Dec 2026 and reproduce the outputs in ../data/ (for k0_quad.py up to the
last digits of the quadrature error estimate).
