# Exact symbolic check of the Laplace-transform evaluation of
#   K0 = int_0^1 E[Y_u^2 max Y] du  (Y a standard one-dimensional Brownian bridge)
# used in the proof of Theorem 7.1.  Requires sympy.
import sympy as sp

k, s, m, y, T, K0 = sp.symbols('k s m y T K0', positive=True)

# free resolvent from 0 to y and resolvent killed at the barrier m (0 <= m, y < m)
def free(yv):
    return sp.exp(-k * sp.Abs(yv)) / k

def killed(yv, mv):
    return (sp.exp(-k * sp.Abs(yv)) - sp.exp(-k * (2 * mv - yv))) / k

# inner m-integral for y > 0: the killed term vanishes for m < y
yp = sp.symbols('yp', positive=True)
inner_pos = sp.integrate(free(yp) ** 2, (m, 0, yp)) + \
    sp.integrate(sp.simplify(free(yp) ** 2 - killed(yp, m) ** 2), (m, yp, sp.oo))
claim_pos = sp.exp(-2 * k * yp) * (yp + sp.Rational(3, 4) / k) / k ** 2
print("inner m-integral, y>0, matches claim:", sp.simplify(inner_pos - claim_pos) == 0)

# inner m-integral for y = -yn < 0
yn = sp.symbols('yn', positive=True)
inner_neg = sp.integrate(sp.simplify(free(-yn) ** 2 - killed(-yn, m) ** 2), (m, 0, sp.oo))
claim_neg = sp.exp(-2 * k * yn) * (sp.Rational(3, 4) / k) / k ** 2
print("inner m-integral, y<0, matches claim:", sp.simplify(inner_neg - claim_neg) == 0)

# outer y-integral of y^2 times the inner integral
outer = sp.integrate(yp ** 2 * claim_pos, (yp, 0, sp.oo)) + \
    sp.integrate(yn ** 2 * claim_neg, (yn, 0, sp.oo))
outer = sp.simplify(outer)
print("y-integral =", outer, " (claim 3/(4 k^6)):", sp.simplify(outer - sp.Rational(3, 4) / k ** 6) == 0)
outer_s = sp.simplify(outer.subs(k, sp.sqrt(2 * s)))
print("in terms of s:", outer_s)

# Laplace transform of the scaling expression K0 T^2 / sqrt(2 pi)
lap = sp.integrate(sp.exp(-s * T) * K0 * T ** 2 / sp.sqrt(2 * sp.pi), (T, 0, sp.oo))
sol = sp.solve(sp.Eq(lap, outer_s), K0)[0]
print("K0 =", sp.simplify(sol), "=", sp.N(sol, 20))
print("claim 3 sqrt(2 pi)/64 :", sp.simplify(sol - 3 * sp.sqrt(2 * sp.pi) / 64) == 0)

# leading variance coefficient c L K0 / (3 pi) versus c L / (32 sqrt(2 pi))
coef = sp.simplify(sol / (3 * sp.pi))
print("K0/(3 pi) =", coef, " equals 1/(32 sqrt(2 pi)):",
      sp.simplify(coef - 1 / (32 * sp.sqrt(2 * sp.pi))) == 0, "=", sp.N(coef, 15))
