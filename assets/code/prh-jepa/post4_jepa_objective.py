"""PRH and JEPA, part 4: JEPA from first principles.

Reproduces every number in the post:
https://luumsk.github.io/blog/2026/prh-jepa-4-jepa-first-principles/

Toy one-dimensional settings for the three JEPA ingredients:
  section 3: L2 vs L1 predictors (conditional mean vs median), the minimum
             L1 loss as a conditional deviation, the envelope step behind
             V-JEPA's gradient formula, and the collapsed solution
             (also used in section 4);
  section 5: what the conditioning variable Delta buys the predictor;
  section 6: the EMA target encoder of I-JEPA (momentum 0.996 -> 1).
Requires: numpy. Runs in a few seconds.
"""
import numpy as np

rng = np.random.default_rng(0)
N = 200_000                                     # Monte Carlo sample size

# ---------------------------------------------------------------- section 5
# Two context features: s1 is shared by all target positions, s2 enters each
# position with its own sign and size. Target at position j:
#   y_j = s1 + b_j s2 + noise.
# Without Delta the predictor gives one answer for every position, so the best
# it can do is the position average E_j[y_j | s1, s2] = s1 + mean(b) s2 = s1.
# The encoder is still rewarded for keeping s1, but no longer for keeping s2.
b = np.array([1.5, 0.5, -0.5, -1.5])            # position-specific coefficient
sig = 0.5                                       # target noise std
s1 = rng.normal(size=N)
j = rng.integers(0, 4, size=N)                  # position = Delta
noise = rng.normal(size=N)
s2 = np.random.default_rng(5).normal(size=N)    # own stream: later draws unchanged
y = s1 + b[j] * s2 + sig * noise


def l2_fit(feats, groups=None):
    """Best linear L2 predictor; one fit per group if groups is given."""
    X = np.column_stack(feats + [np.ones(N)])
    if groups is None:
        coef = np.linalg.lstsq(X, y, rcond=None)[0]
        return np.mean((y - X @ coef) ** 2), coef[:-1]
    res, coefs = np.empty(N), []
    for q in range(4):
        k = groups == q
        coef = np.linalg.lstsq(X[k], y[k], rcond=None)[0]
        res[k] = y[k] - X[k] @ coef
        coefs.append(coef[:-1])
    return np.mean(res ** 2), np.array(coefs)


print("== section 5: conditioning variable")
_, coef_with = l2_fit([s1, s2], j)
_, coef_without = l2_fit([s1, s2])
print("coefficients (s1, s2) per position, with Delta:\n", coef_with.round(3))
print("coefficients (s1, s2), without Delta:", coef_without.round(3))
exact = {  # (encoder keeps, Delta given?) -> exact minimum L2 loss
    ("nothing", True): 1 + np.mean(b**2) + sig**2,
    ("s1", True): np.mean(b**2) + sig**2,
    ("s1, s2", True): sig**2,
    ("nothing", False): 1 + np.mean(b**2) + sig**2,
    ("s1", False): np.mean(b**2) + sig**2,
    ("s1, s2", False): np.mean(b**2) + sig**2,
}
feats = {"nothing": [], "s1": [s1], "s1, s2": [s1, s2]}
for (keep, with_delta), ex in exact.items():
    mc, _ = l2_fit(feats[keep], j if with_delta else None)
    print(f"encoder keeps {keep:8s} Delta={with_delta!s:5s}: "
          f"exact {ex:.3f}, MC {mc:.3f}")

# ---------------------------------------------------------------- section 6
m = 0.996
print("\n== section 6: EMA target encoder")
print(f"averaging window 1/(1-m) = {1/(1-m):.0f} steps")
print(f"half-life ln2 / -ln m = {np.log(2)/-np.log(m):.0f} steps")
print(f"weight left on a step 250 steps ago: m^250 = {m**250:.3f}")
# Toy: online weight theta_t = t (moves steadily); EMA lags behind it.
theta_bar = 0.0
for t in range(1, 5001):
    theta_bar = m * theta_bar + (1 - m) * t
print(f"online theta = 5000, EMA theta_bar = {theta_bar:.1f}, lag = {5000 - theta_bar:.1f}")

# ---------------------------------------------------------------- section 3
print("\n== section 3: L2 vs L1 predictors")
s = rng.normal(size=N)                          # context representation
eps = rng.exponential(1.0, size=N)              # skewed noise: mean 1, median ln 2
Y = s + eps                                     # target representation


def fit(loss, steps=4000, lr=0.5):
    """Gradient descent on a predictor P(s) = w s + b."""
    w, b = 0.0, 0.0
    for t in range(steps):
        r = w * s + b - Y
        g = 2 * r if loss == "L2" else np.sign(r)    # d loss / d prediction
        step = lr / np.sqrt(1 + t)
        w, b = w - step * np.mean(g * s), b - step * np.mean(g)
    return w, b


for loss in ("L2", "L1"):
    w, b = fit(loss)
    r = w * s + b - Y
    val = np.mean(r**2) if loss == "L2" else np.mean(np.abs(r))
    print(f"{loss}: slope {w:.3f}, intercept {b:.3f}, loss {val:.3f}")
print(f"targets: mean of noise = 1.000, median = ln 2 = {np.log(2):.3f}")
print(f"exact minima: L2 = Var(eps) = 1.000, L1 = E|eps - ln2| = ln 2 = {np.log(2):.3f}")
# Sign rule: d/dc E|Y - c| = P(Y < c) - P(Y > c)
for c in (0.3, np.log(2), 1.0):
    print(f"  c = {c:.3f}: P(eps<c) - P(eps>c) = {np.mean(eps < c) - np.mean(eps > c):+.3f}")

print("\n== section 3: minimum L1 loss = expected deviation of Y given e")
s1, s2 = rng.normal(size=N), rng.normal(size=N)
Yg = s1 + s2 + 0.5 * rng.normal(size=N)         # Var Y = 2.25
k = np.sqrt(2 / np.pi)                          # E|G| for G ~ N(0, 1)
for name, e, sd in (("collapsed (constant)", None, 1.5),      # sd(Y)
                    ("keeps s1", s1, np.sqrt(1.25)),         # sd(s2 + noise)
                    ("keeps s1 and s2", s1 + s2, 0.5)):      # sd(noise)
    if e is None:
        pred = np.median(Yg) * np.ones(N)
    else:                                        # Gaussian: median = mean = linear
        pred = np.polyval(np.polyfit(e, Yg, 1), e)
    print(f"{name:22s}: sd(Y | e) = {sd:.3f}, min L1 exact sqrt(2/pi)*sd = {k*sd:.3f}, "
          f"MC {np.mean(np.abs(Yg - pred)):.3f}")
print("collapsed context AND collapsed target: loss = 0.000 (trivial solution)")

print("\n== section 3: envelope step")
# Encoder e_t = s1 + t s2.  min_P L1(t) = sqrt(2/pi) * sd(Y | e_t),
# sd^2 = 2.25 - (1 + t)^2 / (1 + t^2).  Optimal predictor P*(e) = beta* e.
def min_l1(t):
    return k * np.sqrt(2.25 - (1 + t)**2 / (1 + t**2))


t0, h = 0.5, 1e-4
beta = (1 + t0) / (1 + t0**2)
total = (min_l1(t0 + h) - min_l1(t0 - h)) / (2 * h)                     # d/dt of the minimum
partial = np.mean(np.sign(beta * (s1 + t0 * s2) - Yg) * beta * s2)     # predictor held fixed
print(f"t = {t0}: optimal beta = {beta:.3f}, min L1 = {min_l1(t0):.3f}")
print(f"d/dt min_P L1 (finite difference) = {total:.4f}")
print(f"dL1/dt with P fixed at P* (MC)    = {partial:.4f}")
for t in (0.0, 0.5, 1.0):
    print(f"  t = {t}: min L1 = {min_l1(t):.3f}")
