"""PRH and JEPA, part 7: LeJEPA, why an isotropic Gaussian, and how SIGReg enforces it.

Reproduces every number in the post:
https://luumsk.github.io/blog/2026/prh-jepa-7-lejepa-sigreg/

  section 1: Lemmas 1-2 (ridge bias, OLS variance) for isotropic vs anisotropic Z;
  section 2: the Fisher-information step of Theorem 1 (Gaussian vs Laplace, tr Sigma^-1);
  section 3: the Epps-Pulley statistic as in Algorithm 1, on random 1-D projections;
             an "X"-shaped cloud that is whitened but not Gaussian; a squashed cloud;
  section 4: a 3-point distribution with the first five moments of N(0, 1);
  section 5: the O(1/N) bias of Theorem 6, and the null level of EP;
  section 6: bounded gradients (Theorem 4) vs a moment loss, with one outlier.
Requires: numpy. Runs in about ten seconds.
"""
import numpy as np

rng = np.random.default_rng(0)
np.set_printoptions(precision=3, suppress=True)

# ---------------------------------------------------------------- section 1
print("== section 1: linear probes on isotropic vs anisotropic embeddings (K = 2)")
N, reps, sigma = 100, 4000, 1.0
spectra = {"isotropic (1, 1)": np.array([1.0, 1.0]), "anisotropic (1.9, 0.1)": np.array([1.9, 0.1])}
for name, lam in spectra.items():
    beta_true = np.array([0.0, 1.0])               # aligned with the weakest direction
    ols, ridge = [], []
    for _ in range(reps):
        Z = rng.normal(size=(N, 2)) * np.sqrt(lam)
        y = Z @ beta_true + sigma * rng.normal(size=N)
        G = Z.T @ Z
        ols.append(np.linalg.solve(G, Z.T @ y))
        ridge.append(np.linalg.solve(G + 10.0 * np.eye(2), Z.T @ y))
    ols, ridge = np.array(ols), np.array(ridge)
    print(f"{name:24s} sum 1/lambda = {np.sum(1/lam):6.3f} | "
          f"tr Var(OLS) MC {np.trace(np.cov(ols.T)):.4f}, "
          f"formula sigma^2/N * sum 1/lambda = {sigma**2 / N * np.sum(1/lam):.4f} | "
          f"ridge (lambda_wd = 10) bias norm MC {np.linalg.norm(ridge.mean(0) - beta_true):.3f}, "
          f"formula 10/(N lambda_min + 10) = {10 / (N * lam.min() + 10):.3f}")

# ---------------------------------------------------------------- section 2
print("\n== section 2: Fisher information J(p) = E |d/dx log p|^2")
x = rng.normal(size=10**6)
print(f"Gaussian, var 1: J = E[x^2] = {np.mean(x**2):.3f} (exact 1)")
b = 1 / np.sqrt(2)                                    # Laplace scale with variance 2 b^2 = 1
xl = rng.laplace(scale=b, size=10**6)
print(f"Laplace, var 1: score = -sign(x)/b, J = 1/b^2 = {1/b**2:.3f}, var check {xl.var():.3f}")
for name, lam in spectra.items():
    print(f"{name:24s} trace {lam.sum():.1f}: J of N(0, Sigma) = tr Sigma^-1 = {np.sum(1/lam):.3f}")

# ---------------------------------------------------------------- section 3
t = np.linspace(-5, 5, 17)                            # Algorithm 1: 17 knots on [-5, 5]
w = np.exp(-0.5 * t**2)                               # target CF of N(0,1), also the window


def ep(z):
    """Epps-Pulley statistic of 1-D samples z against N(0, 1), as in Algorithm 1."""
    ecf = np.exp(1j * np.outer(z, t)).mean(0)
    return len(z) * np.trapezoid(np.abs(ecf - w)**2 * w, t)


def directions(M):
    ang = np.arange(M) * np.pi / M                    # M directions on the half circle
    return np.stack([np.cos(ang), np.sin(ang)], 1), ang


n = 2000
gauss = rng.normal(size=(n, 2))
s = rng.choice([-1.0, 1.0], size=n)
g1 = rng.normal(size=n)
xshape = np.stack([g1, s * g1], 1)                    # x2 = +-x1: an "X"
squash = rng.normal(size=(n, 1)) * np.array([[np.cos(0.5), np.sin(0.5)]]) * np.sqrt(2)
print("\n== section 3: the clouds' covariances")
for name, Z in (("isotropic Gaussian", gauss), ("X shape", xshape), ("squashed onto a line", squash)):
    print(f"{name:22s} cov = {np.cov(Z.T).round(3).tolist()}")

A, ang = directions(10)
print("\n== section 3: EP along 10 directions on the half circle (angle in degrees)")
print("angle:            ", (ang * 180 / np.pi).round(0))
for name, Z in (("isotropic Gaussian", gauss), ("X shape", xshape), ("squashed onto a line", squash)):
    T = np.array([ep(Z @ a) for a in A])
    print(f"{name:22s} EP = {T.round(1)} | mean (SIGReg) {T.mean():.1f} | max {T.max():.1f}")

# ---------------------------------------------------------------- section 4
print("\n== section 4: 3-point distribution {-sqrt3, 0, sqrt3} w.p. {1/6, 2/3, 1/6}")
vals, probs = np.array([-np.sqrt(3), 0, np.sqrt(3)]), np.array([1, 4, 1]) / 6
for k in range(1, 7):
    gk = {1: 0, 2: 1, 3: 0, 4: 3, 5: 0, 6: 15}[k]
    print(f"moment {k}: 3-point {np.sum(probs * vals**k):6.3f}   N(0,1) {gk}")
three = rng.choice(vals, size=n, p=probs)
print(f"EP of 2000 samples: 3-point {ep(three):.1f}, Gaussian {ep(rng.normal(size=n)):.2f}")

# ---------------------------------------------------------------- section 5
print("\n== section 5: E|ecf(t)|^2 = |phi(t)|^2 + (1 - |phi(t)|^2)/N  (Theorem 6)")
for Nb in (16, 256):
    sims = np.array([np.abs(np.exp(1j * rng.normal(size=Nb)).mean())**2 for _ in range(20000)])
    phi2 = np.exp(-1.0)                               # |phi(1)|^2 for N(0,1)
    print(f"N = {Nb:3d}, t = 1: MC {sims.mean():.4f}, formula {phi2 + (1 - phi2) / Nb:.4f}")
null = [ep(rng.normal(size=n)) for _ in range(300)]
exact = np.sqrt(2 * np.pi) - np.sqrt(2 * np.pi / 3)   # int (1 - e^{-t^2}) e^{-t^2/2} dt
print(f"EP on exact Gaussian samples (N = {n}, 300 draws): mean {np.mean(null):.3f}, "
      f"sd {np.std(null):.3f}, 95th pct {np.percentile(null, 95):.3f}; "
      f"limit sqrt(2pi) - sqrt(2pi/3) = {exact:.3f}")

# ---------------------------------------------------------------- section 6
print("\n== section 6: gradient on one sample, EP vs a 4th-moment loss")


def ep_grad(z):
    """d EP / d z_i, from d ecf / d z_i = i t e^{i t z_i} / N (the factor N cancels)."""
    ecf = np.exp(1j * np.outer(z, t)).mean(0)
    integrand = 2 * np.real(np.conj(ecf - w)[None, :] * 1j * t * np.exp(1j * np.outer(z, t))) * w
    return np.trapezoid(integrand, t, axis=1)


def m4_grad(z):
    """d/dz_i of (mean z^4 - 3)^2."""
    return 2 * (np.mean(z**4) - 3) * 4 * z**3 / len(z)


z = rng.normal(size=256)
for out in (3.0, 30.0, 300.0):
    zz = z.copy()
    zz[0] = out
    print(f"outlier z_0 = {out:5.0f}: |dEP/dz_0| = {abs(ep_grad(zz)[0]):.3f}, "
          f"max_i |dEP/dz_i| = {np.abs(ep_grad(zz)).max():.3f}, "
          f"|d moment-loss/dz_0| = {abs(m4_grad(zz)[0]):.3g}")
