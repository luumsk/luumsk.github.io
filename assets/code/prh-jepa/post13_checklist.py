"""PRH and JEPA, part 13: what is a good view of a brain MRI? A checklist.

Reproduces every number in the post:
https://luumsk.github.io/blog/2026/prh-jepa-13-good-view-mri/

A linear-Gaussian stand-in for multi-sequence MRI:
  anatomy  z ~ N(0, I_4)            (the world state, one per patient)
  scanner  s ~ N(0, I_2)            (the nuisance, one per scan session)
  scan     x = A_m z + 2 B_m s + 0.5 e,   m in {T1, FLAIR}, x in R^12.
A whitened JEPA with a linear encoder and identity predictor, trained on
positive pairs (u, v), maximizes tr(W^T C_uv W) subject to W^T C_uu W = I:
a generalized eigenproblem, solved here in closed form.
Three view designs per sequence:
  masked copies      two noisy copies of ONE scan (share anatomy and scanner);
  same-scanner pair  two scans of one patient on the same scanner (share both);
  cross-scanner pair two scans of one patient on different scanners (share anatomy only).
Requires: numpy, scipy. Runs in a few seconds.
"""
import numpy as np
from scipy.linalg import eigh

rng = np.random.default_rng(0)
np.set_printoptions(precision=3, suppress=True)
dz, ds, dx, k = 4, 2, 12, 4
A = {m: rng.normal(size=(dx, dz)) / np.sqrt(dz) for m in ("T1", "FLAIR")}
B = {m: rng.normal(size=(dx, ds)) / np.sqrt(ds) for m in ("T1", "FLAIR")}
SCAN, NOISE, MASK = 2.0, 0.5, 0.5


def scan(m, z, s):
    return z @ A[m].T + SCAN * s @ B[m].T + NOISE * rng.normal(size=(len(z), dx))


def train(m, design, n=20000):
    """Closed-form whitened linear JEPA on one sequence's positive pairs."""
    z = rng.normal(size=(n, dz))
    s1 = rng.normal(size=(n, ds))
    if design == "masked copies":
        x = scan(m, z, s1)
        u = x + MASK * rng.normal(size=x.shape)
        v = x + MASK * rng.normal(size=x.shape)
    elif design == "same-scanner pair":
        u, v = scan(m, z, s1), scan(m, z, s1)
    else:                                            # cross-scanner pair
        u, v = scan(m, z, s1), scan(m, z, rng.normal(size=(n, ds)))
    Cuu = np.cov(np.vstack([u, v]).T)
    Cuv = (u - u.mean(0)).T @ (v - v.mean(0)) / n
    lam, W = eigh((Cuv + Cuv.T) / 2, Cuu)
    return W[:, ::-1][:, :k]                         # top-k: W^T Cuu W = I


def rankme(Z, eps=1e-7):
    sv = np.linalg.svd(Z, compute_uv=False)
    q = sv / sv.sum() + eps
    return float(np.exp(-(q * np.log(q)).sum()))


def mnn(F1, F2, kappa=10):
    def nn(F):
        F = F / np.linalg.norm(F, axis=1, keepdims=True)
        S = F @ F.T
        np.fill_diagonal(S, -np.inf)
        return np.argsort(-S, 1)[:, :kappa]
    a, b = nn(F1), nn(F2)
    return float(np.mean([len(set(a[i]) & set(b[i])) / kappa for i in range(len(F1))]))


def procrustes(F1, F2):
    U, _, Vt = np.linalg.svd(F1.T @ F2)
    return U @ Vt                                    # Q with F1 Q ≈ F2


designs = ("masked copies", "same-scanner pair", "cross-scanner pair")
print("== per design: what each sequence's encoder learns (k = 4 directions)")
enc = {}
for d in designs:
    enc[d] = {m: train(m, d) for m in ("T1", "FLAIR")}
    for m in ("T1", "FLAIR"):
        W = enc[d][m]
        Ca = W.T @ A[m] @ A[m].T @ W                 # covariance of E[f | z] (anatomy part)
        Cs = SCAN**2 * W.T @ B[m] @ B[m].T @ W       # variance explained by the scanner
        tot = np.trace(W.T @ (A[m] @ A[m].T + SCAN**2 * B[m] @ B[m].T + NOISE**2 * np.eye(dx)) @ W)
        rho = np.sum(np.sqrt(np.clip(np.linalg.eigvalsh(Ca), 0, None))) / k   # tr C^(1/2) / k
        print(f"{d:19s} {m:5s}: rho (anatomy-explained fraction) {rho:.3f}, "
              f"share of variance from scanner {np.trace(Cs) / tot:.3f}")

print("\n== evaluation: T1 encoder vs FLAIR encoder on 1,000 held-out patients")
n_fit, n_test = 2000, 1000
zf, zt = rng.normal(size=(n_fit, dz)), rng.normal(size=(n_test, dz))
for d in designs:
    W1, W2 = enc[d]["T1"], enc[d]["FLAIR"]
    for pairing in ("different scanners", "same scanner"):
        sf1, st1 = rng.normal(size=(n_fit, ds)), rng.normal(size=(n_test, ds))
        sf2 = sf1 if pairing == "same scanner" else rng.normal(size=(n_fit, ds))
        st2 = st1 if pairing == "same scanner" else rng.normal(size=(n_test, ds))
        F1f, F2f = scan("T1", zf, sf1) @ W1, scan("FLAIR", zf, sf2) @ W2
        F1t, F2t = scan("T1", zt, st1) @ W1, scan("FLAIR", zt, st2) @ W2
        mu1, mu2 = F1f.mean(0), F2f.mean(0)
        F1f, F2f, F1t, F2t = F1f - mu1, F2f - mu2, F1t - mu1, F2t - mu2
        Q = procrustes(F1f, F2f)
        err = float(np.mean(np.sum((F1t @ Q - F2t)**2, 1)))
        r1 = float(np.mean(((F1t @ Q) @ F2t.T).argmax(1) == np.arange(n_test)))
        print(f"{d:19s} | eval pairs on {pairing:18s}: mutual 10-NN {mnn(F1t, F2t):.3f} "
              f"(chance {10 / (n_test - 1):.3f}), held-out error {err:.2f}, R@1 {r1:.3f} (chance 0.001)")

print("\n== Theorem 3 bound vs measured (different-scanner evaluation)")
for d in designs:
    rhos = []
    for m in ("T1", "FLAIR"):
        W = enc[d][m]
        Ca = W.T @ A[m] @ A[m].T @ W
        rhos.append(np.sum(np.sqrt(np.clip(np.linalg.eigvalsh(Ca), 0, None))) / k)
    print(f"{d:19s}: rho T1 {rhos[0]:.3f}, FLAIR {rhos[1]:.3f} -> bound 2k(1 - min rho) = {2 * k * (1 - min(rhos)):.2f}")

print("\n== label-free monitors on 2,000 T1 scans (different scanners)")
zz, ss = rng.normal(size=(2000, dz)), rng.normal(size=(2000, ds))
X = scan("T1", zz, ss)
for d in designs:
    F = X @ enc[d]["T1"]
    # how much of the embedding a linear probe can read from the scanner
    coef, *_ = np.linalg.lstsq(np.c_[ss, np.ones(2000)], F, rcond=None)
    r2 = 1 - np.sum((F - np.c_[ss, np.ones(2000)] @ coef)**2) / np.sum((F - F.mean(0))**2)
    print(f"{d:19s}: RankMe {rankme(F):.2f} of {k}, mean std {F.std(0).mean():.3f}, "
          f"scanner R^2 {r2:.3f}")
