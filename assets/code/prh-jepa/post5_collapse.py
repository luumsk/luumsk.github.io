"""PRH and JEPA, part 5: collapse, and how the LeCun family prevents it.

Reproduces every number in the post:
https://luumsk.github.io/blog/2026/prh-jepa-5-collapse/

  section 1: complete vs dimensional collapse, seen in the covariance spectrum;
  section 2: Jing et al.'s linear dynamics dW/dt = W X (strong augmentation);
  section 3: VICReg's terms, why the hinge is on the std and not the variance,
             and a linear encoder trained with each term removed;
  section 4: VICReg and Barlow Twins in the whitened limit (an identity);
  section 5: Hadamard's inequality behind the information-theoretic reading;
  section 6: RankMe on the clouds of section 1.
Requires: numpy, scipy. Runs in about ten seconds.
"""
import numpy as np
from scipy.linalg import expm

rng = np.random.default_rng(0)
np.set_printoptions(precision=3, suppress=True)
n, k = 2000, 8


def cov(Z):
    return np.cov(Z, rowvar=False)


def rankme(Z, eps=1e-7):
    """Garrido et al., eq. 1-2: exp entropy of normalized singular values (uncentered Z)."""
    s = np.linalg.svd(Z, compute_uv=False)
    p = s / s.sum() + eps
    return float(np.exp(-(p * np.log(p)).sum()))


# ---------------------------------------------------------------- section 1
print("== section 1: three clouds in R^8")
healthy = rng.normal(size=(n, k))
dimensional = rng.normal(size=(n, 2)) @ rng.normal(size=(2, k))
dimensional /= dimensional.std(0, ddof=1)                   # every dimension has std 1
complete0 = 1e-3 * rng.normal(size=(n, k))                 # collapsed to 0, tiny noise
complete_c = 3.0 + 1e-3 * rng.normal(size=(n, k))           # collapsed to a nonzero point
clouds = {"healthy": healthy, "dimensional (rank 2)": dimensional,
          "complete, at 0": complete0, "complete, at c": complete_c}
for name, Z in clouds.items():
    ev = np.linalg.eigvalsh(cov(Z))[::-1]
    print(f"{name:22s} cov eigenvalues {ev.round(3)}  mean std {Z.std(0).mean():.3f}")

# ---------------------------------------------------------------- section 2
print("\n== section 2: dW/dt = W X with X fixed (Jing et al., Lemma 1, Thm. 1)")
# Data covariance I_4; augmentation noise of variance a on the last two coordinates.
# X = Sigma0 - Sigma1 = diag(1, 1, 1 - a, 1 - a)  (the paper's eq. 7 with unit weights)
W0 = np.eye(4)
for a in (0.5, 2.0):
    X = np.diag([1, 1, 1 - a, 1 - a])
    for t in (0.0, 1.0, 3.0):
        sv = np.linalg.svd(W0 @ expm(t * X), compute_uv=False)
        print(f"a = {a}: t = {t}: singular values of W(t) = {sv.round(3)}")

# ---------------------------------------------------------------- section 3
print("\n== section 3a: gradient of std vs variance for a nearly collapsed batch")
for spread in (1.0, 1e-3):
    x = spread * rng.normal(size=256)
    xc = x - x.mean()
    g_var = 2 * xc / (len(x) - 1)                          # d Var / d x_i
    g_std = xc / ((len(x) - 1) * x.std(ddof=1))            # d std / d x_i
    print(f"spread {spread:g}: |grad Var| = {np.linalg.norm(g_var):.2e}, "
          f"|grad std| = {np.linalg.norm(g_std):.2e}")

print("\n== section 3b: VICReg terms on the clouds (gamma = 1)")


def vicreg_terms(Z, gamma=1.0, eps=1e-4):
    S = np.sqrt(Z.var(0, ddof=1) + eps)
    v = np.mean(np.maximum(0, gamma - S))
    C = cov(Z)
    c = (C**2).sum() - (np.diag(C)**2).sum()
    return v, c / Z.shape[1]


for name, Z in clouds.items():
    v, c = vicreg_terms(Z)
    print(f"{name:22s} v = {v:.3f}  c = {c:.3f}")

print("\n== section 3c: linear encoder, two noisy views, terms removed one at a time")
d, kk = 8, 4
sig_noise = np.array([0.10, 0.12, 0.14, 0.16, 1.0, 1.0, 1.0, 1.0])  # view noise: 4 clean, 4 noisy directions
Xd = rng.normal(size=(n, d))
X1 = Xd + sig_noise * rng.normal(size=(n, d))
X2 = Xd + sig_noise * rng.normal(size=(n, d))


def train(lam, mu, nu, steps=3000, lr=0.01, seed=1):
    """Full-batch Adam on W; gradients of eq. 6 written out by hand."""
    W = np.random.default_rng(seed).normal(0, 0.3, (kk, d))
    m1, m2 = np.zeros_like(W), np.zeros_like(W)
    for _ in range(steps):
        Z1, Z2 = X1 @ W.T, X2 @ W.T
        g1 = lam * 2 * (Z1 - Z2) / n
        g2 = -g1.copy()
        for Z, g in ((Z1, g1), (Z2, g2)):
            Zc = Z - Z.mean(0)
            S = np.sqrt(Zc.var(0, ddof=1) + 1e-4)
            g += mu * (-(S < 1).astype(float) * Zc / ((n - 1) * S)) / kk          # variance hinge
            C = Zc.T @ Zc / (n - 1)
            Coff = C - np.diag(np.diag(C))
            g += nu * 4 * Zc @ Coff / ((n - 1) * kk)                # covariance
        G = g1.T @ X1 + g2.T @ X2
        m1, m2 = 0.9 * m1 + 0.1 * G, 0.999 * m2 + 0.001 * G**2
        W -= lr * m1 / (np.sqrt(m2) + 1e-8)
    return W


for name, (lam, mu, nu) in {"invariance only": (25, 0, 0),
                            "invariance + variance": (25, 25, 0),
                            "full VICReg": (25, 25, 1)}.items():
    W = train(lam, mu, nu)
    Z1, Z2 = X1 @ W.T, X2 @ W.T
    ev = np.linalg.eigvalsh(cov(Z1))[::-1]
    s = np.mean(np.sum((Z1 - Z2)**2, 1))
    v, c = vicreg_terms(Z1)
    print(f"{name:22s} s = {s:.3f} v = {v:.3f} c = {c:.3f} | cov eig {ev.round(2)} | "
          f"RankMe {rankme(Z1):.2f} | mean std {Z1.std(0).mean():.3f} | "
          f"weight on clean directions {(W[:, :4]**2).sum() / (W**2).sum():.3f}")

# ---------------------------------------------------------------- section 4
print("\n== section 4: whitened limit, invariance = 2k - 2 tr C")
A = rng.normal(size=(n, kk))
B = A + 0.7 * rng.normal(size=(n, kk))


def whiten(Z):
    Zc = Z - Z.mean(0)
    L = np.linalg.cholesky(np.cov(Zc, rowvar=False, ddof=0))
    return Zc @ np.linalg.inv(L).T


Za, Zb = whiten(A), whiten(B)
Ccross = Za.T @ Zb / n
lhs = np.mean(np.sum((Za - Zb)**2, 1))
print(f"cov(Za) = I: {np.allclose(np.cov(Za, rowvar=False, ddof=0), np.eye(kk))}")
print(f"(1/n) sum |za - zb|^2 = {lhs:.4f}, 2k - 2 tr C = {2*kk - 2*np.trace(Ccross):.4f}")
print(f"Barlow Twins (lambda = 1) = |C - I|_F^2 = {((Ccross - np.eye(kk))**2).sum():.4f}")

# ---------------------------------------------------------------- section 5
print("\n== section 5: Hadamard's inequality, log det Sigma <= sum log Sigma_jj")
for rho in (0.0, 0.5, 0.9, 0.99):
    Sig = np.array([[1, rho], [rho, 1]])
    print(f"rho = {rho}: log det = {np.log(np.linalg.det(Sig)):.3f}, sum log diag = 0.000")
for name, Z in clouds.items():
    C = cov(Z)
    sign, ld = np.linalg.slogdet(C)
    print(f"{name:22s} log det = {ld:9.2f}  sum log diag = {np.log(np.diag(C)).sum():9.2f}")

# ---------------------------------------------------------------- section 6
print("\n== section 6: RankMe (k = 8)")
for name, Z in clouds.items():
    print(f"{name:22s} RankMe = {rankme(Z):.2f}")
