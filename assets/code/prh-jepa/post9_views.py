"""PRH and JEPA, part 9: good views, bad views, and next-token prediction.

Reproduces every number in the post:
https://luumsk.github.io/blog/2026/prh-jepa-9-good-bad-views/

  section 1: Theorem 2 (kernel mismatch bound) on a random 8-state world;
  section 2: Theorem 3 (nuisance costs alignment) for whitened encoders;
  section 3: Proposition 3 on a product world, 3 states x 2 nuisances:
             raise beta_1 and watch a nuisance direction enter the top k;
  section 4: Proposition 4 (next-token loss = prediction + log-partition):
             the temperature limit, and the GL(k) invariance that rotation-
             and neighbour-based metrics do not share.
Requires: numpy. Runs in about a second.
"""
import numpy as np

rng = np.random.default_rng(0)
np.set_printoptions(precision=3, suppress=True)


def spectral(Pi, k):
    """Top-k eigenfunctions (after the constant) of the Markov operator of Pi."""
    p = Pi.sum(1)
    K = np.diag(p**-0.5) @ Pi @ np.diag(p**-0.5)
    mu, V = np.linalg.eigh(K)
    mu, V = mu[::-1], V[:, ::-1]
    return mu, np.diag(p**-0.5) @ V[:, 1:k + 1], K


def best_rotation_error(A, B, p):
    """min_Q (E_p |A(z) - Q B(z)|^2)^(1/2), by orthogonal Procrustes in L2(p)."""
    M = A.T @ np.diag(p) @ B
    U, _, Vt = np.linalg.svd(M)
    Q = U @ Vt
    return float(np.sqrt(np.sum(p[:, None] * (A - B @ Q.T)**2)))


# ---------------------------------------------------------------- section 1
print("== section 1: Theorem 2 on a random 8-state world, k = 2")
n, k = 8, 2
S = rng.random((n, n))
S = S + S.T
Pi1 = S / S.sum()                                   # the world's positive pairs
p = Pi1.sum(1)
R = rng.random((n, n))
R = R + R.T
R = R / R.sum()
# an unrelated kernel with the same marginal: Sinkhorn-scale R to marginal p
for _ in range(500):
    d = np.sqrt(p / R.sum(1))
    R = d[:, None] * R * d[None, :]
mu1, Phi1, K1 = spectral(Pi1, k)
print("mu of world kernel:", mu1.round(4))
for eps in (0.001, 0.01, 0.1, 0.3, 1.0):
    Pi2 = (1 - eps) * Pi1 + eps * R                 # second modality: partly different positives
    mu2, Phi2, K2 = spectral(Pi2, k)
    delta = mu2[k] - mu2[k + 1]
    dK = K1 - K2
    bound = 2**1.5 / delta * min(np.sqrt(k) * np.linalg.norm(dK, 2), np.linalg.norm(dK, "fro"))
    err = best_rotation_error(Phi1, Phi2, p)
    print(f"mix eps = {eps:5.3f}: |K1-K2|_2 = {np.linalg.norm(dK, 2):.4f}, gap delta = {delta:.4f}, "
          f"error = {err:.4f}, bound = {bound:.4f}, ratio = {err / bound:.3f}")

# ---------------------------------------------------------------- section 2
print("\n== section 2: Theorem 3, k = 2, one direction spent on nuisance")
N = 200_000
z = rng.normal(size=(N, 2))                         # the state's two coordinates
nu1, nu2 = rng.normal(size=N), rng.normal(size=N)   # independent nuisances
f1 = np.column_stack([z[:, 0], nu1])                # modality 1: one state, one nuisance direction
f2 = z.copy()                                       # modality 2: a function of the state alone
# E[f1 | z] = (z_0, 0) has covariance diag(1, 0); E[f2 | z] = z has covariance I.
for name, Cf in (("f1", np.diag([1.0, 0.0])), ("f2", np.eye(2))):
    rho = np.trace(np.sqrt(Cf)) / 2                 # Cf is diagonal here, so sqrt is entrywise
    print(f"{name}: covariance of E[f|z] = diag{np.diag(Cf)}, rho = {rho:.3f}")
U, s, Vt = np.linalg.svd(f1.T @ f2 / N)
Q = U @ Vt
err = np.mean(np.sum((f1 @ Q - f2)**2, 1))          # rows: Q^T f1 vs f2, same min
print(f"min_Q E|Q f1 - f2|^2 = {err:.3f}, bound 2k(1 - min rho) = {2 * 2 * (1 - 0.5):.3f}")

# ---------------------------------------------------------------- section 3
print("\n== section 3: Proposition 3 on 3 states x 2 nuisances, k = 2")
A = np.array([[.80, .15, .05],                      # corruption of the state (row-stochastic,
              [.15, .70, .15],                      #  symmetric, so p is uniform)
              [.05, .15, .80]])
pz = np.ones(3) / 3
alpha = np.sort(np.linalg.eigvalsh(A @ A))[::-1]    # A*A = A^2 for symmetric A, uniform p
print("alpha (eigenvalues of A*A):", alpha.round(4))
qn = np.ones(2) / 2
Pi_world = np.diag(pz) @ A @ A                      # the world's own kernel (two corruptions of a state)
# good-view JEPA: positives (z, nu), (z', nu') with nu, nu' independent
Pi_good = np.kron(Pi_world, np.outer(qn, qn))
_, Fg, _ = spectral(Pi_good, 2)
for e in (0.35, 0.25, 0.20, 0.12, 0.05):              # beta_1 rising
    B = np.array([[1 - e, e], [e, 1 - e]])          # corruption of the nuisance
    beta1 = (1 - 2 * e)**2
    Pi_bad = np.kron(np.diag(pz) @ A @ A, np.diag(qn) @ B @ B)   # two corruptions of one observation
    mu, Fb, _ = spectral(Pi_bad, 2)
    pobs = Pi_bad.sum(1)
    # which of the top-2 eigenfunctions depend on the nuisance (j >= 1)?
    resid = Fb.reshape(3, 2, 2)                     # [state, nuisance, direction]
    r = int(np.sum(np.abs(resid[:, 0, :] - resid[:, 1, :]).max(0) > 1e-8))
    err = best_rotation_error(Fb, Fg, pobs)**2
    print(f"e = {e:.2f}: beta_1 = {beta1:.4f} vs alpha_2 = {alpha[2]:.4f} -> "
          f"top eigenvalues {mu[1:4].round(4)}, r = {r}, "
          f"error vs good-view encoder = {err:.3f} (bound 2r = {2 * r})")

# ---------------------------------------------------------------- section 4
print("\n== section 4: Proposition 4")
logits = np.array([2.0, 1.0, 0.5, -1.0])
y = 1
for t in (1.0, 0.3, 0.1, 0.01):
    A_t = t * np.log(np.sum(np.exp(logits / t)))
    print(f"t = {t:4.2f}: t*logsumexp(l/t) = {A_t:.4f}, loss_t = {A_t - logits[y]:.4f}  "
          f"(max logit {logits.max():.1f}, margin {logits.max() - logits[y]:.1f})")
kk, V, Nc = 8, 50, 300
h = rng.normal(size=(Nc, kk))
W = rng.normal(size=(V, kk))
U, _, Vt = np.linalg.svd(rng.normal(size=(kk, kk)))
G = U @ np.diag(np.geomspace(1, 30, kk)) @ Vt      # invertible, condition number 30
h2, W2 = h @ G.T, W @ np.linalg.inv(G)             # h -> G h, w -> G^{-T} w
print(f"logits unchanged under h -> Gh, w -> G^-T w: {np.allclose(h @ W.T, h2 @ W2.T)}")


def mnn(A, B, kappa=10):
    def nn(F):
        F = F / np.linalg.norm(F, axis=1, keepdims=True)
        S = F @ F.T
        np.fill_diagonal(S, -np.inf)
        return np.argsort(-S, 1)[:, :kappa]
    a, b = nn(A), nn(B)
    return np.mean([len(set(a[i]) & set(b[i])) / kappa for i in range(len(A))])


def linear_cka(A, B):
    A, B = A - A.mean(0), B - B.mean(0)
    return np.linalg.norm(A.T @ B)**2 / (np.linalg.norm(A.T @ A) * np.linalg.norm(B.T @ B))


Qr, _ = np.linalg.qr(rng.normal(size=(kk, kk)))
print(f"same h, rotated:      mutual 10-NN = {mnn(h, h @ Qr.T):.3f}, linear CKA = {linear_cka(h, h @ Qr.T):.3f}")
print(f"same h, G-transformed: mutual 10-NN = {mnn(h, h2):.3f}, linear CKA = {linear_cka(h, h2):.3f}")
