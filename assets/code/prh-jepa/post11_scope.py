"""PRH and JEPA, part 11: scope, what the theorem covers and what it doesn't.

Reproduces every number in the post:
https://luumsk.github.io/blog/2026/prh-jepa-11-scope/

Small worlds that make four of the paper's stated limits concrete:
  section 2: population vs finite samples (Theorem 2 applied to estimated kernels);
  section 3: a lossy rendering (two states, one caption);
  section 4: a learned linear predictor (a derivation of ours, not in the paper):
             the optimum follows the largest |mu|, not the largest mu;
  section 5: a map with orthonormal rows between 768 and 384 dimensions
             fitted on unrelated embeddings (train vs held-out R@1).
Requires: numpy. Runs in about a second.
"""
import numpy as np

rng = np.random.default_rng(0)
np.set_printoptions(precision=3, suppress=True)


def spectral(Pi, k):
    p = Pi.sum(1)
    K = np.diag(p**-0.5) @ Pi @ np.diag(p**-0.5)
    mu, V = np.linalg.eigh(K)
    mu, V = mu[::-1], V[:, ::-1]
    return mu, np.diag(p**-0.5) @ V[:, 1:k + 1], K


def rot_err(A, B, p):
    U, _, Vt = np.linalg.svd(A.T @ np.diag(p) @ B)
    return float(np.sqrt(np.sum(p[:, None] * (A - B @ (U @ Vt).T)**2)))


# the 5-state world of part 8
Wt = np.array([[0, 4, 1, 0, 0], [4, 0, 3, 1, 0], [1, 3, 0, 2, 1],
               [0, 1, 2, 0, 4], [0, 0, 1, 4, 0]], float)
Pi = Wt / Wt.sum()
p = Pi.sum(1)
k = 2
mu, Phi, K = spectral(Pi, k)

# ---------------------------------------------------------------- section 2
print("== section 2: two modalities, each estimating pi from n sampled positive pairs")
flat = Pi.ravel()
for n in (100, 1000, 10000, 100000):
    errs, bounds = [], []
    for rep in range(50):
        Ks = []
        for m in range(2):
            counts = rng.multinomial(n, flat).reshape(5, 5).astype(float)
            S = (counts + counts.T) / (2 * n)            # symmetrized empirical law
            Ks.append(S)
        # compare the two spectral solutions on the true marginal p
        _, F1, K1 = spectral(Ks[0], k)
        _, F2, K2 = spectral(Ks[1], k)
        errs.append(rot_err(F1, F2, p))
        mu2 = np.sort(np.linalg.eigvalsh(K2))[::-1]
        bounds.append(2**1.5 / (mu2[k] - mu2[k + 1]) * min(np.sqrt(k) * np.linalg.norm(K1 - K2, 2),
                                                            np.linalg.norm(K1 - K2, "fro")))
    print(f"n = {n:6d}: mean misalignment {np.mean(errs):.4f}, mean Theorem 2 bound {np.mean(bounds):.4f}, "
          f"err*sqrt(n) = {np.mean(errs) * np.sqrt(n):.2f}")

# ---------------------------------------------------------------- section 3
print("\n== section 3: a lossy rendering, states 3 and 4 share one caption")
g2 = np.array([0, 1, 2, 3, 3])                           # caption of each state
M = np.zeros((5, 4))
M[np.arange(5), g2] = 1
Pi_c = M.T @ Pi @ M                                      # positives on captions
_, Fc, _ = spectral(Pi_c, k)
h2 = Fc[g2]                                              # read on states: equal on 3 and 4
print("caption-side embedding of states 3 and 4:", h2[3].round(3), h2[4].round(3))
print(f"min_Q (E_p |Phi - Q h2|^2)^(1/2) = {rot_err(Phi, h2, p):.4f}  (0 for an injective rendering)")
print(f"|Phi(3) - Phi(4)| = {np.linalg.norm(Phi[3] - Phi[4]):.4f} (a distance the captions cannot express)")

# ---------------------------------------------------------------- section 4
print("\n== section 4: a learned linear predictor P, loss E|P h(z) - h(z')|^2, h whitened")
# two triangles joined by one edge (part 6): mu = 1, .795, -.167, -.5, -.5, -.629
A6 = np.zeros((6, 6))
for a, b in [(0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5), (2, 3)]:
    A6[a, b] = A6[b, a] = 1
Pi6 = A6 / A6.sum()
p6 = Pi6.sum(1)
mu6, _, K6 = spectral(Pi6, 2)
T6 = np.diag(1 / p6) @ Pi6
print("mu:", mu6.round(3))


def whiten(H, pp):
    H = H - pp @ H
    w, U = np.linalg.eigh(H.T @ np.diag(pp) @ H)
    return H @ U @ np.diag(w**-0.5) @ U.T


def loss_identity(H):
    d = H[:, None, :] - H[None, :, :]
    return float(np.sum(Pi6 * (d**2).sum(-1)))


def loss_linear(H):
    C = H.T @ Pi6 @ H                                    # C_ij = <h_i, T h_j>_p, the optimal P
    return kk - float(np.sum(C**2)), C


kk = 2
best = {"identity": (np.inf, None), "linear": (np.inf, None)}
for _ in range(20000):
    H = whiten(rng.normal(size=(6, kk)), p6)
    li = loss_identity(H)
    ll, _ = loss_linear(H)
    if li < best["identity"][0]:
        best["identity"] = (li, H)
    if ll < best["linear"][0]:
        best["linear"] = (ll, H)
_, V6 = np.linalg.eigh(K6)
V6 = V6[:, ::-1]
Phi6 = np.diag(p6**-0.5) @ V6
for name in ("identity", "linear"):
    H = best[name][1]
    proj = np.abs(H.T @ np.diag(p6) @ Phi6)              # overlap with each eigenfunction
    share = (proj**2).sum(0)
    print(f"{name:8s} predictor: best of 20,000 loss {best[name][0]:.4f}; "
          f"share of span on phi_1..phi_5 = {share[1:].round(3)}")
print(f"theory, identity: 2 sum(1 - mu_i) over mu_1, mu_2 = {2 * ((1 - mu6[1]) + (1 - mu6[2])):.4f}")
print(f"theory, linear:   k - sum of the 2 largest mu_i^2 (i >= 1) = "
      f"{kk - np.sum(np.sort(mu6[1:]**2)[::-1][:2]):.4f}  (mu_1^2 = {mu6[1]**2:.3f}, mu_5^2 = {mu6[5]**2:.3f})")

# ---------------------------------------------------------------- section 5
print("\n== section 5: map with orthonormal rows, 768 -> 384, on UNRELATED embeddings")
da, db, n_test = 768, 384, 1000
print(f"free parameters: {da * db - db * (db + 1) // 2:,}")


def r_at_1(X, Y, R):
    S = (X @ R) @ Y.T                                    # X: (n, da), R: (da, db)
    return float(np.mean(S.argmax(1) == np.arange(len(X))))


for n_fit in (100, 1000, 4000, 30000):
    X, Y = rng.normal(size=(n_fit, da)), rng.normal(size=(n_fit, db))
    U, _, Vt = np.linalg.svd(X.T @ Y, full_matrices=False)
    R = U @ Vt                                           # (da, db), orthonormal columns
    m = min(n_fit, 1000)                                 # score among 1,000 fitted pairs (or all if fewer)
    Xt, Yt = rng.normal(size=(n_test, da)), rng.normal(size=(n_test, db))
    print(f"fit on {n_fit:5d} pairs: R@1 among {m} of the fitted pairs {r_at_1(X[:m], Y[:m], R):.3f} "
          f"(chance {1 / m:.3f}), among {n_test} new pairs {r_at_1(Xt, Yt, R):.3f} (chance {1 / n_test:.3f})")
