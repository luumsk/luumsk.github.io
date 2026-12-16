"""PRH and JEPA, part 8: the Platonic Representation Theorem.

Reproduces every number in the post:
https://luumsk.github.io/blog/2026/prh-jepa-8-platonic-theorem/

A 5-state world, two modalities that render it injectively (vectors for
"images", shuffled labels for "captions"), one shared positive-pair law.
Each modality's whitened JEPA (identity predictor) is trained on its own
observations only; we then check Lemma 1, Prop. 1, Theorem 1 (eq. 2) and
Prop. 2 of Balestriero & LeCun (2610.39302, Sec. 2.1, App. A.2).
Requires: numpy. Runs in about a second.
"""
import numpy as np

rng = np.random.default_rng(0)
np.set_printoptions(precision=3, suppress=True)
k = 2

# ---------------------------------------------------------------- the world
Wt = np.array([[0, 4, 1, 0, 0],                      # co-occurrence weights between states
               [4, 0, 3, 1, 0],
               [1, 3, 0, 2, 1],
               [0, 1, 2, 0, 4],
               [0, 0, 1, 4, 0]], float)
Pi = Wt / Wt.sum()
p = Pi.sum(1)
K = np.diag(p**-0.5) @ Pi @ np.diag(p**-0.5)
mu = np.sort(np.linalg.eigvalsh(K))[::-1]
print("== the world")
print("p =", p, " (x", int(Wt.sum()), "=", (p * Wt.sum()).round(0), ")")
print("eigenvalues mu =", mu.round(4), f" gap mu_2 - mu_3 = {mu[2] - mu[3]:.4f}")
print(f"Prop. 1 minimum 2 sum_(i<=2)(1 - mu_i) = {2 * np.sum(1 - mu[1:3]):.4f}")

# ---------------------------------------------------------------- two renderings
# modality 1: each state is a vector in R^3 (injective)
X1 = rng.normal(size=(5, 3))
# modality 2: each state is a caption id, listed in a shuffled order
sigma = np.array([3, 0, 4, 1, 2])                    # caption c describes state sigma[c]
inv = np.argsort(sigma)                              # state z is described by caption inv[z]
print("\n== renderings")
print("image of each state (rows):\n", X1.round(2))
print("caption c describes state:", sigma)


def train_jepa(Pi_obs, p_obs, seed, steps=300):
    """Whitened JEPA with identity predictor on one modality's own observations.

    The encoder is a lookup table (one embedding per observation, k columns).
    Projected gradient descent: step on E|f(x) - f(x')|^2, then re-whiten.
    """
    D = np.diag(p_obs)

    def whiten(F):
        F = F - p_obs @ F
        w, U = np.linalg.eigh(F.T @ D @ F)
        return F @ U @ np.diag(w**-0.5) @ U.T

    F = whiten(np.random.default_rng(seed).normal(size=(len(p_obs), k)))
    for _ in range(steps):
        G = 4 * (D @ F - Pi_obs @ F)
        F = whiten(F - 0.1 * G / p_obs[:, None])
    diff = F[:, None, :] - F[None, :, :]
    return F, float(np.sum(Pi_obs * (diff**2).sum(-1)))


# Modality 1 sees pairs of images; its observations are indexed like the states.
F1, L1 = train_jepa(Pi, p, seed=1)
# Modality 2 sees pairs of captions; observation c is caption c.
Pi2 = Pi[np.ix_(sigma, sigma)]                       # pi on captions: pi(sigma[c], sigma[c'])
F2, L2 = train_jepa(Pi2, p[sigma], seed=2)
print("\n== each JEPA trained alone")
print(f"modality 1 loss {L1:.4f}, modality 2 loss {L2:.4f}")

# Compose with the renderings: h_m(z) = f_m(g_m(z))
h1 = F1                                              # image of state z is row z
h2 = F2[inv]                                         # caption of state z is row inv[z]
D = np.diag(p)
print("whitened: E_p h1 h1^T =", (h1.T @ D @ h1).round(3).tolist(),
      " E_p h2 h2^T =", (h2.T @ D @ h2).round(3).tolist())
print("h1 (state embedding from images):\n", h1.round(3))
print("h2 (state embedding from captions):\n", h2.round(3))
print(f"without any rotation: max |h1 - h2| = {np.abs(h1 - h2).max():.3f}")

# ---------------------------------------------------------------- Theorem 1
# Both are Q_m Phi; so h1 = Q h2 with Q = h1^T D h2 (the L2(p) cross-Gram matrix).
Q = h1.T @ D @ h2
print("\n== Theorem 1: h1 = Q h2")
print("Q =", Q.round(4).tolist(), f" Q Q^T = I: {np.allclose(Q @ Q.T, np.eye(k))}, det {np.linalg.det(Q):+.3f}")
print(f"max |h1 - h2 Q^T| over all 5 states = {np.abs(h1 - h2 @ Q.T).max():.2e}")

# ---------------------------------------------------------------- Prop. 2
print("\n== Prop. 2 (i): moments of unpaired samples")
R = np.array([[0, -1], [1, 0]])
print("mean of h2 under p:", (p @ h2).round(6), " E_p (R h2)(R h2)^T =", (R @ h2.T @ D @ h2 @ R.T).round(3).tolist())


def procrustes(A, B):
    """argmin_{R in O(k)} |A - B R^T|_F  (rows are paired embeddings)."""
    U, _, Vt = np.linalg.svd(A.T @ B)
    return U @ Vt


print("\n== Prop. 2 (ii): orthogonal Procrustes from paired states")
for pairs in ([0], [0, 3], [1, 4], [0, 1, 2, 3, 4]):
    Rhat = procrustes(h1[pairs], h2[pairs])
    fit = np.abs(h1[pairs] - h2[pairs] @ Rhat.T).max()
    err = np.abs(h1 - h2 @ Rhat.T).max()
    print(f"pairs {pairs}: |R - Q| = {np.abs(Rhat - Q).max():.2e}, "
          f"fit on pairs {fit:.2e}, max error on all states {err:.3f}")
# With one pair in k = 2, Q followed by the reflection across the line of
# h1[0] also fits that pair exactly (a rotation, since Q is a reflection).
a = h1[0] / np.linalg.norm(h1[0])
Ref = 2 * np.outer(a, a) - np.eye(2)                 # reflection across the line of h1[0]
R_alt = Ref @ Q
print(f"one pair, other exact fit: fit on pair {np.abs(h1[0] - R_alt @ h2[0]).max():.2e}, "
      f"max error on all states {np.abs(h1 - h2 @ R_alt.T).max():.3f}")
