"""PRH and JEPA, part 2: why would representations converge?

Reproduces every number in the worked example (section 7) of the post:
https://luumsk.github.io/blog/2026/prh-jepa-2-why-converge/

A four-state weather world (Markov chain), its co-occurrence and PMI kernel,
and binary-NCE learners trained by gradient descent on the exact loss.
Requires: numpy. Runs in a few seconds.
"""
import numpy as np

np.set_printoptions(precision=2, suppress=True)

# World: weather as a Markov chain over (sun, cloud, rain, storm)
M = np.array([[.70, .20, .08, .02],
              [.25, .45, .25, .05],
              [.10, .30, .45, .15],
              [.05, .15, .40, .40]])
w, v = np.linalg.eig(M.T)
s = np.real(v[:, w.real.argmax()])
s /= s.sum()                                                 # stationary distribution
# Co-occurrence with a window of one day: offsets t' = t, t + 1, t - 1
J = np.diag(s) + np.diag(s) @ M + (np.diag(s) @ M).T
P_coor = J / J.sum()
P = P_coor.sum(axis=1)
K_pmi = np.log(P_coor / np.outer(P, P))
print("stationary s =", s)
print("K_PMI =\n", K_pmi)
for c in (0.0, 1.0):
    print(f"eigenvalues of K_PMI + {c}:", np.linalg.eigvalsh(K_pmi + c))


def train(perm, seed, p_pos=0.75, k=4, steps=20000, lr=2.0):
    """Binary NCE with g = F F^T, on inputs relabelled by `perm` (a bijection)."""
    A = p_pos * P_coor[np.ix_(perm, perm)]
    B = (1 - p_pos) * np.outer(P[perm], P[perm])
    F = np.random.default_rng(seed).normal(0, .1, (4, k))
    for _ in range(steps):
        sig = 1 / (1 + np.exp(-F @ F.T))
        G = (A + B) * sig - A                                  # dL/dg for every pair
        F = F - lr * 2 * G @ F                                 # chain rule: dL/dF = 2 G F
    return F[np.argsort(perm)]                                 # rows back in world order


def nce_loss(F, p_pos=0.75):
    A, B, g = p_pos * P_coor, (1 - p_pos) * np.outer(P, P), F @ F.T
    return (A * np.logaddexp(0, -g) + B * np.logaddexp(0, g)).sum()


def rotation_residual(F1, F2):
    U, _, Vt = np.linalg.svd(F2.T @ F1)                        # Procrustes: F1 ~ F2 Q
    return np.abs(F1 - F2 @ (U @ Vt)).max()


# Main result: two "modalities" (two bijections), two random initializations
F_img = train([0, 1, 2, 3], seed=1)
F_txt = train([2, 0, 3, 1], seed=2)
print("PMI + log 3 =\n", K_pmi + np.log(3))
print("image kernel =\n", F_img @ F_img.T)
print("text kernel =\n", F_txt @ F_txt.T)
print("max coordinate difference:", np.abs(F_img - F_txt).max())     # ~2.5
print("after Procrustes rotation:", rotation_residual(F_img, F_txt))  # ~1e-15

# Variation 1: p_pos = 0.5 makes c = 0, and K_PMI alone is not PSD
a, b = train([0, 1, 2, 3], 1, p_pos=0.5), train([2, 0, 3, 1], 2, p_pos=0.5)
print("p_pos=0.5: max |kernel - PMI| =", np.abs(a @ a.T - K_pmi).max(),
      " max |K_img - K_txt| =", np.abs(a @ a.T - b @ b.T).max())

# Variation 2: capacity. Ten random initializations per embedding dimension k
for k in (1, 2, 4):
    losses = [nce_loss(train([0, 1, 2, 3], seed, k=k)) for seed in range(10)]
    print(f"k={k}: distinct final losses over 10 seeds:", sorted(set(np.round(losses, 3))))
