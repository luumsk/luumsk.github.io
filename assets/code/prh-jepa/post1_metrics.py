"""PRH and JEPA, part 1: what the PRH claims, and how alignment is measured.

Reproduces the worked example (section 5) of the post:
https://luumsk.github.io/blog/2026/prh-jepa-1-what-prh-claims/

Nine points in three clusters (representation A), four transformations of it
(representation B), compared with mutual 1-NN and linear CKA.
Requires: numpy. Runs in under a second.
"""
import numpy as np

c = np.array([[0, 0], [0.5, 0.1], [0.1, 0.7]])
A = np.vstack([c, c + [3, 0], c + [12, 0]])                 # clusters at x = 0, 3, 12


def nn(X):
    """Index of each point's nearest neighbour (Euclidean, no normalization)."""
    D = ((X[:, None] - X[None]) ** 2).sum(-1)
    np.fill_diagonal(D, np.inf)
    return D.argmin(1)


def mnn(A, B):
    """Mutual nearest-neighbour alignment with kappa = 1."""
    return (nn(A) == nn(B)).mean()


def cka(A, B):
    """Linear CKA = cosine between the centered kernel matrices."""
    H = np.eye(len(A)) - 1 / len(A)
    K, L = H @ A @ A.T @ H, H @ B @ B.T @ H
    return (K * L).sum() / np.sqrt((K * K).sum() * (L * L).sum())


t = np.deg2rad(40)
R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
cases = {
    "40 degree rotation": A @ R.T,
    "middle cluster moved next to the far one": np.vstack([c, c + [9, 0], c + [12, 0]]),
    "vectors shuffled inside the middle cluster": A[[0, 1, 2, 4, 5, 3, 6, 7, 8]],
    "vertical axis stretched x10": A @ np.diag([1, 10]),
}
print("nearest neighbours in A:", nn(A))
for name, B in cases.items():
    print(f"{name:44s} nn={nn(B)}  mNN={mnn(A, B):.3f}  CKA={cka(A, B):.3f}")
# expected: 1.000/1.000, 1.000/0.716, 0.778/0.998, 0.667/0.940
