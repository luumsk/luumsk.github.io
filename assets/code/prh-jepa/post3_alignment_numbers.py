"""PRH and JEPA, part 3: reading an alignment number.

Reproduces every number in the post:
https://luumsk.github.io/blog/2026/prh-jepa-3-reading-an-alignment-number/

Testbed: the 1,797 handwritten digits of scikit-learn; modality 1 sees the left
half of each 8x8 image, modality 2 the right half. Alignment is mutual kappa-NN
with cosine neighbours, as in the PRH (N = 1024, kappa = 10).
Requires: numpy, scikit-learn. Runs in about ten seconds.
"""
import numpy as np
from sklearn.datasets import load_digits

X = load_digits().data.reshape(-1, 8, 8)
left, right = X[:, :, :4].reshape(len(X), -1), X[:, :, 4:].reshape(len(X), -1)


def knn(F, k):
    """Indices of each row's k nearest neighbours by cosine similarity."""
    F = F / np.linalg.norm(F, axis=1, keepdims=True).clip(1e-12)
    S = F @ F.T
    np.fill_diagonal(S, -np.inf)
    return np.argsort(-S, axis=1)[:, :k]


def mnn(a, b, k):
    """Mutual kappa-NN alignment from two neighbour-index arrays."""
    return np.mean([len(set(a[i]) & set(b[i])) / k for i in range(len(a))])


def relu_net(F, width, seed):
    """An untrained one-layer ReLU network with Gaussian weights."""
    W = np.random.default_rng(seed).normal(0, F.shape[1] ** -0.5, (F.shape[1], width))
    return np.maximum((F - F.mean(0)) @ W, 0)


# Sections 1-3: observed score, chance level, permutation null
rng = np.random.default_rng(0)
N, k = 1024, 10
idx = rng.choice(len(X), N, replace=False)
a, b = knn(left[idx], k), knn(right[idx], k)
obs = mnn(a, b, k)
null = []
for _ in range(1000):                       # false pairing: item i <-> item p[i]
    p = rng.permutation(N)
    null.append(mnn(a, np.argsort(p)[b[p]], k))
null = np.array(null)
var = k * (k / (N - 1)) * (1 - k / (N - 1)) * (N - 1 - k) / (N - 2)   # hypergeometric
print(f"[1] observed mNN, left vs right: {obs:.3f}")
print(f"[2] chance k/(N-1) = {k / (N - 1):.4f}; per-item sd {np.sqrt(var) / k:.3f}; "
      f"sd of mean if independent {np.sqrt(var) / k / np.sqrt(N):.4f}")
print(f"[3] null mean {null.mean():.4f}, sd {null.std():.4f}; "
      f"p-value {(1 + (null >= obs).sum()) / (1 + len(null)):.4f}; "
      f"calibrated {(obs - null.mean()) / (1 - null.mean()):.3f}")

# Section 4: chance is not uncertainty (30 overlapping subsets of 1,024 digits)
sub_rng = np.random.default_rng(1)
subs = [mnn(knn(left[i], k), knn(right[i], k), k)
        for i in (sub_rng.choice(len(X), N, replace=False) for _ in range(30))]
print(f"[4] 30 subsets: sd {np.std(subs):.4f}, range {min(subs):.3f}-{max(subs):.3f}")

# Section 5a: N and kappa (mean over 5 subsets; the full set for N = 1797)
print("[5a] N, then mNN (ratio to chance) for kappa = 1, 10, 50")
for n in (128, 256, 512, 1024, 1797):
    row = []
    for kk in (1, 10, 50):
        ms = [mnn(knn(left[i], kk), knn(right[i], kk), kk)
              for i in (np.random.default_rng(100 + s).choice(len(X), n, replace=False)
                        for s in range(5 if n < len(X) else 1))]
        row.append(f"{np.mean(ms):.3f} ({np.mean(ms) / (kk / (n - 1)):.1f}x)")
    print(f"     N={n:4d}: " + " | ".join(row))

# Section 5b: width, without any learning
full = X.reshape(len(X), -1)[idx]
for width in [4, 16, 64, 256, 1024, 4096]:
    same = mnn(knn(relu_net(full, width, 1), k), knn(relu_net(full, width, 2), k), k)
    halves = mnn(knn(relu_net(left[idx], width, 1), k), knn(relu_net(right[idx], width, 2), k), k)
    print(f"[5b] width {width:4d}: same input {same:.3f}   left vs right {halves:.3f}")

# Section 5c: maximum over m = 24 x 24 null comparisons
mu0, s0, m = 0.0098, 0.0011, 24 * 24
max_rng = np.random.default_rng(2)
sim = np.mean([max_rng.normal(mu0, s0, m).max() for _ in range(5000)])
print(f"[5c] E[max] approx {mu0 + s0 * np.sqrt(2 * np.log(m)):.4f}, simulated {sim:.4f}")


# Section 6: Procrustes R@1 on unrelated 64-dimensional embeddings
def r1(A, B):
    A = A / np.linalg.norm(A, axis=1, keepdims=True)
    B = B / np.linalg.norm(B, axis=1, keepdims=True)
    return np.mean((A @ B.T).argmax(1) == np.arange(len(A)))


pro_rng = np.random.default_rng(3)
dim, n_test = 64, 1000
for n_fit in (16, 64, 128, 1024):
    A = pro_rng.normal(size=(n_fit + n_test, dim))
    B = pro_rng.normal(size=(n_fit + n_test, dim))           # independent of A
    U, _, Vt = np.linalg.svd(B[:n_fit].T @ A[:n_fit])
    Q = U @ Vt                                                # A ~ B Q on the fit pairs
    print(f"[6] fit on {n_fit:4d} pairs: R@1 on them {r1(A[:n_fit], B[:n_fit] @ Q):.3f} "
          f"(chance {1 / n_fit:.4f}); held-out {r1(A[n_fit:], B[n_fit:] @ Q):.3f} "
          f"(chance {1 / n_test:.3f})")
