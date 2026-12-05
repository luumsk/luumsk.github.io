"""PRH and JEPA, part 6: what a JEPA learns, the spectral view.

Reproduces every number in the post:
https://luumsk.github.io/blog/2026/prh-jepa-6-spectral-view/

World: 6 states, two triangles {0,1,2} and {3,4,5} joined by the edge 2-3.
Positive pairs are the edges, so pi(z, z') = A[z, z'] / sum(A).
Checks, on this world, every step of the proof of Prop. 1 of
Balestriero & LeCun (2610.39302, App. A.1) and the Laplacian-eigenmap
link of Balestriero & LeCun (2205.11508, Thm. 2).
Requires: numpy, scipy. Runs in about a second.
"""
import numpy as np
from scipy.linalg import eigh

rng = np.random.default_rng(0)
np.set_printoptions(precision=3, suppress=True)

A = np.zeros((6, 6))
for a, b in [(0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5), (2, 3)]:
    A[a, b] = A[b, a] = 1
Pi = A / A.sum()                       # positive-pair law, symmetric
p = Pi.sum(1)                          # marginal = degree / 14
D = np.diag(p)
T = np.diag(1 / p) @ Pi                # Markov operator T_pi = D^-1 Pi
K = np.diag(p**-0.5) @ Pi @ np.diag(p**-0.5)
mu, V = np.linalg.eigh(K)
mu, V = mu[::-1], V[:, ::-1]           # descending
Phi_all = np.diag(p**-0.5) @ V         # eigenfunctions phi_i = D^-1/2 v_i
Phi_all *= np.sign(Phi_all[0] + 1e-9)  # sign convention: positive at state 0
# mu_3 = mu_4 is a tie: pick the basis explicitly (antisymmetric in each triangle)
Phi_all[:, 3] = np.array([1, -1, 0, 0, 0, 0]) / np.sqrt(2 / 7)
Phi_all[:, 4] = np.array([0, 0, 0, 0, 1, -1]) / np.sqrt(2 / 7)

print("== the world")
print("degrees:", A.sum(1).astype(int), " p =", p, "(x14:", (p * 14).round(3), ")")
print("rows of T sum to 1:", np.allclose(T.sum(1), 1))
print("eigenvalues mu of K_pi:", mu.round(4))
print("phi_0 (should be all ones):", Phi_all[:, 0].round(3))
print("phi_1:", Phi_all[:, 1].round(3))
print("phi_2:", Phi_all[:, 2].round(3))
print("phi_3:", Phi_all[:, 3].round(3))
print("phi_4:", Phi_all[:, 4].round(3))
print("T phi_i = mu_i phi_i:", all(np.allclose(T @ Phi_all[:, i], mu[i] * Phi_all[:, i]) for i in range(6)))


def ip(h, g):
    """<h, g>_p = sum_z p(z) h(z) g(z)."""
    return float(np.sum(p * h * g))


h, g = rng.normal(size=6), rng.normal(size=6)
print("\n== self-adjointness in L2(p)")
print(f"<h, T g>_p = {ip(h, T @ g):.6f},  <T h, g>_p = {ip(T @ h, g):.6f}")
print(f"plain dot products: h.(T g) = {h @ T @ g:.6f}, (T h).g = {(T @ h) @ g:.6f}")
print("eigenfunctions orthonormal in L2(p):",
      np.allclose(Phi_all.T @ D @ Phi_all, np.eye(6)))


def whiten(H):
    """Center and whiten H (6 x k) under p: E_p h = 0, E_p h h^T = I."""
    H = H - p @ H
    C = H.T @ D @ H
    w, U = np.linalg.eigh(C)
    return H @ U @ np.diag(w**-0.5) @ U.T


def loss(H):
    """E_pi |h(z) - h(z')|^2."""
    diff = H[:, None, :] - H[None, :, :]
    return float(np.sum(Pi * (diff**2).sum(-1)))


print("\n== the identity E_pi|h - h'|^2 = 2k - 2 sum_j <h_j, T h_j>_p")
for k in (1, 2):
    H = whiten(rng.normal(size=(6, k)))
    rhs = 2 * k - 2 * sum(ip(H[:, j], T @ H[:, j]) for j in range(k))
    print(f"k = {k}: random whitened h: lhs = {loss(H):.4f}, rhs = {rhs:.4f}")

print("\n== Ky Fan: the minimum is 2 sum_{i<=k} (1 - mu_i)")
for k in (1, 2, 3):
    best = 2 * np.sum(1 - mu[1:k + 1])
    Phi = Phi_all[:, 1:k + 1]
    rand = [loss(whiten(rng.normal(size=(6, k)))) for _ in range(20000)]
    print(f"k = {k}: 2 sum(1 - mu) = {best:.4f}, loss(Phi) = {loss(Phi):.4f}, "
          f"best of 20,000 random whitened h = {min(rand):.4f}, "
          f"gap mu_k - mu_k+1 = {mu[k] - mu[k + 1]:.4f}")

print("\n== rotations: Q Phi has the same loss (k = 2)")
th = 0.7
Q = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
Phi2 = Phi_all[:, 1:3]
print(f"loss(Phi) = {loss(Phi2):.4f}, loss(Phi Q^T) = {loss(Phi2 @ Q.T):.4f}")

print("\n== a tie in the spectrum (k = 3): mu_3 = mu_4")
print(f"mu_3 = {mu[3]:.4f}, mu_4 = {mu[4]:.4f}")
Phi3 = Phi_all[:, 1:4]
mix = Phi_all[:, [1, 2]]
mix = np.column_stack([mix, np.cos(0.4) * Phi_all[:, 3] + np.sin(0.4) * Phi_all[:, 4]])
alt = Phi_all[:, [1, 2, 4]]
P = Phi3 @ Phi3.T @ D                  # L2(p) projection onto span(phi_1..phi_3)
print(f"loss(phi_1, phi_2, phi_3) = {loss(Phi3):.4f}")
print(f"loss(phi_1, phi_2, phi_4) = {loss(alt):.4f}")
print(f"loss(phi_1, phi_2, cos(.4) phi_3 + sin(.4) phi_4) = {loss(mix):.4f}")
print(f"|projection of phi_4 onto span(phi_1..phi_3)|_p = {np.sqrt(ip(P @ Phi_all[:, 4], P @ Phi_all[:, 4])):.4f}")

print("\n== projected gradient descent from a random start (k = 1)")
H = whiten(rng.normal(size=(6, 1)))
for step in range(51):
    if step in (0, 5, 20, 50):
        c = abs(ip(H[:, 0], Phi_all[:, 1]))
        print(f"step {step:3d}: loss = {loss(H):.4f}, |<h, phi_1>_p| = {c:.4f}")
    G = 4 * (D @ H - Pi @ H)           # gradient of E_pi |h - h'|^2 in h
    H = whiten(H - 0.1 * G / p[:, None])   # = whiten(0.6 H + 0.4 T H)

print("\n== Laplacian eigenmaps (2205.11508, Thm. 2): (D_A - A) v = lambda D_A v")
lam, U = eigh(np.diag(A.sum(1)) - A, np.diag(A.sum(1)))
print("generalized eigenvalues lambda:", lam.round(4), " 1 - mu:", (1 - mu).round(4))
u1 = U[:, 1] / np.sqrt(ip(U[:, 1], U[:, 1]))
print("LE vector, rescaled to unit L2(p) norm:", u1.round(3), " phi_1:", Phi_all[:, 1].round(3))
