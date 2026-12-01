"""PRH and JEPA, part 0: the linear algebra toolkit.

Reproduces every number in the post:
https://luumsk.github.io/blog/2026/prh-jepa-0-toolkit/

Requires: numpy. Runs in under a second.
"""
import numpy as np

np.set_printoptions(precision=3, suppress=True)

# Section 3: whitening a 2D cloud by hand
C = np.array([[5.0, 4.0], [4.0, 5.0]])
W = np.array([[2.0, -1.0], [-1.0, 2.0]]) / 3
print("eigenvalues of C:", np.linalg.eigvalsh(C))          # [1. 9.]
print("W C W =\n", W @ C @ W)                                # identity
print("W (3,3) =", W @ [3, 3], "  W (1,-1) =", W @ [1, -1])  # (1,1) and (1,-1)

# Section 4: a rotated whitened embedding is still whitened
t = np.deg2rad(30)
Q = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
print("Q I Q^T =\n", Q @ np.eye(2) @ Q.T)

# Section 5: Rayleigh quotient example
u = np.array([1.0, 0.0])
print("u^T C u =", u @ C @ u, "<= lambda_1 =", np.linalg.eigvalsh(C).max())

# Section 6: orthogonal Procrustes recovers a 60 degree rotation
X = np.array([[1.0, 0.0, 2.0], [0.0, 1.0, 1.0]])
th = np.pi / 3
Q60 = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
Y = Q60 @ X
U, s, Vt = np.linalg.svd(Y @ X.T)
print("R = U V^T equals Q:", np.allclose(U @ Vt, Q60))

# Section 8: a four-state world
Pi = np.array([[2, 1, 0, 0], [1, 2, 0.5, 0], [0, 0.5, 2, 1], [0, 0, 1, 2]]) / 13
p = Pi.sum(1)
K = np.diag(p ** -0.5) @ Pi @ np.diag(p ** -0.5)              # normalized kernel
T = np.diag(1 / p) @ Pi                                       # Markov matrix
mu, V = np.linalg.eigh(K)
mu, V = mu[::-1], V[:, ::-1]
phi1 = V[:, 1] / np.sqrt(p)
phi1 *= np.sign(phi1[-1])                                     # fix the sign
print("p =", p * 13, "/ 13")
print("eigenvalues of K:", mu)                                # 1, 0.878, 0.381, 0.217
print("rows of T sum to 1:", np.allclose(T.sum(1), 1))
print("phi_1 =", phi1)                                        # (-1.21, -0.77, 0.77, 1.21)
print("mean, variance of phi_1 under p:", p @ phi1, p @ phi1 ** 2)
print("gap mu_1 - mu_2 =", mu[1] - mu[2])                     # 0.497

# Section 9: empirical characteristic function of the sample {-1, +1}
sample = np.array([-1.0, 1.0])
t = 1.0
print("phi_hat(1) =", np.mean(np.exp(1j * t * sample)).real, "  Gaussian:", np.exp(-t ** 2 / 2))
