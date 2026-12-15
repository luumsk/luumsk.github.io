"""PRH and JEPA, part 12: JEPA as a world model.

Reproduces every number in the post:
https://luumsk.github.io/blog/2026/prh-jepa-12-world-model/

A toy version of V-JEPA 2-AC (Assran et al. 2025, Sec. 3):
  - the "robot" is a point p in the square [-1, 1]^2; an action a moves it, p' = clip(p + a);
  - a FROZEN encoder maps a position to a 32-d representation, z = tanh(W p + b);
  - a predictor P(z, a) -> z' is fitted on one-step (teacher-forcing) targets, as in eq. 2,
    but with squared error (ridge regression) instead of L1, so the fit is closed-form;
  - error accumulation in autoregressive rollouts (why the paper adds a rollout loss, eq. 3);
  - planning: minimize the energy |P(a; z) - z_goal|_1 (eq. 5) over actions with the
    cross-entropy method (CEM), execute the first action, re-plan (receding horizon).
The toy omits the rollout loss and uses a random-feature predictor.
Requires: numpy. Runs in about ten seconds.
"""
import numpy as np

rng = np.random.default_rng(0)
np.set_printoptions(precision=3, suppress=True)
D, H, AMAX = 32, 512, 0.2                                # representation size, features, max step

W, b = rng.normal(0, 1.5, (D, 2)), rng.normal(0, 0.5, D)
encode = lambda p: np.tanh(p @ W.T + b)                  # frozen encoder E


def step(p, a):
    return np.clip(p + np.clip(a, -AMAX, AMAX), -1, 1)


# ---------------------------------------------------------------- training data
n = 20000
P0 = rng.uniform(-1, 1, (n, 2))
A0 = rng.uniform(-AMAX, AMAX, (n, 2))
Z0, Z1 = encode(P0), encode(step(P0, A0))
U, c = rng.normal(0, 1, (H, D + 2)) / np.sqrt(D + 2), rng.normal(0, 1, H)
feat = lambda z, a: np.tanh(np.concatenate([z, a / AMAX], -1) @ U.T + c)
F = feat(Z0, A0)

# predictor P(z, a) = z + feat(z, a) V. For a closed-form fit we use squared error
# (ridge regression); V-JEPA 2-AC trains its predictor on the L1 loss of eq. 2.
V = np.linalg.solve(F.T @ F + 1e-2 * np.eye(H), F.T @ (Z1 - Z0))
predict = lambda z, a: z + feat(z, a) @ V

Pt, At = rng.uniform(-1, 1, (2000, 2)), rng.uniform(-AMAX, AMAX, (2000, 2))
Zt, Zt1 = encode(Pt), encode(step(Pt, At))
print("== teacher forcing (held-out transitions, mean |.|_1 per dimension)")
print(f"predictor error {np.mean(np.abs(predict(Zt, At) - Zt1)):.4f}; "
      f"'nothing moves' baseline z' = z: {np.mean(np.abs(Zt - Zt1)):.4f}")

# ---------------------------------------------------------------- rollouts
print("\n== autoregressive rollouts: feed predictions back in (300 random trajectories)")
p = rng.uniform(-0.5, 0.5, (300, 2))
z_hat = encode(p)
for T in range(1, 9):
    a = rng.uniform(-AMAX, AMAX, (300, 2))
    p = step(p, a)
    z_hat = predict(z_hat, a)
    if T in (1, 2, 4, 8):
        print(f"T = {T}: rollout error {np.mean(np.abs(z_hat - encode(p))):.4f}")

# ---------------------------------------------------------------- energy landscape
print("\n== energy E(a) = |P(a; z) - z_goal|_1 for one step, start (0, 0), goal (0, -0.1)")
p_start, p_goal = np.zeros(2), np.array([0.0, -0.1])
zs, zg = encode(p_start), encode(p_goal)
grid = np.linspace(-AMAX, AMAX, 41)
Eg = np.array([[np.abs(predict(zs[None], np.array([[ax, ay]])) - zg).sum() for ax in grid] for ay in grid])
iy, ix = np.unravel_index(Eg.argmin(), Eg.shape)
print(f"argmin over a 41 x 41 grid: a = ({grid[ix]:+.2f}, {grid[iy]:+.2f}); true action (+0.00, -0.10)")
print(f"energy at the argmin {Eg.min():.3f}, at a = 0: {Eg[20, 20]:.3f}, at the opposite action (0, +0.1): "
      f"{np.abs(predict(zs[None], np.array([[0, 0.1]])) - zg).sum():.3f}")


# ---------------------------------------------------------------- planning
def cem(z, zg, samples=200, elite=20, iters=10, seed=0):
    """Cross-entropy method over one action (horizon 1), as in V-JEPA 2-AC's Table 3."""
    r = np.random.default_rng(seed)
    mean, std = np.zeros(2), np.ones(2) * AMAX
    for _ in range(iters):
        a = np.clip(mean + std * r.normal(size=(samples, 2)), -AMAX, AMAX)
        e = np.abs(predict(np.repeat(z[None], samples, 0), a) - zg).sum(1)
        best = a[np.argsort(e)[:elite]]
        mean, std = best.mean(0), best.std(0) + 1e-4
    return mean


print("\n== model-predictive control: plan, execute the first action, re-plan")
starts = rng.uniform(-0.9, 0.9, (20, 2))
goals = rng.uniform(-0.9, 0.9, (20, 2))
final, success = [], 0
for i, (ps, pg) in enumerate(zip(starts, goals)):
    p, zg = ps.copy(), encode(pg)
    d0 = np.linalg.norm(ps - pg)
    for s in range(15):
        p = step(p, cem(encode(p), zg, seed=100 * i + s))
    final.append(np.linalg.norm(p - pg))
    success += final[-1] < 0.05
    if i < 3:
        print(f"episode {i}: start-goal distance {d0:.3f} -> after 15 steps {final[-1]:.3f}")
print(f"20 episodes: mean start-goal distance {np.mean(np.linalg.norm(starts - goals, axis=1)):.3f}, "
      f"mean final distance {np.mean(final):.3f}, success (< 0.05) {success}/20")
