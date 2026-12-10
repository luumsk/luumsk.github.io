"""PRH and JEPA, part 10: the experiments behind the theorem, read through part 3.

Reproduces every derived number in the post:
https://luumsk.github.io/blog/2026/prh-jepa-10-experiments/

The inputs are numbers reported in Balestriero & LeCun (2610.39302); this
script recomputes the chance levels, ratios, gaps-in-seed-units, Theorem 3
bounds, the iso-alignment exponent of the scaling law, the captioner's noise
level and the free parameters of a map between different dimensions.
Requires: numpy. Runs instantly.
"""
import numpy as np

print("== chance levels (part 3, section 2)")
for name, N, kappa in (("Flickr test, N = 1000", 1000, 10), ("WIT-1024", 1024, 10),
                       ("COCO test, N = 5000", 5000, 10)):
    print(f"{name:22s} mutual 10-NN chance kappa/(N-1) = {kappa / (N - 1):.4f}")
print(f"R@1 among 1,000 captions: chance 1/1000 = {1 / 1000:.3f}")

print("\n== Table 1 (Flickr, 1,000 test pairs, mean +- half-range over 3 seeds)")
t1 = {"good-view JEPA": (.062, .003, .044, .002, .133, .004),
      "bad-view JEPA": (.047, .001, .027, .002, .095, .003),
      "next-token": (.042, .001, .021, .002, .077, .005),
      "next-token, pairs": (.043, .001, .023, .003, .083, .008)}
for name, (m, dm, r1, dr1, r5, dr5) in t1.items():
    print(f"{name:18s} mNN/chance = {m / (10 / 999):5.1f}x   R@1/chance = {r1 / .001:4.0f}x")
g, b = t1["good-view JEPA"], t1["bad-view JEPA"]
print(f"good - bad: mNN {g[0] - b[0]:.3f} vs half-ranges {g[1]}, {b[1]};"
      f" R@1 {g[2] - b[2]:.3f} vs half-ranges {g[3]}, {b[3]}")

print("\n== Sec. 3.4 / Table 2: text encoders vs frozen DINOv2 ViT-B/14 (Flickr)")
print(f"good-view vs bad-view R@1: .246 / .133 = {.246 / .133:.2f}")

print("\n== Theorem 3 bounds from the measured scene-explained fractions (k = 32)")
for name, rho, measured in (("good-view", .804, 33.5), ("bad-view", .655, 39.4), ("next-token", .608, 40.3)):
    print(f"{name:10s} rho = {rho}: 2k(1 - rho) = {2 * 32 * (1 - rho):.1f} "
          f"(paper, unrounded rho: see text), measured error {measured}")

print("\n== Sec. 3.2: trimming")
print(f"whole captions vs default: (.246 - .185)/.246 = {(.246 - .185) / .246:.3f}")
print(f"default seed range .230-.260: width {(.260 - .230):.3f}; largest knob effect .016")

print("\n== Sec. 4.2: 42 times fewer samples")
print(f"900M / 21.6M = {900 / 21.6:.1f}; WIT .109 (good) vs .111 (next-token)")
print(f"at matched 21.6M samples (33M encoder): .108 vs .071, ratio {.108 / .071:.2f}")

print("\n== Sec. 4.3 / Table 3: 109M JEPA vs language models (WIT-1024, DINOv2 ViT-B)")
for name, v in (("good-view JEPA 109M", .184), ("Qwen2.5-72B", .154), ("Llama-3-70B", .151),
                ("CLIP B/32 text", .124), ("all-mpnet-base-v2", .118), ("next-token 109M", .111),
                ("bad-view JEPA 109M", .088)):
    print(f"{name:20s} {v:.3f}  ({v / (10 / 1023):4.1f}x chance)")
print(f"parameters: 72B / 109M = {72e9 / 109e6:.0f}")
print(f"fourth seed caveat: 4 seeds average .168 (3 seeds .184, 4th .121): "
      f"implied 3-seed mean {(4 * .168 - .121) / 3:.3f}")

print("\n== Sec. 4.4: the scaling law R@1 = a + d log M + b log(1 + q^alpha M^beta N^gamma / c)")
print("iso-alignment at fixed N: q^alpha M^beta = const  =>  q ∝ M^(-beta/alpha); paper: q ∝ M^-0.30")
for factor in (2, 10):
    print(f"  {factor}x more samples: same alignment with q multiplied by {factor**-0.30:.3f} "
          f"(q can drop by {1 - factor**-0.30:.0%})")
print(f"prediction RMSE .0093 vs seed-to-seed difference .0096: ratio {.0093 / .0096:.2f}")
for q, obs, pred in ((1, .418, .455), (.1, .348, .389), (0, .338, .337)):
    print(f"320M samples, q = {q}: observed {obs}, predicted {pred}, "
          f"miss {pred - obs:+.3f} = {(pred - obs) / .0093:+.1f} x RMSE")

print("\n== Sec. 5.1: captioner noise matched to the residual cosine")
for c in (.29, .30, .33):
    s = np.sqrt(c**-2 - 1)
    print(f"cosine c = {c:.2f}: sigma = (c^-2 - 1)^(1/2) = {s:.2f}, check (1 + sigma^2)^(-1/2) = {(1 + s**2)**-0.5:.2f}")

print("\n== after Prop. 2: free parameters of a map with orthonormal rows, d_a >= d_b")
for da, db in ((768, 384),):
    print(f"d_a = {da}, d_b = {db}: d_a d_b - d_b(d_b + 1)/2 = {da * db - db * (db + 1) // 2:,}")
print(f"a rotation in R^384 has 384*383/2 = {384 * 383 // 2:,} free parameters")

print("\n== Sec. 5.2: pair-free alignment")
print(f"ImageNet-100 top-5: good-view JEPA 64.4 vs Qwen3-8B 47.6: +{64.4 - 47.6:.1f} points")
print(f"Flickr, no pairs: R@1 16.4% vs chance {100 / 1000:.1f}%")
