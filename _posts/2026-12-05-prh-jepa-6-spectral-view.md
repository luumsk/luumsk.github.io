---
title: "PRH and JEPA, part 6: what a JEPA learns, the spectral view"
description: "A whitened JEPA learns the top eigenvectors of the graph its positive pairs draw on the world, unique up to rotation when the spectrum has a gap. The full proof, step by step, and a six-state world where every step can be checked by hand."
tags: [JEPA, Representation learning, Math notes]
math: true
---

{% include series-prh-jepa.html current=6 %}

[Part 5](/blog/2026/prh-jepa-5-collapse/) showed that VICReg and Barlow Twins, pushed to their limit, are whitened JEPAs. This post asks what such a JEPA learns. The answer is the bridge between Part II (JEPA) and Part III (the theorem):

- The positive pairs draw a **graph** on the world. A whitened JEPA with squared loss learns the **top eigenvectors** of that graph's random-walk operator. This is the population form of **Laplacian eigenmaps**.
- The solution is **unique up to a rotation** when there is a gap between the $$k$$-th and $$(k+1)$$-th eigenvalues, and not otherwise.
- The answer depends only on the world and the positive pairs, which is why two modalities can end up with the same representation (part 8).

We prove this step by step (Prop. 1 of the JEPA theorem paper) and check every step on a world of six states.

**The story of this post in one paragraph.** Part 5 left us with a whitened JEPA: the embedding must use all $$k$$ dimensions equally, and the only choice left is which directions to use. The loss asks each coordinate to change as little as possible between the two states of a positive pair. Draw the positive pairs as a graph on the world's states, and "changes little along edges" means "constant inside tightly linked groups, different across weak links". The best such coordinates are the top eigenvectors of the graph's random walk, a classical object called Laplacian eigenmaps. Two things follow, and they are the thread to the theorem: **the answer depends only on the graph**, not on the modality; and **it is unique up to a rotation only when the eigenvalues have a gap** at $$k$$. Part 8 builds the Platonic Representation Theorem on exactly these two facts.

<!--more-->

The sources are Balestriero & LeCun, [*Proving and Improving the PRH with JEPAs*](https://arxiv.org/abs/2610.39302), Section 2.1 and Appendix A.1–A.2, and Balestriero & LeCun, [*Contrastive and Non-Contrastive Self-Supervised Learning Recover Global and Local Spectral Embedding Methods*](https://arxiv.org/abs/2205.11508), Sections 3–4. Notation follows [part 0](/blog/2026/prh-jepa-0-toolkit/), whose §5 (Ky Fan), §7 (weighted inner products) and §8 (Markov matrices) this post uses throughout.

**Code:** every number in this post comes from [`post6_spectral.py`](https://github.com/luumsk/luumsk.github.io/blob/main/assets/code/prh-jepa/post6_spectral.py) (NumPy and SciPy, runs in about a second).

**One analogy for the whole post.** The world's states are houses in two villages joined by one road. Positive pairs are next-door neighbours. An embedding coordinate gives every house a number, and the JEPA wants numbers that neighbours agree on.

## 1. The positive-pair graph

The theorem paper works on a world small enough to write down (Sec. 2.1).

<div class="box def" markdown="1">
<p class="box-title">World and positive pairs (Balestriero & LeCun, Sec. 2.1)</p>
- A **world** is a finite set $$\mathcal Z$$ of states $$z$$ with probabilities $$p(z) > 0$$.
- A JEPA is trained on **positive pairs** of states $$(z, z') \sim \pi$$, where $$\pi$$ is a **symmetric** distribution on $$\mathcal Z \times \mathcal Z$$ ($$\pi(z, z') = \pi(z', z)$$) with both marginals equal to $$p$$: $$\sum_{z'}\pi(z, z') = p(z)$$.
- In matrix form: $$\Pi_{zz'} = \pi(z, z')$$, $$D = \operatorname{diag}(p)$$, and the **normalized kernel** $$K_\pi = D^{-1/2}\,\Pi\,D^{-1/2}$$, with eigenvalues $$1 = \mu_0 \ge \mu_1 \ge \dots$$ and orthonormal eigenvectors $$v_0 = D^{1/2}\mathbf 1, v_1, \dots$$

</div>

Read $$\pi$$ as a weighted graph: the states are nodes, and the weight of the edge between $$z$$ and $$z'$$ is how often they are drawn as a positive pair. Here we skip the observations $$x$$ entirely and train on states directly. Part 8 shows why that loses nothing when each modality's rendering of a state is one-to-one (Lemma 1 of the paper).

<div class="box example" markdown="1">
<p class="box-title">Example: two triangles joined by one edge</p>
Six states. States 0, 1, 2 form one triangle, states 3, 4, 5 another, and the edge 2–3 joins them. A positive pair is a uniformly chosen edge, in either direction: $$\pi(z, z') = 1/14$$ for each of the 7 edges taken both ways, 0 otherwise. The marginal is then each state's degree over 14:

$$
p = \tfrac{1}{14}\,(2,\ 2,\ 3,\ 3,\ 2,\ 2).
$$

The two "bridge" states 2 and 3 have three neighbours each; the others have two.

</div>

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
Think of two villages connected by one road. Positive pairs are "people who live next door". Most neighbour pairs stay inside a village; only the two houses at the ends of the road have a neighbour in the other village.

</div>

## 2. The Markov operator and its eigenfunctions

An embedding of the world is a function $$h: \mathcal Z \to \R^k$$; one coordinate is a function $$h_j: \mathcal Z \to \R$$, i.e. a vector with one entry per state. The paper's key operator (App. A.1) is:

<div class="box def" markdown="1">
<p class="box-title">Markov operator (Balestriero & LeCun, App. A.1)</p>

$$
(T_\pi h)(z) = \E_\pi\big[h(z') \mid z\big] = \sum_{z'} \frac{\pi(z, z')}{p(z)}\,h(z'),
\qquad\text{i.e. } T_\pi = D^{-1}\Pi .
$$

$$T_\pi h$$ replaces the value at each state by the average value over its positive partners. Each row of $$D^{-1}\Pi$$ sums to 1: it is the transition matrix of a random walk that steps from $$z$$ to a positive partner.

</div>

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
Give every house in the two villages a number, say its temperature. Applying $$T_\pi$$ once replaces each house's number by the average of its neighbours'. Numbers that hardly change under this averaging are smooth across the graph; numbers that flip sign between neighbours are rough. The eigenvalues sort functions from smoothest ($$\mu = 1$$, a constant) to roughest.

</div>

**Self-adjoint in $$L^2(p)$$.** $$T_\pi$$ is not a symmetric matrix ($$D^{-1}\Pi \ne \Pi D^{-1}$$ in general), but it is symmetric for the right inner product, $$\langle h, g\rangle_p = \sum_z p(z)\,h(z)\,g(z)$$ ([part 0, §7](/blog/2026/prh-jepa-0-toolkit/)). The proof is one line:

$$
\langle h, T_\pi g\rangle_p = \sum_z p(z)\,h(z)\sum_{z'}\frac{\pi(z,z')}{p(z)}\,g(z') = \sum_{z, z'}\pi(z, z')\,h(z)\,g(z') ,
$$

and the right side is unchanged when we swap the roles of $$h$$ and $$g$$, because $$\pi$$ is symmetric. So $$\langle h, T_\pi g\rangle_p = \langle T_\pi h, g\rangle_p$$. For two random vectors in the example, both sides are $$0.030031$$, while the plain dot products $$h\cdot(T_\pi g) = 0.127$$ and $$(T_\pi h)\cdot g = 0.320$$ differ.

**Same eigenvalues as $$K_\pi$$.** Write $$T_\pi = D^{-1}\Pi = D^{-1/2}\,K_\pi\,D^{1/2}$$. If $$K_\pi v_i = \mu_i v_i$$, then $$\phi_i = D^{-1/2}v_i$$ satisfies

$$
T_\pi\phi_i = D^{-1/2}K_\pi D^{1/2} D^{-1/2} v_i = D^{-1/2}\mu_i v_i = \mu_i\,\phi_i ,
$$

and $$\langle\phi_i, \phi_j\rangle_p = v_i^\top D^{-1/2} D\, D^{-1/2}v_j = v_i^\top v_j = \delta_{ij}$$. So the **eigenfunctions** $$\phi_i$$ are orthonormal in $$L^2(p)$$. The top one is constant: $$T_\pi\mathbf 1 = \mathbf 1$$ (averaging a constant gives the constant), so $$\mu_0 = 1$$ and $$\phi_0 = \mathbf 1$$. Because $$T_\pi$$ averages, no eigenvalue exceeds 1 in absolute value.

<div class="box result" markdown="1">
<p class="box-title">The spectrum of the two-triangle world</p>

| $$i$$ | $$\mu_i$$ | $$\phi_i$$ on states 0, 1, 2, 3, 4, 5 |
|---|---|---|
| 0 | 1 | 1, 1, 1, 1, 1, 1 |
| 1 | 0.795 | 1.178, 1.178, 0.696, −0.696, −1.178, −1.178 |
| 2 | −0.167 | 0.866, 0.866, −1.155, −1.155, 0.866, 0.866 |
| 3 | −0.5 | 1.871, −1.871, 0, 0, 0, 0 |
| 4 | −0.5 | 0, 0, 0, 0, 1.871, −1.871 |
| 5 | −0.629 | (not needed below) |

</div>

$$\phi_1$$ is positive on one triangle and negative on the other, and smaller at the bridge states. That is the function we will find a JEPA learning.

<figure>
<svg viewBox="0 0 520 200" role="img" aria-label="Graph of six states: a triangle of states 0, 1, 2 on the left and a triangle of states 3, 4, 5 on the right, joined by an edge between 2 and 3. Each node shows the value of the first non-constant eigenfunction phi 1: 1.18 at states 0 and 1, 0.70 at state 2, minus 0.70 at state 3, minus 1.18 at states 4 and 5." style="width:100%;height:auto;color:var(--text);font:13px system-ui,sans-serif">
  <g stroke="currentColor" stroke-width="1.6" opacity="0.7">
    <path d="M80 45 L80 155 L190 100 Z" fill="none"/><path d="M440 45 L440 155 L330 100 Z" fill="none"/><path d="M190 100 H330" stroke-dasharray="5 4"/>
  </g>
  <g style="fill:var(--demo-tp, #1f6fd1);stroke:var(--bg)" stroke-width="2">
    <circle cx="80" cy="45" r="22"><title>state 0: phi_1 = 1.178</title></circle>
    <circle cx="80" cy="155" r="22"><title>state 1: phi_1 = 1.178</title></circle>
    <circle cx="190" cy="100" r="13"><title>state 2: phi_1 = 0.696</title></circle>
  </g>
  <g style="fill:var(--demo-fn, #e82f81);stroke:var(--bg)" stroke-width="2">
    <circle cx="330" cy="100" r="13"><title>state 3: phi_1 = -0.696</title></circle>
    <circle cx="440" cy="45" r="22"><title>state 4: phi_1 = -1.178</title></circle>
    <circle cx="440" cy="155" r="22"><title>state 5: phi_1 = -1.178</title></circle>
  </g>
  <g fill="#fff" text-anchor="middle" font-weight="600"><text x="80" y="50">0</text><text x="80" y="160">1</text><text x="190" y="105">2</text><text x="330" y="105">3</text><text x="440" y="50">4</text><text x="440" y="160">5</text></g>
  <g fill="currentColor" text-anchor="middle">
    <text x="30" y="50">+1.18</text><text x="30" y="160">+1.18</text><text x="190" y="135">+0.70</text>
    <text x="330" y="135">−0.70</text><text x="490" y="50">−1.18</text><text x="490" y="160">−1.18</text>
    <text x="260" y="90" font-size="11">bridge</text>
  </g>
</svg>
<figcaption>The two-triangle world, coloured by the sign of the first non-constant eigenfunction φ<sub>1</sub>, with its value next to each state. Circle size is proportional to |φ<sub>1</sub>|.</figcaption>
</figure>

## 3. The main derivation

<div class="box result" markdown="1">
<p class="box-title">Proposition 1 (Balestriero & LeCun, Sec. 2.1; proof in App. A.2)</p>
Let the loss be squared distance, $$\ell(a, b) = \lVert a - b\rVert^2$$, let the anti-collapse term **whiten** the embeddings ($$\E_p h = 0$$, $$\E_p hh^\top = I_k$$), and let $$1 \le k < \lvert\mathcal Z\rvert$$. Then

$$
\min_h\ \E_{(z,z')\sim\pi}\big\lVert h(z) - h(z')\big\rVert^2 = 2\sum_{i=1}^{k}(1 - \mu_i),
$$

and if $$\mu_k > \mu_{k+1}$$ the minimizers are exactly $$Q\,\Phi_\pi$$ for $$Q \in O(k)$$, with the **spectral embedding** $$\Phi_\pi(z) = \big(\phi_1(z), \dots, \phi_k(z)\big)$$.

</div>

In the paper's words: "a JEPA with second-order anti-collapse learns the top eigenvectors of the graph its positives draw, the population form of Laplacian eigenmaps, unique up to rotation when the spectrum has a gap." The predictor here is the identity, as discussed in [part 4, §5](/blog/2026/prh-jepa-4-jepa-first-principles/).

**Plan of the proof.** Step 1 turns the loss into a sum of $$\langle h_j, T_\pi h_j\rangle_p$$, so minimizing it means finding the coordinates the random walk changes least. Step 2 rewrites whitening as "orthonormal and orthogonal to the constant". Step 3 applies Ky Fan to get the best value and where it is attained. Step 4 uses the gap to show the minimizer is unique up to rotation.

**Step 1: rewrite the loss.** Write $$h = (h_1, \dots, h_k)$$ and expand the square coordinate by coordinate:

$$
\E_\pi\lVert h(z) - h(z')\rVert^2 = \sum_{j=1}^{k}\Big(\E_\pi h_j(z)^2 + \E_\pi h_j(z')^2 - 2\,\E_\pi h_j(z)\,h_j(z')\Big).
$$

Both marginals of $$\pi$$ are $$p$$, so $$\E_\pi h_j(z)^2 = \E_\pi h_j(z')^2 = \E_p h_j^2 = 1$$ by whitening. The cross term is the double sum from §2: $$\E_\pi h_j(z)h_j(z') = \sum_{z,z'}\pi(z,z')h_j(z)h_j(z') = \langle h_j, T_\pi h_j\rangle_p$$. Hence

$$
\E_\pi\lVert h(z) - h(z')\rVert^2 = 2k - 2\sum_{j=1}^{k}\big\langle h_j,\ T_\pi h_j\big\rangle_p .
$$

Minimizing the loss is maximizing $$\sum_j\langle h_j, T_\pi h_j\rangle_p$$: each coordinate should change as little as possible along one step of the random walk. For a random whitened $$h$$ in the example, both sides equal $$2.2557$$ ($$k = 1$$) and $$4.2658$$ ($$k = 2$$).

**Step 2: the constraints in $$L^2(p)$$ language.** Whitening says $$\langle h_i, h_j\rangle_p = \delta_{ij}$$ (orthonormal) and $$\langle h_i, \mathbf 1\rangle_p = 0$$ (centered). So $$h_1, \dots, h_k$$ is an orthonormal family in $$\mathbf 1^\perp$$, the functions orthogonal to the constant. $$T_\pi$$ maps $$\mathbf 1^\perp$$ to itself, since $$\langle T_\pi h, \mathbf 1\rangle_p = \langle h, T_\pi\mathbf 1\rangle_p = \langle h, \mathbf 1\rangle_p = 0$$, and on that space its eigenpairs are $$(\mu_i, \phi_i)_{i\ge1}$$.

**Step 3: Ky Fan.** The **Ky Fan maximum principle** ([part 0, §5](/blog/2026/prh-jepa-0-toolkit/)) says that for a self-adjoint operator, the sum $$\sum_{j=1}^k\langle h_j, T h_j\rangle$$ over orthonormal families is at most the sum of the $$k$$ largest eigenvalues, with equality if and only if $$\operatorname{span}(h_1, \dots, h_k)$$ is spanned by eigenfunctions of those eigenvalues. Applied on $$\mathbf 1^\perp$$:

$$
\sum_{j=1}^k\langle h_j, T_\pi h_j\rangle_p \le \sum_{i=1}^k\mu_i
\quad\Longrightarrow\quad
\E_\pi\lVert h(z) - h(z')\rVert^2 \ge 2k - 2\sum_{i=1}^k\mu_i = 2\sum_{i=1}^k(1 - \mu_i).
$$

$$\Phi_\pi$$ attains it, since $$\langle\phi_i, T_\pi\phi_i\rangle_p = \mu_i$$.

**Step 4: uniqueness from the gap.** If $$\mu_k > \mu_{k+1}$$, there is only one $$k$$-dimensional space spanned by eigenfunctions of the top $$k$$ eigenvalues, $$\operatorname{span}(\phi_1, \dots, \phi_k)$$. Any minimizer $$h$$ is an orthonormal basis of that space, and two orthonormal bases of the same space differ by an orthogonal matrix ([part 0, §4](/blog/2026/prh-jepa-0-toolkit/)), so $$h = Q\Phi_\pi$$. Conversely, every $$Q\Phi_\pi$$ is whitened and has the same loss. ∎

<div class="box example" markdown="1">
<p class="box-title">Example: the bound on the two-triangle world</p>

| $$k$$ | $$2\sum_{i\le k}(1-\mu_i)$$ | loss of $$\Phi_\pi$$ | best of 20,000 random whitened $$h$$ | gap $$\mu_k - \mu_{k+1}$$ |
|---|---|---|---|---|
| 1 | 0.4093 | 0.4093 | 0.4450 | 0.962 |
| 2 | 2.7427 | 2.7427 | 2.8586 | 0.333 |
| 3 | 5.7427 | 5.7427 | 5.7668 | 0 |

No random whitened embedding beats the bound; the spectral embedding meets it exactly. For $$k = 2$$, the rotated embedding $$\Phi_\pi Q^\top$$ (angle 0.7) also has loss 2.7427.

</div>

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
The loss asks for coordinates that barely change when you step to a neighbour: "slow" functions on the graph. Whitening forbids the trivial slow function (a constant) and forbids repeating a coordinate. The slowest allowed coordinate is the one that changes only where the graph is thinnest, at the bridge: +1 on one village, −1 on the other.

</div>

## 4. Learning it by gradient descent

The proof says where the minimum is; it does not say gradient descent finds it. On this example it does. Take $$k = 1$$, start from a random whitened $$h$$, take a gradient step on the loss, and re-whiten. The gradient of $$\sum_{z,z'}\pi(z,z')(h(z) - h(z'))^2$$ in $$h(z)$$ is $$4\sum_{z'}\pi(z,z')(h(z) - h(z')) = 4\,(D h - \Pi h)(z)$$. Scaling it by $$1/p(z)$$ gives $$4(h - T_\pi h)$$, so a step of size 0.1 is

```python
G = 4 * (D @ H - Pi @ H)               # gradient of E_pi |h(z) - h(z')|^2
H = whiten(H - 0.1 * G / p[:, None])   # = whiten(0.6 H + 0.4 T H)
```

Each step multiplies the $$\phi_i$$-component of $$h$$ by $$0.6 + 0.4\mu_i$$, which is largest for $$\mu_1$$, and whitening rescales. This is **power iteration** on $$0.6 I + 0.4 T_\pi$$:

| step | loss | $$\lvert\langle h, \phi_1\rangle_p\rvert$$ |
|---|---|---|
| 0 | 2.6108 | 0.289 |
| 5 | 0.4415 | 0.992 |
| 20 | 0.4093 | 1.000 |

The step size matters: with 0.5 the factor becomes $$-1 + 2\mu_i$$, which is largest in absolute value for the most *negative* eigenvalue, and the iteration converges to the wrong function.

## 5. When the gap closes

The gap condition $$\mu_k > \mu_{k+1}$$ is not a technicality. In the two-triangle world, $$\mu_3 = \mu_4 = -0.5$$: $$\phi_3$$ and $$\phi_4$$ are "swap the two outer states" in the left and in the right triangle, and by symmetry they have the same eigenvalue. For $$k = 3$$:

| embedding $$(h_1, h_2, h_3)$$ | loss |
|---|---|
| $$\phi_1, \phi_2, \phi_3$$ | 5.7427 |
| $$\phi_1, \phi_2, \phi_4$$ | 5.7427 |
| $$\phi_1, \phi_2, \cos(0.4)\,\phi_3 + \sin(0.4)\,\phi_4$$ | 5.7427 |

All three are minimizers, but they span different spaces ($$\phi_4$$ is orthogonal to the span of $$\phi_1, \phi_2, \phi_3$$). No rotation turns one into another. Two JEPAs trained on this world with $$k = 3$$ could both be optimal and still disagree on their third coordinate. Part 8 turns the gap into the condition for two modalities to agree.

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
Inside each village, the two outer houses are placed exactly alike. So "number the outer houses of the left village differently" and "number the outer houses of the right village differently" are equally good third coordinates. Two careful JEPAs can pick different ones, and no rotation makes them agree. A gap means the top-$$k$$ list has a clear cut-off.

</div>

The paper flags one more limit right after Prop. 1. LeJEPA's SIGReg term (part 7) asks for the full distribution $$\mathcal N(0, I_k)$$, not just whitening. It "is rotation invariant and has the same second moments; Proposition 1 does not cover uniqueness under its full-distribution constraint, which we leave as an assumption."

## 6. Laplacian eigenmaps, and the SSL zoo

**Laplacian eigenmaps** is a classical method for embedding a graph with adjacency matrix $$A$$ and degree matrix $$D_A$$: solve $$\min_Z \tr\,Z^\top(D_A - A)Z$$ subject to $$Z^\top D_A Z = I$$ and drop the constant solution (2205.11508, eq. 10). Its solutions are the generalized eigenvectors of $$(D_A - A)\,v = \lambda\,D_A\,v$$. Multiply by $$D_A^{-1}$$:

$$
(I - D_A^{-1}A)\,v = \lambda\,v \iff T_\pi v = (1 - \lambda)\,v ,
$$

because, with $$\pi \propto A$$ and $$p \propto$$ degree, $$D_A^{-1}A = D^{-1}\Pi = T_\pi$$. So the Laplacian-eigenmap eigenvalues are $$\lambda_i = 1 - \mu_i$$ and the eigenvectors are the same $$\phi_i$$. In the example, the generalized eigenvalues are $$0, 0.205, 1.167, 1.5, 1.5, 1.629$$, exactly $$1 - \mu_i$$, and the Laplacian-eigenmap vector, rescaled to unit $$L^2(p)$$ norm, is $$-\phi_1$$: the same function up to the sign, which is the rotation group $$O(1) = \{\pm1\}$$.

Balestriero & LeCun (2022) prove this link for the actual SSL losses, on the finite training set with the graph $$G$$ of positive pairs:

<div class="box result" markdown="1">
<p class="box-title">SSL methods as spectral methods (Balestriero & LeCun 2022, Thm. 2, Prop. 1, Thm. 5)</p>
- **VICReg** with the variance and covariance terms enforced as constraints solves Laplacian eigenmaps: "solving the LE problem is equivalent to solving a constrained VICReg problem" (Thm. 2 and the text after it). With a network, it is Laplacian eigenmaps in embedding space and kernel locality preserving projections in input space (Prop. 1).
- **SimCLR** has a closed-form global minimizer built from the top singular vectors of $$G$$, and "regardless of the loss and graph estimation, the rank of $$Z^\star_\tau$$ is given by $$\min(K, \operatorname{rank}(G))$$" (Thm. 5).
- In general, contrastive and non-contrastive methods correspond to "global and local spectral embedding methods respectively" (abstract).

</div>

So the spectral view is not specific to one loss: whichever of these methods you use, the positive-pair graph decides what can be learned, and the loss decides which part of its spectrum you get.

## 7. What this sets up

Nothing in Prop. 1 mentions images, text or any modality. The minimizer depends only on $$\pi$$, the world's positive-pair structure. The theorem paper's Lemma 1 adds that a one-to-one rendering $$x = g_m(z)$$ "only changes coordinates": an encoder $$f$$ on observations is a function $$h = f \circ g_m$$ on states, with the same loss. So two modalities whose positive pairs come from the same $$\pi$$ both learn $$Q_m\Phi_\pi$$, and they agree up to one rotation. That is the Platonic Representation Theorem of part 8.

## What to carry forward

- **A whitened JEPA learns the slowest functions on its positive-pair graph.** The loss is $$2k - 2\sum_j\langle h_j, T_\pi h_j\rangle_p$$, and Ky Fan puts the minimum at the top-$$k$$ eigenfunctions of $$T_\pi$$, with value $$2\sum_{i\le k}(1 - \mu_i)$$.
- **Uniqueness needs a gap.** With $$\mu_k > \mu_{k+1}$$ the minimizers are exactly $$Q\Phi_\pi$$; with a tie, different optimal encoders can span different spaces. This is the condition behind the theorem's alignment result and its bound when positives differ.
- **The views decide the graph, and the graph decides the representation.** Part 9 uses this to tell good views (which share the world's graph) from bad views (which add a nuisance graph).

<div class="box notation" markdown="1">
<p class="box-title">Notation in this post</p>

| Symbol | Meaning |
|---|---|
| $$\mathcal Z$$, $$z$$, $$p(z)$$ | finite world, a state, its probability |
| $$\pi$$, $$\Pi$$ | positive-pair distribution (symmetric, marginals $$p$$), its matrix |
| $$D = \operatorname{diag}(p)$$ | marginal as a diagonal matrix |
| $$K_\pi = D^{-1/2}\Pi D^{-1/2}$$ | normalized kernel, eigenpairs $$(\mu_i, v_i)$$ |
| $$T_\pi = D^{-1}\Pi$$ | Markov operator, eigenfunctions $$\phi_i = D^{-1/2}v_i$$ |
| $$\langle h, g\rangle_p$$, $$L^2(p)$$ | $$\sum_z p(z)h(z)g(z)$$, the space of functions with that inner product |
| $$h = (h_1, \dots, h_k)$$ | embedding of states, $$\mathcal Z \to \R^k$$ |
| $$\Phi_\pi = (\phi_1, \dots, \phi_k)$$ | spectral embedding |
| $$Q \in O(k)$$ | rotation or reflection |
| $$A$$, $$D_A$$, $$\lambda_i$$ | adjacency, degree matrices; eigenmap eigenvalues $$\lambda_i = 1 - \mu_i$$ |
| $$G$$ | graph of positive pairs on a training set (2205.11508) |

</div>

Next: [LeJEPA and SIGReg](/blog/2026/prh-jepa-7-lejepa-sigreg/) derives why the isotropic Gaussian is the best target distribution for embeddings and how SIGReg enforces it with random one-dimensional projections.
