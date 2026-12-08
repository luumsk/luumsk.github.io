---
title: "PRH and JEPA, part 8: the Platonic Representation Theorem"
description: "JEPAs trained separately on any number of modalities learn the same embedding of the world up to one rotation each, when they share their positive pairs. The theorem, its proof from Lemma 1 and Proposition 1, why unpaired data cannot find the rotation, why k pairs can, and what the idealized setting leaves out."
tags: [JEPA, Representation learning, Math notes]
math: true
---

{% include series-prh-jepa.html current=8 %}

Part III of the series reaches its main result. [Part 6](/blog/2026/prh-jepa-6-spectral-view/) showed that a whitened JEPA learns the top eigenvectors of the graph its positive pairs draw on the world, and [part 7](/blog/2026/prh-jepa-7-lejepa-sigreg/) gave the objective the paper trains with. This post turns part 6 into the **Platonic Representation Theorem** of Balestriero & LeCun.

**The story of this post in one paragraph.** Real JEPAs never see the states of the world; they see pixels or tokens. Yet the loss only ever asks one thing of them: put the two members of each positive pair close, and keep the embeddings spread out. It never looks at what an observation contains, only at which observations are paired. If each observation names exactly one state, an encoder is then just a table "state → embedding", and an image JEPA and a text JEPA that share their positive pairs are solving the **same problem**. By part 6, that problem has **one answer up to a rotation**. That is the theorem. The central tension is that this blindness cuts both ways. It is why the modality cannot matter, and it is also why nothing inside either model says how its answer is turned relative to the other's. Unpaired data cannot find that rotation; a handful of known pairs, as many as the embedding has dimensions, fixes it.

- **Lemma 1:** a one-to-one rendering only changes coordinates, so every modality's loss is the same loss on world states.
- **Theorem 1:** with shared positive pairs and a solution unique up to rotation (Prop. 1 of part 6), encoders trained **separately** learn the **same embedding of the world up to one rotation each**.
- **Proposition 2:** the first two moments of unpaired data look the same under every rotation, but $$k$$ paired examples determine it by orthogonal Procrustes.

We check every step on a five-state world rendered as "images" and as shuffled "captions", each modality trained without ever seeing the other. The hypotheses listed at the end are the thread of the rest of the series: part 9 drops **shared positive pairs**, and part 10 reads the paper's experiments, whose alignment scores fit exactly the rotation of Prop. 2 on pairs.

<!--more-->

The source is Balestriero & LeCun, [*Proving and Improving the Platonic Representation Hypothesis with JEPAs*](https://arxiv.org/abs/2610.39302), Sections 1–2.1 and Appendix A.1–A.2. Notation follows [part 0](/blog/2026/prh-jepa-0-toolkit/) and [part 6](/blog/2026/prh-jepa-6-spectral-view/).

**Code:** every number in this post comes from [`post8_theorem.py`](https://github.com/luumsk/luumsk.github.io/blob/main/assets/code/prh-jepa/post8_theorem.py) (NumPy only, runs in about a second).

**One analogy for the whole post.** Two people map the same city without ever meeting: one from street photos, the other from street names. The theorem says when their maps must be the same map, turned differently on the table.

| piece | role in the analogy | job |
|---|---|---|
| states $$z$$, positive pairs $$\pi$$ | the city's streets, and which streets are next to each other | the only thing the loss sees |
| rendering $$g_m$$ | the clues: street photos or street names | tell streets apart, nothing more (§2) |
| encoder $$f_m$$ | one mapmaker | place every street on a sheet |
| whitening $$\Omega$$ | the rule "use the whole sheet, evenly" | block collapse ([part 5](/blog/2026/prh-jepa-5-collapse/)) |
| rotation $$Q_m$$ | how each finished map lies on the table | the one freedom left (§3) |
| paired examples | landmarks known to be the same place on both maps | fix the turn (§4) |

## 1. The setting

<div class="box def" markdown="1">
<p class="box-title">World, modalities and objective (Balestriero & LeCun, Sec. 2.1)</p>
- A **world**: a finite set $$\mathcal Z$$ of states with probabilities $$p(z) > 0$$.
- $$M \ge 2$$ **modalities**. Modality $$m$$ observes state $$z$$ through an **injective rendering** $$x = g_m(z)$$, "e.g., the pixels of a photograph or the tokens of a caption". Injective means two different states never give the same observation.
- A JEPA of modality $$m$$ is trained on **positive pairs** $$(g_m(z), g_m(z'))$$ with $$(z, z') \sim \pi_m$$, symmetric, both marginals $$p$$.
- Its encoder $$f: \mathcal X_m \to \R^k$$ minimizes (eq. 1)

  $$
  L_m(f) = \E_{(z,z')\sim\pi_m}\,\ell\big(f(g_m(z)),\ f(g_m(z'))\big) + \Omega(f),
  $$

  a prediction term $$\ell$$ plus an anti-collapse term $$\Omega$$ that depends on $$f$$ "only through the distribution of its embeddings".
- **Rotation invariance:** $$\ell(Qa, Qb) = \ell(a, b)$$ for every $$Q \in O(k)$$, and rotating every embedding leaves $$\Omega$$ unchanged.
- **The predictor is the identity:** "$$\ell$$ compares the two embeddings directly".

</div>

Which real objectives fit? The paper lists (Sec. 2.1, App. A.1): spectral contrastive learning and whitened MSE exactly; VICReg and Barlow Twins "only in a whitened hard-constraint limit" ([part 5, §5](/blog/2026/prh-jepa-5-collapse/)); and LeJEPA's SIGReg, which is rotation invariant "in expectation over its projection directions" ([part 7](/blog/2026/prh-jepa-7-lejepa-sigreg/)). JEPAs with a learned predictor, "often conditioned on an action", are explicitly not covered ([part 4, §5](/blog/2026/prh-jepa-4-jepa-first-principles/)).

<div class="box example" markdown="1">
<p class="box-title">Example: a five-state world, two renderings</p>
States $$0, \dots, 4$$, with co-occurrence weights

| | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| **0** | 0 | 4 | 1 | 0 | 0 |
| **1** | 4 | 0 | 3 | 1 | 0 |
| **2** | 1 | 3 | 0 | 2 | 1 |
| **3** | 0 | 1 | 2 | 0 | 4 |
| **4** | 0 | 0 | 1 | 4 | 0 |

normalized to sum to 1, so $$\pi(z, z') = $$ weight$$/32$$ and $$p = (5, 8, 7, 7, 5)/32$$. The eigenvalues of $$K_\pi$$ are $$1, 0.595, -0.223, -0.641, -0.732$$, so for $$k = 2$$ the gap is $$\mu_2 - \mu_3 = 0.418$$.

- **Images:** state $$z$$ is rendered as a vector in $$\R^3$$ (five random vectors, all different).
- **Captions:** state $$z$$ is rendered as a caption id, in shuffled order: caption $$c$$ describes state $$(3, 0, 4, 1, 2)_c$$.

Both modalities share $$\pi$$: two captions are a positive pair exactly when the states they describe are.

</div>

## 2. Lemma 1: renderings only change coordinates

<div class="box result" markdown="1">
<p class="box-title">Lemma 1 (Balestriero & LeCun, App. A.2)</p>
If $$g_m$$ is injective, $$f \mapsto f \circ g_m$$ is a bijection between encoders on $$g_m(\mathcal Z)$$ and functions $$\mathcal Z \to \R^k$$, and

$$
L_m(f) = L_{\pi_m}(f\circ g_m), \qquad L_\pi(h) = \E_{(z,z')\sim\pi}\,\ell\big(h(z), h(z')\big) + \Omega(h).
$$

</div>

The proof has to show two things: that encoders and state tables correspond one to one, and that the loss gives the same value on both.

**Proof.** An injective $$g_m$$ has a left inverse $$g_m^{-1}$$ on its image $$g_m(\mathcal Z)$$. Every encoder $$f$$ gives a function on states, $$h = f\circ g_m$$, and every $$h$$ comes from exactly one encoder on the image, $$f = h \circ g_m^{-1}$$. For the loss: the pair $$(g_m(z), g_m(z'))$$ is mapped by $$f$$ to $$(h(z), h(z'))$$, so the prediction terms agree. The embeddings $$f(x)$$ of the data $$x = g_m(z)$$, $$z \sim p$$, have the distribution of $$h(z)$$, so the $$\Omega$$ terms agree too. ∎

In words: on the states it can actually observe, an encoder is nothing more than a table "state → embedding". What the observations look like (pixels, tokens, their dimension) never enters the loss. In the example, the image vectors and the caption ids play no role beyond telling the states apart. This is the first side of the tension: the loss is blind to what observations look like, so the modality drops out.

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
One mapmaker works from street photos, the other from street names. If every photo shows exactly one street and every name names exactly one street, then "which streets are next to each other" is the same question for both. Whether the clues are photos or names does not change the question.

</div>

## 3. Theorem 1

Lemma 1 rewrites every modality's problem as the **same** problem $$\min_h L_\pi(h)$$ on world states, as soon as $$\pi_1 = \dots = \pi_M = \pi$$. Prop. 1 ([part 6, §3](/blog/2026/prh-jepa-6-spectral-view/)) says what the solutions of that one problem are: for squared loss with whitening and $$\mu_k > \mu_{k+1}$$, exactly $$\{Q\Phi_\pi : Q\in O(k)\}$$, one **rotation orbit**.

<div class="box result" markdown="1">
<p class="box-title">Theorem 1: Platonic Representation Theorem (Balestriero & LeCun, eq. 2)</p>
Let $$M \ge 2$$ modalities share one positive-pair distribution, $$\pi_1 = \dots = \pi_M = \pi$$, and let the minimizers of $$L_\pi$$ be unique up to rotation. Then there is one embedding of the world $$h^\star: \mathcal Z\to\R^k$$ such that every minimizer $$f_m^\star$$ of $$L_m$$, for every modality $$m$$, satisfies

$$
f_m^\star\circ g_m = Q_m\,h^\star \quad\text{for some } Q_m\in O(k),
$$

so any two modalities agree up to the single rotation $$Q_m Q_{m'}^\top$$.

</div>

The proof only chains the two facts above: Lemma 1 moves every modality to world states, and Prop. 1 says the solution there is one rotation orbit.

**Proof (App. A.2).** By Lemma 1, $$f$$ minimizes $$L_m$$ if and only if $$f\circ g_m$$ minimizes $$L_\pi$$, for every $$m$$. The minimizers of $$L_\pi$$ form one orbit $$\{Qh^\star\}$$, so $$f_m^\star\circ g_m = Q_m h^\star$$. For one state $$z$$ seen by two modalities: $$f_m^\star(g_m(z)) = Q_m h^\star(z) = Q_m Q_{m'}^\top\, Q_{m'}h^\star(z) = Q_mQ_{m'}^\top\, f_{m'}^\star(g_{m'}(z))$$, using $$Q_{m'}^\top Q_{m'} = I$$. ∎

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
Both mapmakers are answering the same question (Lemma 1), and that question has only one correct map, up to how it is turned on the table (Prop. 1). So their two maps must be the same map, each turned its own way. Turning one by $$Q_mQ_{m'}^\top$$ lays it exactly on the other.

</div>

The paper states the scope in the same breath: "in this idealized JEPA setting–one finite world rendered injectively, shared positives, population optima, and minimizers unique up to rotation–the PRH becomes a theorem, for images and texts as for any" modality.

<div class="box example" markdown="1">
<p class="box-title">Example: two JEPAs that never meet</p>
Each modality trains its own whitened JEPA ($$k = 2$$, identity predictor) on its own positive pairs only: projected gradient descent from a random start, 300 steps, as in [part 6, §4](/blog/2026/prh-jepa-6-spectral-view/). Both reach the Prop. 1 minimum $$2\sum_{i\le2}(1 - \mu_i) = 3.2555$$, and both are whitened.

Reading each encoder through its rendering gives two embeddings of the five states, $$h_1 = f_1^\star\circ g_1$$ and $$h_2 = f_2^\star\circ g_2$$:

| state | $$h_1$$ (from images) | $$h_2$$ (from captions) |
|---|---|---|
| 0 | (−0.202, −1.733) | (−0.782, −1.559) |
| 1 | (0.468, −0.782) | (−0.821, −0.397) |
| 2 | (1.460, 0.966) | (−0.690, 1.609) |
| 3 | (−0.819, 0.707) | (1.073, 0.141) |
| 4 | (−1.444, 0.643) | (1.560, −0.255) |

They differ by up to 3.0 in a coordinate. But with

$$
Q = \begin{pmatrix}-0.8359 & 0.5489\\ 0.5489 & 0.8359\end{pmatrix}, \qquad QQ^\top = I,\ \det Q = -1,
$$

$$h_1(z) = Q\,h_2(z)$$ for all five states, to $$1.6\times10^{-15}$$. Here $$Q$$ is a reflection, which $$O(k)$$ includes. Because both are whitened, $$Q$$ can be read off directly as the cross-Gram matrix $$Q = \E_p\,h_1h_2^\top$$: if $$h_1 = Qh_2$$ then $$\E_p h_1 h_2^\top = Q\,\E_p h_2h_2^\top = Q$$.

</div>

<figure>
<svg viewBox="0 0 620 330" role="img" aria-label="Two scatter plots of the five world states in two dimensions. Left: the embedding learned from images (blue) and the embedding learned from captions (pink) are at different positions. Right: after applying one orthogonal matrix Q to the caption embedding, every pink point lands exactly on the blue point of the same state." style="width:100%;height:auto;color:var(--text);font:12px system-ui,sans-serif">
  <g stroke="currentColor" opacity="0.3"><path d="M40 160 H280 M160 40 V280"/></g>
  <text x="160" y="22" fill="currentColor" text-anchor="middle" font-weight="600">as learned, separately</text>
  <g stroke="currentColor" opacity="0.3"><path d="M350 160 H590 M470 40 V280"/></g>
  <text x="470" y="22" fill="currentColor" text-anchor="middle" font-weight="600">captions after one rotation Q</text>
  <circle cx="147.9" cy="264.0" r="9" style="fill:var(--demo-tp, #1f6fd1)" opacity="0.85"><title>state 0, from images: (-0.202, -1.733)</title></circle>
  <text x="147.9" y="268.0" fill="#fff" text-anchor="middle" font-size="11" font-weight="600">0</text>
  <circle cx="188.1" cy="206.9" r="9" style="fill:var(--demo-tp, #1f6fd1)" opacity="0.85"><title>state 1, from images: (0.468, -0.782)</title></circle>
  <text x="188.1" y="210.9" fill="#fff" text-anchor="middle" font-size="11" font-weight="600">1</text>
  <circle cx="247.6" cy="102.0" r="9" style="fill:var(--demo-tp, #1f6fd1)" opacity="0.85"><title>state 2, from images: (1.460, 0.966)</title></circle>
  <text x="247.6" y="106.0" fill="#fff" text-anchor="middle" font-size="11" font-weight="600">2</text>
  <circle cx="110.8" cy="117.6" r="9" style="fill:var(--demo-tp, #1f6fd1)" opacity="0.85"><title>state 3, from images: (-0.819, 0.707)</title></circle>
  <text x="110.8" y="121.6" fill="#fff" text-anchor="middle" font-size="11" font-weight="600">3</text>
  <circle cx="73.4" cy="121.4" r="9" style="fill:var(--demo-tp, #1f6fd1)" opacity="0.85"><title>state 4, from images: (-1.444, 0.643)</title></circle>
  <text x="73.4" y="125.4" fill="#fff" text-anchor="middle" font-size="11" font-weight="600">4</text>
  <circle cx="113.1" cy="253.6" r="13" fill="none" stroke-width="2.5" style="stroke:var(--demo-fn, #e82f81)"><title>state 0, from captions: (-0.782, -1.559)</title></circle>
  <text x="130.1" y="257.6" style="fill:var(--demo-fn, #e82f81)" font-size="11" font-weight="600">0</text>
  <circle cx="110.7" cy="183.8" r="13" fill="none" stroke-width="2.5" style="stroke:var(--demo-fn, #e82f81)"><title>state 1, from captions: (-0.821, -0.397)</title></circle>
  <text x="127.7" y="187.8" style="fill:var(--demo-fn, #e82f81)" font-size="11" font-weight="600">1</text>
  <circle cx="118.6" cy="63.5" r="13" fill="none" stroke-width="2.5" style="stroke:var(--demo-fn, #e82f81)"><title>state 2, from captions: (-0.690, 1.609)</title></circle>
  <text x="135.6" y="67.5" style="fill:var(--demo-fn, #e82f81)" font-size="11" font-weight="600">2</text>
  <circle cx="224.4" cy="151.6" r="13" fill="none" stroke-width="2.5" style="stroke:var(--demo-fn, #e82f81)"><title>state 3, from captions: (1.073, 0.141)</title></circle>
  <text x="241.4" y="155.6" style="fill:var(--demo-fn, #e82f81)" font-size="11" font-weight="600">3</text>
  <circle cx="253.6" cy="175.3" r="13" fill="none" stroke-width="2.5" style="stroke:var(--demo-fn, #e82f81)"><title>state 4, from captions: (1.560, -0.255)</title></circle>
  <text x="270.6" y="179.3" style="fill:var(--demo-fn, #e82f81)" font-size="11" font-weight="600">4</text>
  <circle cx="457.9" cy="264.0" r="9" style="fill:var(--demo-tp, #1f6fd1)" opacity="0.85"><title>state 0, from images: (-0.202, -1.733)</title></circle>
  <text x="457.9" y="268.0" fill="#fff" text-anchor="middle" font-size="11" font-weight="600">0</text>
  <circle cx="498.1" cy="206.9" r="9" style="fill:var(--demo-tp, #1f6fd1)" opacity="0.85"><title>state 1, from images: (0.468, -0.782)</title></circle>
  <text x="498.1" y="210.9" fill="#fff" text-anchor="middle" font-size="11" font-weight="600">1</text>
  <circle cx="557.6" cy="102.0" r="9" style="fill:var(--demo-tp, #1f6fd1)" opacity="0.85"><title>state 2, from images: (1.460, 0.966)</title></circle>
  <text x="557.6" y="106.0" fill="#fff" text-anchor="middle" font-size="11" font-weight="600">2</text>
  <circle cx="420.8" cy="117.6" r="9" style="fill:var(--demo-tp, #1f6fd1)" opacity="0.85"><title>state 3, from images: (-0.819, 0.707)</title></circle>
  <text x="420.8" y="121.6" fill="#fff" text-anchor="middle" font-size="11" font-weight="600">3</text>
  <circle cx="383.4" cy="121.4" r="9" style="fill:var(--demo-tp, #1f6fd1)" opacity="0.85"><title>state 4, from images: (-1.444, 0.643)</title></circle>
  <text x="383.4" y="125.4" fill="#fff" text-anchor="middle" font-size="11" font-weight="600">4</text>
  <circle cx="457.9" cy="264.0" r="13" fill="none" stroke-width="2.5" style="stroke:var(--demo-fn, #e82f81)"><title>state 0, from captions: (-0.202, -1.733)</title></circle>
  <circle cx="498.1" cy="206.9" r="13" fill="none" stroke-width="2.5" style="stroke:var(--demo-fn, #e82f81)"><title>state 1, from captions: (0.468, -0.782)</title></circle>
  <circle cx="557.6" cy="102.0" r="13" fill="none" stroke-width="2.5" style="stroke:var(--demo-fn, #e82f81)"><title>state 2, from captions: (1.460, 0.966)</title></circle>
  <circle cx="420.8" cy="117.6" r="13" fill="none" stroke-width="2.5" style="stroke:var(--demo-fn, #e82f81)"><title>state 3, from captions: (-0.819, 0.707)</title></circle>
  <circle cx="383.4" cy="121.4" r="13" fill="none" stroke-width="2.5" style="stroke:var(--demo-fn, #e82f81)"><title>state 4, from captions: (-1.444, 0.643)</title></circle>
  <g transform="translate(200 315)"><circle cx="0" cy="-4" r="6" style="fill:var(--demo-tp, #1f6fd1)"/><text x="10" y="0" fill="currentColor">from images (h₁)</text><circle cx="130" cy="-4" r="8" fill="none" stroke-width="2.5" style="stroke:var(--demo-fn, #e82f81)"/><text x="142" y="0" fill="currentColor">from captions (h₂)</text></g>
</svg>
<figcaption>The five states embedded by each modality's JEPA, trained separately. Left: as learned, the two embeddings disagree. Right: after the single orthogonal map Q, each caption embedding (ring) lands on the image embedding (dot) of the same state. Hover a point for its coordinates.</figcaption>
</figure>

## 4. Proposition 2: finding the rotation

Theorem 1 says the rotation $$Q = Q_1Q_2^\top$$ exists. Can we find it? This is the other side of the tension. The same blindness that made the modality irrelevant hides the rotation: we show first that each modality's own data cannot find it (part i), then that a few pairs can (part ii).

<div class="box result" markdown="1">
<p class="box-title">Proposition 2: <em>k</em> pairs identify the rotation (Balestriero & LeCun, Sec. 2.1)</p>
(i) Every rotation of a whitened embedding is whitened, so no statistic of the first two moments of **unpaired** samples from two modalities identifies the rotation between them. (ii) If the embeddings of $$n \ge k$$ world states span $$\R^k$$, the rotation $$Q$$ with $$f_1^\star\circ g_1 = Q\,f_2^\star\circ g_2$$ is the unique minimizer over $$R\in O(k)$$ of

$$
\sum_{i\le n}\big\lVert f_1^\star(g_1(z_i)) - R\,f_2^\star(g_2(z_i))\big\rVert^2 ,
$$

the **orthogonal Procrustes** problem ([part 0, §6](/blog/2026/prh-jepa-0-toolkit/)).

</div>

**Proof (App. A.2).** Write $$u = f_2^\star\circ g_2$$, so $$f_1^\star\circ g_1 = Qu$$ and $$\E_p uu^\top = I_k$$.
(i) For any $$R\in O(k)$$: $$\E_p (Ru)(Ru)^\top = R\,\E_p uu^\top R^\top = RR^\top = I_k$$, and the means are 0 for every $$R$$. Every candidate looks the same to first and second moments.
(ii) Stack the paired embeddings as columns, $$X = [u(z_1), \dots, u(z_n)]$$ and $$Y = QX$$. The objective $$\lVert Y - RX\rVert_F^2$$ is at least 0, and 0 at $$R = Q$$. If $$RX = QX$$, then $$(R - Q)X = 0$$, and since $$X$$ has rank $$k$$, $$R = Q$$. ∎

<div class="box example" markdown="1">
<p class="box-title">Example: how many pairs?</p>
On the five-state world, Procrustes on a few paired states (rows: states whose image and caption we know belong together):

| paired states | $$\max\lvert R - Q\rvert$$ | error on the pairs | largest error on all 5 states |
|---|---|---|---|
| {0} | 1.78 | $$3\times10^{-16}$$ | 2.997 |
| {0, 3} | $$4\times10^{-16}$$ | $$1\times10^{-15}$$ | 0.000 |
| {1, 4} | $$9\times10^{-16}$$ | $$3\times10^{-16}$$ | 0.000 |
| all 5 | $$6\times10^{-16}$$ | $$4\times10^{-16}$$ | 0.000 |

With $$k = 2$$, two pairs recover $$Q$$ exactly. One pair is not enough: one vector does not span $$\R^2$$, and the reflection across that vector's line fits the pair perfectly while missing the other states by up to 3.0. The paper's numerical checks find the same: "Procrustes on $$k$$ generic pairs recovers $$Q$$, and $$k - 1$$ pairs admit another exact fit" (App. A.6). In the paper's words, "pairs enter only through one $$k \times k$$ orthogonal matrix, which $$k$$ pairs in general position determine; when the positives differ, more pairs average out the residual misalignment of Theorem 2."

</div>

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
Two maps of the same city, drawn by people who never met, are identical up to how each was turned on the table. Looking at each map alone, you cannot tell how to turn one onto the other, since both look like equally good maps. Pin two landmarks that you know are the same place, and the turn is fixed.

</div>

**Beyond second moments.** Part (i) is about means and covariances. The paper adds that on a *finite* world the distribution of $$u(z)$$ "is finitely supported and cannot be rotation invariant for $$k \ge 2$$, which is why unpaired data can refine a map in practice, and why the shared geometry of a finite world can reveal it". With good views, it uses this for pair-free alignment (Sec. 5.2). The opposite extreme is a rotation-invariant embedding distribution, "as SIGReg's target $$\mathcal N(0, I_k)$$ in the limit of a continuum of world states": then "no statistic of unpaired samples identifies $$Q$$" (App. A.2). So the more perfectly an encoder meets SIGReg's target, the less its unpaired data can say about the rotation.

## 5. What the theorem does not cover

The limits below are the paper's own, stated next to the results. Each one is a place where the real loss can see more than "which states are paired", or where the answer is not one rotation orbit, so the argument of §2–3 no longer goes through as stated. Part 11 collects them with the experiments.

- **An idealized setting.** One finite world, injective renderings, shared positives, population optima (no finite-sample error), minimizers unique up to rotation (Sec. 1, after Thm. 1).
- **Identity predictor.** World-model JEPAs with a learned, action-conditioned predictor are outside the analysis (Sec. 2.1). So are I-JEPA and V-JEPA as trained.
- **Uniqueness under SIGReg is assumed.** Prop. 1 proves uniqueness for whitening; for SIGReg's full-distribution constraint, the paper leaves it "as an assumption" (after Prop. 1).
- **Different dimensions.** DINOv2 has 768 dimensions and the paper's text JEPA 384. Mapping between them needs "a linear map with orthonormal rows, a case the theory does not cover"; for $$d_a \ge d_b$$ it has $$d_ad_b - d_b(d_b+1)/2$$ free parameters, "0.22M for DINOv2 ViT-B", all fitted on pairs (after Prop. 2).
- **Positives that differ.** Theorem 1 needs $$\pi_1 = \pi_2$$. Real image pairs and caption pairs do not relate exactly the same states. Theorem 2 (part 9) bounds the misalignment in terms of how much the two kernels differ and the spectral gap.

## What to carry forward

- **Shared positives make the representation belong to the world.** Lemma 1 removes the modality; Prop. 1 leaves one rotation orbit; so $$f_m^\star\circ g_m = Q_mh^\star$$ for every modality.
- **The rotation needs pairs, but few.** Unpaired first and second moments cannot identify it; $$k$$ states in general position determine it by Procrustes. This is why the paper's Procrustes R@1 is fitted on pairs, and why it must be scored on held-out pairs ([part 3, §6](/blog/2026/prh-jepa-3-reading-an-alignment-number/)).
- **The hypotheses do the work.** Identity predictor, shared $$\pi$$, a spectral gap. Part 9 asks what happens when the positives are not shared, and which view designs make them shared.

<div class="box notation" markdown="1">
<p class="box-title">Notation in this post</p>

| Symbol | Meaning |
|---|---|
| $$\mathcal Z$$, $$z$$, $$p$$ | finite world, state, its probability |
| $$M$$, $$m$$ | number of modalities, one modality |
| $$g_m$$, $$\mathcal X_m$$ | injective rendering of modality $$m$$, its observations |
| $$\pi_m$$, $$\pi$$ | positive-pair law of modality $$m$$; the shared one |
| $$f$$, $$f_m^\star$$ | encoder, a minimizer for modality $$m$$ |
| $$\ell$$, $$\Omega$$ | prediction term, anti-collapse term (eq. 1) |
| $$L_m$$, $$L_\pi$$ | objective on observations, the same objective on states |
| $$h = f\circ g_m$$, $$h^\star$$ | encoder read on states; the shared embedding of the world |
| $$Q_m$$, $$Q = Q_1Q_2^\top$$ | rotation of modality $$m$$; rotation between two modalities |
| $$\Phi_\pi$$, $$\mu_i$$ | spectral embedding and eigenvalues (part 6) |
| $$X$$, $$Y = QX$$ | paired embeddings stacked as columns (Prop. 2) |

</div>

Next: [Good views, bad views, and next-token prediction](/blog/2026/prh-jepa-9-good-bad-views/) bounds the misalignment when positives differ, and shows which views make an encoder spend its dimensions on a nuisance such as the scanner.
