---
title: "PRH and JEPA, part 1: what the Platonic Representation Hypothesis claims, and how alignment is measured"
description: "The Platonic Representation Hypothesis says vision and language models converge to one representation of reality. Here is the claim stated precisely, and the two metrics behind the evidence, mutual nearest neighbours and CKA, derived step by step with a worked example."
tags: [JEPA, Representation learning, Math notes]
math: true
---

{% include series-prh-jepa.html current=1 %}

In 2024, Huh, Cheung, Wang and Isola argued that neural networks trained on images and networks trained on text are slowly learning the *same* representation of the world. They called it the **Platonic Representation Hypothesis** (PRH). Every piece of evidence for it, and every later theorem about it, depends on how "the same" is measured. This post states the claim precisely and derives the two metrics behind it. A nine-point example then shows what each metric can and cannot see.

<!--more-->

The source is Huh et al., [*The Platonic Representation Hypothesis*](https://arxiv.org/abs/2405.07987) (ICML 2024). Section numbers below refer to that paper. Notation follows [part 0](/blog/2026/prh-jepa-0-toolkit/).

## 1. The claim

<div class="box def" markdown="1">
<p class="box-title">The Platonic Representation Hypothesis (Huh et al., Sec. 1)</p>
Neural networks, trained with different objectives on different data and modalities, are converging to a shared statistical model of reality in their representation spaces.
</div>

The picture behind it is Plato's cave. There is a world with states $$z$$, which no model sees directly. A camera turns a state into an image $$x$$, and a person describing it turns it into a caption $$y$$. A vision model learns from the images, and a language model from the captions. If both models end up organizing their inputs in the same way, it is because both are recovering the structure of the world behind the images and the captions.

<figure>
<svg viewBox="0 0 660 230" role="img" aria-label="A world state z at the left produces an image x and a caption y. An image encoder maps x to a vector in R^n and a text encoder maps y to a vector in R^m. Each encoder gives an N by N kernel matrix over the same N paired samples, and an alignment metric compares the two kernels." style="width:100%;height:auto;color:var(--text);font:13px system-ui,sans-serif">
  <defs><marker id="p1-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="10" y="90" width="80" height="48" rx="8" style="fill:var(--surface-2)"/>
    <rect x="140" y="30" width="96" height="44" rx="8"/><rect x="140" y="154" width="96" height="44" rx="8"/>
    <rect x="286" y="30" width="110" height="44" rx="8" style="fill:var(--primary-tonal)"/><rect x="286" y="154" width="110" height="44" rx="8" style="fill:var(--primary-tonal)"/>
    <rect x="446" y="22" width="60" height="60" style="fill:var(--surface)"/><rect x="446" y="146" width="60" height="60" style="fill:var(--surface)"/>
    <rect x="560" y="90" width="90" height="48" rx="8"/>
    <path d="M90 104 L136 58" marker-end="url(#p1-arrow)"/><path d="M90 124 L136 170" marker-end="url(#p1-arrow)"/>
    <path d="M236 52 H282" marker-end="url(#p1-arrow)"/><path d="M236 176 H282" marker-end="url(#p1-arrow)"/>
    <path d="M396 52 H442" marker-end="url(#p1-arrow)"/><path d="M396 176 H442" marker-end="url(#p1-arrow)"/>
    <path d="M506 52 L556 100" marker-end="url(#p1-arrow)"/><path d="M506 176 L556 128" marker-end="url(#p1-arrow)"/>
  </g>
  <g stroke="currentColor" stroke-width="0.6" opacity="0.5"><path d="M466 22 V82 M486 22 V82 M446 42 H506 M446 62 H506 M466 146 V206 M486 146 V206 M446 166 H506 M446 186 H506"/></g>
  <g fill="currentColor" text-anchor="middle">
    <text x="50" y="119">world z</text>
    <text x="188" y="57">image x</text><text x="188" y="181">caption y</text>
    <text x="341" y="50">f_img</text><text x="341" y="66" font-size="11">x → ℝⁿ</text>
    <text x="341" y="174">f_text</text><text x="341" y="190" font-size="11">y → ℝᵐ</text>
    <text x="476" y="100" font-size="12">K_img (N×N)</text><text x="476" y="224" font-size="12">K_text (N×N)</text>
    <text x="605" y="111">metric</text><text x="605" y="127">m(K, L)</text>
  </g>
</svg>
<figcaption>The measurement behind the PRH. Embeddings from the two models live in different spaces (ℝⁿ and ℝᵐ), so they cannot be compared directly. Their kernels over the same N image–caption pairs are both N×N matrices, so those can.</figcaption>
</figure>

Three words in the claim need pinning down:

- **"Representation"** is an encoder, a function $$f : X \to \R^n$$.
- **"Converging"** is a *trend*: a similarity score between models that rises as models get larger and more capable. It does not say that any two models are already equal.
- **"Shared statistical model of reality"** is made precise in Section 4 of the paper, which argues that the common target is a kernel built from co-occurrence statistics of the world. That argument is post 2.

The rest of this post is about the similarity score.

## 2. From a representation to a kernel

The embeddings of an image model (in $$\R^n$$) and of a language model (in $$\R^m$$) cannot be compared coordinate by coordinate. The dimensions differ, and even when they match, there is no reason coordinate 17 should mean the same thing in both. The PRH therefore compares *how each model arranges the data*, using three definitions from Sec. 1:

<div class="box def" markdown="1">
<p class="box-title">Definitions (Huh et al., Sec. 1)</p>
- A **representation** is a function $$f : X \to \R^n$$.
- Its **kernel** is $$K(x_i, x_j) = \langle f(x_i), f(x_j)\rangle$$, which measures how similar the representation considers two inputs.
- A **kernel-alignment metric** $$m(K_1, K_2) \in \R$$ measures how similar two kernels are. **Alignment** is the value of such a metric.
</div>

On a finite dataset the kernel is the Gram matrix of [part 0, §1](/blog/2026/prh-jepa-0-toolkit/): stack the $$N$$ embeddings as rows of $$F$$, and $$K = FF^\top$$.

**Across modalities, pairs make the kernels comparable.** For images and text, the paper uses a paired dataset $$\{(x_i, y_i)\}_{i=1}^N$$: Wikipedia images and their captions (WIT). It compares

$$
K_{\text{img}}(i,j) = \langle f_{\text{img}}(x_i), f_{\text{img}}(x_j)\rangle, \qquad K_{\text{text}}(i,j) = \langle f_{\text{text}}(y_i), f_{\text{text}}(y_j)\rangle
$$

(eq. 1–2). Both are $$N\times N$$ matrices indexed by the same items $$i, j$$, so any metric on pairs of matrices can compare them.

**What a kernel forgets.** By [part 0, §4](/blog/2026/prh-jepa-0-toolkit/), rotating every embedding leaves the kernel unchanged: $$K(Qf) = K(f)$$ for every $$Q \in O(n)$$. Any alignment measured through kernels is therefore *automatically "up to rotation"*. Two models whose embeddings differ by a rotation are perfectly aligned. This is the first appearance of the rotation that the Platonic Representation Theorem in post 8 is about.

## 3. Mutual nearest neighbours

The PRH's main metric asks a local question: *do the two models agree on which items are close to each item?*

<div class="box def" markdown="1">
<p class="box-title">Mutual κ-nearest-neighbour alignment (Huh et al., App. A, eq. 9–11)</p>
Let $$\phi_i = f(x_i)$$ and $$\psi_i = g(y_i)$$ be the two models' embeddings of pair $$i$$, and let $$S(\phi_i)$$ be the set of indices of the $$\kappa$$ nearest neighbours of $$\phi_i$$ among $$\{\phi_j : j \ne i\}$$ (likewise $$S(\psi_i)$$). Then

$$
m_{\text{NN}} = \frac1N\sum_{i=1}^N \frac{1}{\kappa}\,\big\lvert S(\phi_i) \cap S(\psi_i)\big\rvert \;\in [0, 1].
$$

For each item, count how many of its $$\kappa$$ neighbours the two models share, divide by $$\kappa$$, and average over items.
</div>

<figure>
<svg viewBox="0 0 660 230" role="img" aria-label="Two panels of points, image space and text space. In both, item i is highlighted together with its three nearest neighbours. Items 1 and 2 are neighbours of i in both spaces. Item 3 is a neighbour only in image space, and item 4 only in text space. The overlap is 2 out of 3." style="width:100%;height:auto;color:var(--text);font:13px system-ui,sans-serif">
  <g fill="none" stroke="currentColor" stroke-width="1" opacity="0.35"><rect x="10" y="10" width="300" height="190" rx="8"/><rect x="350" y="10" width="300" height="190" rx="8"/></g>
  <g fill="none" stroke="currentColor" stroke-dasharray="4 4" opacity="0.6"><circle cx="160" cy="105" r="52"/><circle cx="500" cy="105" r="52"/></g>
  <g stroke="currentColor" stroke-width="1.2">
    <circle cx="160" cy="105" r="9" style="fill:var(--text)"/>
    <circle cx="195" cy="92" r="9" style="fill:var(--primary)"/><circle cx="140" cy="140" r="9" style="fill:var(--primary)"/><circle cx="185" cy="140" r="9" style="fill:var(--pink-num)"/>
    <circle cx="60" cy="50" r="9" style="fill:var(--surface-2)"/><circle cx="260" cy="45" r="9" style="fill:var(--surface-2)"/><circle cx="270" cy="170" r="9" style="fill:var(--surface-2)"/><circle cx="50" cy="165" r="9" style="fill:var(--surface-2)"/>
    <circle cx="500" cy="105" r="9" style="fill:var(--text)"/>
    <circle cx="535" cy="120" r="9" style="fill:var(--primary)"/><circle cx="470" cy="78" r="9" style="fill:var(--primary)"/><circle cx="525" cy="70" r="9" style="fill:var(--pink-num)"/>
    <circle cx="615" cy="40" r="9" style="fill:var(--surface-2)"/><circle cx="400" cy="50" r="9" style="fill:var(--surface-2)"/><circle cx="610" cy="175" r="9" style="fill:var(--surface-2)"/><circle cx="395" cy="170" r="9" style="fill:var(--surface-2)"/>
  </g>
  <g fill="currentColor" text-anchor="middle" font-size="12">
    <text x="160" y="125" font-weight="500">i</text>
    <text x="210" y="80">1</text><text x="125" y="160">2</text><text x="200" y="160">3</text>
    <text x="60" y="35">4</text><text x="260" y="30">5</text><text x="285" y="190">6</text><text x="35" y="185">7</text>
    <text x="500" y="125" font-weight="500">i</text>
    <text x="550" y="140">1</text><text x="455" y="66">2</text><text x="540" y="58">4</text>
    <text x="615" y="25">5</text><text x="400" y="35">3</text><text x="625" y="195">6</text><text x="380" y="190">7</text>
    <text x="160" y="222">image space: S = {1, 2, 3}</text><text x="500" y="222">text space: S = {1, 2, 4}</text>
  </g>
</svg>
<figcaption>Neighbourhoods of item i with κ = 3. Items 1 and 2 (teal) are neighbours in both spaces. Item 3 (pink) is a neighbour only in image space, and item 4 only in text space. Item i contributes 2/3 to the average.</figcaption>
</figure>

**Distances are cosines.** Before searching for neighbours, the paper normalizes every feature to unit length (App. C). For unit vectors,

$$
\lVert a - b\rVert^2 = \lVert a\rVert^2 + \lVert b\rVert^2 - 2\langle a, b\rangle = 2 - 2\cos\theta ,
$$

so the nearest neighbour is the one with the highest cosine similarity.

**The protocol used for the headline results (App. C).**

- $$\kappa = 10$$ neighbours over $$N = 1024$$ image–caption pairs from WIT.
- Vision models: the class token of each layer. Language models: each layer, average-pooled to a single vector.
- Feature entries above the 95th percentile are clipped, because transformers have outlier dimensions.
- Alignment is computed for every pair of layers, and **the maximum is reported**.

Post 3 comes back to what these choices mean for the size of the number.

**What $$m_{\text{NN}}$$ ignores.** The score depends only on which items are closest to each item. Any change that keeps every item's ranking of the others leaves it unchanged:

- rotations, since they preserve distances ([part 0, §4](/blog/2026/prh-jepa-0-toolkit/));
- scaling, globally and, after unit normalization, per point;
- even nonlinear distortions, as long as they keep the rankings.

A stretch along one axis, which is an invertible linear map in $$GL(n)$$, can reorder neighbours, so $$m_{\text{NN}}$$ is not invariant to $$GL(n)$$.

## 4. CKA

The paper first tried the standard metric, **centered kernel alignment** (CKA, Kornblith et al. 2019). It found only a weak trend, even between models of the same modality (App. A). The definition, in the paper's form:

<div class="box def" markdown="1">
<p class="box-title">CKA (Huh et al., App. A, eq. 12–14)</p>
Center each kernel matrix, $$\bar K_{ij} = K_{ij} - \frac1N\sum_l K_{il}$$ (likewise $$\bar L$$). Then

$$
\mathrm{HSIC}(K, L) = \frac{1}{(N-1)^2}\tr(\bar K\bar L), \qquad
\mathrm{CKA}(K, L) = \frac{\mathrm{HSIC}(K,L)}{\sqrt{\mathrm{HSIC}(K,K)\,\mathrm{HSIC}(L,L)}} .
$$
</div>

HSIC (the Hilbert–Schmidt Independence Criterion) measures how strongly the two kernels co-vary. CKA normalizes it.

**CKA is a cosine between matrices.** Subtracting row means is right-multiplication by the centering matrix: $$\bar K = KH$$ ([part 0, §2](/blog/2026/prh-jepa-0-toolkit/)). Using $$H^2 = H$$ and the cyclic property of the trace,

$$
\tr(\bar K\bar L) = \tr(KHLH) = \langle HKH,\; HLH\rangle_F .
$$

The factors $$1/(N-1)^2$$ cancel in the ratio, so

$$
\mathrm{CKA}(K, L) = \frac{\langle HKH, HLH\rangle_F}{\lVert HKH\rVert_F\,\lVert HLH\rVert_F} .
$$

That is the cosine of the angle between the two centered kernel matrices, each read as a vector of $$N^2$$ numbers. For Gram matrices the inner product is non-negative, so CKA lies in $$[0, 1]$$.

**With a linear kernel it becomes a correlation.** Let $$F$$ and $$G$$ be centered embedding matrices, so $$K = FF^\top$$ and $$L = GG^\top$$. Then

$$
\tr(KL) = \tr(FF^\top GG^\top) = \tr(G^\top F\,F^\top G) = \lVert F^\top G\rVert_F^2 ,
\qquad
\mathrm{CKA} = \frac{\lVert F^\top G\rVert_F^2}{\lVert F^\top F\rVert_F\,\lVert G^\top G\rVert_F} .
$$

In one dimension, $$F = a$$ and $$G = b$$ are centered vectors, and this is $$\langle a,b\rangle^2/(\lVert a\rVert^2\lVert b\rVert^2)$$: the squared Pearson correlation $$r^2$$.

**What CKA ignores.** Rotations, because $$K$$ does not change. Isotropic scaling, because it cancels in the ratio. CKA is not invariant to $$GL(n)$$.

**CKA counts every pair of items.** Each of the $$N^2$$ entries contributes, so the largest distances and the highest-variance directions dominate the score. In the paper's words, CKA would ask how similar "an orange and Bill Gates" are, which "may not be critical" (App. A).

**Between CKA and nearest neighbours: CKNNA.** The paper also restricts the HSIC sum to pairs that are mutual neighbours, with $$\alpha(i,j) = 1$$ if $$j$$ is among the $$\kappa$$ nearest neighbours of $$i$$ in both spaces and 0 otherwise (eq. 16–18). With $$\kappa = N$$ this is CKA again. Smaller $$\kappa$$ makes it local, and the paper finds the alignment trend gets stronger as $$\kappa$$ decreases (Fig. 10).

## 5. Worked example: what each metric sees

Nine points in $$\R^2$$, in three clusters of three, centered at $$x = 0$$, $$3$$ and $$12$$. Call this representation $$A$$. Each of four transformations produces a second representation $$B$$, which we compare with $$A$$ using $$\kappa = 1$$. (For readability, the example skips the unit normalization: on 2D points it would map everything onto a circle.)

<div class="box example" markdown="1">
<p class="box-title">Example: four transformations of the same nine points</p>

| $$B$$ is $$A$$ after ... | $$m_{\text{NN}}$$ | linear CKA | Reading |
|---|---|---|---|
| a 40° rotation | 1.000 | 1.000 | both ignore rotations |
| moving the middle cluster next to the far one | 1.000 | 0.716 | $$m_{\text{NN}}$$ is blind to the global layout |
| shuffling which vector belongs to which point inside the middle cluster | 0.778 | 0.998 | CKA is almost blind to local structure |
| stretching the vertical axis ×10 (invertible linear) | 0.667 | 0.940 | neither ignores $$GL(2)$$ |
</div>

Check the shuffle row by hand. In $$A$$, the middle-cluster points 3, 4 and 5 have nearest neighbours 4, 3 and 3. After the shuffle they have 5, 5 and 3. One of the three agrees, so the middle cluster contributes 1/3 instead of 1, and $$m_{\text{NN}} = (6 + 1)/9 = 0.778$$. CKA hardly moves, because the shuffled distances, about 0.5, are tiny next to the distances of up to 12 between clusters.

```python
import numpy as np
c = np.array([[0, 0], [0.5, 0.1], [0.1, 0.7]])
A = np.vstack([c, c + [3, 0], c + [12, 0]])

def nn(X):                                    # index of each point's nearest neighbour
    D = ((X[:, None] - X[None]) ** 2).sum(-1); np.fill_diagonal(D, np.inf)
    return D.argmin(1)

def mnn(A, B):  return (nn(A) == nn(B)).mean()  # kappa = 1

def cka(A, B):                                # linear CKA = cosine of centered kernels
    H = np.eye(len(A)) - 1 / len(A)
    K, L = H @ A @ A.T @ H, H @ B @ B.T @ H
    return (K * L).sum() / np.sqrt((K * K).sum() * (L * L).sum())

t = np.deg2rad(40); R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
for B in [A @ R.T,
          np.vstack([c, c + [9, 0], c + [12, 0]]),
          A[[0, 1, 2, 4, 5, 3, 6, 7, 8]],
          A @ np.diag([1, 10])]:
    print(f"mNN={mnn(A, B):.3f}  CKA={cka(A, B):.3f}")
```

The two metrics answer different questions. $$m_{\text{NN}}$$ asks whether each item has the same neighbours. CKA asks whether the overall layout matches, and the large distances dominate that answer. The PRH chose the local question.

## 6. The evidence, in one paragraph

With this metric the paper reports three trends:

- **Vision models converge with competence.** Among 78 vision models compared on Places-365, the models that solve more VTAB tasks are more aligned with each other (Fig. 2).
- **Language and vision models align, and more so as they improve.** Alignment between language models and vision models on WIT grows roughly linearly with language-modelling performance, measured as 1 − bits-per-byte (Fig. 3). CLIP, trained with captions, aligns most, and less after fine-tuning on ImageNet.
- **Alignment tracks downstream skill.** Language models that align better with DINOv2 also score higher on HellaSwag and GSM8K (Fig. 4).

The paper is open about the scale of the result: the alignment in Fig. 3 "only reaches a score of 0.16", out of a maximum of 1. It leaves open whether 0.16 is strong alignment plus noise, or weak alignment with major differences left to explain (Sec. 6).

## What to carry forward

- **Alignment is a statement about kernels.** It is automatically "up to rotation", and it cannot see which coordinate system a model uses.
- **The metric decides what "same" means.** Mutual neighbours: the same local structure. CKA: the same global layout. Neither is invariant to general invertible linear maps, which will matter when post 9 shows that next-token prediction is only pinned down up to $$GL(k)$$.
- **A score needs a reference point.** What would 0.16 be for two unrelated models, for $$N = 1024$$ and $$\kappa = 10$$? Post 3 derives it.

<div class="box notation" markdown="1">
<p class="box-title">Notation in this post</p>

| Symbol | Meaning |
|---|---|
| $$f, g$$ (or $$f_{\text{img}}, f_{\text{text}}$$) | the two encoders being compared |
| $$(x_i, y_i)$$, $$N$$ | paired inputs (image, caption), number of pairs |
| $$\phi_i = f(x_i)$$, $$\psi_i = g(y_i)$$ | embeddings of pair $$i$$ |
| $$K, L$$ | kernel (Gram) matrices, $$N\times N$$ |
| $$S(\phi_i)$$, $$\kappa$$ | index set of the $$\kappa$$ nearest neighbours of $$\phi_i$$ |
| $$m_{\text{NN}}$$ | mutual nearest-neighbour alignment |
| $$H$$, $$\bar K = KH$$ | centering matrix, centered kernel |
| HSIC, CKA | kernel cross-covariance; its normalized version |
| $$\alpha(i,j)$$ | 1 if $$i, j$$ are mutual neighbours, else 0 (CKNNA) |
</div>

Next: [why would representations converge at all?](/blog/2026/prh-jepa-2-why-converge/) The paper's answer is that contrastive learners recover a pointwise-mutual-information kernel, derived in full in post 2.
