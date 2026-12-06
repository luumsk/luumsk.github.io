---
title: "PRH and JEPA, part 1: what the Platonic Representation Hypothesis claims, and how alignment is measured"
description: "The Platonic Representation Hypothesis says vision and language models converge to one representation of reality. Here is the claim stated precisely, and the two metrics behind the evidence, mutual nearest neighbours and CKA, derived step by step with a worked example."
tags: [JEPA, Representation learning, Math notes]
math: true
---

{% include series-prh-jepa.html current=1 %}

In 2024, Huh, Cheung, Wang and Isola argued that neural networks trained on images and networks trained on text are slowly learning the *same* picture of the world. They called this the **Platonic Representation Hypothesis** (PRH). Whether it holds depends on what "the same" means, and the paper measures it with specific formulas. This post states the claim precisely, derives the two measures behind the evidence, and uses a nine-point example to show what each measure can and cannot see.

**The story of this post in one paragraph.** The PRH says that models of images and models of text are learning the same picture of the world. But their vectors live in different spaces, so "the same" cannot mean "the same numbers". It can only mean: the two models agree on *which inputs are similar*. That turns the claim into a comparison of two similarity tables, and every way of comparing tables decides for us what "the same" means. Mutual nearest neighbours asks whether each item has the same close neighbours in both models; CKA asks whether the whole layout matches, and is dominated by the largest distances. The tension to keep in mind: **each metric is blind to something**, so a high or low score is only a statement about what that metric can see. This sets up part 2 (why models would converge at all) and part 3 (how to read the size of a score).

<!--more-->

The source is Huh et al., [*The Platonic Representation Hypothesis*](https://arxiv.org/abs/2405.07987) (ICML 2024). Section numbers below refer to that paper. Notation follows [part 0](/blog/2026/prh-jepa-0-toolkit/).

**Code:** every number in this post comes from [`post1_metrics.py`](https://github.com/luumsk/luumsk.github.io/blob/main/assets/code/prh-jepa/post1_metrics.py) (NumPy only, runs in under a second).

**One analogy for the whole post.** One person draws a map of a city; another writes walking directions. Each model is one of these two descriptions, and an alignment metric is a way of checking whether they describe the same city.

## 1. The claim

<div class="box def" markdown="1">
<p class="box-title">The Platonic Representation Hypothesis (Huh et al., Sec. 1)</p>
Neural networks, trained with different objectives on different data and modalities, are converging to a shared statistical model of reality in their representation spaces.

</div>

The name comes from Plato's cave. In the allegory, prisoners see only shadows on a wall, never the objects that cast them. Here, the "objects" are the states of the world, $$z$$, which no model sees directly. A camera turns a state into an image $$x$$, and a person describing it turns it into a caption $$y$$: the images and captions are the shadows. A vision model learns from images, a language model from captions. If both end up organizing their inputs the same way, the natural explanation is that both are recovering the structure of the world behind the shadows.

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
One person draws a map of a city, and another writes walking directions. They use completely different "languages". But if both are accurate, they must agree on which places are close to which. The PRH says that, as models get better, they look more and more like two accurate descriptions of the same city.

</div>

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
<figcaption>How the PRH is measured. The two models' embeddings live in different spaces (ℝⁿ and ℝᵐ), so they cannot be compared directly. But their similarity tables (kernels) over the same N image–caption pairs are both N×N, so those can.</figcaption>
</figure>

Three words in the claim need pinning down:

- **"Representation"** means an encoder: a function $$f : X \to \R^n$$ that turns an input into a vector of numbers.
- **"Converging"** means a *trend*: a similarity score between models that keeps rising as models get larger and better. It does not claim that any two models are already identical.
- **"Shared statistical model of reality"** is made precise in Section 4 of the paper. The common target turns out to be a similarity measure built from how often things in the world appear together. That argument is post 2.

The rest of this post is about the similarity score.

## 2. From a representation to a kernel

We cannot compare an image model's vectors (in $$\R^n$$) with a language model's vectors (in $$\R^m$$) number by number. The sizes may differ, and even when they match, there is no reason the 17th number should mean the same thing in both models. So the PRH compares something else: *which inputs each model considers similar*. It uses three definitions (Sec. 1):

<div class="box def" markdown="1">
<p class="box-title">Definitions (Huh et al., Sec. 1)</p>
- A **representation** is a function $$f : X \to \R^n$$.
- Its **kernel** is $$K(x_i, x_j) = \langle f(x_i), f(x_j)\rangle$$: how similar the representation considers two inputs.
- A **kernel-alignment metric** $$m(K_1, K_2) \in \R$$ measures how similar two kernels are. **Alignment** is the value of such a metric.

</div>

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
Comparing a map with walking directions symbol by symbol is pointless: one uses lines on paper, the other sentences. But both can answer "which places are close to which?". A kernel is that table of closeness, and alignment compares the two tables.

</div>

On a finite dataset the kernel is the Gram matrix of [part 0, §1](/blog/2026/prh-jepa-0-toolkit/): stack the $$N$$ embeddings as rows of $$F$$, and $$K = FF^\top$$ is the table of all pairwise similarities.

**Pairs make the two kernels comparable.** For images and text, the paper uses a dataset of matched pairs $$\{(x_i, y_i)\}_{i=1}^N$$: Wikipedia images and their captions (the WIT dataset). It computes

$$
K_{\text{img}}(i,j) = \langle f_{\text{img}}(x_i), f_{\text{img}}(x_j)\rangle, \qquad K_{\text{text}}(i,j) = \langle f_{\text{text}}(y_i), f_{\text{text}}(y_j)\rangle
$$

(eq. 1–2). Both are $$N\times N$$ tables whose rows and columns refer to the same items $$i, j$$. So they can be compared entry by entry, with any metric for comparing two matrices.

**What a kernel forgets.** By [part 0, §4](/blog/2026/prh-jepa-0-toolkit/), rotating every embedding does not change the kernel: $$K(Qf) = K(f)$$ for every rotation $$Q \in O(n)$$. So any alignment measured through kernels is automatically "up to rotation". If two models' embeddings differ only by a rotation, they are perfectly aligned. This is the first appearance of the rotation that the Platonic Representation Theorem in post 8 is about.

## 3. Mutual nearest neighbours

The PRH's main metric asks a local question: *for each item, do the two models agree on which other items are closest to it?*

<div class="box def" markdown="1">
<p class="box-title">Mutual κ-nearest-neighbour alignment (Huh et al., App. A, eq. 9–11)</p>
Let $$\phi_i = f(x_i)$$ and $$\psi_i = g(y_i)$$ be the two models' embeddings of pair $$i$$. Let $$S(\phi_i)$$ be the set of the $$\kappa$$ items closest to $$\phi_i$$ among all the others $$\{\phi_j : j \ne i\}$$, and likewise $$S(\psi_i)$$. Then

$$
m_{\text{NN}} = \frac1N\sum_{i=1}^N \frac{1}{\kappa}\,\big\lvert S(\phi_i) \cap S(\psi_i)\big\rvert \;\in [0, 1].
$$

In words: for each item, count how many of its $$\kappa$$ nearest neighbours the two models have in common, divide by $$\kappa$$, and average over all items. 1 means the models agree on every neighbourhood; 0 means they never share a neighbour.

</div>

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
For each landmark, ask both the map and the directions for its 10 nearest landmarks, and count how many they name in common. The score only checks *which* places are near, never *how* near, and never how the districts are laid out across the city.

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
<figcaption>The neighbourhoods of item i with κ = 3. Items 1 and 2 (teal) are neighbours in both spaces. Item 3 (pink) is a neighbour only in image space, and item 4 only in text space. Item i contributes 2/3 to the average.</figcaption>
</figure>

**Distance here means angle.** Before looking for neighbours, the paper rescales every feature vector to length 1 (App. C). For unit vectors,

$$
\lVert a - b\rVert^2 = \lVert a\rVert^2 + \lVert b\rVert^2 - 2\langle a, b\rangle = 2 - 2\cos\theta ,
$$

so the nearest neighbour is simply the one with the highest cosine similarity: the smallest angle.

**The protocol behind the headline results (App. C):**

- $$\kappa = 10$$ neighbours, over $$N = 1024$$ image–caption pairs from WIT.
- Vision models: the class token of each layer. Language models: each layer, averaged over tokens into a single vector.
- Feature values above the 95th percentile are clipped, because transformers have a few extreme "outlier" dimensions.
- Alignment is computed for every pair of layers, and **the highest value is reported**.

Post 3 comes back to what these choices mean for the size of the score.

**What $$m_{\text{NN}}$$ ignores.** The score depends only on *which* items are closest to each item, not on how far away they are. So it does not change under:

- rotations, which preserve all distances ([part 0, §4](/blog/2026/prh-jepa-0-toolkit/));
- rescaling, of all points together, and (after normalizing to length 1) of each point separately;
- even nonlinear distortions, as long as each item keeps the same ranking of the others.

A stretch along one axis, however, can change which points are closest. A stretch is an invertible linear map (it belongs to $$GL(n)$$), so $$m_{\text{NN}}$$ is *not* unchanged by all of $$GL(n)$$.

## 4. CKA

The paper first tried the standard metric, **centered kernel alignment** (CKA, Kornblith et al. 2019). With CKA it found only a weak trend, even between models of the same modality (App. A). Here is the definition, in the paper's form:

<div class="box def" markdown="1">
<p class="box-title">CKA (Huh et al., App. A, eq. 12–14)</p>
Center each kernel by subtracting its row means, $$\bar K_{ij} = K_{ij} - \frac1N\sum_l K_{il}$$ (likewise $$\bar L$$). Then

$$
\mathrm{HSIC}(K, L) = \frac{1}{(N-1)^2}\tr(\bar K\bar L), \qquad
\mathrm{CKA}(K, L) = \frac{\mathrm{HSIC}(K,L)}{\sqrt{\mathrm{HSIC}(K,K)\,\mathrm{HSIC}(L,L)}} .
$$

</div>

HSIC (the Hilbert–Schmidt Independence Criterion) measures how much two kernels vary together, like a covariance between two tables. CKA divides it by the "variance" of each kernel, the way a correlation divides a covariance by two standard deviations.

**CKA is the cosine of the angle between two matrices.** Subtracting row means is the same as multiplying by the centering matrix: $$\bar K = KH$$ ([part 0, §2](/blog/2026/prh-jepa-0-toolkit/)). Using $$H^2 = H$$ and the cyclic property of the trace,

$$
\tr(\bar K\bar L) = \tr(KHLH) = \langle HKH,\; HLH\rangle_F .
$$

The factors $$1/(N-1)^2$$ cancel in the ratio, so

$$
\mathrm{CKA}(K, L) = \frac{\langle HKH, HLH\rangle_F}{\lVert HKH\rVert_F\,\lVert HLH\rVert_F} .
$$

Read each centered kernel as one long vector of $$N^2$$ numbers. Then CKA is the cosine of the angle between those two vectors. For Gram matrices this inner product is never negative, so CKA lies between 0 and 1.

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
CKA looks at the whole similarity table at once: one global picture. Comparing two maps by all their pairwise distances, the long distances between far-apart suburbs dominate, and the street layout inside one neighbourhood barely counts. That is why CKA is sensitive to the global layout and almost blind to local detail.

</div>

**With a linear kernel, CKA becomes a squared correlation.** Let $$F$$ and $$G$$ be centered embedding matrices, so $$K = FF^\top$$ and $$L = GG^\top$$. Then

$$
\tr(KL) = \tr(FF^\top GG^\top) = \tr(G^\top F\,F^\top G) = \lVert F^\top G\rVert_F^2 ,
\qquad
\mathrm{CKA} = \frac{\lVert F^\top G\rVert_F^2}{\lVert F^\top F\rVert_F\,\lVert G^\top G\rVert_F} .
$$

In one dimension, $$F = a$$ and $$G = b$$ are centered vectors, and this is $$\langle a,b\rangle^2/(\lVert a\rVert^2\lVert b\rVert^2)$$: the squared Pearson correlation $$r^2$$.

**What CKA ignores.** Rotations, because they don't change $$K$$. Uniform rescaling, because it cancels in the ratio. Like $$m_{\text{NN}}$$, CKA is not unchanged by all of $$GL(n)$$.

**CKA counts every pair of items.** All $$N^2$$ entries contribute, so the largest distances and the directions with the most variance dominate the score. In the paper's words, CKA cares about how similar "an orange and Bill Gates" are, which "may not be critical" (App. A).

**In between: CKNNA.** The paper also defines a hybrid (eq. 16–18). It keeps only the pairs $$(i, j)$$ that are mutual neighbours, using a weight $$\alpha(i,j)$$ that is 1 if $$j$$ is among the $$\kappa$$ nearest neighbours of $$i$$ in both spaces and 0 otherwise. With $$\kappa = N$$, every pair is kept, and this is CKA again. Smaller $$\kappa$$ makes it more local, and the paper finds the alignment trend gets stronger as $$\kappa$$ shrinks (Fig. 10).

## 5. Worked example: what each metric sees

Take nine points in $$\R^2$$, in three clusters of three, centered at $$x = 0$$, $$3$$ and $$12$$. Call this representation $$A$$. Apply four different transformations to get a second representation $$B$$, and compare it with $$A$$ using $$\kappa = 1$$. (To keep it readable, the example skips the length-1 normalization: with 2D points it would push everything onto a circle.)

<div class="box example" markdown="1">
<p class="box-title">Example: four transformations of the same nine points</p>

| $$B$$ is $$A$$ after ... | $$m_{\text{NN}}$$ | linear CKA | Reading |
|---|---|---|---|
| a 40° rotation | 1.000 | 1.000 | both ignore rotations |
| moving the middle cluster next to the far one | 1.000 | 0.716 | $$m_{\text{NN}}$$ cannot see the global layout |
| shuffling which vector belongs to which point inside the middle cluster | 0.778 | 0.998 | CKA barely sees local structure |
| stretching the vertical axis ×10 (an invertible linear map) | 0.667 | 0.940 | neither ignores $$GL(2)$$ |

</div>

The shuffle row can be checked by hand. In $$A$$, the middle-cluster points 3, 4 and 5 have nearest neighbours 4, 3 and 3. After the shuffle they have 5, 5 and 3. Only one of the three matches, so the middle cluster contributes 1/3 instead of 1, and $$m_{\text{NN}} = (6 + 1)/9 = 0.778$$. CKA barely moves: the shuffled distances, about 0.5, are tiny next to the distances of up to 12 between clusters, and CKA is dominated by those.

The two metrics in code follow their formulas line by line:

```python
def mnn(A, B):
    """Mutual nearest-neighbour alignment with kappa = 1."""
    return (nn(A) == nn(B)).mean()       # nn(X): each point's nearest neighbour


def cka(A, B):
    """Linear CKA = cosine between the two centered kernels."""
    H = np.eye(len(A)) - 1 / len(A)      # centering matrix
    K = H @ A @ A.T @ H
    L = H @ B @ B.T @ H
    return (K * L).sum() / np.sqrt((K * K).sum() * (L * L).sum())
```

The [full script](https://github.com/luumsk/luumsk.github.io/blob/main/assets/code/prh-jepa/post1_metrics.py) builds the nine points and the four transformations.

The two metrics answer different questions, and the table shows each one's blind spot. $$m_{\text{NN}}$$ asks: does each item have the same neighbours? It cannot see the global layout (row 2). CKA asks: does the overall layout match? It is dominated by the largest distances and barely sees local structure (row 3). The PRH chose the local question.

## 6. The evidence, briefly

Using mutual nearest neighbours, the paper reports three trends:

- **Vision models converge as they get more capable.** Among 78 vision models compared on Places-365, the ones that solve more tasks of the VTAB benchmark are more aligned with each other (Fig. 2).
- **Language and vision models align, more so as they improve.** On WIT, the alignment between language models and vision models grows roughly linearly with language-modelling performance, measured as 1 − bits-per-byte (Fig. 3). CLIP, which was trained with captions, aligns most, and less after it is fine-tuned on ImageNet.
- **Alignment tracks downstream skill.** Language models that align better with the vision model DINOv2 also score higher on the HellaSwag and GSM8K benchmarks (Fig. 4).

The paper is open about how big the effect is: the alignment in Fig. 3 "only reaches a score of 0.16", where the maximum is 1. It leaves open whether 0.16 means strong alignment plus noise, or weak alignment with major differences still unexplained (Sec. 6).

## What to carry forward

- **Alignment is a statement about kernels.** It is automatically "up to rotation": it cannot see which axes a model uses.
- **The metric decides what "same" means.** Mutual neighbours: the same local neighbourhoods. CKA: the same overall layout. Neither is unchanged by general invertible linear maps, which will matter when post 9 shows that next-token prediction is only pinned down up to $$GL(k)$$.
- **A score needs a reference point.** What would 0.16 be for two unrelated models, with $$N = 1024$$ and $$\kappa = 10$$? Post 3 works it out.

<div class="box notation" markdown="1">
<p class="box-title">Notation in this post</p>

| Symbol | Meaning |
|---|---|
| $$f, g$$ (or $$f_{\text{img}}, f_{\text{text}}$$) | the two encoders being compared |
| $$(x_i, y_i)$$, $$N$$ | paired inputs (image, caption), number of pairs |
| $$\phi_i = f(x_i)$$, $$\psi_i = g(y_i)$$ | embeddings of pair $$i$$ |
| $$K, L$$ | kernel (Gram) matrices, $$N\times N$$ |
| $$S(\phi_i)$$, $$\kappa$$ | the set of the $$\kappa$$ nearest neighbours of $$\phi_i$$ |
| $$m_{\text{NN}}$$ | mutual nearest-neighbour alignment |
| $$H$$, $$\bar K = KH$$ | centering matrix, centered kernel |
| HSIC, CKA | how much two kernels vary together; its normalized version |
| $$\alpha(i,j)$$ | 1 if $$i, j$$ are mutual neighbours, else 0 (CKNNA) |

</div>

Next: [why would representations converge at all?](/blog/2026/prh-jepa-2-why-converge/) The paper's answer is that contrastive learners recover a pointwise-mutual-information kernel, derived in full in post 2.
