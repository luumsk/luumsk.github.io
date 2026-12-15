---
title: "PRH and JEPA, part 11: scope, what the theorem covers"
description: "The Platonic Representation Theorem holds in an idealized setting. This post collects every limit the paper states, shows four of them on small examples, and says for each what would have to be proved or measured to remove it."
tags: [JEPA, Representation learning, Math notes]
math: true
---

{% include series-prh-jepa.html current=11 %}

Parts [8](/blog/2026/prh-jepa-8-platonic-theorem/) to [10](/blog/2026/prh-jepa-10-experiments/) presented the theorem, its extensions and the experiments. A theorem is only as useful as its assumptions are clear, so this post puts all the limits in one place, using only the limits the paper states itself.

**The story of this post in one paragraph.** The Platonic Representation Theorem is exact, but only in a small, clean world: finitely many states, infinite data, one observation per state, shared positive pairs, an identity predictor and a unique optimum. Real setups break at least one of these, and the paper says so itself. This post turns that list into a map of open problems. The question that sorts them is **does breaking this assumption only blur the answer, or change it?** A limit that blurs the answer leaves the theorem's prediction intact up to an error that more data or a cleaner protocol shrinks. A limit that changes the answer makes the encoders learn something else, and no amount of data fixes it. For each limit we say what the theory assumes, what goes wrong without it, and what would have to be proved or measured to remove it.

- **Blurs:** finite data. Two modalities' estimated embeddings differ by an error that shrinks like $$1/\sqrt n$$. Scores through a map between different dimensions are inflated on the pairs it was fitted on, but not on new pairs.
- **Changes:** lossy renderings and a learned predictor. A caption shared by two scenes merges them for good, and a linear predictor learns different eigenvectors from the identity.
- **Unknown:** uniqueness under SIGReg, and the link from spectral solutions to trained networks. The paper assumes these instead of proving them.

We show four of these limits on small worlds whose answers can be checked by hand. The sorting matters for the rest of the series: part 12's world models break the predictor assumption, the one that changes the answer, and part 13 picks the MRI setup that breaks as few as possible.

<!--more-->

The source is Balestriero & LeCun, [*Proving and Improving the PRH with JEPAs*](https://arxiv.org/abs/2610.39302), mainly Sections 2.1–2.4, 4.4 and 7 ("Known limitations"). Notation follows [part 8](/blog/2026/prh-jepa-8-platonic-theorem/).

**Code:** every number in this post comes from [`post11_scope.py`](https://github.com/luumsk/luumsk.github.io/blob/main/assets/code/prh-jepa/post11_scope.py) (NumPy only, runs in about a second).

**One analogy for the whole post.** As in parts 8–10, two mapmakers draw the same city without meeting. Each limit below is a way their working conditions differ from the theorem's perfect ones. A blurring limit makes their maps a little shaky; a changing limit makes them draw a different map.

| in the theorem | in the analogy |
|---|---|
| world state $$z$$ | a street |
| modality | one mapmaker (photographs or descriptions) |
| positive pair | one walk between two neighbouring streets |
| embedding | the map |
| rotation $$Q$$ | turning one map to lay it over the other |

## 1. The paper's own summary

The conclusion states the limits in two sentences. Our theorems, it says, "are population statements over a finite world with injective renderings and matched marginals; real modalities are lossy, and finite-sample training relies on the network's inductive bias." And: "no experiment meets the hypotheses of Theorem 1 exactly."

The first sentence lists four assumptions; the second says the experiments meet none of them exactly. The rest of this post takes these apart one by one and sorts each into *blurs* or *changes*. Sections 2–5 are about the **theory**: what the theorems assume. Section 6 is about the **experiments**: where they depart from the theory.

## 2. Infinite data, a finite world

**What the theory assumes.** The theorems are about **population optima**: the best encoder when the loss is computed over the whole distribution of positive pairs, not over a training set. The world is a **finite** set of states.

**What goes wrong without it.** With finite data, each modality only sees a sample of positive pairs. Its estimate of the kernel $$K_\pi$$ is noisy, and two modalities have different noise. So even with truly shared positives, their spectral embeddings differ a little.

<div class="box example" markdown="1">
<p class="box-title">Example: two modalities, each with n sampled pairs</p>
Take the 5-state world of part 8 ($$k = 2$$). Each modality draws its own $$n$$ positive pairs from the same $$\pi$$, estimates the kernel, and computes its spectral embedding. We report the misalignment of the two embeddings after the best rotation, and Theorem 2's bound applied to the two estimated kernels, averaged over 50 repetitions:

| $$n$$ | misalignment | Thm. 2 bound | misalignment × $$\sqrt n$$ |
|---|---|---|---|
| 100 | 0.313 | 2.53 | 3.13 |
| 1,000 | 0.093 | 0.63 | 2.95 |
| 10,000 | 0.030 | 0.19 | 3.03 |
| 100,000 | 0.009 | 0.059 | 2.84 |

The misalignment shrinks like $$1/\sqrt n$$: the last column stays near 3.

</div>

Theorem 2 already does part of the job. Apply it to the two **estimated** kernels, and it bounds the misalignment of the two estimated spectral embeddings. The table shows that this bound holds, about 6–8 times above the actual error.

**What would remove the limit.** Two things are missing. First, a bound on how far an estimated kernel is from $$K_\pi$$ after $$n$$ samples; standard concentration results would give one, and with Theorem 2 they would give a finite-sample theorem for spectral solutions. Second, and harder: real encoders are networks trained by gradient descent, not spectral solutions computed from a kernel. In the paper's words, finite-sample training "relies on the network's inductive bias" (the solutions a given architecture and optimizer tend to find). No current result covers that.

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
Each mapmaker learns which streets connect by walking. With a few walks their maps differ; with many walks they converge. The theorem describes the map you would get from infinitely many walks.

</div>

So finite data **blurs** the answer: the theorem's prediction is still the right target, reached at a known rate. What is not known is whether a network trained by gradient descent heads for that target at all.

## 3. One-to-one renderings

**What the theory assumes.** Each modality renders a state **injectively**: two different states never give the same observation (part 8, Lemma 1).

**What goes wrong without it.** Real modalities are **lossy**. A caption describes only part of a photograph, so two different scenes can get the same caption. An encoder must give one embedding to one caption, so it cannot separate those two scenes.

<div class="box example" markdown="1">
<p class="box-title">Example: two states, one caption</p>
In the 5-state world of part 8, let states 3 and 4 share one caption. The caption JEPA is trained on its own positives (now among 4 captions) and is read back on the 5 states. It gives states 3 and 4 the same embedding, (1.196, 0.485). The image JEPA keeps them $$0.627$$ apart. After the best rotation, the two modalities differ by $$0.191$$ (root-mean-square over states), against 0 for injective renderings.

</div>

The paper covers this case only indirectly: "Theorem 2 covers that departure only through the kernel mismatch" (Sec. 2.3). Merging states changes the caption side's kernel, and Theorem 2 bounds the effect of that change. The theorem paper also recalls that Huh et al.'s original argument for the PRH has the same gap: "they note that it fails for lossy observations, which remain open" (Sec. 6).

**What would remove the limit.** A version of Theorem 1 for many-to-one renderings. A natural candidate statement: the lossy modality learns the best embedding that is constant on the states it cannot tell apart. One would then need to bound its distance to the full embedding.

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
If the description-mapmaker's clues use one street name for two different streets, they must draw those two streets on one spot. Their map still mostly agrees with the photo-mapmaker's, but never on those two streets.

</div>

So a lossy rendering **changes** the answer: the error of 0.191 is a population value, and more data does not shrink it. Theorem 2 bounds it, but the shared embedding of Theorem 1 no longer exists.

## 4. The identity predictor

**What the theory assumes.** "The predictor is the identity": the loss compares the two embeddings directly (Sec. 2.1). JEPAs "used as world models predict one embedding from the other through a learned predictor, often conditioned on an action, which our analysis does not cover." That includes I-JEPA and V-JEPA ([part 4](/blog/2026/prh-jepa-4-jepa-first-principles/)) and the world models of part 12.

**What goes wrong without it.** A learned predictor can change *which* eigenvectors the JEPA learns. Here is a short derivation of our own (it is not in the paper). Let the predictor be a linear map $$P$$, and keep whitening. Write $$C$$ for the $$k\times k$$ matrix with entries $$C_{ij} = \langle h_i, T_\pi h_j\rangle_p$$. Expanding the square as in [part 6](/blog/2026/prh-jepa-6-spectral-view/):

$$
\E_\pi\lVert Ph(z) - h(z')\rVert^2 = \tr(PP^\top) + k - 2\tr(PC).
$$

The best $$P$$ is $$P = C$$ (set the derivative in $$P$$ to zero; $$C$$ is symmetric). Then the loss becomes $$k - \lVert C\rVert_F^2$$. Minimizing it means making $$\lVert C\rVert_F^2$$ large, and $$\lVert C\rVert_F^2$$ is largest when $$h$$ spans the eigenvectors with the largest **squared** eigenvalues $$\mu_i^2$$, $$i \ge 1$$. So a linear predictor selects eigenvalues by size, whatever their sign. The identity predictor selects the largest $$\mu_i$$.

<div class="box example" markdown="1">
<p class="box-title">Example: the two-triangle world of part 6, k = 2</p>
The eigenvalues are $$\mu_0 = 1$$ (the constant $$\phi_0$$, which centring removes) and $$\mu_1, \dots, \mu_5 = 0.795, -0.167, -0.5, -0.5, -0.629$$.

| predictor | eigenvectors learned | loss (found / theory) |
|---|---|---|
| identity | $$\phi_1$$ (0.973), $$\phi_2$$ (0.936) | 2.861 / 2.743 |
| linear, optimal $$P$$ | $$\phi_1$$ (0.988), $$\phi_5$$ (0.974) | 0.996 / 0.972 |

"Learned" is the best of 20,000 random whitened $$h$$; in brackets, how much of each eigenvector its span contains (1 = fully). With the linear predictor, the second direction is $$\phi_5$$, whose eigenvalue $$-0.629$$ is large in size but negative. On a graph, a negative eigenvalue means a function that flips sign at almost every step. The identity predictor would never pick it.

</div>

**What would remove the limit.** A characterization of the optima with a learned predictor: linear first (as above), then nonlinear, then conditioned on an action or a position. The question that matters for the PRH is whether two modalities' predictors pick the same eigenvectors, and whether the solutions stay unique up to rotation.

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
Without a predictor, neighbouring streets must get the same mark, so the map records what changes slowly across the city: its districts. With a predictor, neighbouring streets only need marks that can be predicted from each other. "Always the opposite mark" is perfectly predictable too, so the map may record a checkerboard that flips at every corner instead.

</div>

This is the clearest case of a limit that **changes** the answer. Both predictors see the same positives, the same kernel and infinite data, and still learn different subspaces. Part 12's world models all have a learned predictor, so this is the gap between the theorem and them.

## 5. Other limits of the theory

- **Uniqueness under SIGReg is assumed.** Prop. 1 proves uniqueness up to rotation for whitening. For LeJEPA's SIGReg, which asks for a full Gaussian distribution, the paper leaves it "as an assumption" ([part 7](/blog/2026/prh-jepa-7-lejepa-sigreg/)). It also notes that this constraint is one "a finite world cannot meet exactly": finitely many states cannot have a Gaussian distribution. *To remove it:* prove uniqueness, or a stability bound, for objectives that match a distribution and not only its covariance.
- **Theorem 2 is for spectral solutions only.** It compares the exact eigenvectors of two kernels, not two trained networks (Sec. 7). *To remove it:* combine it with a bound on how close training gets to the spectral solution.
- **Next-token prediction is covered only heuristically.** Prop. 4 shows the form of the loss. But Prop. 3 "assumes one encoder and a kernel on one space", and next-token prediction is not a spectral JEPA. So applying Prop. 3 and Theorem 4 to language models is "a prediction to test rather than a corollary" ([part 9](/blog/2026/prh-jepa-9-good-bad-views/)). Language models are also identified only up to an invertible linear map, not a rotation. *To remove it:* a theory for two-encoder objectives with a log-partition term.
- **Different embedding dimensions.** DINOv2 has 768 dimensions and the text JEPA 384. The map between them has orthonormal rows, "a case the theory does not cover" (after Prop. 2). See the example below.

<div class="box example" markdown="1">
<p class="box-title">Example: what a 768 → 384 map can fit by itself</p>
Such a map has 220,992 free parameters. We fit it by Procrustes on **unrelated** random embeddings (no true link at all), then score R@1:

| pairs used to fit | R@1 among the fitted pairs | R@1 on 1,000 new pairs |
|---|---|---|
| 100 | 1.000 | 0.001 |
| 1,000 | 1.000 | 0.002 |
| 4,000 | 1.000 | 0.001 |
| 30,000 | 0.373 | 0.001 |

Even fitted on 30,000 pairs, the size of the paper's largest fit, the map matches 37% of pairs that have nothing in common, 373 times chance. On new pairs it is at chance (0.001). So scores through such a map are only meaningful on held-out pairs, which is what the paper reports ([part 3, §6](/blog/2026/prh-jepa-3-reading-an-alignment-number/)).

</div>

*To remove it:* a version of Theorem 1 where the two encoders have different $$k$$; for example, the smaller one could match the top eigenvectors of the larger one.

Of the limits in this section, different dimensions only **blur** a score, and held-out pairs remove that blur. Next-token prediction **changes** the answer (an invertible linear map is a weaker match than a rotation). For SIGReg and for trained networks the effect is **unknown**: the paper assumes what it does not prove.

## 6. Where the experiments depart from the theory

The paper lists these itself (Secs. 4.4 and 7):

- **No experiment meets Theorem 1 exactly.** The runs use LeJEPA (uniqueness assumed), and "the image side mostly uses crops as positives", i.e. bad views.
- **Where good views come from.** This is "the main caveat". Good views require knowing which texts describe the same scene. On Flickr and COCO, humans grouped the captions by image. On the web-text corpus, two of each image's three texts were written by an image captioner whose vision encoder is CLIP ViT-L/14, so they "carry information distilled from image–text training". Without that captioner, good views on the alt-text and a text-only paraphrase reach .060 on WIT, against .107 with the recaptions. So the comparisons with language models at scale depend on those texts. The comparisons *between views*, on identical texts, do not.
- **Tuning.** "Hyperparameters were tuned only for the good-view JEPA."
- **The scaling law** fails beyond its fitted range for good views, its "exponents are poorly identified", and it is "an empirical summary of one recipe, not a consequence of Theorem 4" ([part 10, §6](/blog/2026/prh-jepa-10-experiments/)).

*To remove them:* good views that need no paired or captioner data (for example, several frames of one video, which the paper tests only at small scale), the same tuning budget for every objective, and a scaling law derived from Theorem 4 instead of fitted.

The captioner caveat matters most for our thread. It does not blur the comparisons between views, which use identical texts. But it can **change** the at-scale comparison with language models, where the alignment of good views roughly halves without the captioner (.107 to .060 on WIT).

## 7. Summary

| limit | stated in | effect | open problem |
|---|---|---|---|
| population optima | Sec. 7 | blurs | finite-sample bound; trained networks instead of spectral solutions |
| injective renderings | Secs. 2.3, 7 | changes | Theorem 1 for many-to-one renderings |
| identity predictor | Sec. 2.1 | changes | optima with learned, action-conditioned predictors |
| uniqueness under SIGReg | after Prop. 1 | unknown | uniqueness or stability for distribution matching |
| spectral solutions only (Thm. 2) | Sec. 7 | unknown | link to trained encoders |
| next-token prediction | Sec. 2.4 | changes | theory for two encoders with a log-partition term |
| different dimensions | after Prop. 2 | blurs | Theorem 1 with different $$k$$ |
| good views need grouping or a captioner | Sec. 7 | changes (vs LMs) | good views from unpaired data (e.g. video frames) |
| scaling law | Sec. 4.4 | unknown | a law derived from Theorem 4 |

"Effect" is our own sorting, from the examples above and the paper's numbers; the paper lists the limits but does not sort them.

## What to carry forward

- **Some limits blur the answer, others change it.** Finite data and a map between dimensions only blur it: the error shrinks like $$1/\sqrt n$$, or vanishes on held-out pairs. Lossy renderings and a learned predictor change it: even with infinite data, the encoders learn something else. A learned linear predictor picks eigenvectors by $$\lvert\mu_i\rvert$$, not by $$\mu_i$$.
- **World models sit on the wrong side of that line.** Their predictor is learned and conditioned on actions, which is the limit that changes the answer. Part 12 looks at one, V-JEPA 2-AC, and at why the theory does not reach it yet.
- **For my MRI work:** the setting closest to the theory is a SIGReg JEPA with an identity predictor, good views from real paired acquisitions, and alignment scored only on held-out pairs. Part 13 builds on this.

<div class="box notation" markdown="1">
<p class="box-title">Notation in this post</p>

| Symbol | Meaning |
|---|---|
| $$n$$ | number of sampled positive pairs |
| $$K_\pi$$, $$T_\pi$$, $$\mu_i$$, $$\phi_i$$ | kernel, Markov operator, eigenvalues and eigenfunctions (part 6) |
| $$P$$, $$C$$ | linear predictor; matrix of $$\langle h_i, T_\pi h_j\rangle_p$$ |
| $$k$$ | embedding dimension |
| $$Q$$ | rotation laid between two embeddings |
| R@1 | fraction of items whose best match after mapping is their true partner |

</div>

Next: [JEPA as a world model](/blog/2026/prh-jepa-12-world-model/) looks at V-JEPA 2-AC: a JEPA whose predictor takes actions, used to plan robot movements, and why the theory does not reach it yet.
