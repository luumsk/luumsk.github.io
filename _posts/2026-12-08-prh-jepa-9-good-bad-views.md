---
title: "PRH and JEPA, part 9: good views, bad views, and next-token prediction"
description: "What happens to the Platonic Representation Theorem when two modalities do not share their positive pairs? Misalignment is bounded by kernel mismatch over the spectral gap, positives made by corrupting one observation waste directions on its nuisance, and next-token prediction is such a bad-view JEPA."
tags: [JEPA, Representation learning, Math notes]
math: true
---

{% include series-prh-jepa.html current=9 %}

[Part 8](/blog/2026/prh-jepa-8-platonic-theorem/) proved that JEPAs with **shared** positive pairs agree up to one rotation. Its last section listed the hypotheses that did the work. This post drops the most fragile one: that every modality pairs up the same states.

**The story of this post in one paragraph.** A JEPA learns whatever its two views reliably share. That is why it works, and it is also how it fails. If two observations of one scene are the positives, the only thing they share is the scene, so the encoder learns the scene, and two modalities can align. If the positives are two corrupted copies of **one** observation, they also share that observation's **nuisance**: its wording, its camera angle. The encoder may then spend some of its $$k$$ directions on the nuisance, and no rotation can match those directions with another modality, which never sees that nuisance. The damage comes in three steps. Slightly different positives give slightly different embeddings, with the leading directions protected by a spectral gap. Bad views waste whole directions, at a fixed price each. And next-token prediction, the usual text side of the PRH, turns out to be a JEPA with bad views, whose embedding is in addition fixed only up to a stretch, not a rotation. The central tension is the one in the first sentence: **sharing is the signal, but the views decide what is shared**.

- **Theorem 2.** If the two modalities' positives differ, their embeddings differ too, at most by how different their kernels are divided by the spectral gap.
- **Theorem 3 and Prop. 3.** Each direction an encoder spends on its own nuisance costs a fixed amount of alignment. Bad views spend such directions exactly when the nuisance survives the corruption better than the world's $$k$$-th direction does; good views spend none.
- **Theorem 4 and Prop. 4.** With bad views the data, not the designer, decide which states end up paired. Next-token prediction is such a bad-view JEPA, identified only up to an invertible linear map.

We check each result on a small world where it holds exactly. This post matters for the rest of the series: part 10 reads the paper's experiments as tests of these predictions, and part 13 asks what a good view of a brain MRI would be, since masked patches of one scan are bad views.

<!--more-->

The source is Balestriero & LeCun, [*Proving and Improving the PRH with JEPAs*](https://arxiv.org/abs/2610.39302), Sections 2.2–2.4 and Appendix A.3–A.5. Notation follows [part 6](/blog/2026/prh-jepa-6-spectral-view/) and [part 8](/blog/2026/prh-jepa-8-platonic-theorem/).

**Code:** every number in this post comes from [`post9_views.py`](https://github.com/luumsk/luumsk.github.io/blob/main/assets/code/prh-jepa/post9_views.py) (NumPy only, runs in about a second).

**One analogy for the whole post.** As in part 8, two people map the same city without meeting, one from street photos and one from street descriptions. Each has ink for only $$k$$ directions. This post asks what goes wrong when their notes on which streets go together differ, or when their clues carry something that is not about the city at all.

| piece | role in the analogy | job |
|---|---|---|
| world kernel $$\pi_m$$ | each mapmaker's notes on which streets go together | sets the map (§1) |
| nuisance $$\nu$$ | where the photographer stood, which words the writer chose | real, but not about the city (§2) |
| good views | two photos of one street, taken on different days | share only the street |
| bad views | two smudged copies of one photo | share the street **and** where the photographer stood (§3) |
| spectral gap $$\delta$$ | how clearly the big districts stand apart from the alleys | protects the main directions (§1) |
| $$G\in GL(k)$$ | stretching a map and rewriting its legend to match | invisible to a softmax (§5) |

## 1. If the positives differ, how far apart are the maps? (Theorem 2)

Two modalities observe the same world, with the same marginal $$p$$. But their positive pairs follow different laws, $$\pi_1 \ne \pi_2$$. For example, captions may pair up scenes a little differently than photographs do. Each JEPA learns the spectral embedding of its own kernel ([part 6](/blog/2026/prh-jepa-6-spectral-view/)). How far apart can the two embeddings be?

<div class="box result" markdown="1">
<p class="box-title">Theorem 2: kernel mismatch bounds misalignment (Balestriero & LeCun, Sec. 2.2, eq. 3)</p>
Let $$\pi_1, \pi_2$$ have the same marginal $$p$$, let $$\Phi_1, \Phi_2$$ be their spectral embeddings, and let $$\delta = \mu_k - \mu_{k+1} > 0$$ be the eigengap of $$K_{\pi_2}$$. Then

$$
\min_{Q\in O(k)}\Big(\E_p\big\lVert\Phi_1(z) - Q\Phi_2(z)\big\rVert^2\Big)^{1/2}
\le \frac{2^{3/2}}{\delta}\,\min\Big(\sqrt k\,\lVert K_{\pi_1} - K_{\pi_2}\rVert_2,\ \lVert K_{\pi_1} - K_{\pi_2}\rVert_F\Big).
$$

</div>

How to read it:

- **Left side:** the typical distance between the two embeddings of a state, after rotating one onto the other as well as possible.
- **Numerator:** how different the two kernels are. $$\lVert\cdot\rVert_2$$ is the spectral norm (the largest singular value) and $$\lVert\cdot\rVert_F$$ the Frobenius norm (the square root of the sum of squared entries).
- **Denominator:** the eigengap $$\delta$$, how clearly the top $$k$$ eigenvalues stand apart from the rest.

So only two things matter: how different the two graphs of positives are, and how well separated the top of the spectrum is.

The proof is about the eigenvectors, not about any encoder: by part 6, each JEPA's answer **is** its kernel's top eigenvectors, so we only need to know how far eigenvectors move when the matrix moves. That is a classical result:

<div class="box result" markdown="1">
<p class="box-title">A Davis–Kahan theorem (Yu, Wang & Samworth's variant, used in App. A.3)</p>
Let $$\Sigma, \hat\Sigma$$ be symmetric matrices with orthonormal top-$$k$$ eigenvectors $$V, \hat V$$, and let $$\delta$$ be the gap between the $$k$$-th and $$(k+1)$$-th eigenvalues of $$\Sigma$$. Then for some orthogonal $$\hat O$$,
$$\lVert\hat V\hat O - V\rVert_F \le 2^{3/2}\min\big(\sqrt k\lVert\hat\Sigma - \Sigma\rVert_2, \lVert\hat\Sigma - \Sigma\rVert_F\big)/\delta$$.

</div>

**Proof of Theorem 2 (App. A.3).**

1. Multiplying a function by $$D^{1/2}$$ turns the space $$L^2(p)$$ into ordinary $$\R^{\lvert\mathcal Z\rvert}$$, and turns the operator $$T_{\pi_m}$$ into the matrix $$K_m = K_{\pi_m}$$ (part 6, §2). Distances are preserved.
2. Both $$K_m$$ have the same top eigenvector, $$D^{1/2}\mathbf 1$$ with eigenvalue 1, because the two marginals are the same. So we can ignore it and work on the space $$H$$ orthogonal to it.
3. On $$H$$, let $$V_m$$ hold the top-$$k$$ eigenvectors of $$K_m$$. Row $$z$$ of $$V_m$$ is $$\sqrt{p(z)}\,\Phi_m(z)^\top$$. Hence $$\E_p\lVert\Phi_1 - Q\Phi_2\rVert^2 = \lVert V_1 - V_2Q^\top\rVert_F^2$$.
4. Davis–Kahan with $$\Sigma = K_2$$ and $$\hat\Sigma = K_1$$ gives the bound. ∎

**Where alignment lives.** The paper notes that the same argument can be applied to any block of eigenvectors that has gaps on both sides. This suggests that the leading directions, which are separated by large gaps, are protected, while directions at the end of the spectrum "need not align at all".

<div class="box example" markdown="1">
<p class="box-title">Example: mixing in unrelated positives</p>
Take a random world of 8 states with kernel $$\pi_1$$ (eigenvalues $$\mu = 1, 0.281, 0.221, 0.105, \dots$$). The second modality's positives are $$\pi_2 = (1-\varepsilon)\pi_1 + \varepsilon R$$: a fraction $$\varepsilon$$ of its pairs come from an unrelated kernel $$R$$ with the same marginal. We use $$k = 2$$, as in the paper's Fig. 2.

| $$\varepsilon$$ | $$\lVert K_1 - K_2\rVert_2$$ | gap $$\delta$$ | error | bound | error / bound |
|---|---|---|---|---|---|
| 0.001 | 0.0004 | 0.116 | 0.0006 | 0.0125 | 0.049 |
| 0.01 | 0.0036 | 0.114 | 0.0062 | 0.126 | 0.049 |
| 0.1 | 0.036 | 0.102 | 0.066 | 1.41 | 0.047 |
| 0.3 | 0.108 | 0.060 | 0.240 | 7.21 | 0.033 |
| 1 | 0.361 | 0.079 | 1.455 | 18.3 | 0.079 |

The error grows with the mismatch and always stays below the bound, here at less than 8% of it. On the paper's 300 random worlds, the error reaches at most 18% of the bound.

</div>

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
Two maps drawn from slightly different notes about which streets connect will agree on the big districts, which are clearly separated, and may disagree on small alleys. The bigger the gap between "big" and "small", the less a small disagreement in the notes matters.

</div>

## 2. What can a direction be wasted on? Nuisance (Theorem 3)

In part 8, each state had exactly one observation. To talk about views, the paper adds a **nuisance** $$\nu$$ to each observation: something about the observation that is not about the world. Examples: which words a caption happens to use, or from which angle a photo was taken. The nuisance is drawn independently of the state. An observation is now $$x = g_m(z, \nu)$$, so one state has many observations.

<div class="box def" markdown="1">
<p class="box-title">Good and bad views (Balestriero & LeCun, Sec. 2.3)</p>
- **Good views:** the positive pair is two observations of related states, $$(g_m(z, \nu), g_m(z', \nu'))$$ with $$(z, z')\sim\pi$$, and **independent** nuisances $$\nu, \nu'$$. Example: two photographs, or two descriptions, of one scene.
- **Bad views:** the positive pair is two corruptions of **one** observation. Example: two crops of one photo, or two maskings of one sentence. The two views **share** the observation's nuisance.
- **Scene-explained fraction.** For a centered, whitened encoder $$f$$, let $$C_f = \mathrm{Cov}\,\E[f(x)\mid z]$$: the covariance of the part of the embedding that the state explains. Then $$\rho(f) = \tr\,C_f^{1/2}/k$$, a number between 0 and 1.

</div>

$$\rho(f) = 1$$ means the embedding depends only on the state. $$\rho(f) < 1$$ means part of it depends on the nuisance. The paper stresses that the nuisance is a nuisance *for alignment only*: a robot that acts through a camera does need to know the camera's angle. But no caption tells you that angle, so no rotation can match it across modalities.

<div class="box result" markdown="1">
<p class="box-title">Theorem 3: nuisance costs alignment (Sec. 2.3, eq. 4)</p>
Let $$f_1, f_2$$ be centered, whitened encoders of two modalities into $$\R^k$$. Over paired observations $$(x_1, x_2)$$ of one world state, with independent nuisances,

$$
\min_{Q\in O(k)}\E\big\lVert Qf_1(x_1) - f_2(x_2)\big\rVert^2 \ge 2k\Big(1 - \min_m\rho(f_m)\Big),
$$

and $$\rho(f) = 1$$ if and only if $$f(x)$$ is a function of the world state alone.

</div>

**Proof (App. A.4), step by step.** The goal is to show that the best rotation can only use the part of each embedding that the state explains; whatever depends on the nuisance contributes nothing to the match.

1. *A trace.* Both encoders are whitened, so, as in [part 5, §5](/blog/2026/prh-jepa-5-collapse/), $$\E\lVert Qf_1 - f_2\rVert^2 = 2k - 2\tr(Q\Sigma)$$ with $$\Sigma = \E[f_1(x_1)f_2(x_2)^\top]$$. The best rotation makes $$\tr(Q\Sigma)$$ as large as possible. By **von Neumann's trace inequality**, that maximum is the **nuclear norm** $$\lVert\Sigma\rVert_*$$, the sum of the singular values of $$\Sigma$$ (Procrustes attains it). So the minimum error is $$2k - 2\lVert\Sigma\rVert_*$$.
2. *Only the state connects the two.* Once $$z$$ is fixed, $$x_1$$ and $$x_2$$ are independent, because their nuisances are. So $$\Sigma = \E[u(z)w(z)^\top]$$ with $$u = \E[f_1\mid z]$$ and $$w = \E[f_2\mid z]$$. Their covariances are $$C_1 = C_{f_1}$$ and $$C_2 = C_{f_2}$$.
3. *Total covariance.* The law of total covariance splits $$\mathrm{Cov}\,f_2 = I_k$$ into $$C_2$$ plus the average within-state covariance. So $$C_2 \preceq I_k$$, and likewise $$C_1 \preceq I_k$$.
4. *Hölder's inequality.* Write $$\Sigma = C_1^{1/2}RC_2^{1/2}$$ with $$\lVert R\rVert_{op} \le 1$$ (by Cauchy–Schwarz). (The paper builds $$R$$ with pseudoinverses, since $$C_1, C_2$$ may be singular.) Hölder's inequality for Schatten norms gives $$\lVert\Sigma\rVert_* \le \lVert C_1^{1/2}\rVert_*\,\lVert R\rVert_{op}\,\lVert C_2^{1/2}\rVert_{op}$$. The middle factor is at most 1, and so is the last one, by step 3. So $$\lVert\Sigma\rVert_* \le \tr\,C_1^{1/2} = k\rho(f_1)$$. Swapping the roles gives $$k\rho(f_2)$$. ∎

This bound needs no spectral gap. In words: every direction an encoder spends on its own nuisance is lost for alignment, whatever the other modality learns.

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
Each mapmaker has ink for $$k$$ directions. A photo-mapmaker who spends one direction recording where each photographer stood has drawn something real, but the description-mapmaker never learns where anyone stood. No turning of the maps can line that direction up. Every such direction is ink spent on something the other map cannot match.

</div>

<div class="box example" markdown="1">
<p class="box-title">Example: one direction spent on the nuisance</p>
Take $$k = 2$$ and a state with two standard Gaussian coordinates $$z = (z_0, z_1)$$. Encoder 1 outputs $$(z_0, \nu_1)$$: one direction for the state, one for its nuisance. So $$C_{f_1} = \operatorname{diag}(1, 0)$$ and $$\rho(f_1) = 0.5$$. Encoder 2 outputs $$z$$ itself, so $$\rho(f_2) = 1$$. The bound is $$2k(1 - 0.5) = 2$$. The best rotation, on 200,000 samples, gives $$1.996$$: the bound is tight.

</div>

## 3. Which views waste directions? (Proposition 3)

Theorem 3 prices a wasted direction. Proposition 3 says which choice of views wastes one; this is the "views decide what is shared" side of the tension.

<div class="box result" markdown="1">
<p class="box-title">Proposition 3: good views ignore nuisance, bad views capture it (Sec. 2.3; formal version in App. A.4)</p>
Use the objective of Prop. 1 (squared loss and whitening).

(i) If $$\mu_k > \max(\mu_{k+1}, 0)$$, a **good-view** JEPA learns a function of the state alone ($$\rho = 1$$). Good-view JEPAs of any number of modalities with the same $$\pi$$ then agree up to one rotation each, on every observation.

(ii) Let a **bad-view** JEPA corrupt state and nuisance independently. Write $$1 = \alpha_0 \ge \alpha_1 \ge \dots$$ for how much two corruptions of one observation still agree along each direction of the state, and $$1 = \beta_0 \ge \beta_1 \ge \dots$$ for the same along the nuisance. If there is a gap after the $$k$$-th eigenvalue, the JEPA spends $$r$$ of its $$k$$ directions on the nuisance, its alignment error with any whitened encoder of another modality is at least $$2r$$, and

$$
r \ge 1 \iff \beta_1 > \alpha_k .
$$

</div>

(Formally, the $$\alpha_i$$ and $$\beta_j$$ are the eigenvalues of $$A^*A$$ and $$B^*B$$, where $$A$$ and $$B$$ are the corruptions of the state and of the nuisance.)

**Why (i).** With good views, the two nuisances are independent of everything. So the JEPA's operator averages out any function of $$\nu$$: such functions get eigenvalue 0. The functions with non-zero eigenvalues are $$\phi_i(z)$$, which depend on the state alone, and Prop. 1 picks the top $$k$$ of them.

**Why (ii).**

1. Two corruptions of one observation have a joint law that is a **product**: a state part times a nuisance part.
2. A product of two operators has eigenvalues $$\alpha_i\beta_j$$ and eigenfunctions $$\psi_i(z)\chi_j(\nu)$$.
3. The eigenfunctions with $$j \ge 1$$ depend on the nuisance and average to zero once the state is fixed. Each one that enters the top $$k$$ lowers $$\tr\,C_f^{1/2}$$ by one. So $$\rho = 1 - r/k$$, and Theorem 3 gives the error $$2k(1-\rho) = 2r$$.
4. The largest nuisance eigenvalue is $$\alpha_0\beta_1 = \beta_1$$. It enters the top $$k$$ exactly when it beats the $$k$$-th state eigenvalue, $$\alpha_k\beta_0 = \alpha_k$$.

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
Give the photo-mapmaker two smudged copies of the same photo as a matching pair. The copies always share the camera angle, so the easiest thing to match them on is often the angle, not the street. Two photos of the same street taken on different days share only the street. A JEPA learns whatever its two views reliably share, so the choice of views decides what ends up on the map.

</div>

<div class="box example" markdown="1">
<p class="box-title">Example: 3 states × 2 nuisances, a nuisance that survives corruption more and more</p>
The state corruption $$A$$ is a symmetric stochastic matrix on 3 states, giving $$\alpha = (1, 0.562, 0.302)$$. The nuisance is binary, and the corruption flips it with probability $$e$$, so $$\beta_1 = (1-2e)^2$$: the smaller $$e$$, the more the nuisance survives. We solve the bad-view JEPA ($$k = 2$$) on the 6 observations and compare it with a good-view JEPA of the same world. The last column is the best-rotation error between the two.

| $$e$$ | $$\beta_1$$ | vs $$\alpha_2 = 0.302$$ | top eigenvalues after 1 | $$r$$ | error |
|---|---|---|---|---|---|
| 0.35 | 0.090 | below | 0.562, 0.302, 0.090 | 0 | 0.000 |
| 0.25 | 0.250 | below | 0.562, 0.302, 0.250 | 0 | 0.000 |
| 0.20 | 0.360 | above | 0.562, 0.360, 0.302 | 1 | 2.000 |
| 0.12 | 0.578 | above | 0.578, 0.562, 0.325 | 1 | 2.000 |
| 0.05 | 0.810 | above | 0.810, 0.562, 0.456 | 1 | 2.000 |

The switch happens exactly when $$\beta_1$$ passes $$\alpha_2$$, and the error is then exactly $$2r$$.

</div>

**Research link (the main one of the series).** Masked patches of one MRI scan are bad views. The scanner's contrast, the bias field and the field of view are the same for every patch of a scan. So two patches keep almost all of that nuisance: $$\beta_1 \approx 1 > \alpha_k$$. Prop. 3 then predicts that a plain 3D I-JEPA-style model spends some of its directions on the scanner. This is the formal version of an observation in my notes: "scanner effects are predictable". Good views for MRI would be two acquisitions of the same anatomy, such as a T1 and a registered FLAIR of one patient (idea C), whose nuisances are independent. Part 13 returns to this.

## 4. Who decides which states are paired: the views or the data? (Theorem 4)

Prop. 3 assumes the corruption acts on state and nuisance separately. Real data are messier. Masking two different captions of one scene can leave the same words, so two *different* observations can still end up as positives. Whether that happens depends on the data. The paper calls $$\pi_{W_m}$$ the **induced world kernel**: the probability that a positive pair of modality $$m$$ joins an observation of $$z$$ to one of $$z'$$.

<div class="box result" markdown="1">
<p class="box-title">Theorem 4: views and data set the world kernel (Sec. 2.3, informal; formal in App. A.4)</p>
Suppose the $$k$$-th eigenvalue of $$K_{\pi_{W_m}}$$ exceeds both the next one and the share of nuisance that the positives keep. (i) each spectral solution $$f_m$$ is within $$\tau_m$$ of a rotation of the spectral embedding of $$\pi_{W_m}$$, where $$\tau_m$$ grows with how much positive pairs mix state and nuisance, and is 0 when they do not mix them; (ii) for two modalities, the best-rotation error is at most $$d + \tau_1 + \tau_2$$ (eq. 5), where $$d$$ is the misalignment of the spectral embeddings of $$\pi_{W_1}$$ and $$\pi_{W_2}$$, which Theorem 2 bounds.

</div>

Good views induce the world's own kernel, with $$\tau_m = 0$$. That gives Theorem 1 again, now with many observations per state. A bad-view JEPA does not choose its world kernel: the data do, through how densely they cover each state. The paper's Fig. 3 sorts positives into four kinds:

| positives | which observations they join | resulting kernel |
|---|---|---|
| good views (two captions of one image) | every description of a scene, never another | the world's own, by design |
| bad views, weak (two maskings of one caption) | mostly a caption with itself; other captions only where corruptions overlap | sparse: needs dense data |
| bad views, strong | corruptions also coincide across scenes | mixes scenes, whatever the data size |
| next-token prediction | a prefix with its continuation; contexts with the same next token | narrow within scenes, plus leaks through frequent tokens |

On a synthetic world (Fig. 4), weak bad views need a "reach" $$\Delta$$ that shrinks with the number of samples per state $$N$$, roughly as $$\log N/N$$. If the reach is so large that it crosses scenes, alignment stops improving (it caps at .95 there). Good views align exactly with one sample per state.

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
With good views, the notes "these two streets go together" are written by the city itself: any two photos of one street are paired. With smudged copies, two different photos get paired only when their smudges happen to look alike. With few photos per street such coincidences are rare and the notes have gaps; with many photos they chain up into a full street. The mapmaker with smudged copies needs far more photos to write the same notes.

</div>

## 5. Is next-token prediction a JEPA? Yes, with bad views (Proposition 4)

Language models are the usual text side of the PRH. Embed a context $$c$$ as $$h(c)\in\R^k$$ and each token $$v$$ by an output vector $$w_v$$. The next-token loss with a softmax splits into two terms (eq. 6):

$$
-\log\frac{e^{\langle h(c), w_y\rangle}}{\sum_v e^{\langle h(c), w_v\rangle}}
= \underbrace{-\big\langle h(c), w_y\big\rangle}_{\text{prediction}}
+ \underbrace{\log\sum_v e^{\langle h(c), w_v\rangle}}_{\text{anti-collapse } A(h(c))} .
$$

<div class="box result" markdown="1">
<p class="box-title">Proposition 4: next-token prediction has the form of a JEPA (Sec. 2.4)</p>
(i) It is a JEPA: the context encoder is $$h$$, the target encoder is $$y\mapsto w_y$$, the prediction is an inner product, and the positives $$(c, y)$$ come from within one sequence.

(ii) The second term $$A$$ does not depend on the target. With a temperature $$t$$, $$tA(h/t) \to \max_v\langle h, w_v\rangle$$ as $$t\to0$$, so the loss tends to the margin $$\max_v\langle h, w_v\rangle - \langle h, w_y\rangle \ge 0$$.

(iii) With enough dimensions, the minimizers satisfy $$\langle h(c), w_v\rangle = \log p(v\mid c) + b(c)$$. This set does not change under $$h\mapsto Gh$$, $$w\mapsto G^{-\top}w$$ for any invertible $$G$$. So $$h$$ is fixed at best up to an invertible linear map, not up to a rotation.

</div>

**(ii) in numbers.** Logits $$(2, 1, 0.5, -1)$$, and the target is the 2nd token:

| temperature $$t$$ | $$tA(\ell/t)$$ | loss |
|---|---|---|
| 1 | 2.495 | 1.495 |
| 0.3 | 2.012 | 1.012 |
| 0.1 | 2.000 | 1.000 |

The log-partition tends to the largest logit, and the loss to the margin $$2 - 1 = 1$$. The term $$A$$ pushes down the logits of the other tokens, which spreads contexts apart: it acts against collapse.

**(iii) in numbers.** Every logit is unchanged, since $$\langle Gh, G^{-\top}w\rangle = h^\top G^\top G^{-\top}w = \langle h, w\rangle$$. But $$Gh$$ is not a rotation of $$h$$. For 300 random 8-dimensional embeddings and a $$G$$ with condition number 30:

| compared with $$h$$ | mutual 10-NN | linear CKA |
|---|---|---|
| a rotation $$Qh$$ | 1.000 | 1.000 |
| $$Gh$$ (same logits) | 0.297 | 0.533 |

Two language models that make identical predictions can still disagree on neighbours and on CKA. This is the gap anticipated in [part 1](/blog/2026/prh-jepa-1-what-prh-claims/): mutual-kNN and CKA ignore rotations, but not general linear maps.

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
Stretch a map along one axis and squeeze it along another, then change the legend to compensate. Every reading taken through the legend stays the same. But which towns look closest to each other has changed. A softmax only reads through the legend, so it cannot tell the two maps apart; a neighbour-based metric can.

</div>

**The paper's reading, and its status.** The positives of next-token prediction are a prefix and its continuation within one document. So its kernel links texts through shared wording, like masked-span JEPAs, and not through shared world states. A prefix and its continuation share their document's nuisance: the author's words and style. By Prop. 3, next-token prediction should therefore spend directions on that nuisance, and align with vision worse than a good-view JEPA. The paper is clear that this is a heuristic: Prop. 3 assumes one encoder and a kernel on one space, so this is "a prediction to test rather than a corollary". Part 10 looks at the test.

## What to carry forward

- **Misalignment = kernel mismatch / gap.** Theorem 2: at most $$2^{3/2}\lVert K_1 - K_2\rVert/\delta$$. Well-separated leading directions align; the tail need not.
- **Each nuisance direction costs 2.** Theorem 3: error $$\ge 2k(1 - \rho)$$ for any whitened pair, no gap needed. Bad views spend $$r$$ directions on nuisance exactly when $$\beta_1 > \alpha_k$$ (Prop. 3); good views spend none.
- **Next-token prediction is a bad-view JEPA, fixed only up to $$GL(k)$$.** Its positives share a document's nuisance, and its embeddings are fixed only up to an invertible linear map. Both predict weaker alignment with vision. Part 10 checks this against the paper's experiments.

<div class="box notation" markdown="1">
<p class="box-title">Notation in this post</p>

| Symbol | Meaning |
|---|---|
| $$\pi_1, \pi_2$$, $$K_1, K_2$$ | two modalities' positive-pair laws and normalized kernels |
| $$\delta$$ | eigengap $$\mu_k - \mu_{k+1}$$ of $$K_2$$ |
| $$\lVert\cdot\rVert_2$$, $$\lVert\cdot\rVert_F$$, $$\lVert\cdot\rVert_*$$ | spectral, Frobenius, nuclear norm |
| $$\nu$$, $$x = g_m(z,\nu)$$ | nuisance, rendering with a nuisance |
| $$C_f$$, $$\rho(f)$$ | covariance of $$\E[f\mid z]$$; scene-explained fraction $$\tr C_f^{1/2}/k$$ |
| $$A$$, $$B$$, $$\alpha_i$$, $$\beta_j$$ | state and nuisance corruptions; how much two corruptions still agree |
| $$r$$ | number of directions spent on the nuisance |
| $$\pi_{W_m}$$, $$\tau_m$$ | induced world kernel; distance of the encoder to its spectral embedding (Thm. 4) |
| $$h(c)$$, $$w_v$$, $$A(h)$$ | context embedding, token output vector, log-partition |
| $$t$$, $$G\in GL(k)$$ | temperature, invertible linear map |

</div>

Next: [The experiments behind the theorem](/blog/2026/prh-jepa-10-experiments/) reads the paper's results with the checklist of part 3: which theorem each experiment tests, and how closely it matches the theorem's assumptions.
