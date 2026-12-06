---
title: "PRH and JEPA, part 5: collapse, and how the LeCun family prevents it"
description: "A JEPA's loss is smallest when every input gets the same embedding. This post derives the two kinds of collapse, why strong augmentation causes the subtler one, how VICReg and Barlow Twins prevent both by pushing toward whitened embeddings, and how RankMe detects collapse without labels."
tags: [JEPA, Representation learning, Math notes]
math: true
---

{% include series-prh-jepa.html current=5 %}

[Part 4](/blog/2026/prh-jepa-4-jepa-first-principles/) ended on a problem: a JEPA's prediction loss is smallest when every input is mapped to the same vector. This post asks how the LeCun group's methods rule that out.

- There are two failures. In **complete collapse** all embeddings are one point. In **dimensional collapse** they vary, but only inside a low-dimensional subspace.
- **VICReg** and **Barlow Twins** prevent both by pushing the covariance of the embeddings toward a diagonal or identity matrix. In the limit they impose **whitening**, and under whitening the prediction loss becomes the quantity that part 6 turns into an eigenvalue problem.
- **RankMe** measures collapse without labels, but it cannot see every kind on its own.

We check every step on small point clouds and a linear encoder trained in NumPy.

**The story of this post in one paragraph.** Training asks two views of the same input to get matching embeddings. Matching is easiest when the embeddings say nothing, or say one thing many times. So the loss alone rewards collapse, either completely (one point) or partly (a few directions). Strong augmentation even causes the partial kind by itself. The LeCun group's fixes, VICReg and Barlow Twins, add rules that force the embeddings to spread out and use every dimension. Pushed to the limit, those rules are one constraint, **whitening**. Under whitening the only choice left is *which* directions to spend the dimensions on, and that is the question part 6 answers. The tension throughout is **agreement versus information**: every term in these losses either rewards the two views for agreeing or stops them from agreeing by saying nothing. And because the loss cannot show collapse, we also need a way to detect it from the embeddings.

<!--more-->

The sources are papers by Yann LeCun's group: Jing, Vincent, LeCun & Tian, [*Understanding Dimensional Collapse*](https://arxiv.org/abs/2110.09348), Sections 3–4; Bardes, Ponce & LeCun, [*VICReg*](https://arxiv.org/abs/2105.04906), Section 4.1; Zbontar et al., [*Barlow Twins*](https://arxiv.org/abs/2103.03230), Section 2.1; Shwartz-Ziv et al., [*An Information-Theoretic Perspective on VICReg*](https://arxiv.org/abs/2303.00633), Section 4.1; Garrido et al., [*RankMe*](https://arxiv.org/abs/2210.02885), Section 3.1; and Balestriero & LeCun, [*Proving and Improving the PRH with JEPAs*](https://arxiv.org/abs/2610.39302), Appendix A.1. Notation follows [part 0](/blog/2026/prh-jepa-0-toolkit/).

**Code:** every number in this post comes from [`post5_collapse.py`](https://github.com/luumsk/luumsk.github.io/blob/main/assets/code/prh-jepa/post5_collapse.py) (NumPy and SciPy, runs in a few seconds).

**One analogy for the whole post.** An embedding is a questionnaire of $$k$$ questions filled in about an input. The two views of an input are two people filling in the questionnaire about the same photo, and training rewards them for giving the same answers.

## 1. Two kinds of collapse

Collect $$n$$ embeddings $$z_1, \dots, z_n \in \R^k$$ as the rows of a matrix $$Z \in \R^{n\times k}$$. Their **covariance matrix** is

$$
C(Z) = \frac{1}{n-1}\sum_{i=1}^{n}(z_i - \bar z)(z_i - \bar z)^\top \in \R^{k\times k}, \qquad \bar z = \frac1n\sum_i z_i
$$

(VICReg eq. 3). Its eigenvalues say how much the cloud spreads along each of $$k$$ orthogonal directions ([part 0, §3](/blog/2026/prh-jepa-0-toolkit/)).

<div class="box def" markdown="1">
<p class="box-title">Complete and dimensional collapse (Jing et al., Sec. 3, Fig. 1)</p>
- **Complete collapse:** "the embedding vectors collapse to [the] same point." Every eigenvalue of $$C(Z)$$ is 0.
- **Dimensional collapse:** "the embedding vectors only span a lower dimensional space." Some eigenvalues are 0 (or nearly 0), the others are not.

</div>

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
Complete collapse is a survey where everyone gives the same answer to every question. Dimensional collapse is a survey of 8 questions where the answers to all 8 can be predicted from the answers to 2: there are 8 columns, but only 2 columns' worth of information.

</div>

Four clouds of $$n = 2000$$ points in $$\R^8$$ show the difference:

| cloud | eigenvalues of $$C(Z)$$ | mean std per dimension |
|---|---|---|
| healthy (standard Gaussian) | 1.10, 1.07, 1.04, 1.03, 1.00, 0.95, 0.90, 0.87 | 0.997 |
| dimensional (rank 2, each dimension rescaled to std 1) | 5.51, 2.49, 0, 0, 0, 0, 0, 0 | 1.000 |
| complete, at 0 (noise of std 0.001) | all ≈ 0 | 0.001 |
| complete, at $$c = 3\cdot\mathbf 1$$ (same noise) | all ≈ 0 | 0.001 |

Every dimension of the rank-2 cloud has standard deviation 1, exactly like the healthy one. A check on per-dimension spread cannot tell them apart; the eigenvalues can.

## 2. Why dimensional collapse happens

One might expect that pushing negative examples apart, as contrastive methods do, would use every dimension. Jing et al. show that it does not, in a model small enough to solve.

**Setting (Sec. 4.1).** A linear encoder $$z = Wx$$ with $$W \in \R^{k\times d}$$, trained by gradient flow (gradient descent with an infinitely small step) on the InfoNCE loss. The two views are $$x_i$$ and $$x'_i = x_i + $$ noise.

**Step 1 (Lemma 1).** By the chain rule, $$\dot W = -G$$ with $$G = \sum_i (g_{z_i} x_i^\top + g_{z'_i} {x'_i}^\top)$$, where $$g_{z_i}$$ is the gradient of the loss with respect to $$z_i$$. The dot means the derivative in training time $$t$$.

**Step 2 (eq. 5–7, Lemma 2).** For InfoNCE, $$G = -WX$$, so

$$
\dot W = W X, \qquad X = \hat\Sigma_0 - \hat\Sigma_1 ,
$$

where $$\hat\Sigma_0$$ is a weighted covariance of the *data* (differences between samples) and $$\hat\Sigma_1$$ a weighted covariance of the *augmentation* (differences between the two views of a sample). Both are positive semi-definite.

**Step 3 (Theorem 1).** Treat $$X$$ as fixed. The equation $$\dot W = WX$$ is linear, and its solution is $$W(t) = W(0)\,e^{tX}$$. Write $$X = \sum_j \lambda_j u_j u_j^\top$$ (eigenvalues $$\lambda_j$$, orthonormal eigenvectors $$u_j$$). Then $$e^{tX}u_j = e^{\lambda_j t}u_j$$, so

$$
W(t)\,u_j = e^{\lambda_j t}\,W(0)\,u_j .
$$

Along every direction $$u_j$$ where the augmentation varies more than the data ($$\lambda_j < 0$$), the encoder's response decays exponentially to zero. The embedding covariance $$C = W\,\mathrm{Cov}(x)\,W^\top$$ then has rank at most the number of non-negative $$\lambda_j$$. This is Corollary 1: "With strong augmentation, the embedding space covariance matrix becomes low-rank."

<div class="box example" markdown="1">
<p class="box-title">Example: four input directions, noise on two</p>
Take $$\hat\Sigma_0 = I_4$$ and augmentation noise of variance $$a$$ on the last two coordinates, so $$X = \operatorname{diag}(1, 1, 1-a, 1-a)$$, and start from $$W(0) = I_4$$.

| $$t$$ | singular values, $$a = 0.5$$ | singular values, $$a = 2$$ |
|---|---|---|
| 0 | 1, 1, 1, 1 | 1, 1, 1, 1 |
| 1 | 2.718, 2.718, 1.649, 1.649 | 2.718, 2.718, 0.368, 0.368 |
| 3 | 20.09, 20.09, 4.48, 4.48 | 20.09, 20.09, 0.050, 0.050 |

With mild noise ($$a = 0.5$$) all four directions grow, at different rates. With strong noise ($$a = 2$$) two of them vanish: dimensional collapse.

</div>

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
Suppose one question asks about something the augmentation changes, like the photo's colour, more than about the photo itself. The two people will rarely agree on it, so the cheapest way to agree is to leave that question blank for every photo. Do this for enough questions and the questionnaire has collapsed to a few.

</div>

**Scope.** In real training $$X$$ is not fixed: its weights depend on $$W$$ through the softmax. Theorem 1 is stated "with fixed matrix X". The paper names a second cause that works even with weak augmentation: **implicit regularization**, the tendency of gradient descent on stacked linear layers to favour low-rank solutions (Sec. 5).

## 3. VICReg: three terms, one per failure

VICReg ("Variance-Invariance-Covariance Regularization") adds explicit terms against both kinds of collapse. The two views of a batch give embedding matrices $$Z, Z' \in \R^{n \times k}$$, and $$z^j$$ denotes column $$j$$ of $$Z$$: dimension $$j$$ across the batch.

<div class="box def" markdown="1">
<p class="box-title">The VICReg loss (Bardes, Ponce & LeCun, Sec. 4.1, eq. 1–6)</p>

$$
\ell(Z, Z') = \lambda\, s(Z, Z') + \mu\,\big[v(Z) + v(Z')\big] + \nu\,\big[c(Z) + c(Z')\big],
$$

- **invariance** $$s(Z, Z') = \frac1n\sum_i \lVert z_i - z'_i\rVert_2^2$$: the two views should match;
- **variance** $$v(Z) = \frac1k\sum_{j=1}^{k}\max\!\big(0,\ \gamma - S(z^j, \epsilon)\big)$$ with $$S(x, \epsilon) = \sqrt{\mathrm{Var}(x) + \epsilon}$$: every dimension's standard deviation should be at least $$\gamma = 1$$;
- **covariance** $$c(Z) = \frac1k\sum_{i\neq j}[C(Z)]_{ij}^2$$: different dimensions should be uncorrelated.

The paper uses $$\lambda = \mu = 25$$, $$\nu = 1$$ and $$\epsilon = 10^{-4}$$ (Sec. 4.2).

</div>

The variance term rules out complete collapse, and the covariance term rules out dimensional collapse. On the clouds of §1:

| cloud | $$v$$ | $$c$$ |
|---|---|---|
| healthy | 0.007 | 0.005 |
| dimensional | 0.000 | 3.569 |
| complete (either) | 0.990 | 0.000 |

Each failure is caught by exactly one term.

**Why the standard deviation, not the variance.** The paper says this choice "is crucial": with the variance in the hinge, "the gradient of S with respect to x becomes close to 0 when x is close to $$\bar x$$", and the embeddings collapse. The calculus is short. For one dimension $$x \in \R^n$$ with mean $$\bar x$$ and $$\sigma = \mathrm{std}(x)$$,

$$
\frac{\partial\,\mathrm{Var}(x)}{\partial x_i} = \frac{2(x_i - \bar x)}{n - 1},
\qquad
\frac{\partial\,\sigma}{\partial x_i} = \frac{x_i - \bar x}{(n-1)\,\sigma} .
$$

The first is proportional to the spread, so it vanishes as the batch shrinks to a point. In the second the spread cancels, so the gradient vector has norm $$1/\sqrt{n-1}$$ whatever the spread. For a batch of 256:

| spread of the batch | gradient norm of Var | gradient norm of std |
|---|---|---|
| 1 | $$1.2\times10^{-1}$$ | $$6.3\times10^{-2}$$ |
| 0.001 | $$1.3\times10^{-4}$$ | $$6.3\times10^{-2}$$ |

A nearly collapsed batch gets a 1,000× weaker push back from the variance version.

<div class="box example" markdown="1">
<p class="box-title">Example: a linear encoder with terms removed</p>
Inputs $$x \in \R^8$$ are standard Gaussian. Each view adds noise: standard deviation 0.10, 0.12, 0.14, 0.16 on four "clean" directions and 1.0 on four "noisy" ones. A linear encoder $$z = Wx \in \R^4$$ is trained by full-batch Adam on $$n = 2000$$ pairs, with the paper's weights.

| loss | $$s$$ | $$v$$ | $$c$$ | eigenvalues of $$C(Z)$$ | weight on clean directions |
|---|---|---|---|---|---|
| invariance only | 0.000 | 0.990 | 0.000 | 0, 0, 0, 0 | 0.915 |
| + variance | 0.075 | 0.000 | 3.087 | 4.06, 0, 0, 0 | 1.000 |
| full VICReg | 0.122 | 0.000 | 0.082 | 1.38, 1.15, 0.87, 0.62 | 1.000 |

Invariance alone collapses completely. Adding the variance term keeps every output's spread at 1, but all four outputs copy the single cleanest direction: dimensional collapse with a perfect-looking spread. Only the full loss uses all four clean directions. "Weight on clean directions" is the share of $$\lVert W\rVert_F^2$$ on the first four inputs: both runs that avoid complete collapse ignore the noisy directions entirely.

</div>

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
Invariance says "agree with your twin". Variance adds "but don't just say nothing". Covariance adds "and don't say the same thing four times". Each rule closes the loophole the previous one left open.

</div>

## 4. Barlow Twins: the cross-correlation matrix

Barlow Twins works with the **cross-correlation** between the two views instead. With embeddings mean-centered over the batch,

<div class="box def" markdown="1">
<p class="box-title">The Barlow Twins loss (Zbontar et al., Sec. 2.1, eq. 1–2)</p>

$$
\mathcal L_{BT} = \sum_i (1 - \mathcal C_{ii})^2 + \lambda \sum_i\sum_{j \neq i}\mathcal C_{ij}^2,
\qquad
\mathcal C_{ij} = \frac{\sum_b z^A_{b,i}\, z^B_{b,j}}{\sqrt{\sum_b (z^A_{b,i})^2}\,\sqrt{\sum_b (z^B_{b,j})^2}} ,
$$

where $$b$$ runs over the batch and $$i, j$$ over embedding dimensions. $$\mathcal C$$ is a $$k \times k$$ matrix with entries in $$[-1, 1]$$. The paper uses $$\lambda = 5\cdot 10^{-3}$$ (Sec. 2.2).

</div>

The first term, the **invariance term**, pushes each dimension to be perfectly correlated with itself across the two views. The second, the **redundancy reduction term**, decorrelates different dimensions, "so that the output units contain non-redundant information about the sample." Both terms are minimized together by $$\mathcal C = I$$. Shrinking the embeddings does not help either, because every entry is divided by the standard deviations; as the VICReg paper puts it about Barlow Twins, "because all variables are normalized over a batch, there is no incentive for them to shrink nor expand" (Sec. 3).

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
Barlow Twins grades the two questionnaires side by side. Answer 3 of one person should track answer 3 of the other perfectly across photos (the diagonal). Answer 3 should tell you nothing about answer 5 (the off-diagonal). Then every question carries something new.

</div>

## 5. Both are whitening in disguise

**Whitening** ([part 0, §3](/blog/2026/prh-jepa-0-toolkit/)) means centered embeddings with identity covariance: $$\E z = 0$$, $$\E zz^\top = I_k$$. VICReg's variance and covariance terms are both zero exactly when $$C(Z)$$ is diagonal with entries at least $$\gamma^2$$. Turn them into a hard constraint at $$\gamma = 1$$ with the mean fixed, and the constraint is whitening. The JEPA theorem paper states it this way (App. A.1): VICReg (with the mean fixed) and Barlow Twins (with $$\lambda = 1$$) fit its objective "only in a whitened hard-constraint limit, where their minimizers are those of Proposition 1."

What does the invariance term become under that constraint? Let both views be whitened, and write $$\mathcal C = \frac1n\sum_i z_i {z'_i}^\top$$ for their cross-covariance. Expand the square:

$$
\frac1n\sum_i \lVert z_i - z'_i\rVert^2
= \underbrace{\tfrac1n\textstyle\sum_i\lVert z_i\rVert^2}_{\tr\,I_k \,=\, k}
+ \underbrace{\tfrac1n\textstyle\sum_i\lVert z'_i\rVert^2}_{k}
- \tfrac2n\textstyle\sum_i z_i^\top z'_i
= 2k - 2\,\tr\,\mathcal C .
$$

The first two terms are the traces of the two covariance matrices, both $$I_k$$, and the last is the trace of the cross-covariance. Under whitening, minimizing VICReg's invariance term is the same as maximizing $$\tr\,\mathcal C$$, the total correlation between matching dimensions. For Barlow Twins with $$\lambda = 1$$ and whitened views, the loss is $$\lVert \mathcal C - I\rVert_F^2$$. On two whitened 4-dimensional samples the script gives $$1.4638$$ for both sides of the identity, and $$\lVert\mathcal C - I\rVert_F^2 = 0.1371$$.

The same expansion over a population of positive pairs gives $$2k - 2\sum_j\langle h_j, T_\pi h_j\rangle_p$$. That is the first line of the proof part 6 is about.

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
Under whitening, every question must have answers that vary equally across photos, and no two questions may overlap. That fixes the budget. The only thing left to choose is *which* $$k$$ questions to ask, and matching the two people means asking the questions they agree on most.

</div>

## 6. An information-theoretic reading

Shwartz-Ziv et al. ask what VICReg optimizes in terms of information. Under assumptions on the network (Sec. 3–4; the conditional output density is close to Gaussian when input noise is small), they approximate the part of the objective that VICReg's regularizer handles as (eq. 10)

$$
\sum_{i=1}^{N}\log\frac{\lvert\Sigma_Z\rvert}{\lvert\Sigma(x_i)\rvert\cdot\lvert\Sigma(x'_i)\rvert},
$$

where $$\lvert\cdot\rvert$$ is the determinant, $$\Sigma_Z$$ the covariance of all embeddings, and $$\Sigma(x_i)$$ the covariance of the embeddings of one input under noise. Maximizing $$\log\lvert\Sigma_Z\rvert$$ is maximizing the entropy of a Gaussian approximation of the embeddings. Theorem 2 says the maximizing $$\Sigma_Z$$ is diagonal. The step underneath is a classical inequality:

<div class="box result" markdown="1">
<p class="box-title">Hadamard's inequality</p>
For a positive-definite $$\Sigma \in \R^{k\times k}$$,

$$
\log\det\Sigma \le \sum_{j=1}^k \log \Sigma_{jj},
$$

with equality if and only if $$\Sigma$$ is diagonal.

</div>

**Proof.** Let $$\Delta = \operatorname{diag}(\Sigma_{11}, \dots, \Sigma_{kk})$$ and $$R = \Delta^{-1/2}\Sigma\,\Delta^{-1/2}$$, the correlation matrix (ones on the diagonal). Then $$\det\Sigma = \det\Delta\cdot\det R$$, so it suffices to show $$\det R \le 1$$. The eigenvalues $$r_1, \dots, r_k$$ of $$R$$ are positive and sum to $$\tr R = k$$. The determinant is their product, and by the inequality of arithmetic and geometric means, $$\prod_j r_j \le \big(\tfrac1k\sum_j r_j\big)^k = 1$$, with equality only if every $$r_j = 1$$, i.e. $$R = I$$. ∎

For a $$2\times2$$ correlation matrix with off-diagonal $$\rho$$, $$\log\det = \log(1 - \rho^2)$$: $$-0.288$$ at $$\rho = 0.5$$, $$-1.661$$ at $$0.9$$, $$-3.917$$ at $$0.99$$, against $$0$$ for the diagonal sum. So, in the paper's words, the objective is maximized "by diagonalizing the covariance matrix and increasing its diagonal elements". Minimizing off-diagonal entries is VICReg's covariance term. For the diagonal, the paper replaces the sum of log-variances, which is unstable near zero, by "an upper bound", which gives VICReg's variance term.

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
The determinant is the volume of the cloud of answers. For a fixed spread on each question, the volume is largest when the questions are independent; if two questions overlap, the cloud is squashed into a thinner, tilted shape. A questionnaire with more volume tells more photos apart, so maximizing volume means asking independent questions with widely spread answers.

</div>

## 7. EMA and stop-gradient: the heuristic route

I-JEPA and V-JEPA ([part 4, §6](/blog/2026/prh-jepa-4-jepa-first-principles/)) use no variance or covariance term. They rely on a predictor, a stop-gradient, and a target encoder that is a moving average of the context encoder. V-JEPA's justification is a hypothesis: the EMA keeps "the predictor ... close to optimal, thereby preventing collapse" (Sec. 3.1). I-JEPA reports that the EMA target "has proven essential" (Sec. 3). Neither paper proves that collapse cannot happen.

LeJEPA (part 7) is the group's answer to this: it is "heuristics-free, e.g., no stop-gradient, no teacher–student, no hyper-parameter schedulers" (abstract), and replaces them with a regularizer on the whole distribution of the embeddings.

## 8. Monitoring without labels: RankMe

The loss does not reveal collapse: complete collapse has the *lowest* invariance loss of all (§3, $$s = 0.000$$). RankMe measures how many dimensions the embeddings use, from the embeddings alone.

<div class="box def" markdown="1">
<p class="box-title">RankMe (Garrido, Balestriero, Najman & LeCun, Sec. 3.1, eq. 1–2)</p>

$$
\operatorname{RankMe}(Z) = \exp\Big(-\sum_{k=1}^{\min(N, K)} p_k \log p_k\Big),
\qquad
p_k = \frac{\sigma_k(Z)}{\lVert\sigma(Z)\rVert_1} + \epsilon ,
$$

where $$\sigma_k(Z)$$ are the singular values of the embedding matrix $$Z \in \R^{N\times K}$$ and $$\lVert\sigma(Z)\rVert_1$$ their sum.

</div>

The $$p_k$$ form a probability distribution over directions, weighted by how much each is used. The exponential of its entropy is the "effective number" of directions: $$K$$ when all singular values are equal, 1 when only one is non-zero. The paper notes that it also measures "the whitening of the embeddings in addition to their rank".

| cloud ($$K = 8$$) | RankMe | mean std |
|---|---|---|
| healthy | 7.99 | 0.997 |
| dimensional (rank 2) | 1.96 | 1.000 |
| complete, at 0 | 8.00 | 0.001 |
| complete, at $$c$$ | 1.01 | 0.001 |

Two things to note. RankMe catches the dimensional collapse that the spread missed. But it rates the cloud collapsed at 0 as perfectly healthy: dividing by $$\lVert\sigma\rVert_1$$ makes it **scale-invariant**, so tiny isotropic noise around a point looks full-rank. The cloud collapsed at a non-zero point scores 1, because RankMe uses $$Z$$ *uncentered*, and the shared offset $$c$$ becomes one dominant singular value. The invariance-only encoder of §3 shows the same blind spot: spread 0.000, RankMe 3.37.

<div class="box def" markdown="1">
<p class="box-title">Rule</p>
Log RankMe **and** the spread (mean standard deviation per dimension) on a fixed held-out batch. RankMe catches dimensional collapse; the spread catches complete collapse. Neither is enough alone.

</div>

**Research link.** My 3D JEPA script already logs an effective rank (`eff_rank` in `jepa3d.py`). RankMe is the published, label-free version of that number. Idea B (monitoring pool consistency during training) needs a collapse check next to it, because a collapsed encoder is trivially "consistent".

## What to carry forward

- **Collapse has two forms, and the loss hides both.** Complete collapse sets every covariance eigenvalue to 0; dimensional collapse sets some of them to 0. Strong augmentation alone can cause the second (Jing et al., Thm. 1).
- **VICReg and Barlow Twins are soft whitening.** In the hard-constraint limit they are whitened JEPAs, and the invariance term becomes $$2k - 2\,\tr\,\mathcal C$$. Part 6 shows what the minimizer of that is: eigenvectors of the positive-pair graph.
- **Measure rank and spread together.** RankMe is scale-invariant and uses uncentered embeddings, so it can call a collapsed cloud healthy; the per-dimension spread catches that case.

<div class="box notation" markdown="1">
<p class="box-title">Notation in this post</p>

| Symbol | Meaning |
|---|---|
| $$Z, Z' \in \R^{n\times k}$$ | embeddings of the two views of a batch (rows $$z_i$$) |
| $$z^j$$ | column $$j$$ of $$Z$$: dimension $$j$$ across the batch |
| $$C(Z)$$ | covariance matrix of the embeddings |
| $$W$$, $$X = \hat\Sigma_0 - \hat\Sigma_1$$ | linear encoder; data minus augmentation covariance (Jing et al.) |
| $$s$$, $$v$$, $$c$$ | VICReg invariance, variance, covariance terms |
| $$\lambda, \mu, \nu$$, $$\gamma$$, $$\epsilon$$ | VICReg weights, target std, numerical constant |
| $$\mathcal C$$ | cross-correlation (Barlow Twins) or cross-covariance (§5) of the two views |
| $$\Sigma_Z$$, $$R$$ | covariance of all embeddings, correlation matrix |
| $$\sigma_k(Z)$$, $$p_k$$ | singular values of $$Z$$, their normalized weights in RankMe |

</div>

Next: [What a JEPA learns: the spectral view](/blog/2026/prh-jepa-6-spectral-view/) proves that a whitened JEPA learns the top eigenvectors of the graph its positive pairs draw.
