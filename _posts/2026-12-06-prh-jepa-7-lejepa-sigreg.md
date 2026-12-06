---
title: "PRH and JEPA, part 7: LeJEPA, why an isotropic Gaussian, and how SIGReg enforces it"
description: "LeJEPA proves that embeddings should follow an isotropic Gaussian to serve unknown downstream probes, and enforces it with SIGReg: Epps–Pulley tests on random one-dimensional projections. The derivations behind each step, and small examples where matching moments or covariances is not enough."
tags: [JEPA, Representation learning, Math notes]
math: true
---

{% include series-prh-jepa.html current=7 %}

[Part 5](/blog/2026/prh-jepa-5-collapse/) showed how VICReg and Barlow Twins prevent collapse by pushing the covariance toward the identity, and [part 6](/blog/2026/prh-jepa-6-spectral-view/) showed what a whitened JEPA then learns. LeJEPA goes one step further and asks: which *distribution* should the embeddings have? Its answers:

- For linear and nonlinear probes trained later on unknown tasks, the best distribution is the **isotropic Gaussian** $$\mathcal N(0, sI_K)$$. Anisotropy raises the probes' bias and variance.
- Matching a $$K$$-dimensional distribution can be reduced to matching **one-dimensional projections** along random directions (Cramér–Wold).
- Each projection is compared with $$\mathcal N(0,1)$$ by the **Epps–Pulley** test, which has bounded gradients. Moment matching does not, and it can be fooled.

The resulting loss, LeJEPA, has one trade-off weight and no stop-gradient or teacher network. The JEPA theorem paper trains its encoders with it.

**The story of this post in one paragraph.** Whitening fixes the covariance of the embeddings, but many very different clouds share one covariance, including nearly collapsed ones. LeJEPA asks for the whole shape: an isotropic Gaussian. The post has two halves. **Why that shape:** a frozen encoder will be read by probes trained later on tasks nobody knows yet, and the isotropic Gaussian is the shape that makes the worst such probe as good as possible (§2–3). **How to enforce it:** checking a high-dimensional shape directly is expensive, but a shape is fixed by all its one-dimensional shadows, so it is enough to test random projections against $$\mathcal N(0,1)$$ (§4). The test must be both strict and safe to train with; moments fail one or the other, and the Epps–Pulley test passes both (§5–6). The result is the training objective used by the theorem paper of part 8.

<!--more-->

The source is Balestriero & LeCun, [*LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics*](https://arxiv.org/abs/2511.08544), Sections 2–5 and Appendix B. Notation follows [part 0](/blog/2026/prh-jepa-0-toolkit/); characteristic functions are in its §9.

**Code:** every number in this post comes from [`post7_lejepa.py`](https://github.com/luumsk/luumsk.github.io/blob/main/assets/code/prh-jepa/post7_lejepa.py) (NumPy only, runs in about a second).

**One analogy for the whole post.** Think of the cloud of embeddings as a lump of clay. LeJEPA wants to shape it into a smooth, round ball, and since it cannot see the whole lump at once, it checks the shape by the shadows it casts.

## 1. What LeJEPA asks of a JEPA

The paper defines a JEPA by two requirements (Definition 1): the embedding of one view must be "predictable from" the embedding of another, and the embeddings must be "not degenerate". [Part 5](/blog/2026/prh-jepa-5-collapse/) covered the usual ways to meet the second: negatives, variance and covariance terms, and "teacher-student networks with stop-gradient". LeJEPA replaces all of them by one requirement on the **distribution** of the embeddings, chosen for what a pretrained encoder is for: frozen embeddings, then a cheap probe trained on a task we do not know in advance.

Throughout, $$Z \in \R^{N\times K}$$ holds $$N$$ embeddings of dimension $$K$$, and the eigenvalues of their covariance are $$\lambda_1, \dots, \lambda_K$$. **Isotropic** means all $$\lambda_k$$ are equal; **anisotropic** means they are not. To compare fairly, the paper fixes the total variance $$\sum_k\lambda_k$$, the "energy", and changes only the shape.

## 2. Linear probes: anisotropy costs bias and variance

A **linear probe** fits labels $$y \in \R^N$$ from the embeddings by ridge regression (Sec. 3.1, eq. OLS):

$$
\hat\beta = \arg\min_{\beta\in\R^K}\ \lVert y - Z\beta\rVert_2^2 + \lambda_{\text{wd}}\lVert\beta\rVert_2^2 = (Z^\top Z + \lambda_{\text{wd}}I)^{-1}Z^\top y ,
$$

with $$y = Z\beta_{\text{true}} + \varepsilon$$, $$\E\varepsilon = 0$$, $$\mathrm{Var}\,\varepsilon = \sigma^2 I$$. (We write $$\lambda_{\text{wd}}$$ for the ridge weight, as App. B does, to keep $$\lambda$$ for eigenvalues.) Diagonalize $$Z^\top Z = Q\Lambda Q^\top$$; in the population, $$\Lambda \approx N\operatorname{diag}(\lambda_1, \dots, \lambda_K)$$.

**Bias (Lemma 1, proof in App. B.1).** Take the expectation over the noise:

$$
\E\hat\beta - \beta_{\text{true}} = (Z^\top Z + \lambda_{\text{wd}}I)^{-1}Z^\top Z\beta_{\text{true}} - \beta_{\text{true}} = -\lambda_{\text{wd}}\,Q(\Lambda + \lambda_{\text{wd}}I)^{-1}Q^\top\beta_{\text{true}} .
$$

The middle step writes $$(A+\lambda I)^{-1}A - I = -\lambda(A + \lambda I)^{-1}$$. Now choose a task whose true parameter points along the eigenvector of the *smallest* eigenvalue $$\Lambda_{\min}$$. Its bias has norm $$\frac{\lambda_{\text{wd}}}{\Lambda_{\min} + \lambda_{\text{wd}}}\lVert\beta_{\text{true}}\rVert$$. For an isotropic $$Z$$ with the same energy, every eigenvalue equals the mean $$\bar\Lambda > \Lambda_{\min}$$, so the bias is smaller. Some task always exists for which anisotropy hurts.

**Variance (Lemma 2, proof in App. B.2).** Without the ridge term the estimator is unbiased, and

$$
\mathrm{Var}(\hat\beta\mid Z) = (Z^\top Z)^{-1}Z^\top\,\sigma^2 I\,Z(Z^\top Z)^{-1} = \sigma^2(Z^\top Z)^{-1},
\qquad
\tr\,\mathrm{Var}(\hat\beta) = \sigma^2\sum_{k=1}^{K}\frac{1}{\Lambda_k}.
$$

<div class="box result" markdown="1">
<p class="box-title">The inequality behind Lemma 2 (and Theorem 1 below)</p>
For positive numbers with a fixed sum, $$\sum_{k=1}^K \frac{1}{\lambda_k} \ge \frac{K^2}{\sum_k\lambda_k}$$, with equality if and only if all $$\lambda_k$$ are equal.

</div>

This is Jensen's inequality for the convex function $$1/x$$, as the paper uses, or equivalently the inequality between the arithmetic and harmonic means. So, at fixed energy, the probe's total variance is smallest exactly when the embeddings are isotropic.

<div class="box example" markdown="1">
<p class="box-title">Example: two embeddings with the same energy</p>
$$K = 2$$, total variance 2, $$N = 100$$, $$\sigma = 1$$, true parameter along the weaker direction, 4,000 repetitions.

| embedding spectrum | $$\sum 1/\lambda_k$$ | $$\tr\,\mathrm{Var}(\hat\beta_{\text{OLS}})$$: simulated / formula | ridge bias ($$\lambda_{\text{wd}} = 10$$): simulated / formula |
|---|---|---|---|
| isotropic (1, 1) | 2.000 | 0.0202 / 0.0200 | 0.092 / 0.091 |
| anisotropic (1.9, 0.1) | 10.526 | 0.1104 / 0.1053 | 0.507 / 0.500 |

The anisotropic embedding carries the same total variance, but its probe varies about five times more and is about five times more biased on this task.

</div>

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
A later user will measure the clay along a direction of their choosing. Where the lump is squashed thin, that measurement is like a ruler with very fine, faint marks: the probe has to read a large coefficient off a small signal, so noise is amplified, and the ridge penalty, which dislikes large coefficients, shrinks exactly that coefficient the most. A round ball of the same total size gives every direction a readable scale.

</div>

## 3. Nonlinear probes: the isotropic Gaussian

For $$k$$-NN and kernel probes the paper computes the **integrated square bias** (ISB): the probe's squared bias averaged over query points.

<div class="box result" markdown="1">
<p class="box-title">Theorem 1 (Balestriero & LeCun 2025, Sec. 3.2; proofs in App. B.4, B.7)</p>
Under regularity conditions (App. A), the ISB of radius-$$r_0$$ $$k$$-NN equals $$\frac{r_0^4}{(K+2)^2}\tau_g^2\,J(p) + O(r_0^4)$$, and the kernel probe's ISB is bounded by a similar expression in $$J(p)$$. "Among distributions with a scalar-based covariance constraint, the isotropic Gaussian is the unique minimizer of the integrated square bias."

</div>

Here $$p$$ is the density of the embeddings, $$\tau_g$$ a constant of the task, and

$$
J(p) = \int\lVert\nabla\log p(x)\rVert^2\,p(x)\,dx
$$

is the **Fisher information** of $$p$$ as a location family: how sharply $$p$$ changes when it is shifted. Smooth, spread-out densities have small $$J$$. The key step (App. B, Lemma 6 and Theorem 9) has two parts.

**Step 1: at fixed covariance, the Gaussian has the least Fisher information.** For a mean-zero $$p$$ with covariance $$\Sigma$$, $$J(p) \ge \tr\,\Sigma^{-1}$$, with equality if and only if $$p = \mathcal N(0, \Sigma)$$. The paper's proof: shift $$p$$ by $$\theta$$; the estimator $$T(X) = X$$ is unbiased for $$\theta$$ with covariance $$\Sigma$$, so the matrix Cramér–Rao bound gives $$\Sigma \succeq \mathcal I^{-1}$$, i.e. $$\mathcal I \succeq \Sigma^{-1}$$, where $$\mathcal I$$ is the Fisher information matrix and $$J = \tr\,\mathcal I$$. Equality in Cramér–Rao forces the score $$\nabla\log p$$ to be linear in $$x$$, which means $$p$$ is Gaussian.

**Step 2: at fixed energy, the isotropic covariance has the least $$\tr\,\Sigma^{-1}$$.** $$\tr\,\Sigma^{-1} = \sum_k 1/\lambda_k$$, and the box of §2 says this is smallest when all $$\lambda_k$$ are equal.

| density (variance 1, or trace 2 in 2-D) | $$J(p)$$ |
|---|---|
| Gaussian $$\mathcal N(0, 1)$$ | 1.000 |
| Laplace, scale $$1/\sqrt2$$ | 2.000 |
| $$\mathcal N(0, I_2)$$ | 2.000 |
| $$\mathcal N(0, \operatorname{diag}(1.9, 0.1))$$ | 10.526 |

The Laplace density has a kink at 0, so its score $$-\operatorname{sign}(x)/b$$ jumps there and $$J = 1/b^2 = 2$$: twice the Gaussian's at the same variance.

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
A nearest-neighbour probe pinches off a small piece of the clay and averages the labels inside it. If the clay has lumps or kinks inside the piece, more points sit on one side than the other, and the average is pulled off-centre: that is the bias. The smoothest possible clay for a given size is the Gaussian, and the evenest is round.

</div>

**Design principle.** In the paper's words: "embeddings $$f_\theta(x)$$ should follow an isotropic Gaussian distribution to minimize worst-case risk across downstream tasks." The rest of the paper is about enforcing that during training.

## 4. Testing a distribution through one-dimensional shadows

Asking the embedding distribution $$P_\theta$$ to equal a target $$Q = \mathcal N(0, I_K)$$ is framed as a **hypothesis test** (eq. 2): the null hypothesis $$H_0: P_\theta = Q$$ against $$H_1: P_\theta \neq Q$$. A test statistic is a number that is small when the samples look like $$Q$$; minimizing it pushes $$P_\theta$$ toward $$Q$$. Multivariate tests cost at least $$O(N^2)$$, so the paper reduces the problem to one dimension.

<div class="box result" markdown="1">
<p class="box-title">Lemma 3: hyperspherical Cramér–Wold (Sec. 4.1)</p>
For random vectors $$X, Y \in \R^d$$:

$$
\langle u, X\rangle \overset{d}{=} \langle u, Y\rangle\ \ \text{for all } u \in \mathbb S^{d-1}
\iff X \overset{d}{=} Y ,
$$

where $$\overset{d}{=}$$ is equality in distribution and $$\mathbb S^{d-1}$$ the unit sphere.

</div>

**Why it holds.** The characteristic function of $$X$$ at a frequency vector $$s = r u$$ (length $$r$$, direction $$u$$) is $$\E e^{i\langle s, X\rangle} = \E e^{ir\langle u, X\rangle}$$: the characteristic function of the one-dimensional projection $$\langle u, X\rangle$$, evaluated at $$r$$. If every projection has the same distribution for $$X$$ and $$Y$$, their characteristic functions agree at every $$s$$, and a distribution is determined by its characteristic function ([part 0, §9](/blog/2026/prh-jepa-0-toolkit/)).

So the test can be **sketched**: pick directions $$a \in \mathcal A = \{a_1, \dots, a_M\}$$, project the embeddings, test each projection against $$\mathcal N(0, 1)$$ (eq. 3), and combine. Theorem 2 shows that taking the maximum over directions gives a valid test of the full null hypothesis as the sample grows. For training, the paper averages instead, "to avoid sparse gradient over the directions":

<div class="box def" markdown="1">
<p class="box-title">Definition 2: SIGReg (Sec. 4.1)</p>

$$
\operatorname{SIGReg}_T\big(\mathcal A, \{f_\theta(x_n)\}_{n=1}^N\big) = \frac{1}{\lvert\mathcal A\rvert}\sum_{a\in\mathcal A} T\big(\{a^\top f_\theta(x_n)\}_{n=1}^N\big),
$$

**S**ketched **I**sotropic **G**aussian **Reg**ularization, with a univariate test $$T$$; the paper recommends Epps–Pulley (§6). The directions are random unit vectors, resampled at every step (Algorithm 1 uses 256).

</div>

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
You cannot see the high-dimensional lump directly, but you can shine a light from any angle and look at its shadow. Two lumps that cast identical shadows from every angle are the same shape. SIGReg checks a few random shadows per step, different ones each time, and pushes each shadow toward the shadow of a perfect ball.

</div>

Why random directions, and not just the coordinate axes? Because the axes can look perfect while the distribution is not. LeJEPA's Fig. 5 uses an "X"-shaped cloud: $$x_1 \sim \mathcal N(0,1)$$ and $$x_2 = \pm x_1$$ with a random sign. Both coordinates are exactly standard Gaussian, and the covariance is the identity (the sample gives 1.02, 0.013, 1.022), so VICReg and Barlow Twins see nothing wrong. But the projection on the diagonal is 0 half of the time.

<div class="box example" markdown="1">
<p class="box-title">Example: Epps–Pulley along 10 directions (N = 2000)</p>

| direction | isotropic Gaussian | "X" shape | squashed onto a line |
|---|---|---|---|
| 0° | 1.7 | 2.7 | 54.5 |
| 18° | 1.7 | 7.0 | 121.4 |
| 36° | 1.2 | 73.0 | 128.0 |
| 54° | 0.8 | 72.3 | 69.2 |
| 72° | 0.7 | 5.4 | 4.2 |
| 90° | 0.9 | 1.0 | 118.8 |
| 108° | 1.2 | 6.8 | 623.3 |
| 126° | 1.1 | 79.6 | 717.6 |
| 144° | 1.0 | 80.2 | 182.9 |
| 162° | 1.2 | 8.2 | 3.4 |
| **mean (SIGReg)** | 1.2 | 33.6 | 202.3 |
| **max** | 1.7 | 80.2 | 717.6 |

Along the axes (0° and 90°) the "X" scores 2.7 and 1.0, inside the Gaussian's range; near its diagonals (36°–54°, 126°–144°) it scores above 70. The third column is a cloud squashed onto one line at 29°: almost every direction catches it.

</div>

## 5. Why not match moments?

A simpler test would compare moments: mean, variance, skewness, kurtosis. The paper rules this out twice.

**Moments are insufficient (Theorem 3).** Matching the first $$K$$ moments of every projection, for any finite $$K$$, "does not imply" equal distributions. A concrete case: the three-point distribution on $$\{-\sqrt3, 0, \sqrt3\}$$ with probabilities $$\{\tfrac16, \tfrac23, \tfrac16\}$$.

| moment | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| three-point | 0 | 1 | 0 | 3 | 0 | 9 |
| $$\mathcal N(0,1)$$ | 0 | 1 | 0 | 3 | 0 | 15 |

The first five moments agree, yet the distribution is three spikes: a nearly collapsed embedding. Its Epps–Pulley statistic on 2,000 samples is 59.6, far above the Gaussian null (§6: mean 1.1, 95th percentile 3.1).

**Moments are unstable.** The gradient of the $$k$$-th moment involves $$(a^\top f_\theta(x))^{k-1}$$, so a single large embedding produces a huge gradient (Sec. 4.2.1: the gradient norm scales as $$O(k)$$ and the variance of its estimate as $$O(k^2 m_{2(k-1)})$$). Higher moments identify the distribution better but train worse: "training stability and identifiability can not be achieved simultaneously."

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
Describing each shadow by a few summary numbers (its width, its lopsidedness, how heavy its edges are) lets lumpy shapes through, like the three spikes above, which match a ball's first five numbers. Adding higher summaries closes some gaps but makes the check hypersensitive: one crumb of clay far out dominates the fourth or sixth power.

</div>

## 6. The Epps–Pulley test

The **empirical characteristic function** (ECF) of projected samples $$z_1, \dots, z_N$$ is $$\hat\phi(t) = \frac1N\sum_{j}e^{itz_j}$$, an average of points on the unit circle. The test compares it with the target's characteristic function $$\phi(t) = e^{-t^2/2}$$:

<div class="box def" markdown="1">
<p class="box-title">Epps–Pulley statistic (Sec. 4.2.3)</p>

$$
EP = N\int_{-\infty}^{\infty}\big\lvert\hat\phi(t) - \phi(t)\big\rvert^2 w(t)\,dt .
$$

Algorithm 1 uses the weight $$w(t) = e^{-t^2/2}$$ and the trapezoid rule on 17 points in $$[-5, 5]$$; the paper finds this "sufficient" (Sec. 5.1).

</div>

```python
t = np.linspace(-5, 5, 17)                     # quadrature knots
w = np.exp(-0.5 * t**2)                        # phi(t) of N(0,1), also the weight
def ep(z):                                     # z: N projected embeddings
    ecf = np.exp(1j * np.outer(z, t)).mean(0)  # empirical CF at each knot
    return len(z) * np.trapezoid(np.abs(ecf - w)**2 * w, t)
```

**Bounded gradients (Theorem 4).** Each $$e^{itz}$$ has modulus 1 whatever $$z$$ is, so the integrand is bounded, and so are its derivatives in each $$z_i$$; the paper bounds the first by $$4\sigma^2/N$$ and the second by $$C\sqrt\pi\sigma^3/(2N)$$, with $$\sigma$$ the bandwidth of $$w$$. Compare a kurtosis loss $$(\overline{z^4} - 3)^2$$ on 256 standard Gaussian samples with one outlier $$z_0$$:

| outlier $$z_0$$ | $$\lvert\partial EP/\partial z_0\rvert$$ | largest $$\lvert\partial EP/\partial z_i\rvert$$ | $$\lvert\partial(\text{kurtosis loss})/\partial z_0\rvert$$ |
|---|---|---|---|
| 3 | 0.019 | 0.112 | 0.227 |
| 30 | 0.074 | 0.104 | $$2.7\times10^{6}$$ |
| 300 | 0.001 | 0.124 | $$2.7\times10^{13}$$ |

**Minibatch bias of order $$1/N$$ (Theorem 6).** The square $$\lvert\hat\phi(t)\rvert^2$$ is biased upward. Expand it as a double sum over pairs $$(j, l)$$ of i.i.d. samples:

$$
\E\lvert\hat\phi(t)\rvert^2 = \frac{1}{N^2}\sum_{j,l}\E\,e^{it(z_j - z_l)} = \frac{1}{N^2}\Big(N\cdot 1 + N(N-1)\lvert\phi_P(t)\rvert^2\Big) = \lvert\phi_P(t)\rvert^2 + \frac{1 - \lvert\phi_P(t)\rvert^2}{N},
$$

where $$\phi_P$$ is the true characteristic function of the projections: the $$N$$ terms with $$j = l$$ equal 1, and each of the others factorizes into $$\phi_P(t)\overline{\phi_P(t)}$$. This is the paper's $$\E\hat L_N = L + \frac1N\int w(t)\big(1 - \lvert\phi_P(t)\rvert^2\big)dt$$. At $$t = 1$$ for Gaussian samples, the formula gives 0.4074 for $$N = 16$$ (simulated 0.4072) and 0.3703 for $$N = 256$$ (simulated 0.3712), against the true $$\lvert\phi(1)\rvert^2 = 0.3679$$.

The same calculation gives the **null level** of $$EP$$: for exact $$\mathcal N(0,1)$$ samples, $$\E\,EP \to \int(1 - e^{-t^2})e^{-t^2/2}dt = \sqrt{2\pi} - \sqrt{2\pi/3} = 1.059$$. Over 300 draws of 2,000 samples: mean 1.108, standard deviation 1.022, 95th percentile 3.089. Those are the reference values used in §4–5.

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
The characteristic function wraps each point of a shadow around a circle at speed $$t$$ and takes the average position. However far out a crumb of clay lands, it is still one point on the circle, so it can move the average only a little. A moment, by contrast, gives a crumb at 300 a weight of $$300^4$$.

</div>

## 7. The LeJEPA loss

With $$V$$ views of each of $$B$$ inputs, of which the first $$V_g$$ are "global", and $$z_{n,v}$$ the embedding of view $$v$$ of input $$n$$ (Sec. 5.1):

<div class="box def" markdown="1">
<p class="box-title">LeJEPA (Balestriero & LeCun 2025, Sec. 5.1, eq. 5–7 and LeJEPA)</p>

$$
\mathcal L_{\text{LeJEPA}} = \frac{\lambda}{V}\sum_{v=1}^{V}\operatorname{SIGReg}\big(\{z_{n,v}\}_{n=1}^{B}\big) + \frac{1-\lambda}{B}\sum_{n=1}^{B}\mathcal L_{\text{pred}}^{(V_g)}\big(\{z_{n,v}\}_{v=1}^{V}\big),
\qquad
\mathcal L_{\text{pred}} = \frac1V\sum_{v'=1}^{V}\lVert\mu_n - z_{n,v'}\rVert_2^2,
$$

where $$\mu_n = \frac1{V_g}\sum_{v\le V_g}z_{n,v}$$ is the mean of the global views. The paper recommends $$\lambda = 0.05$$ (Sec. 6.1).

</div>

Every view predicts the mean of the global views, and SIGReg keeps each view's embeddings close to $$\mathcal N(0, I_K)$$. The predictor is the identity, there is no stop-gradient and no teacher: "The absence of prototypes, stop-gradients, and teacher-student networks makes (LeJEPA) appealing as it only contains one hyperparameter, $$\lambda$$" (Sec. 5.1).

How it relates to the earlier posts:

- SIGReg's target has mean 0 and covariance $$I_K$$, so in the limit it **whitens**, like the hard-constraint limits of VICReg and Barlow Twins in [part 5, §5](/blog/2026/prh-jepa-5-collapse/). It asks for more: Gaussian projections in every direction, which rules out the "X" and the three spikes.
- The prediction term is the squared distance between positive views, the loss of Prop. 1 in [part 6](/blog/2026/prh-jepa-6-spectral-view/). The theorem paper notes (after Prop. 1) that SIGReg's target "is rotation invariant and has the same second moments; Proposition 1 does not cover uniqueness under its full-distribution constraint, which we leave as an assumption."
- That paper trains every encoder with "the same LeJEPA objective (invariance to the mean of two global views, plus SIGReg with $$\lambda = 0.02$$)" (Sec. 3, Setup), so a SIGReg JEPA with an identity predictor is the objective closest to its theory.

**Research link.** For my 3D brain MRI JEPA, this is the alternative to I-JEPA's EMA target: same encoder, identity predictor, SIGReg on the embeddings. It is the version the theorem of part 8 speaks to most directly.

## What to carry forward

- **Isotropic Gaussian embeddings are optimal for unknown probes.** For linear probes, because $$\sum_k 1/\lambda_k$$ is smallest at equal eigenvalues; for nonlinear probes, because the Gaussian has the least Fisher information at a given covariance.
- **SIGReg = random 1-D Epps–Pulley tests.** Cramér–Wold reduces the $$K$$-dimensional match to projections; characteristic functions give bounded gradients and a $$1/N$$ minibatch bias. Covariance-only regularizers miss distributions like the "X".
- **LeJEPA is a whitened JEPA with an identity predictor, plus more.** It sits inside the setting of the JEPA theorem, except that uniqueness under its full-distribution constraint is assumed rather than proved.

<div class="box notation" markdown="1">
<p class="box-title">Notation in this post</p>

| Symbol | Meaning |
|---|---|
| $$Z \in \R^{N\times K}$$, $$\lambda_k$$ | embeddings, eigenvalues of their covariance |
| $$\hat\beta$$, $$\lambda_{\text{wd}}$$, $$\sigma^2$$ | linear probe, ridge weight, label noise variance |
| $$\Lambda_k$$ | eigenvalues of $$Z^\top Z$$ ($$\approx N\lambda_k$$) |
| $$J(p)$$, $$\mathcal I$$ | Fisher information functional, Fisher information matrix |
| $$P_\theta$$, $$Q$$ | distribution of the embeddings, target $$\mathcal N(0, I_K)$$ |
| $$a \in \mathcal A$$, $$M$$ | projection directions, their number |
| $$\hat\phi(t)$$, $$\phi(t)$$, $$w(t)$$ | empirical and target characteristic functions, weight |
| $$EP$$ | Epps–Pulley statistic |
| $$z_{n,v}$$, $$V$$, $$V_g$$, $$\mu_n$$ | embedding of view $$v$$ of input $$n$$, number of views, global views, their mean |
| $$\lambda$$ (§7) | LeJEPA trade-off between SIGReg and prediction |

</div>

Next: [Part 8, the Platonic Representation Theorem](/blog/2026/prh-jepa-8-platonic-theorem/), proves that JEPAs trained separately on any number of modalities learn the same representation up to one rotation, when they share their positive pairs.
