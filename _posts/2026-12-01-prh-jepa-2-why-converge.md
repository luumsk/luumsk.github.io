---
title: "PRH and JEPA, part 2: why would representations converge?"
description: "The Platonic Representation Hypothesis gives one precise reason for convergence: a contrastive learner trained on co-occurrences learns the pointwise mutual information of the world, whatever modality it reads. The derivation step by step, its assumptions, and a toy world where two learners provably agree."
tags: [JEPA, Representation learning, Math notes]
math: true
---

{% include series-prh-jepa.html current=2 %}

[Part 1](/blog/2026/prh-jepa-1-what-prh-claims/) defined *what* the Platonic Representation Hypothesis measures. This post is about *why* convergence would happen. The paper gives two kinds of answers. First, three informal pressures that shrink the set of good solutions. Second, one precise mechanism: a contrastive learner, trained to tell co-occurring observations from random pairs, ends up with a kernel equal to the **pointwise mutual information** (PMI) of the world. That kernel does not depend on which modality the learner reads. We derive this second answer step by step, list every assumption it needs, and check it in a four-state toy world.

<!--more-->

The source is Huh et al., [*The Platonic Representation Hypothesis*](https://arxiv.org/abs/2405.07987), Sections 3, 4 and 6 and Appendix F. Notation follows [part 0](/blog/2026/prh-jepa-0-toolkit/).

## 1. Three pressures toward one solution

The paper writes training as a constrained search (Sec. 3):

$$
f^\star = \arg\min_{f \in \mathcal F}\; \E_{x\sim\text{dataset}}\big[\mathcal L(f, x)\big] + \mathcal R(f).
$$

- $$\mathcal L$$ is the **training objective**.
- $$\mathcal F$$ is the **function class**: the architecture and its size.
- $$\mathcal R$$ is **regularization**, explicit or implicit.

Each part gets one hypothesis about why different models would end up at the same $$f^\star$$:

<div class="box def" markdown="1">
<p class="box-title">Three hypotheses (Huh et al., Sec. 3)</p>
- **Multitask scaling** (the objective and the data): there are fewer representations competent for $$N$$ tasks than for $$M < N$$ tasks. Each new task or data point is another constraint, so the set of solutions shrinks. As data grows, minimizing the empirical risk $$\E_{x\sim\text{dataset}}$$ also minimizes the population risk $$\E_{x\sim\text{reality}}$$.
- **Capacity** (the function class): if an optimal representation exists, larger hypothesis spaces are more likely to contain it, so bigger models are more likely to converge to the same solution.
- **Simplicity bias** (regularization): deep networks prefer simple fits, and the bigger the network, the stronger the preference, so large models converge to a smaller solution space.
</div>

These are hypotheses, not theorems. They explain why the set of solutions might shrink, but they don't say what the remaining solution *is*. Section 4 of the paper gives one concrete candidate, "one concrete candidate for the form of the platonic representation; other candidates could be arrived at from other modeling assumptions". The rest of this post derives it.

## 2. An idealized world

<div class="box def" markdown="1">
<p class="box-title">The idealized world (Huh et al., Sec. 4.1)</p>
- The world is a sequence of $$T$$ discrete events $$z_1, \dots, z_T$$, drawn from an unknown distribution.
- Each modality observes every event through a **bijective, deterministic** function: an image $$x_t = \mathrm{obs}_X(z_t)$$, a caption $$y_t = \mathrm{obs}_Y(z_t)$$.
</div>

**Bijective** means no information is lost or added: different events give different observations, and every observation comes from exactly one event. This is the assumption that does the heavy lifting below. The paper's footnote offers a looser reading: an "event" can be any variable that indexes observations, and the joint distribution of those indices is itself "the platonic reality".

<figure>
<svg viewBox="0 0 660 200" role="img" aria-label="Three rows over eight time steps. Top row: world events sun, sun, cloud, rain, rain, storm, rain, cloud. Middle row: one image per event. Bottom row: one word per event. A highlighted window around time step 4 covers steps 3 to 5; the observations inside the window form co-occurring pairs with the observation at step 4." style="width:100%;height:auto;color:var(--text);font:12px system-ui,sans-serif">
  <rect x="226" y="8" width="210" height="184" rx="10" style="fill:var(--primary-tonal)"/>
  <g fill="currentColor" font-size="12"><text x="8" y="46">world z</text><text x="8" y="106">image x</text><text x="8" y="166">word y</text></g>
  <g fill="none" stroke="currentColor" stroke-width="1.2">
    <rect x="92" y="28" width="60" height="28" rx="6"/><rect x="162" y="28" width="60" height="28" rx="6"/><rect x="232" y="28" width="60" height="28" rx="6"/><rect x="302" y="28" width="60" height="28" rx="6" stroke-width="2.4"/>
    <rect x="372" y="28" width="60" height="28" rx="6"/><rect x="442" y="28" width="60" height="28" rx="6"/><rect x="512" y="28" width="60" height="28" rx="6"/><rect x="582" y="28" width="60" height="28" rx="6"/>
    <rect x="102" y="84" width="40" height="34" style="fill:var(--surface-2)"/><rect x="172" y="84" width="40" height="34" style="fill:var(--surface-2)"/><rect x="242" y="84" width="40" height="34" style="fill:var(--surface-2)"/><rect x="312" y="84" width="40" height="34" style="fill:var(--surface-2)" stroke-width="2.4"/>
    <rect x="382" y="84" width="40" height="34" style="fill:var(--surface-2)"/><rect x="452" y="84" width="40" height="34" style="fill:var(--surface-2)"/><rect x="522" y="84" width="40" height="34" style="fill:var(--surface-2)"/><rect x="592" y="84" width="40" height="34" style="fill:var(--surface-2)"/>
  </g>
  <g fill="currentColor" text-anchor="middle">
    <text x="122" y="46">sun</text><text x="192" y="46">sun</text><text x="262" y="46">cloud</text><text x="332" y="46" font-weight="600">rain</text><text x="402" y="46">rain</text><text x="472" y="46">storm</text><text x="542" y="46">rain</text><text x="612" y="46">cloud</text>
    <text x="122" y="105" font-size="10">img</text><text x="192" y="105" font-size="10">img</text><text x="262" y="105" font-size="10">img</text><text x="332" y="105" font-size="10" font-weight="600">img</text><text x="402" y="105" font-size="10">img</text><text x="472" y="105" font-size="10">img</text><text x="542" y="105" font-size="10">img</text><text x="612" y="105" font-size="10">img</text>
    <text x="122" y="166">"sunny"</text><text x="192" y="166">"sunny"</text><text x="262" y="166">"cloudy"</text><text x="332" y="166" font-weight="600">"rainy"</text><text x="402" y="166">"rainy"</text><text x="472" y="166">"stormy"</text><text x="542" y="166">"rainy"</text><text x="612" y="166">"cloudy"</text>
    <text x="332" y="186" font-size="11">window |t − t′| ≤ 1 around t = 4</text>
  </g>
</svg>
<figcaption>One world, two bijective views of it. Observations inside a time window co-occur. Because each view is a relabelling of the events, the co-occurrence statistics of images, of words and of events are the same table.</figcaption>
</figure>

## 3. Co-occurrence and pointwise mutual information

Two observations **co-occur** if they appear within $$T_{\text{window}}$$ steps of each other. The co-occurrence distribution is

$$
P_{\text{coor}}(x_a, x_b) \;\propto \sum_{(t, t')\,:\,\lvert t - t'\rvert \le T_{\text{window}}} \Pr(X_t = x_a,\; X_{t'} = x_b).
$$

It is symmetric, because every pair $$(t, t')$$ in the sum comes with $$(t', t)$$. Its marginal is $$P(x) = \sum_{x'} P_{\text{coor}}(x, x')$$ (App. F.1). Comparing the joint with the product of the marginals gives the PMI kernel:

<div class="box def" markdown="1">
<p class="box-title">The PMI kernel</p>

$$
K_{\text{PMI}}(x_a, x_b) = \log\frac{P_{\text{coor}}(x_a, x_b)}{P(x_a)\,P(x_b)} = \log\frac{P_{\text{coor}}(x_a \mid x_b)}{P(x_a)} .
$$

It is positive when the two co-occur more often than chance, zero when they are independent, and negative when they co-occur less often than chance. The second form, used in eq. 4 of the paper, follows from $$P_{\text{coor}}(x_a \mid x_b) = P_{\text{coor}}(x_a, x_b)/P(x_b)$$.
</div>

## 4. A contrastive learner recovers PMI

Train a model to classify pairs:

- **positive pairs** $$(x, x^+)$$, sampled from $$P_{\text{coor}}$$ (two observations close in time);
- **negative pairs** $$(x, x^-)$$, two independent samples from the marginal $$P$$.

The model scores a pair with $$g(x_a, x_b) \in \R$$; in the PRH, $$g$$ is the kernel $$\langle f(x_a), f(x_b)\rangle$$. With $$p_{\text{pos}}$$ the fraction of positive pairs and $$\sigma(u) = 1/(1+e^{-u})$$, the **binary NCE loss** is (App. F.1, eq. 20):

$$
\mathcal L(g) = p_{\text{pos}}\;\E_{(x, x^+)\sim P_{\text{coor}}}\big[-\log\sigma(g(x, x^+))\big] + (1 - p_{\text{pos}})\;\E_{x, x^- \sim P}\big[-\log\sigma(-g(x, x^-))\big].
$$

**Step 1: write the loss pair by pair.** Collect the probability that pair $$(a, b)$$ appears as a positive or as a negative:

$$
\mathcal L(g) = \sum_{a, b}\Big[\,A_{ab}\,\big(-\log\sigma(g_{ab})\big) + B_{ab}\,\big(-\log\sigma(-g_{ab})\big)\Big],
\qquad A_{ab} = p_{\text{pos}}\,P_{\text{coor}}(a,b),\quad B_{ab} = (1 - p_{\text{pos}})\,P(a)P(b).
$$

If $$g$$ can take any value on each pair, every term can be minimized on its own.

**Step 2: minimize one term.** Using $$\frac{d}{du}\big[-\log\sigma(u)\big] = -(1 - \sigma(u))$$ and $$\frac{d}{du}\big[-\log\sigma(-u)\big] = \sigma(u)$$, the derivative with respect to $$g_{ab}$$ is

$$
-A_{ab}\,(1 - \sigma(g_{ab})) + B_{ab}\,\sigma(g_{ab}) = (A_{ab} + B_{ab})\,\sigma(g_{ab}) - A_{ab} .
$$

It is zero when $$\sigma(g_{ab}) = A_{ab}/(A_{ab} + B_{ab})$$. The second derivative, $$(A_{ab} + B_{ab})\,\sigma(1-\sigma)$$, is positive, so this is the unique minimum. Inverting the sigmoid, $$\sigma(u) = q \iff u = \log\frac{q}{1-q}$$, gives

$$
g^\star(a, b) = \log\frac{A_{ab}}{B_{ab}}
= \underbrace{\log\frac{P_{\text{coor}}(a, b)}{P(a)P(b)}}_{K_{\text{PMI}}(a,b)} + \underbrace{\log\frac{p_{\text{pos}}}{1 - p_{\text{pos}}}}_{c} .
$$

**Step 3: read it.** $$A_{ab}/(A_{ab}+B_{ab})$$ is the posterior probability that the pair $$(a, b)$$ is positive, so $$g^\star$$ is the log-odds of "positive", as the paper writes in eq. 3. Up to the constant $$c$$, those log-odds are the PMI.

<div class="box result" markdown="1">
<p class="box-title">Result (Huh et al., eq. 3–5 and App. F.1)</p>
The Bayes-optimal score of a binary NCE learner is $$g^\star = K_{\text{PMI}} + c$$, with $$c = \log\frac{p_{\text{pos}}}{1 - p_{\text{pos}}}$$.
</div>

**The InfoNCE version.** SimCLR-style learners use InfoNCE instead: one anchor $$x$$, one positive and $$K$$ negatives, and a softmax over the scores $$e^{g(x, \cdot)/\tau}$$ of the $$K + 1$$ candidates (eq. 26). The loss is a cross-entropy, so it is minimized when the softmax equals the true posterior probability that candidate $$i$$ is the positive. By Bayes' rule that posterior is

$$
\Pr(i \text{ is positive}) \;\propto\; P_{\text{coor}}(x_i \mid x)\prod_{j \ne i} P(x_j) \;\propto\; \frac{P_{\text{coor}}(x_i \mid x)}{P(x_i)},
$$

since the product over all $$j$$ is the same for every $$i$$. With $$\tau = 1$$, matching the softmax to it gives $$e^{g(x, x_i)} \propto P_{\text{coor}}(x_i\mid x)/P(x_i)$$, where the proportionality constant may depend on the anchor $$x$$. Taking logs:

$$
g^\star(x_a, x_b) = K_{\text{PMI}}(x_a, x_b) + c_X(x_a) \qquad \text{(eq. 29–30)} .
$$

For $$\tau \ne 1$$ the result is PMI up to an offset and a scale.

**Why the offset is a constant.** In the PRH, $$g$$ is a kernel, $$g(x_a, x_b) = \langle f(x_a), f(x_b)\rangle$$, which is symmetric. $$K_{\text{PMI}}$$ is symmetric too. So for every pair,

$$
c_X(x_a) = g(x_a, x_b) - K_{\text{PMI}}(x_a, x_b) = g(x_b, x_a) - K_{\text{PMI}}(x_b, x_a) = c_X(x_b),
$$

and the offset is the same for every input: $$c_X(x_a) = c_X$$ (the argument right after eq. 5).

## 5. Can a dot product equal PMI?

So far $$g$$ could be any function of the pair. The PRH learner is restricted to $$g = \langle f(x_a), f(x_b)\rangle$$, a Gram matrix, and Gram matrices are positive semidefinite (PSD). Conversely, every PSD matrix is a Gram matrix: if $$M = U\Lambda U^\top$$ with $$\Lambda \ge 0$$, the rows of $$F = U\Lambda^{1/2}$$ satisfy $$FF^\top = M$$. So:

$$
\text{there is an } f \text{ with } \langle f(x_a), f(x_b)\rangle = K_{\text{PMI}}(x_a, x_b) + c \iff K_{\text{PMI}} + c\,\mathbf 1\mathbf 1^\top \text{ is PSD}.
$$

The paper (App. F.2, Prop. F.1) gives a sufficient condition. Suppose:

- the off-diagonal entries of $$K_{\text{PMI}}$$ are all non-positive and lie in a narrow band $$[\log\rho_{\min},\; \log\rho_{\min} + \delta]$$;
- the diagonal is large enough: $$P_{\text{coor}}(z_i \mid z_i)/P_{\text{coor}}(z_i) \ge e^{N\delta}\rho_{\min}$$ for every state $$i$$.

Then a constant $$C$$ exists that makes $$K_{\text{PMI}} + C$$ **diagonally dominant**, and therefore PSD. In words: every event co-occurs with itself much more than with others, and the other events are roughly interchangeable. The paper calls the condition "somewhat strict", and notes that exact representation is not necessary for convergence (Remark F.2).

## 6. From observations back to the world

A bijection only relabels events, and relabelling does not change probabilities:

$$
P_{\text{coor}}(x_a, x_b) = P_{\text{coor}}(z_a, z_b), \qquad K_{\text{PMI}}(x_a, x_b) = K_{\text{PMI}}(z_a, z_b).
$$

The same holds for every other bijective modality $$Y$$. Combining with section 4 (eq. 7–8):

<div class="box result" markdown="1">
<p class="box-title">The PRH convergence argument (Huh et al., Sec. 4.2)</p>

$$
K_{\text{PMI}}(z_a, z_b) = \langle f_X(x_a), f_X(x_b)\rangle - c_X = \langle f_Y(y_a), f_Y(y_b)\rangle - c_Y .
$$

Optimal contrastive learners of any bijective modality have the same kernel, the PMI of the world's events, up to a constant. In the paper's words: "find an embedding in which similarity equals PMI".
</div>

Two consequences connect back to the earlier posts:

- **The alignment is perfect.** Centering removes constants: $$H(K + c\,\mathbf 1\mathbf 1^\top)H = HKH$$, because $$H\mathbf 1 = 0$$. So the CKA of [part 1](/blog/2026/prh-jepa-1-what-prh-claims/) between the two kernels is exactly 1. Squared distances, $$K_{aa} + K_{bb} - 2K_{ab}$$, are unchanged by the constant too, so mutual nearest neighbours agree.
- **The embeddings agree up to a rotation.** If two embedding matrices of the same width have the same Gram matrix, $$F_XF_X^\top = F_YF_Y^\top$$, then $$F_Y = F_XQ$$ for some $$Q \in O(k)$$. This is the "up to rotation" from [part 0, §4](/blog/2026/prh-jepa-0-toolkit/), and it is the form the theorem of post 8 will take.

## 7. Worked example: four kinds of weather

Weather follows a Markov chain over four states, sun, cloud, rain and storm. Observations co-occur if they are at most one day apart ($$T_{\text{window}} = 1$$), so

$$
P_{\text{coor}} \propto \diag(s) + \diag(s)M + \big(\diag(s)M\big)^\top ,
$$

where $$M$$ is the transition matrix and $$s$$ its stationary distribution. The three terms come from the pairs at offsets $$t' = t$$, $$t' = t+1$$ and $$t' = t-1$$. With the transition matrix in the code below, $$s = (0.35,\, 0.29,\, 0.26,\, 0.10)$$ and

$$
K_{\text{PMI}} = \begin{pmatrix}
0.83 & -0.76 & -1.61 & -2.17\\
-0.76 & 0.77 & -0.41 & -1.09\\
-1.61 & -0.41 & 0.90 & 0.02\\
-2.17 & -1.09 & 0.02 & 1.79
\end{pmatrix}
\quad(\text{sun, cloud, rain, storm}).
$$

Relative to chance, sun and storm are the rarest neighbours, so their PMI is the most negative. Rain and storm are neighbours about as often as chance predicts, so theirs is about 0.

**The constant decides whether PMI is representable.** The eigenvalues of $$K_{\text{PMI}} + c$$ are $$(-2.16,\, 0.87,\, 1.62,\, 3.97)$$ at $$c = 0$$, and all positive at $$c = 1$$. Binary NCE sets $$c = \log\frac{p_{\text{pos}}}{1-p_{\text{pos}}}$$, so with $$p_{\text{pos}} = 0.75$$ we get $$c = \log 3 \approx 1.10$$, which is enough.

**Two learners, two modalities.** We train two binary-NCE learners by gradient descent on the exact loss, with embedding dimension $$k = 4$$:

- the "image" learner sees the states in their original order;
- the "word" learner sees them in a different order, a different bijection;
- each starts from its own random initialization.

<div class="box example" markdown="1">
<p class="box-title">Result</p>
Both learned kernels equal $$K_{\text{PMI}} + \log 3$$ to two decimals. Their embedding coordinates differ by up to 2.5, but after the best Procrustes rotation the difference is below $$10^{-15}$$.

Two variations show where the argument bends:

- With $$p_{\text{pos}} = 0.5$$ ($$c = 0$$, so the target is not PSD), the learned kernels miss $$K_{\text{PMI}}$$ by up to 1.36. Yet the two learners still agree exactly with each other: they solve the same problem written in different coordinates.
- With $$k = 1$$, ten random initializations end in **three different** local minima (losses 0.546, 0.562 and 0.573), and two learners can disagree. With $$k = 2$$ or $$k = 4$$, all ten runs reach the same loss.
</div>

```python
import numpy as np
M = np.array([[.70,.20,.08,.02], [.25,.45,.25,.05], [.10,.30,.45,.15], [.05,.15,.40,.40]])
w, v = np.linalg.eig(M.T); s = np.real(v[:, w.real.argmax()]); s /= s.sum()
J = np.diag(s) + np.diag(s) @ M + (np.diag(s) @ M).T
Pc = J / J.sum(); P = Pc.sum(1)                    # co-occurrence and its marginal
K_pmi = np.log(Pc / np.outer(P, P))

def train(perm, seed, p_pos=0.75, k=4, steps=20000, lr=2.0):
    A = p_pos * Pc[np.ix_(perm, perm)]            # this learner sees relabelled inputs
    B = (1 - p_pos) * np.outer(P[perm], P[perm])
    F = np.random.default_rng(seed).normal(0, .1, (4, k))
    for _ in range(steps):
        sig = 1 / (1 + np.exp(-F @ F.T))
        F -= lr * 2 * ((A + B) * sig - A) @ F     # gradient of the binary NCE loss
    return F[np.argsort(perm)]                     # rows back in world order

F_img, F_txt = train([0, 1, 2, 3], seed=1), train([2, 0, 3, 1], seed=2)
print(np.round(F_img @ F_img.T - (K_pmi + np.log(3)), 3))     # ~0
U, _, Vt = np.linalg.svd(F_txt.T @ F_img)                     # Procrustes
print(np.abs(F_img - F_txt @ (U @ Vt)).max())                 # ~1e-15
```

The gradient line follows from section 4: $$\partial\mathcal L/\partial g_{ab} = (A_{ab}+B_{ab})\sigma(g_{ab}) - A_{ab}$$, and with $$g = FF^\top$$ the chain rule gives $$\partial\mathcal L/\partial F = 2\,G F$$, where $$G$$ is that symmetric matrix of derivatives.

The $$k = 1$$ run is a toy version of the **Capacity Hypothesis** from section 1. With too little capacity, the loss landscape has several minima, and "the same objective" no longer means "the same solution".

## 8. What the argument assumes

Each assumption below is one the paper states or that the derivation needs. The ones marked *(paper)* are discussed in the paper's Sec. 6 or App. F.

- **Bijective observations** *(paper)*. The argument "only strictly holds for bijective projections of $$Z$$". Lossy or stochastic observations break it: no caption fully determines a photograph. The paper's proposed refinement: models converge when inputs carry enough information and models have enough capacity; otherwise alignment is capped by the mutual information between the inputs. Fig. 9 supports this: denser captions align better with vision.
- **Shared co-occurrence.** Both modalities must see the *same* $$P_{\text{coor}}$$ over events, with the same window and the same events. Two modalities that define "together" differently have different PMI kernels. This is exactly the "shared positive pairs" assumption that the JEPA theorem of post 8 makes explicit, and that post 9 relaxes.
- **Optimal learners.** The derivation uses the Bayes-optimal $$g$$. That needs enough data, and an optimizer that finds the global minimum. The $$k = 1$$ example shows the second can fail.
- **A contrastive objective.** The derivation covers binary NCE and InfoNCE. For other learners, such as masked or autoregressive ones, the paper relies on empirical evidence (Sec. 6). Post 9 shows that next-token prediction behaves quite differently.
- **Representability** *(paper)*. Exact equality needs $$K_{\text{PMI}} + c$$ to be PSD (Prop. F.1). Otherwise, as the $$p_{\text{pos}} = 0.5$$ example shows, learners may still agree with each other but not with PMI.

The paper's other limitations are less mathematical: not every modality shows convergence yet (robotics); the community's own preferences may push models to look alike; and special-purpose systems may not need a model of reality at all.

**A real-data check.** The paper's color study (Fig. 8, App. D) builds the PMI of pixel colors that appear within 4 pixels of each other in CIFAR-10. It embeds that PMI in 3D with multidimensional scaling, and compares the result with the CIELAB perceptual color space and with color-word embeddings from two language models (SimCSE and RoBERTa). All four layouts look roughly the same.

## What to carry forward

- **The PRH's candidate for "the" representation is a kernel:** the PMI of co-occurring events, which is the same for every bijective modality.
- **Agreement and correctness are different things.** Two learners solving the same problem in different coordinates agree with each other, up to rotation, even when neither recovers PMI exactly. This is the core idea of the JEPA proof in post 8.
- **The hidden assumption is shared positive pairs.** Everything works because both modalities define "co-occur" over the same events. The JEPA work replaces "co-occurrence" with "positive pairs" and asks what happens when the modalities' positive pairs differ.

<div class="box notation" markdown="1">
<p class="box-title">Notation in this post</p>

| Symbol | Meaning |
|---|---|
| $$f^\star, \mathcal L, \mathcal F, \mathcal R$$ | trained model, objective, function class, regularizer |
| $$z_t$$, $$T$$ | world event at time $$t$$, length of the sequence |
| $$\mathrm{obs}_X$$, $$x_t$$ | bijective observation function, observation in modality $$X$$ |
| $$T_{\text{window}}$$ | co-occurrence window |
| $$P_{\text{coor}}$$, $$P$$ | co-occurrence distribution, its marginal |
| $$K_{\text{PMI}}$$ | pointwise mutual information kernel |
| $$g$$, $$\sigma$$ | pair score, sigmoid |
| $$p_{\text{pos}}$$, $$c$$ | fraction of positive pairs, constant offset $$\log\frac{p_{\text{pos}}}{1-p_{\text{pos}}}$$ |
| $$A_{ab}, B_{ab}$$ | probability that $$(a,b)$$ is drawn as a positive / as a negative |
| $$c_X$$, $$\tau$$ | per-modality offset, InfoNCE temperature |
| $$M$$, $$s$$ | transition matrix and stationary distribution (example) |
</div>

Next: how big is an alignment of 0.16 really? Post 3 derives the chance level of mutual nearest neighbours, and how scores move with $$N$$, $$\kappa$$ and width.
