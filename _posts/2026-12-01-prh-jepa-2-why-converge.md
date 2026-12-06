---
title: "PRH and JEPA, part 2: why would representations converge?"
description: "The Platonic Representation Hypothesis gives one precise reason for convergence: a contrastive learner trained on co-occurrences learns the pointwise mutual information of the world, whatever modality it reads. The derivation step by step, its assumptions, and a toy world where two learners provably agree."
tags: [JEPA, Representation learning, Math notes]
math: true
---

{% include series-prh-jepa.html current=2 %}

[Part 1](/blog/2026/prh-jepa-1-what-prh-claims/) showed *how* the Platonic Representation Hypothesis measures agreement between models. This post asks *why* models would agree at all. The paper gives two answers:

- **An informal answer:** three pressures that leave fewer and fewer good solutions as models grow.
- **A precise answer:** a model trained to tell "things that appear together" from "random pairs" ends up measuring similarity with one specific formula, the **pointwise mutual information** (PMI) of the world. That formula does not depend on whether the model reads images or text, so two such models must agree.

We derive the precise answer step by step, list what it assumes, and check it in a small world with four kinds of weather.

**The story of this post in one paragraph.** Suppose an image model and a text model both learn by telling pairs that really appeared together from random pairs. The best way to play that game is to score each pair by how much more often the two things appear together than chance would predict: the PMI. If images and captions are just two names for the same world events, their PMI tables are the same table. So the two models must end up with the same similarity table, and their embeddings differ only by a rotation. The catch, and the thread to follow, is what this needs: both modalities must agree on **which things go together** (shared positive pairs), and each observation must be a perfect renaming of an event. Part 8 proves a JEPA version of this argument, and part 9 asks what happens when the positive pairs differ.

<!--more-->

The source is Huh et al., [*The Platonic Representation Hypothesis*](https://arxiv.org/abs/2405.07987), Sections 3, 4 and 6 and Appendix F. Notation follows [part 0](/blog/2026/prh-jepa-0-toolkit/).

**Code:** every number in this post comes from [`post2_pmi.py`](https://github.com/luumsk/luumsk.github.io/blob/main/assets/code/prh-jepa/post2_pmi.py) (NumPy only, runs in a few seconds).

**One analogy for the whole post.** Two people keep a diary of the same weather, day after day. One keeps it in photos, the other in words. The question of this post is why two models, each reading one diary, would learn the same thing.

## 1. Three pressures toward one solution

Training a model means searching for the best function in a large set of candidates. The paper writes this search as (Sec. 3):

$$
f^\star = \arg\min_{f \in \mathcal F}\; \E_{x\sim\text{dataset}}\big[\mathcal L(f, x)\big] + \mathcal R(f).
$$

In words: among all functions $$f$$ the architecture can express, pick the one with the smallest average loss on the data, plus a penalty. The three ingredients are:

- $$\mathcal L$$, the **training objective**: the loss, which says what counts as a good answer.
- $$\mathcal F$$, the **function class**: every function the architecture can represent. A bigger model has a bigger $$\mathcal F$$.
- $$\mathcal R$$, **regularization**: a preference for some solutions over others. It can be explicit (weight decay) or implicit (what gradient descent tends to find).

The paper attaches one hypothesis to each ingredient:

<div class="box def" markdown="1">
<p class="box-title">Three hypotheses (Huh et al., Sec. 3)</p>
- **Multitask scaling** (objective and data). Each task, and each data point, rules out some candidate functions. A function that solves $$N$$ tasks also solves any $$M < N$$ of them, so fewer functions survive as tasks are added. With enough data, doing well on the training set (the *empirical risk*, $$\E_{x\sim\text{dataset}}$$) also means doing well on the real world (the *population risk*, $$\E_{x\sim\text{reality}}$$).
- **Capacity** (function class). If one best representation exists, a larger model is more likely to be able to express it. So bigger models are more likely to find the same solution.
- **Simplicity bias** (regularization). Deep networks prefer simple solutions, and bigger networks prefer them even more. So among the many functions that fit the data, large models tend to land on the same simple one.

</div>

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
Think of a puzzle with more and more clues. Every new clue (task or data point) rules out some answers, until very few fit them all. A bigger model can try more candidate answers, so it is more likely to find one that fits. And when several still fit, a preference for simple answers breaks the tie in the same way for every model.

</div>

These are hypotheses, not theorems. They explain why the set of good solutions might shrink, but not what the last remaining solution looks like. Section 4 of the paper offers one concrete answer, which it calls "one concrete candidate for the form of the platonic representation; other candidates could be arrived at from other modeling assumptions". The rest of this post works through it.

## 2. An idealized world

To get a precise answer, the paper simplifies the world a lot.

<div class="box def" markdown="1">
<p class="box-title">The idealized world (Huh et al., Sec. 4.1)</p>
- The world is a sequence of $$T$$ discrete **events** $$z_1, \dots, z_T$$, one per time step, drawn from some unknown distribution.
- Each modality sees each event through a **bijective, deterministic** observation function: an image $$x_t = \mathrm{obs}_X(z_t)$$, a caption $$y_t = \mathrm{obs}_Y(z_t)$$.

</div>

**Deterministic** means the same event always gives the same observation. **Bijective** means the mapping is one-to-one in both directions: two different events never look the same, and every observation belongs to exactly one event. So an observation is just the event under another name. Nothing is lost and nothing is added. This assumption carries most of the argument below.

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
In the two diaries, every rainy day gets the same rain photo and the word "rainy", and no two kinds of weather share a photo or a word. Each diary is the weather under another name: nothing lost, nothing added. So any count about the weather, such as how often rain follows cloud, is the same in both diaries.

</div>

A footnote in the paper offers a looser reading: an "event" can be anything that indexes observations, and the joint distribution of these indices is itself "the platonic reality".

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
<figcaption>One world, seen two ways. Observations inside the same time window "co-occur". Because each view is just the events under another name, images, words and events all have the same co-occurrence statistics.</figcaption>
</figure>

## 3. Co-occurrence and pointwise mutual information

**Co-occurrence.** Two observations **co-occur** if they appear within $$T_{\text{window}}$$ time steps of each other. Counting how often each pair co-occurs, and normalizing the counts into probabilities, gives the co-occurrence distribution:

$$
P_{\text{coor}}(x_a, x_b) \;\propto \sum_{(t, t')\,:\,\lvert t - t'\rvert \le T_{\text{window}}} \Pr(X_t = x_a,\; X_{t'} = x_b).
$$

The symbol $$\propto$$ means "proportional to": we normalize afterwards so the probabilities sum to 1. The distribution is **symmetric** ($$P_{\text{coor}}(a, b) = P_{\text{coor}}(b, a)$$), because whenever $$(t, t')$$ is in the sum, so is $$(t', t)$$. Its **marginal** $$P(x) = \sum_{x'} P_{\text{coor}}(x, x')$$ is how often $$x$$ appears at all (App. F.1).

**PMI.** The question that matters is not "how often do $$a$$ and $$b$$ appear together?", but "how much *more* often than if they were unrelated?". If $$a$$ and $$b$$ were independent, they would appear together with probability $$P(a)P(b)$$. Comparing the real joint probability with that baseline gives:

<div class="box def" markdown="1">
<p class="box-title">The PMI kernel</p>

$$
K_{\text{PMI}}(x_a, x_b) = \log\frac{P_{\text{coor}}(x_a, x_b)}{P(x_a)\,P(x_b)} = \log\frac{P_{\text{coor}}(x_a \mid x_b)}{P(x_a)} .
$$

- **Positive:** $$a$$ and $$b$$ appear together more often than chance (sun and cloud).
- **Zero:** they are independent; seeing one tells you nothing about the other.
- **Negative:** they appear together less often than chance (sun and storm).

The second form, used in eq. 4 of the paper, follows from $$P_{\text{coor}}(x_a \mid x_b) = P_{\text{coor}}(x_a, x_b)/P(x_b)$$. It reads: how much does seeing $$x_b$$ raise the probability of $$x_a$$?

</div>

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
"Umbrella" and "rain" appear together far more often than chance would predict, so their PMI is high. "The" appears next to everything, so it co-occurs with "rain" very often, yet its PMI with "rain" is about 0: it is common, not related. PMI corrects for how popular each item is.

</div>

## 4. A contrastive learner recovers PMI

We want to know what similarity a *perfect* contrastive learner ends up with. The answer will turn out to be a formula about the world alone, which is why it cannot depend on the modality.

**The learner.** A **contrastive learner** is trained on a simple game: here are two observations, did they really appear together, or were they paired at random?

- **Positive pairs** $$(x, x^+)$$ really co-occurred: they are drawn from $$P_{\text{coor}}$$.
- **Negative pairs** $$(x, x^-)$$ are two independent draws from $$P$$, so any match is by chance.

The model gives each pair a score $$g(x_a, x_b) \in \R$$: high means "probably positive". In the PRH the score is the kernel, $$g(x_a, x_b) = \langle f(x_a), f(x_b)\rangle$$, so the score *is* the model's similarity.

**The loss.** Let $$p_{\text{pos}}$$ be the fraction of pairs that are positive, and $$\sigma(u) = 1/(1+e^{-u})$$ the **sigmoid**, which turns a score into a probability between 0 and 1. The **binary NCE loss** (noise-contrastive estimation, App. F.1, eq. 20) is the usual cross-entropy for this yes/no game:

$$
\mathcal L(g) = p_{\text{pos}}\;\E_{(x, x^+)\sim P_{\text{coor}}}\big[-\log\sigma(g(x, x^+))\big] + (1 - p_{\text{pos}})\;\E_{x, x^- \sim P}\big[-\log\sigma(-g(x, x^-))\big].
$$

The first term punishes low scores on real pairs, and the second punishes high scores on random pairs. Now we find the best possible score.

**Step 1: split the loss into one term per pair.** For a pair of values $$(a, b)$$, let $$A_{ab}$$ be the probability that it is drawn as a positive pair, and $$B_{ab}$$ the probability that it is drawn as a negative pair:

$$
\mathcal L(g) = \sum_{a, b}\Big[\,A_{ab}\,\big(-\log\sigma(g_{ab})\big) + B_{ab}\,\big(-\log\sigma(-g_{ab})\big)\Big],
\qquad A_{ab} = p_{\text{pos}}\,P_{\text{coor}}(a,b),\quad B_{ab} = (1 - p_{\text{pos}})\,P(a)P(b).
$$

Assume for now that the score of each pair can be chosen freely. Then each term can be minimized separately.

**Step 2: minimize one term.** Using $$\frac{d}{du}\big[-\log\sigma(u)\big] = -(1 - \sigma(u))$$ and $$\frac{d}{du}\big[-\log\sigma(-u)\big] = \sigma(u)$$, the derivative with respect to $$g_{ab}$$ is

$$
-A_{ab}\,(1 - \sigma(g_{ab})) + B_{ab}\,\sigma(g_{ab}) = (A_{ab} + B_{ab})\,\sigma(g_{ab}) - A_{ab} .
$$

It is zero when $$\sigma(g_{ab}) = A_{ab}/(A_{ab} + B_{ab})$$. The second derivative, $$(A_{ab} + B_{ab})\,\sigma(1-\sigma)$$, is positive, so this point is the one and only minimum. Undoing the sigmoid, $$\sigma(u) = q \iff u = \log\frac{q}{1-q}$$, gives

$$
g^\star(a, b) = \log\frac{A_{ab}}{B_{ab}}
= \underbrace{\log\frac{P_{\text{coor}}(a, b)}{P(a)P(b)}}_{K_{\text{PMI}}(a,b)} + \underbrace{\log\frac{p_{\text{pos}}}{1 - p_{\text{pos}}}}_{c} .
$$

**Step 3: interpret it.** $$A_{ab}/(A_{ab}+B_{ab})$$ is the probability that the pair $$(a, b)$$ is a real one. So the best score $$g^\star$$ is the **log-odds** that the pair is real ($$\log\frac{q}{1-q}$$ for a probability $$q$$), which is how the paper writes it in eq. 3. And those log-odds are the PMI, plus a constant $$c$$ that depends only on how many positives we show.

<div class="box result" markdown="1">
<p class="box-title">Result (Huh et al., eq. 3–5 and App. F.1)</p>
The best possible score of a binary NCE learner is $$g^\star = K_{\text{PMI}} + c$$, with $$c = \log\frac{p_{\text{pos}}}{1 - p_{\text{pos}}}$$. In plain words: a learner that only learns to spot real pairs ends up measuring similarity as PMI.

</div>

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
Shown two diary pages, the learner must say whether they come from neighbouring days or were drawn at random. The most useful clue is: how much more often do these two kinds of weather sit side by side than chance would predict? That clue is exactly PMI. A learner that plays the game as well as possible is forced to discover it, without ever being told about PMI.

</div>

**The InfoNCE version.** SimCLR-style learners play a slightly different game, called InfoNCE (eq. 26). They are shown one anchor $$x$$ and $$K + 1$$ candidates: one real partner and $$K$$ random ones. They must pick the real partner, using a softmax over the scores $$e^{g(x, \cdot)/\tau}$$, where $$\tau$$ is a temperature. The loss is a cross-entropy, so it is smallest when the softmax equals the true probability that candidate $$i$$ is the real partner. Bayes' rule gives that probability:

$$
\Pr(i \text{ is the partner}) \;\propto\; P_{\text{coor}}(x_i \mid x)\prod_{j \ne i} P(x_j) \;\propto\; \frac{P_{\text{coor}}(x_i \mid x)}{P(x_i)}.
$$

The second step divides by the product of all $$P(x_j)$$, which is the same for every $$i$$. With $$\tau = 1$$, matching the softmax to this gives $$e^{g(x, x_i)} \propto P_{\text{coor}}(x_i\mid x)/P(x_i)$$. Here the proportionality constant may depend on the anchor $$x$$. Taking logs:

$$
g^\star(x_a, x_b) = K_{\text{PMI}}(x_a, x_b) + c_X(x_a) \qquad \text{(eq. 29–30)} .
$$

For $$\tau \ne 1$$ the result is PMI up to an offset and a scale factor.

**Why the offset is a single constant.** The InfoNCE result allows a different offset $$c_X(x_a)$$ for every input. But in the PRH the score is a kernel, $$g(x_a, x_b) = \langle f(x_a), f(x_b)\rangle$$, and a kernel is symmetric: swapping the two inputs changes nothing. $$K_{\text{PMI}}$$ is symmetric too. So for every pair,

$$
c_X(x_a) = g(x_a, x_b) - K_{\text{PMI}}(x_a, x_b) = g(x_b, x_a) - K_{\text{PMI}}(x_b, x_a) = c_X(x_b).
$$

Every input has the same offset, so $$c_X(x_a) = c_X$$ is one number (the argument right after eq. 5).

## 5. Can a dot product equal PMI?

Up to now the score of each pair could be anything. But in the PRH the score must be a dot product of embeddings, $$g = \langle f(x_a), f(x_b)\rangle$$, and that is a real restriction.

A matrix of dot products (a Gram matrix) is always **positive semidefinite** (PSD): it has no negative eigenvalues. The reverse is also true: every PSD matrix is a matrix of dot products. If $$M = U\Lambda U^\top$$ with all eigenvalues $$\Lambda \ge 0$$, the rows of $$F = U\Lambda^{1/2}$$ are embeddings with $$FF^\top = M$$. So:

$$
\text{there is an } f \text{ with } \langle f(x_a), f(x_b)\rangle = K_{\text{PMI}}(x_a, x_b) + c \iff K_{\text{PMI}} + c\,\mathbf 1\mathbf 1^\top \text{ is PSD}.
$$

The paper gives a sufficient condition (App. F.2, Prop. F.1):

- the off-diagonal PMI values (different events) are all zero or negative, and lie in a narrow band $$[\log\rho_{\min},\; \log\rho_{\min} + \delta]$$;
- the diagonal values (each event with itself) are large enough: $$P_{\text{coor}}(z_i \mid z_i)/P_{\text{coor}}(z_i) \ge e^{N\delta}\rho_{\min}$$ for every event $$i$$.

Under these conditions, adding a suitable constant $$C$$ makes the matrix **diagonally dominant**: each diagonal entry is larger than the sum of the absolute values of the other entries in its row. Such a matrix is PSD. In plain words: every event co-occurs with itself much more than with any other, and the other events are all roughly equally unrelated. The paper calls this condition "somewhat strict", and notes that exact equality is not needed for models to converge (Remark F.2).

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
Not every table of similarities can be drawn as points in space. Distances between cities, for example, must satisfy the triangle inequality, or no map can show them. "PSD" is the matching consistency condition for a table of dot products. The constant $$c$$ makes every pair a bit more similar, which can turn an impossible table into a drawable one.

</div>

## 6. From observations back to the world

Since a bijection only renames events, it does not change any probability:

$$
P_{\text{coor}}(x_a, x_b) = P_{\text{coor}}(z_a, z_b), \qquad K_{\text{PMI}}(x_a, x_b) = K_{\text{PMI}}(z_a, z_b).
$$

The same is true for every other bijective modality $$Y$$. Combining this with section 4 (eq. 7–8):

<div class="box result" markdown="1">
<p class="box-title">The PRH convergence argument (Huh et al., Sec. 4.2)</p>

$$
K_{\text{PMI}}(z_a, z_b) = \langle f_X(x_a), f_X(x_b)\rangle - c_X = \langle f_Y(y_a), f_Y(y_b)\rangle - c_Y .
$$

In plain words: a perfect contrastive learner on images and a perfect contrastive learner on text both measure similarity as the PMI of the world's events, up to a constant. The paper's summary: "find an embedding in which similarity equals PMI".

</div>

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
The photo-diary model and the word-diary model answer the same question, "which kinds of weather sit side by side?", about the same weather. There is only one correct answer, so both must give it, each written in its own coordinates. Their similarity tables then match, and the embeddings differ only by a rotation.

</div>

Two consequences tie back to the earlier posts:

- **The alignment is perfect.** Centering removes constants: $$H(K + c\,\mathbf 1\mathbf 1^\top)H = HKH$$, because $$H\mathbf 1 = 0$$. So the CKA from [part 1](/blog/2026/prh-jepa-1-what-prh-claims/) between the two kernels is exactly 1. Squared distances, $$K_{aa} + K_{bb} - 2K_{ab}$$, don't change either (the constant cancels), so the nearest neighbours agree too.
- **The embeddings agree up to a rotation.** If two embedding matrices of the same width have the same Gram matrix, $$F_XF_X^\top = F_YF_Y^\top$$, then $$F_Y = F_XQ$$ for some rotation $$Q \in O(k)$$. The two models arrange the points identically and only point the axes in different directions. This is the "up to rotation" of [part 0, §4](/blog/2026/prh-jepa-0-toolkit/), and it is exactly what the theorem of post 8 will state.

## 7. Worked example: four kinds of weather

The weather each day is sun, cloud, rain or storm, and tomorrow's weather depends only on today's: a **Markov chain** with transition matrix $$M$$ ($$M_{ab}$$ is the probability of going from $$a$$ to $$b$$). Over a long time each weather type occurs with a fixed frequency $$s$$, the **stationary distribution**. Two observations co-occur if they are at most one day apart ($$T_{\text{window}} = 1$$), so

$$
P_{\text{coor}} \propto \diag(s) + \diag(s)M + \big(\diag(s)M\big)^\top .
$$

The three terms count the pairs at offsets $$t' = t$$ (same day), $$t' = t+1$$ (next day) and $$t' = t-1$$ (previous day). With the transition matrix in the code below, $$s = (0.35,\, 0.29,\, 0.26,\, 0.10)$$ and

$$
K_{\text{PMI}} = \begin{pmatrix}
0.83 & -0.76 & -1.61 & -2.17\\
-0.76 & 0.77 & -0.41 & -1.09\\
-1.61 & -0.41 & 0.90 & 0.02\\
-2.17 & -1.09 & 0.02 & 1.79
\end{pmatrix}
\quad(\text{sun, cloud, rain, storm}).
$$

Compared with chance, sun and storm are the rarest neighbours, so their PMI is the most negative. Rain and storm are neighbours about as often as chance predicts, so their PMI is about 0.

**The constant decides whether a dot product can match PMI.** The eigenvalues of $$K_{\text{PMI}} + c$$ are $$(-2.16,\, 0.87,\, 1.61,\, 3.97)$$ at $$c = 0$$. One is negative, so PMI alone is not a matrix of dot products. At $$c = 1$$ all four are positive. Binary NCE sets $$c = \log\frac{p_{\text{pos}}}{1-p_{\text{pos}}}$$, so with $$p_{\text{pos}} = 0.75$$ we get $$c = \log 3 \approx 1.10$$, which is enough.

**Two learners, two modalities.** We train two binary-NCE learners by gradient descent on the exact loss, with embedding dimension $$k = 4$$:

- the "image" learner sees the four weather types in their original order;
- the "word" learner sees them in a different order, which plays the role of a different bijection;
- each starts from its own random initialization.

<div class="box example" markdown="1">
<p class="box-title">Result</p>
Both learned kernels equal $$K_{\text{PMI}} + \log 3$$ to two decimals. The raw embedding coordinates of the two learners differ by up to 2.5, but after the best rotation (Procrustes) they differ by less than $$10^{-15}$$: they are the same embedding, rotated.

Two variations show where the argument bends:

- **$$p_{\text{pos}} = 0.5$$**, so $$c = 0$$ and the target is not PSD. Now the learned kernels miss $$K_{\text{PMI}}$$ by up to 1.36. Yet the two learners still agree exactly with each other, because they solve the same problem under different names.
- **$$k = 1$$**, too little room. Ten random starts end in **three different** solutions (final losses 0.546, 0.562 and 0.573), so two learners can disagree. With $$k = 2$$ or $$k = 4$$, all ten runs reach the same loss.

</div>

The heart of the training code is three lines inside the loop:

```python
for _ in range(steps):
    sig = 1 / (1 + np.exp(-F @ F.T))   # sigma(g) for every pair, g = F F^T
    G = (A + B) * sig - A              # dL/dg for every pair (section 4, step 2)
    F = F - lr * 2 * G @ F             # chain rule: dL/dF = 2 G F
```

`F` holds one embedding per weather type, and `A` and `B` are the matrices $$A_{ab}$$ and $$B_{ab}$$ from section 4. The second line is the derivative we computed by hand, $$(A_{ab}+B_{ab})\sigma(g_{ab}) - A_{ab}$$. Since $$g = FF^\top$$, the chain rule turns it into the gradient for the embeddings, $$2\,GF$$. The [full script](https://github.com/luumsk/luumsk.github.io/blob/main/assets/code/prh-jepa/post2_pmi.py) builds the world, trains both learners, and runs the two variations.

The $$k = 1$$ run is a tiny version of the **Capacity Hypothesis** from section 1. With too little room, the loss has several valleys, and "the same objective" no longer means "the same solution".

## 8. What the argument assumes

Each assumption below is either stated in the paper (marked *paper*, from Sec. 6 or App. F) or needed by the derivation above.

- **Bijective observations** *(paper)*. The argument "only strictly holds for bijective projections of $$Z$$". Real observations lose information (no caption fully describes a photo) or are random (two photos of the same scene differ). The paper suggests a weaker version: models converge when their inputs carry enough information and the models are big enough. Otherwise, alignment is capped by the information the two inputs share. Fig. 9 supports this: longer, more detailed captions align better with vision.
- **Shared co-occurrence.** Both modalities must use the *same* notion of "appearing together": the same events and the same window. Two modalities that pair things differently have different PMI kernels. This is the "shared positive pairs" assumption that the JEPA theorem of post 8 states openly, and that post 9 relaxes.
- **Perfect learners.** The derivation uses the best possible $$g$$. That requires enough data, and an optimizer that reaches the global minimum. The $$k = 1$$ example shows the second can fail.
- **A contrastive objective.** The derivation covers binary NCE and InfoNCE only. For other learners, such as masked models or next-token predictors, the paper relies on experiments (Sec. 6). Post 9 shows that next-token prediction behaves quite differently.
- **Representability** *(paper)*. Exact equality needs $$K_{\text{PMI}} + c$$ to be PSD (Prop. F.1). Otherwise, as the $$p_{\text{pos}} = 0.5$$ example shows, learners may still agree with each other without matching PMI.

The paper's other limitations are less mathematical. Some modalities, such as robotics, show no convergence yet. Researchers' shared habits may make models look alike for social rather than scientific reasons. And special-purpose systems may not need a model of reality at all.

**A real-data check.** The paper's color study (Fig. 8, App. D) computes the PMI of pixel colors that appear within 4 pixels of each other in CIFAR-10 images. It turns that PMI into a 3D map of colors with multidimensional scaling, a method that places points so their distances match a given table. The map is then compared with the CIELAB color space, which is designed to match human color perception, and with color-word embeddings from two language models (SimCSE and RoBERTa). All four look roughly the same.

## What to carry forward

- **The PRH's candidate for "the" representation is a similarity measure:** the PMI of events that appear together. It is the same for every bijective modality.
- **Agreeing and being right are different.** Two learners solving the same problem under different names agree with each other, up to rotation, even when neither one matches PMI exactly. This is the key idea of the JEPA proof in post 8.
- **The hidden assumption is shared positive pairs.** Everything works because both modalities agree on which events "go together". The JEPA work replaces "co-occurrence" with "positive pairs", and asks what happens when the modalities' positive pairs differ.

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

Next: [how big is an alignment of 0.16 really?](/blog/2026/prh-jepa-3-reading-an-alignment-number/) Post 3 derives the chance level of mutual nearest neighbours, and shows how scores move with $$N$$, $$\kappa$$ and network width.
