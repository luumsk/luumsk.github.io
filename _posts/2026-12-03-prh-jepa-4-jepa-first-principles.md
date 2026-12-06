---
title: "PRH and JEPA, part 4: JEPA from first principles"
description: "A JEPA learns by guessing a summary of the hidden part of an input from the visible part. With the best predictor, its loss is the target's leftover uncertainty given the context, which rewards keeping information but is also minimized by a constant summary (collapse). Each part of a JEPA either makes the guessing task meaningful or blocks that shortcut."
tags: [JEPA, Representation learning, Math notes]
math: true
---

{% include series-prh-jepa.html current=4 %}

Part I of the series ended with [a checklist for reading alignment numbers](/blog/2026/prh-jepa-3-reading-an-alignment-number/). Part II turns to the models that the JEPA theorem of part 8 is about. Before we can ask whether JEPAs converge, we need to know what a JEPA is and what its loss rewards.

**The story of this post in one paragraph.** A **Joint-Embedding Predictive Architecture** (JEPA) hides part of the input and learns by guessing it from the visible part. It does not guess the hidden pixels or tokens. It guesses a *summary* of them: the embedding produced by a second network, the target encoder. Summaries can leave out detail that nobody could predict, which is the attraction. But the model also shapes the summary it is graded against, and the easiest summary to predict is one that says nothing: the same vector for every input. That shortcut is **collapse**. Every part of a JEPA either makes the guessing task meaningful or blocks that shortcut.

- With the best possible predictor, the JEPA loss equals the target's **leftover uncertainty** given the context. This is the conditional **variance** for an L2 loss and the conditional **absolute deviation** around the median for an L1 loss.
- Lowering that uncertainty pushes the encoder to keep information. A constant target lowers it too, to zero. This tension runs through the whole post.
- The **conditioning variable** and the **predictor** make the task meaningful. **Stop-gradient** and a slowly moving **target encoder** are there to block collapse. Whether the predictor is learned or the identity also decides whether part 8's theorem applies.

We check each step on one-dimensional toy problems whose answers we can work out by hand.

<!--more-->

The sources are three papers by Yann LeCun's group: Assran et al., [*I-JEPA*](https://arxiv.org/abs/2301.08243), Sections 2–3 and Appendix A.1; Bardes et al., [*V-JEPA*](https://arxiv.org/abs/2404.08471), Section 3; and Huang, LeCun & Balestriero, [*LLM-JEPA*](https://arxiv.org/abs/2509.14252), Section 3.1. All three trace the architecture back to LeCun's position paper *A Path Towards Autonomous Machine Intelligence* (2022). Notation follows [part 0](/blog/2026/prh-jepa-0-toolkit/).

**Code:** every number in this post comes from [`post4_jepa_objective.py`](https://github.com/luumsk/luumsk.github.io/blob/main/assets/code/prh-jepa/post4_jepa_objective.py) (NumPy only, runs in a few seconds).

**One analogy for the whole post.** Think of a fill-in-the-blank exam. The student sees a page with a passage blacked out and must write down what was there. In this post, each part of a JEPA gets a role in that exam.

## 1. Three ways to learn from pairs

Self-supervised learning has no labels. What it has are pairs of inputs $$(x, y)$$ that belong together: two crops of one photo, the visible and the hidden part of an image, a sentence and its code. I-JEPA describes all such methods in one framework (Sec. 2):

<div class="box def" markdown="1">
<p class="box-title">The energy-based view (Assran et al., Sec. 2)</p>
An **energy** is a scalar $$E(x, y) \in \R$$ that scores how well $$x$$ and $$y$$ fit together. Self-supervised learning "assign[s] a high energy to incompatible inputs, and ... a low energy to compatible inputs."

</div>

The three families differ in **where** they compute the energy (I-JEPA Fig. 2):

<figure>
<svg viewBox="0 0 660 232" role="img" aria-label="Three diagrams. Joint-embedding: x and y each go through an encoder and the two embeddings are compared. Generative: x goes through an encoder and a decoder that also receives a conditioning variable, and the output is compared with y in input space. JEPA: x goes through an encoder and a predictor that also receives a conditioning variable; y goes through a target encoder; the prediction and the target embedding are compared in embedding space." style="width:100%;height:auto;color:var(--text);font:12px system-ui,sans-serif">
  <defs><marker id="p4a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0 L10 5 L0 10 z" fill="currentColor"/></marker></defs>
  <g fill="currentColor" text-anchor="middle" font-weight="600"><text x="110" y="16">(a) joint-embedding</text><text x="330" y="16">(b) generative</text><text x="550" y="16">(c) JEPA</text></g>
  <!-- (a) -->
  <g>
    <rect x="70" y="32" width="80" height="40" rx="8" style="fill:var(--demo-tp, #1f6fd1);fill-opacity:0.22;stroke:var(--demo-tp, #1f6fd1);stroke-width:1.5"/>
    <g fill="none" stroke="currentColor" stroke-width="1.2"><rect x="20" y="130" width="70" height="30" rx="6"/><rect x="130" y="130" width="70" height="30" rx="6"/></g>
    <g fill="none" stroke="currentColor" stroke-width="1.2" marker-end="url(#p4a)"><path d="M55 204 V162"/><path d="M165 204 V162"/><path d="M55 130 V52 H68"/><path d="M165 130 V52 H152"/></g>
    <g fill="currentColor" text-anchor="middle"><text x="55" y="220">x</text><text x="165" y="220">y</text><text x="55" y="149">encoder</text><text x="165" y="149">encoder</text><text x="110" y="50">compare</text><text x="110" y="64" font-size="10">embeddings</text></g>
  </g>
  <!-- (b) -->
  <g transform="translate(220 0)">
    <rect x="70" y="32" width="80" height="40" rx="8" style="fill:var(--demo-fn, #e82f81);fill-opacity:0.22;stroke:var(--demo-fn, #e82f81);stroke-width:1.5"/>
    <g fill="none" stroke="currentColor" stroke-width="1.2"><rect x="20" y="130" width="70" height="30" rx="6"/><rect x="20" y="84" width="70" height="30" rx="6"/></g>
    <g fill="none" stroke="currentColor" stroke-width="1.2" marker-end="url(#p4a)"><path d="M55 204 V162"/><path d="M55 130 V116"/><path d="M55 84 V52 H68"/><path d="M165 204 V52 H152"/><path d="M122 99 H92"/></g>
    <g fill="currentColor" text-anchor="middle"><text x="55" y="220">x</text><text x="165" y="220">y</text><text x="55" y="149">encoder</text><text x="55" y="103">decoder</text><text x="131" y="103">Δ</text><text x="110" y="50">compare</text><text x="110" y="64" font-size="10">pixels/tokens</text></g>
  </g>
  <!-- (c) -->
  <g transform="translate(440 0)">
    <rect x="70" y="32" width="80" height="40" rx="8" style="fill:var(--demo-tp, #1f6fd1);fill-opacity:0.22;stroke:var(--demo-tp, #1f6fd1);stroke-width:1.5"/>
    <g fill="none" stroke="currentColor" stroke-width="1.2"><rect x="20" y="130" width="70" height="30" rx="6"/><rect x="20" y="84" width="70" height="30" rx="6"/><rect x="130" y="130" width="70" height="30" rx="6"/></g>
    <g fill="none" stroke="currentColor" stroke-width="1.2" marker-end="url(#p4a)"><path d="M55 204 V162"/><path d="M55 130 V116"/><path d="M55 84 V52 H68"/><path d="M165 204 V162"/><path d="M165 130 V52 H152"/><path d="M122 99 H92"/></g>
    <g fill="currentColor" text-anchor="middle"><text x="55" y="220">x</text><text x="165" y="220">y</text><text x="55" y="149">encoder</text><text x="55" y="103">predictor</text><text x="165" y="143">target</text><text x="165" y="155" font-size="10">encoder</text><text x="131" y="103">Δ</text><text x="110" y="50">compare</text><text x="110" y="64" font-size="10">embeddings</text></g>
  </g>
</svg>
<figcaption>The three architectures of I-JEPA's Fig. 2, redrawn. Blue: the comparison happens in embedding space. Pink: it happens in input space. Δ is the conditioning variable (the paper calls it z).</figcaption>
</figure>

| | compares in | conditioning variable | collapse a concern? (Sec. 2) |
|---|---|---|---|
| joint-embedding (invariance-based) | embedding space | none | yes |
| generative (reconstruction) | input space | yes | no, "as long as the informational capacity of z is low" |
| JEPA | embedding space | yes | yes |

**Collapse** is the failure where the encoder outputs the same vector for every input. Then every pair gets the same low energy, and the energy landscape is "flat" (Sec. 2). A generative model cannot do this, because it has to reproduce $$y$$ itself, and $$y$$ is not constant. A JEPA keeps the conditioning variable and the predictor of the generative design, but compares embeddings like a joint-embedding model. So it gets the freedom of comparing summaries, and with it the collapse problem. In I-JEPA's words, JEPAs "seek representations that are predictive of each other when conditioned on additional information z."

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
A generative model is an exam that asks for the blacked-out passage word for word. A JEPA asks for a short summary of it instead, written in the student's own shorthand. Summaries are easier to get right and closer to meaning. But if students write the shorthand themselves, they can agree that every summary is "stuff" and never be wrong.

</div>

## 2. The JEPA objective, part by part

Put together from the three papers, in this series' notation:

<div class="box def" markdown="1">
<p class="box-title">The JEPA objective (I-JEPA Sec. 3, V-JEPA eq. 1, LLM-JEPA eq. 2)</p>

$$
\min_{\theta, \phi}\; \E_{(x, y, \Delta)}\; D\Big(\operatorname{Pred}_\phi\big(f_\theta(x), \Delta\big),\; \operatorname{sg}\big(f_{\bar\theta}(y)\big)\Big)\;+\;\text{anti-collapse}.
$$

- $$x$$, $$y$$: the **context** and the **target**, two compatible parts of the data (visible and masked patches, Text and Code).
- $$f_\theta$$: the **context encoder**, a network with weights $$\theta$$, mapping an input to embeddings in $$\R^k$$.
- $$f_{\bar\theta}$$: the **target encoder**, the same architecture with weights $$\bar\theta$$ (often an average of past $$\theta$$, see §6).
- $$\Delta$$: the **conditioning variable**, "information about the transformation that computes y from x" (V-JEPA Fig. 2), e.g. the positions of the masked patches.
- $$\operatorname{Pred}_\phi$$: the **predictor**, a network with weights $$\phi$$ that maps the context embedding and $$\Delta$$ to a guess of the target embedding.
- $$D$$: a distance: squared L2 (I-JEPA), L1 (V-JEPA), cosine (LLM-JEPA).
- $$\operatorname{sg}$$: **stop-gradient**, which "does not backpropagate through its argument" (V-JEPA Sec. 3.1): the target is treated as a constant when computing gradients.
- **anti-collapse**: an explicit term, or a mechanism such as the stop-gradient with an averaged target encoder.

</div>

**Notation clash.** I-JEPA and V-JEPA call the conditioning variable $$z$$, and V-JEPA writes it $$\Delta_y$$ in eq. 1. This series uses $$z$$ for the state of the world, so we write $$\Delta$$.

In the exam analogy:

| part | role in the exam | job |
|---|---|---|
| context encoder $$f_\theta$$ | the student reading the visible page | keep useful information |
| target encoder $$f_{\bar\theta}$$ | whoever writes the answer key (a summary of the hidden passage) | define what counts as a right answer |
| $$\Delta$$ | the question: which blank to fill | make the task meaningful (§5) |
| predictor $$\operatorname{Pred}_\phi$$ | turning notes on the page into an answer | make the task meaningful (§5) |
| $$D$$ | the marking scheme | sets what "best guess" means (§3) |
| sg, EMA, extra terms | rules that stop the student rewriting the key | block collapse (§6) |

Two questions organize the rest of the post. What does this loss reward (§3)? And how can it be cheated (§4)?

## 3. What the loss rewards: leftover uncertainty

Take the best predictor for the current encoders and ask what loss is left. That leftover tells us what the *encoder* is pushed to do. V-JEPA works this out for its L1 loss (Sec. 3.1), credits the analysis to Grill et al. (BYOL), and states each step in one line. We fill in the steps and add the L2 case next to it.

Setup, following the paper: ignore $$\Delta$$ and take one-dimensional embeddings. Write $$Y = f_{\bar\theta}(y)$$ for the target embedding, a random number, and $$e = f_\theta(x)$$ for the context embedding. For now the target encoder is held fixed.

### Step 1: the best predictor is the conditional median (L1) or mean (L2)

Fix the context, so $$e$$ is known, and look for the best single guess $$c$$ of $$Y$$. The expected L1 loss is $$\E\lvert Y - c\rvert$$ (conditional on $$e$$). The derivative of $$\lvert Y - c\rvert$$ in $$c$$ is $$-1$$ when $$Y > c$$ and $$+1$$ when $$Y < c$$, so

$$
\frac{d}{dc}\,\E\lvert Y - c\rvert = \Pr(Y < c) - \Pr(Y > c).
$$

This is negative while fewer than half the values lie below $$c$$, and positive once more than half do. So the loss is smallest where half the mass lies on each side: at the **median**. For L2, $$\frac{d}{dc}\E(Y-c)^2 = 2(c - \E Y)$$, which is zero at the **mean**. Doing this for every value of $$e$$:

<div class="box result" markdown="1">
<p class="box-title">Optimal predictors (V-JEPA Sec. 3.1, and the L2 analogue)</p>

$$
P^\star_{L1}(e) = \operatorname{median}(Y \mid e), \qquad P^\star_{L2}(e) = \E[Y \mid e].
$$

The minimum losses are the expected spread of $$Y$$ around them, the **leftover uncertainty** once the context is known:

$$
\min_P \E\lvert P(e) - Y\rvert = \E_e\,\mathrm{MAD}(Y \mid e), \qquad \min_P \E\,(P(e) - Y)^2 = \E_e\,\mathrm{Var}(Y \mid e).
$$

V-JEPA calls $$\mathrm{MAD}$$ the "median absolute deviation". The quantity in the formula is the average absolute distance from the conditional median, $$\E\big[\lvert Y - \operatorname{median}(Y\mid e)\rvert \,\big\vert\, e\big]$$.

</div>

<div class="box example" markdown="1">
<p class="box-title">Example: skewed noise separates the two predictors</p>
Context $$s \sim \mathcal N(0,1)$$, target $$Y = s + \varepsilon$$ with $$\varepsilon$$ exponential with rate 1. This noise is skewed: its mean is 1 and its median is $$\ln 2 = 0.693$$. We fit $$P(s) = ws + b$$ by gradient descent on 200,000 samples.

| loss | slope $$w$$ | intercept $$b$$ | final loss | exact minimum |
|---|---|---|---|---|
| L2 | 1.000 | 0.997 | 0.996 | $$\mathrm{Var}\,\varepsilon = 1$$ |
| L1 | 1.000 | 0.691 | 0.693 | $$\E\lvert\varepsilon - \ln 2\rvert = \ln 2$$ |

The L2 predictor lands on the mean, the L1 predictor on the median. The sign rule is visible directly: $$\Pr(\varepsilon < c) - \Pr(\varepsilon > c)$$ is $$-0.477$$ at $$c = 0.3$$, $$+0.002$$ at $$c = \ln 2$$ and $$+0.265$$ at $$c = 1$$.

</div>

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
Suppose the same visible page fits several answers in the key. Marked by how far off you are, your best single answer is the middle one. Marked by distance squared, far-off answers cost more, so your best answer moves toward them, to the average. Either way, the marks you lose are set by how much the key still varies once you have read the page.

</div>

### Step 2: the encoder is pushed to reduce leftover uncertainty

Step 1 is about the predictor. We want to know what happens to the *encoder*. The paper says that substituting the optimal predictor and "evaluating the expected gradient of the encoder gives"

$$
\nabla_\theta\, \E\big\lvert P^\star(f_\theta(x)) - Y\big\rvert = \nabla_\theta\, \E\,\mathrm{MAD}\big(Y \mid f_\theta(x)\big).
$$

In words: the gradient the encoder receives is the gradient of the leftover uncertainty. The step the paper skips is the **envelope theorem**. Write $$L(\theta, P)$$ for the loss with predictor $$P$$, and $$L^\star(\theta) = \min_P L(\theta, P) = L(\theta, P^\star_\theta)$$ for the loss with the best predictor for the current encoder. By the chain rule, the total change of $$L^\star$$ has two parts: the direct effect of $$\theta$$, and the effect through the best predictor moving:

$$
\frac{dL^\star}{d\theta} = \frac{\partial L}{\partial\theta}\Big|_{P = P^\star_\theta} + \frac{\partial L}{\partial P}\Big|_{P = P^\star_\theta}\cdot\frac{dP^\star_\theta}{d\theta}.
$$

The second part is zero, because $$P^\star_\theta$$ minimizes $$L$$, so the loss does not change to first order when $$P$$ moves away from it. So the gradient that backpropagation gives the encoder, with the predictor held at $$P^\star$$, is the gradient of $$L^\star(\theta) = \E\,\mathrm{MAD}(Y\mid f_\theta(x))$$ from Step 1. The stop-gradient matters here: $$Y$$ is treated as a constant, so $$\theta$$ acts only through the context side.

<div class="box example" markdown="1">
<p class="box-title">Example: checking the envelope step</p>
Let $$Y = s_1 + s_2 + 0.5\,\varepsilon$$ with $$s_1, s_2, \varepsilon$$ independent standard Gaussians, and an encoder with one weight, $$e_t = s_1 + t\,s_2$$. Everything is Gaussian, so the median equals the mean, $$P^\star(e) = \beta^\star e$$, and $$\min_P L = \sqrt{2/\pi}\;\mathrm{sd}(Y\mid e_t)$$ with $$\mathrm{sd}^2 = 2.25 - (1+t)^2/(1+t^2)$$.

At $$t = 0.5$$: $$\beta^\star = 1.2$$ and $$\min_P L = 0.535$$.

- Total derivative of the minimum (finite difference): $$-0.5709$$.
- Partial derivative with the predictor frozen at $$\beta^\star$$ (200,000 samples): $$-0.5703$$.

```python
beta = (1 + t0) / (1 + t0**2)                    # P* for this encoder
total = (min_l1(t0 + h) - min_l1(t0 - h)) / (2 * h)            # dL*/dt
partial = np.mean(np.sign(beta * (s1 + t0 * s2) - Yg) * beta * s2)
# d|P - Y|/dt = sign(P - Y) * dP/dt, with P = beta * e_t and beta frozen
```

</div>

### What this means for the encoder

With the target fixed, the leftover uncertainty falls as the context keeps more of what predicts $$Y$$. Same $$Y$$ as in the example:

| context encoder $$e$$ | $$\mathrm{sd}(Y \mid e)$$ | min L1, exact | min L1, sampled |
|---|---|---|---|
| constant (collapsed) | 1.500 | 1.197 | 1.197 |
| keeps $$s_1$$ | 1.118 | 0.892 | 0.890 |
| keeps $$s_1$$ and $$s_2$$ | 0.500 | 0.399 | 0.398 |

In V-JEPA's words: "the encoder must learn to capture as much information about the video as possible to minimize the deviation of the target."

This result also says why a JEPA predicts summaries instead of pixels. I-JEPA's argument (Sec. 1) is that representation targets are "abstract prediction targets for which unnecessary pixel-level details are potentially eliminated, thereby leading the model to learn more semantic features." With an L2 loss and the best predictor:

- **Generative:** the target is $$y$$ itself, so the leftover loss is $$\E\,\mathrm{Var}(y \mid x)$$. It includes every detail of $$y$$ that $$x$$ cannot predict: the exact texture of grass, sensor noise. The model cannot lower this floor; it is a property of the data.
- **JEPA:** the target is $$f_{\bar\theta}(y)$$, and the target encoder chooses what to keep. The leftover loss $$\E\,\mathrm{Var}(f_{\bar\theta}(y) \mid x)$$ is small when the target encoder keeps what is predictable and drops what is not.

I-JEPA also reports a practical gain: a ViT-H/14 pretrains in less than 1,200 GPU hours, "over 10× more efficient than a ViT-H/14 pretrained with MAE."

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
With a fixed answer key, the only way to lose fewer marks is to read the page more carefully: the student learns. And a key made of summaries does not take marks off for details no reader could have guessed, like the exact spelling of a name that never appears on the page.

</div>

## 4. The cheat: collapse

Everything in §3 held the target encoder fixed. In a JEPA it is not fixed: $$Y = f_{\bar\theta}(y)$$ comes from a network that follows $$\theta$$. "Drop what is not predictable", pushed all the way, becomes "drop everything".

If $$f_\theta = f_{\bar\theta} = c$$ for a constant vector $$c$$, a predictor that always outputs $$c$$ has loss 0. In the terms of §3, a constant target has no leftover uncertainty: $$\mathrm{MAD} = \mathrm{Var} = 0$$, the smallest possible value. In the script, a collapsed context together with a collapsed target gives loss $$0.000$$, below the $$0.399$$ of the best informative encoder in the table above. V-JEPA (Sec. 3) states it directly: the plain regression "would admit a trivial solution, where the encoder outputs a constant representation, regardless of its input."

So the same loss rewards two opposite things: keeping more information in the context, and keeping less in the target. Training only learns something useful if the second route is blocked.

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
If the student is also allowed to write the answer key, the easiest perfect score is a blank key and blank answers. No reading required.

</div>

## 5. Parts that make the task meaningful: Δ and the predictor

### Δ: which blank to fill

Without $$\Delta$$, the predictor knows the context but not *which* part of the target it is asked about. It can only give one answer for all positions, which is the average.

<div class="box example" markdown="1">
<p class="box-title">Example: four target positions</p>
Let the context embedding be a number $$s \sim \mathcal N(0, 1)$$. The target at position $$j \in \{1,2,3,4\}$$ is $$y_j = a_j s + 0.5\,\varepsilon$$ with $$a = (1.5,\, 0.5,\, -0.5,\, -1.5)$$ and noise $$\varepsilon \sim \mathcal N(0,1)$$. Each position is asked equally often.

- **With $$\Delta = j$$:** the best L2 predictor is $$a_j s$$, and the loss is the noise variance, $$0.5^2 = 0.25$$. Fitting a line per position on 200,000 samples gives slopes $$1.502, 0.502, -0.502, -1.504$$ and loss $$0.250$$.
- **Without $$\Delta$$:** the best single slope is the average $$\bar a = 0$$, and the loss is $$\overline{a^2} + 0.25 = 1.25 + 0.25 = 1.50$$. The fit gives slope $$0.007$$ and loss $$1.507$$.

The predictor without $$\Delta$$ learns nothing, even though the context fully determines each target up to noise. In §3's terms: without $$\Delta$$, the leftover uncertainty cannot be lowered by reading the context, so the encoder gets no signal.

</div>

In I-JEPA, $$\Delta$$ is a set of **mask tokens**: "a shared learnable vector with an added positional embedding", one for each patch to predict (Sec. 3). The predictor runs once per target block with that block's mask tokens. V-JEPA does the same with spatio-temporal positions (Sec. 3.2).

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
An exam with four blanks but no question numbers. The student cannot tell which blank an answer is for, so the best they can do is write the same middle-of-the-road answer everywhere.

</div>

### The predictor: predictable, not identical

The predictor lets the two embeddings differ. Without it ($$\operatorname{Pred}(e, \Delta) = e$$), the loss forces $$f_\theta(x)$$ and $$f_{\bar\theta}(y)$$ to be equal, so the representation must be **invariant**: the same for context and target. With it, they need only be **predictable** from each other. As I-JEPA puts it (Sec. 2), JEPAs "do not seek representations invariant to a set of hand-crafted data augmentations."

This choice matters later in the series. The JEPA theorem of part 8 works only in the identity case: "the predictor is the identity", and models with a learned predictor are something its "analysis does not cover" (Balestriero & LeCun, Sec. 2.1). LLM-JEPA makes the choice a dial (§7): with $$k = 0$$ extra tokens, "the predictor is trivial, i.e., $$\operatorname{Pred}(x) = x$$" (Sec. 3.1).

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
Without a predictor, the student's notes on the page must read exactly like the answer key. With one, the notes can be in the student's own words, as long as the student can turn them into the right answer.

</div>

## 6. Parts that block the cheat: stop-gradient and a slow target encoder

**Stop-gradient.** The target $$f_{\bar\theta}(y)$$ is treated as a constant when computing gradients. So no gradient step moves the target toward the prediction; gradients only change the context side. This is the "fixed answer key" of §3.

**An averaged target encoder.** In I-JEPA and V-JEPA, only $$\theta$$ and $$\phi$$ are trained by gradients. The target encoder starts equal to the context encoder and then follows it as an **exponential moving average** (EMA) after each step (I-JEPA App. A.1):

$$
\bar\theta \leftarrow m\,\bar\theta + (1 - m)\,\theta, \qquad m: 0.996 \to 1.0 \text{ linearly over training}.
$$

Unrolling the update shows what $$m$$ means. The parameter from $$n$$ steps ago carries weight $$(1-m)\,m^n$$, so the EMA is a weighted average of recent $$\theta$$'s whose weights fall by a factor $$m$$ per step. At $$m = 0.996$$:

- the weights decay with **half-life** $$\ln 2 / (-\ln m) = 173$$ steps;
- the **averaging window** is about $$1/(1-m) = 250$$ steps; a parameter from 250 steps ago still carries $$m^{250} = 0.367$$ of the weight of the current one;
- if $$\theta$$ moves steadily (in the script, $$\theta_t = t$$), the EMA trails it by a constant $$m/(1-m) = 249$$ steps.

As $$m \to 1$$ at the end of training, the window grows without bound and the target encoder freezes. I-JEPA reports that the EMA target "has proven essential for training JEAs with Vision Transformers [...], we find the same to be true for I-JEPA" (Sec. 3).

**This is a hypothesis, not a proof.** The argument of §3 holds the target fixed, so it cannot rule out collapse. V-JEPA does not claim it does. It states a hypothesis: "incorporating an exponential moving average to compute the representation of y ensures that the predictor evolves faster than the encoder and remains close to optimal, thereby preventing collapse" (Sec. 3.1). Part 5 covers methods that block collapse with an explicit term instead.

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
The answer key is the student's own notes from the last few hundred lessons, averaged. It does change, but slowly. The student cannot drag it to "blank" in one move, and in the meantime the cheapest way to score is to read the page. That the student never drifts there slowly is hoped for, not proven.

</div>

## 7. The three papers as settings of these parts

I-JEPA, V-JEPA and LLM-JEPA are the same objective with different choices for each part.

| part | I-JEPA (images) | V-JEPA (video) | LLM-JEPA (text and code) |
|---|---|---|---|
| context $$x$$ / target $$y$$ | one large block / 4 smaller blocks of patches | visible / masked spatio-temporal blocks | Text / Code |
| $$\Delta$$ | mask tokens (shared vector + position) | spatio-temporal mask tokens | none in eq. 2 |
| predictor | learned network | learned network | the LLM on $$k$$ `[PRED]` tokens; identity if $$k = 0$$ |
| distance $$D$$ | squared L2 | L1, "more stable" | cosine |
| against collapse | sg + EMA target | sg + EMA target | no separate term; next-token loss stays |
| in part 8's setting? | no (learned predictor) | no (learned predictor) | only with $$k = 0$$ |

The details behind each column:

- **I-JEPA** (Sec. 3, Fig. 4, App. A.1). The image is cut into $$N$$ patches, and the target encoder turns them into patch embeddings $$s_{y_1}, \dots, s_{y_N}$$. It samples $$M = 4$$ target blocks $$B_i$$, "possibly overlapping", each covering 0.15–0.2 of the image with aspect ratio 0.75–1.5. The context is one block covering 0.85–1.0 of the image, with every patch that overlaps a target removed, "to ensure a non-trivial prediction task". The loss is $$\frac1M\sum_{i=1}^{M}\sum_{j\in B_i}\lVert \hat s_{y_j} - s_{y_j}\rVert_2^2$$, where $$\hat s_{y_j}$$ is the predictor's guess for patch $$j$$. The paper calls the block layout a "core design choice" (Sec. 1): targets are "relatively semantic, and the context-block is informative, yet sparse" (Fig. 4). For evaluation it uses the target encoder, average-pooled.
- **V-JEPA** (Sec. 3). The masks cover about 90% of the clip on average (Sec. 3.2). The loss is eq. 1, $$\lVert \operatorname{Pred}_\phi(f_\theta(x), \Delta_y) - \operatorname{sg}(f_{\bar\theta}(y))\rVert_1$$: the same as I-JEPA "but we modify it to use an $$\ell_1$$ regression, which we found to be more stable" (Sec. 3.1).


**LLM-JEPA** (Sec. 3.1, eq. 2) adds a JEPA term to the usual next-token loss:

$$
\mathcal L_{\text{LLM-JEPA}} = \underbrace{\sum_{\ell=2}^{L}\mathcal L_{\text{LLM}}\big(\text{Text}_{1:\ell-1}, \text{Text}_\ell\big)}_{\text{generative}} \;+\; \lambda\cdot \underbrace{d\big(\operatorname{Pred}(\operatorname{Enc}(\text{Text})),\ \operatorname{Enc}(\text{Code})\big)}_{\text{JEPA}} .
$$

$$\operatorname{Enc}$$ is the language model itself, and the embedding of a sequence is "the hidden_state of the last token from the last layer". $$d$$ is a cosine distance, since "it is now widely accepted in vision to leverage the cosine similarity", and $$\lambda \ge 0$$ weights the two terms. The pairs are "different views of the same underlying knowledge": a description in natural language and the regular expression or SQL query it describes. The paper adds no separate anti-collapse term. Our reading, which the paper does not state: a constant last-token embedding would hurt next-token prediction, so the generative term discourages collapse indirectly.

One difference between the columns returns in part 9. Masked patches are two parts of one image. Text and Code are two separate renderings of one underlying thing. Part 9 shows why this difference, **good views** versus **bad views**, decides whether two encoders end up aligned.

## 8. Research link: Δ as a target-sequence token

In my brain MRI project, idea C trains a JEPA whose context is one acquisition and whose target is another acquisition of the same anatomy: T1 as context, a registered FLAIR as target. The predictor has to know *which* sequence to predict, so it gets a target-sequence token. In this post's terms that token is $$\Delta$$, and §5's example says what happens without it: the predictor can only predict the average over sequences, and the encoder receives no signal about how they differ.

## What to carry forward

- **A JEPA is fill-in-the-blank on summaries.** Context encoder, predictor, conditioning variable $$\Delta$$, target encoder, distance, and something against collapse. I-JEPA, V-JEPA and LLM-JEPA are choices of these parts.
- **With an optimal predictor, the loss is the target's leftover uncertainty.** Variance for L2, absolute deviation around the median for L1. It rewards an informative context encoder, but a constant target makes it zero. Part 5 is about the methods that block that collapse.
- **The predictor decides whether the theory applies.** With $$\operatorname{Pred} = \text{identity}$$ (LLM-JEPA with $$k = 0$$), the model is in the setting of the JEPA theorem (part 8). I-JEPA and V-JEPA, with learned predictors and EMA targets, are not.

<div class="box notation" markdown="1">
<p class="box-title">Notation in this post</p>

| Symbol | Meaning |
|---|---|
| $$x$$, $$y$$ | context and target parts of the data |
| $$f_\theta$$, $$f_{\bar\theta}$$ | context encoder (trained) and target encoder (EMA of $$\theta$$) |
| $$\operatorname{Pred}_\phi$$ | predictor with weights $$\phi$$ |
| $$\Delta$$ | conditioning variable: what to predict (papers: $$z$$, $$\Delta_y$$) |
| $$D$$, $$d$$ | distance between prediction and target |
| $$\operatorname{sg}$$ | stop-gradient |
| $$Y$$, $$e$$ | target embedding and context embedding as random variables (§3) |
| $$P^\star$$, $$L^\star$$ | optimal predictor, loss with the optimal predictor |
| $$\mathrm{MAD}(Y\mid e)$$ | $$\E\big[\lvert Y - \operatorname{median}(Y\mid e)\rvert \,\big\vert\, e\big]$$ |
| $$m$$ | EMA momentum, 0.996 to 1.0 in I-JEPA |
| $$B_i$$, $$M$$ | target block $$i$$ (set of patches), number of target blocks |
| $$s_{y_j}$$, $$\hat s_{y_j}$$ | target embedding of patch $$j$$, its prediction |
| $$\lambda$$, $$k$$ | LLM-JEPA term weight, number of `[PRED]` tokens |

</div>

Next: [Collapse, and how the LeCun family prevents it](/blog/2026/prh-jepa-5-collapse/) derives VICReg and Barlow Twins as whitening in disguise and shows how to monitor collapse without labels.
