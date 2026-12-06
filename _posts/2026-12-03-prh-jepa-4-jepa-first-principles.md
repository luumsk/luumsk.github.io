---
title: "PRH and JEPA, part 4: JEPA from first principles"
description: "What does a Joint-Embedding Predictive Architecture actually optimize, and why each of its parts? The energy-based view, the general objective with its predictor, conditioning variable and target encoder, and the derivations behind I-JEPA's L2 loss and V-JEPA's L1 loss."
tags: [JEPA, Representation learning, Math notes]
math: true
---

{% include series-prh-jepa.html current=4 %}

Part I of the series ended with [a checklist for reading alignment numbers](/blog/2026/prh-jepa-3-reading-an-alignment-number/). Part II turns to the models the JEPA theorem is about. This post asks: what exactly does a **Joint-Embedding Predictive Architecture** (JEPA) optimize, and what does each of its parts do?

- A JEPA predicts the **representation** of one part of the input from the representation of another, instead of predicting the pixels or tokens themselves.
- Its objective has three parts: a **predictor**, a **conditioning variable** that tells the predictor *what* to predict, and a **target encoder** that produces the thing to predict.
- With an optimal predictor, the loss equals how much the target still varies once the context is known. This is the conditional **variance** for an L2 loss and the conditional **absolute deviation** for an L1 loss. Lowering it pushes the encoder to keep information, but it is also lowered by making the target constant, which is **collapse**.

We check each step on one-dimensional toy problems whose answers we can work out by hand.

<!--more-->

The sources are three papers by Yann LeCun's group: Assran et al., [*I-JEPA*](https://arxiv.org/abs/2301.08243), Sections 2–3 and Appendix A.1; Bardes et al., [*V-JEPA*](https://arxiv.org/abs/2404.08471), Section 3; and Huang, LeCun & Balestriero, [*LLM-JEPA*](https://arxiv.org/abs/2509.14252), Section 3.1. All three trace the architecture back to LeCun's position paper *A Path Towards Autonomous Machine Intelligence* (2022). Notation follows [part 0](/blog/2026/prh-jepa-0-toolkit/).

**Code:** every number in this post comes from [`post4_jepa_objective.py`](https://github.com/luumsk/luumsk.github.io/blob/main/assets/code/prh-jepa/post4_jepa_objective.py) (NumPy only, runs in a few seconds).

## 1. Three ways to learn from compatible pairs

Self-supervised learning has no labels. What it has are pairs of inputs $$(x, y)$$ that belong together: two crops of one photo, the visible and the hidden part of an image, a sentence and its code. I-JEPA describes all such methods in one framework (Sec. 2):

<div class="box def" markdown="1">
<p class="box-title">The energy-based view (Assran et al., Sec. 2)</p>
An **energy** is a scalar $$E(x, y) \in \R$$ that scores how well $$x$$ and $$y$$ fit together. Self-supervised learning "assign[s] a high energy to incompatible inputs, and ... a low energy to compatible inputs."

</div>

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
Energy is a "doesn't fit" score. A shoe and its matching shoe get a low score; a shoe and a glove get a high one. Training shapes the scoring rule so that real pairs sit in valleys and everything else sits on hills.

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

**Collapse** is the failure where the encoder outputs the same vector for every input. Then every pair gets the same low energy, and the energy landscape is "flat" (Sec. 2). A generative model cannot do this, because it has to reproduce $$y$$ itself, and $$y$$ is not constant. A JEPA keeps the conditioning variable and the predictor of the generative design, but compares embeddings like a joint-embedding model. So it inherits the collapse problem. In I-JEPA's words, JEPAs "seek representations that are predictive of each other when conditioned on additional information z."

## 2. Why predict in representation space

I-JEPA's argument (Sec. 1) is that, compared with predicting pixels, representation targets are "abstract prediction targets for which unnecessary pixel-level details are potentially eliminated, thereby leading the model to learn more semantic features." It also reports a practical gain: a ViT-H/14 pretrains in less than 1,200 GPU hours, "over 10× more efficient than a ViT-H/14 pretrained with MAE."

The math of §5 lets us state the first point precisely. For an L2 loss and the best possible predictor, the leftover loss is the **conditional variance** of the target given the context: how much the target still varies when the context is fixed.

- **Generative:** the target is $$y$$ itself, so the leftover loss is $$\E\,\mathrm{Var}(y \mid x)$$. It includes every detail of $$y$$ that $$x$$ cannot predict: the exact texture of grass, sensor noise. The model cannot lower this floor; it is a property of the data.
- **JEPA:** the target is $$\bar f(y)$$, and the target encoder $$\bar f$$ chooses what to keep. The leftover loss $$\E\,\mathrm{Var}(\bar f(y) \mid x)$$ is small when $$\bar f$$ keeps what is predictable and drops what is not.

The second point is the attraction and the danger at once. "Drop what is not predictable" taken to the extreme is "drop everything", and a constant $$\bar f$$ has zero variance. The rest of the objective exists to prevent that.

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
A weather forecaster is judged on "rain tomorrow afternoon", not on where each raindrop will land. Predicting raindrops wastes effort on detail no one can predict. But a forecaster judged only on agreeing with a summary they write themselves can cheat by always writing "weather".

</div>

## 3. The general JEPA objective

Put together from the three papers, in this series' notation:

<div class="box def" markdown="1">
<p class="box-title">The JEPA objective (I-JEPA Sec. 3, V-JEPA eq. 1, LLM-JEPA eq. 2)</p>

$$
\min_{\theta, \phi}\; \E_{(x, y, \Delta)}\; D\Big(\operatorname{Pred}_\phi\big(f_\theta(x), \Delta\big),\; \operatorname{sg}\big(f_{\bar\theta}(y)\big)\Big)\;+\;\text{anti-collapse}.
$$

- $$x$$, $$y$$: the **context** and the **target**, two compatible parts of the data (visible and masked patches, Text and Code).
- $$f_\theta$$: the **context encoder**, a network with weights $$\theta$$, mapping an input to embeddings in $$\R^k$$.
- $$f_{\bar\theta}$$: the **target encoder**, the same architecture with weights $$\bar\theta$$ (often an average of past $$\theta$$, see §4).
- $$\Delta$$: the **conditioning variable**, "information about the transformation that computes y from x" (V-JEPA Fig. 2), e.g. the positions of the masked patches.
- $$\operatorname{Pred}_\phi$$: the **predictor**, a network with weights $$\phi$$ that maps the context embedding and $$\Delta$$ to a guess of the target embedding.
- $$D$$: a distance: squared L2 (I-JEPA), L1 (V-JEPA), cosine (LLM-JEPA).
- $$\operatorname{sg}$$: **stop-gradient**, which "does not backpropagate through its argument" (V-JEPA Sec. 3.1): the target is treated as a constant when computing gradients.
- **anti-collapse**: an explicit term, or a mechanism such as the stop-gradient with an averaged target encoder.

</div>

**Notation clash.** I-JEPA and V-JEPA call the conditioning variable $$z$$, and V-JEPA writes it $$\Delta_y$$ in eq. 1. This series uses $$z$$ for the state of the world, so we write $$\Delta$$.

**Without anti-collapse the objective is trivial.** V-JEPA (Sec. 3) states it directly: the plain regression "would admit a trivial solution, where the encoder outputs a constant representation, regardless of its input." If $$f_\theta = f_{\bar\theta} = c$$ for a constant vector $$c$$, a predictor that always outputs $$c$$ has loss 0, which is the minimum. Part 5 covers the remedies.

### What Δ buys

Without $$\Delta$$, the predictor knows the context but not *which* part of the target it is asked about. It can only predict one answer for all positions, which is the average.

<div class="box example" markdown="1">
<p class="box-title">Example: four target positions</p>
Let the context embedding be a number $$s \sim \mathcal N(0, 1)$$. The target at position $$j \in \{1,2,3,4\}$$ is $$y_j = a_j s + 0.5\,\varepsilon$$ with $$a = (1.5,\, 0.5,\, -0.5,\, -1.5)$$ and noise $$\varepsilon \sim \mathcal N(0,1)$$. Each position is asked equally often.

- **With $$\Delta = j$$:** the best L2 predictor is $$a_j s$$, and the loss is the noise variance, $$0.5^2 = 0.25$$. Fitting a line per position on 200,000 samples gives slopes $$1.502, 0.502, -0.502, -1.504$$ and loss $$0.250$$.
- **Without $$\Delta$$:** the best single slope is the average $$\bar a = 0$$, and the loss is $$\overline{a^2} + 0.25 = 1.25 + 0.25 = 1.50$$. The fit gives slope $$0.007$$ and loss $$1.507$$.

The predictor without $$\Delta$$ learns nothing, even though the context fully determines each target up to noise.

</div>

In I-JEPA, $$\Delta$$ is a set of **mask tokens**: "a shared learnable vector with an added positional embedding", one for each patch to predict (Sec. 3). The predictor runs once per target block with that block's mask tokens. V-JEPA does the same with spatio-temporal positions (Sec. 3.2).

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
"Describe the rest of this room" has no good answer. "Describe what is behind the door on your left" does. The conditioning variable is the question; without it, the best the predictor can do is give the average answer to every possible question.

</div>

### What the predictor buys

The predictor lets the two embeddings differ. Without it ($$\operatorname{Pred}(e, \Delta) = e$$), the loss forces $$f_\theta(x)$$ and $$f_{\bar\theta}(y)$$ to be equal, so the representation must be **invariant**: the same for context and target. With it, they need only be **predictable** from each other, as I-JEPA puts it (Sec. 2): JEPAs "do not seek representations invariant to a set of hand-crafted data augmentations."

LLM-JEPA makes this a dial. Its predictor is the language model itself, run on $$k$$ extra `[PRED]` tokens appended to the input, and "when $$k = 0$$, the predictor is trivial, i.e., $$\operatorname{Pred}(x) = x$$" (Sec. 3.1). The JEPA theorem of part 8 works in exactly this case: "the predictor is the identity", and models with a learned predictor are something its "analysis does not cover" (Balestriero & LeCun, Sec. 2.1). Keep this in mind: I-JEPA and V-JEPA, below, are outside the theorem.

## 4. I-JEPA: masked blocks of one image

<div class="box def" markdown="1">
<p class="box-title">I-JEPA's prediction task (Assran et al., Sec. 3, Fig. 4, App. A.1)</p>
- **Patches.** The image is cut into $$N$$ non-overlapping patches. The target encoder turns them into patch embeddings $$s_y = \{s_{y_1}, \dots, s_{y_N}\}$$.
- **Targets.** Sample $$M = 4$$ blocks $$B_1, \dots, B_4$$ of patches, "possibly overlapping", each with scale in $$(0.15, 0.2)$$ of the image and aspect ratio in $$(0.75, 1.5)$$.
- **Context.** Sample one block with scale in $$(0.85, 1.0)$$ and unit aspect ratio, then remove every patch that overlaps a target block, "to ensure a non-trivial prediction task".
- **Loss.** The average over blocks of the squared L2 distance, summed over the patches of each block:

$$
\frac1M\sum_{i=1}^{M}\sum_{j\in B_i}\big\lVert \hat s_{y_j} - s_{y_j}\big\rVert_2^2 .
$$

</div>

Here $$\hat s_{y_j}$$ is the predictor's guess for patch $$j$$, made from the context embeddings and the mask tokens of block $$B_i$$. The targets are large and the context is spread out, which the paper calls the other "core design choice" next to predicting in representation space (Sec. 1): the targets are "relatively semantic, and the context-block is informative, yet sparse" (Fig. 4).

**The target encoder is an average, not a copy.** Only $$\theta$$ and $$\phi$$ are trained by gradients. The target encoder starts equal to the context encoder and then follows it as an **exponential moving average** (EMA) after each step (App. A.1):

$$
\bar\theta \leftarrow m\,\bar\theta + (1 - m)\,\theta, \qquad m: 0.996 \to 1.0 \text{ linearly over training}.
$$

Unrolling the update shows what $$m$$ means. The parameter from $$n$$ steps ago carries weight $$(1-m)\,m^n$$, so the EMA is a weighted average of recent $$\theta$$'s whose weights fall by a factor $$m$$ per step.

- The weights decay with **half-life** $$\ln 2 / (-\ln m) = 173$$ steps at $$m = 0.996$$.
- The **averaging window** is about $$1/(1-m) = 250$$ steps; a parameter from 250 steps ago still carries $$m^{250} = 0.367$$ of the weight of the current one.
- If $$\theta$$ moves steadily (in the script, $$\theta_t = t$$), the EMA trails it by a constant $$m/(1-m) = 249$$ steps.

As $$m \to 1$$ at the end of training, the window grows without bound and the target encoder freezes. The paper reports that the EMA target "has proven essential for training JEAs with Vision Transformers [...], we find the same to be true for I-JEPA" (Sec. 3). For evaluation it uses the target encoder, average-pooled (App. A.1).

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
The context encoder is a student; the target encoder is the student's notes from the last few hundred lessons, averaged. The student is graded on predicting the notes, which change slowly. A target that moved as fast as the student could be dragged along to any answer, including the useless constant one.

</div>

## 5. V-JEPA: an L1 loss, and what the encoder's gradient is

V-JEPA applies the same idea to video. It masks spatio-temporal blocks covering about 90% of the clip on average (Sec. 3.2) and trains with (eq. 1):

$$
\min_{\theta, \phi}\; \big\lVert \operatorname{Pred}_\phi\big(f_\theta(x), \Delta_y\big) - \operatorname{sg}\big(f_{\bar\theta}(y)\big)\big\rVert_1 ,
$$

the same as I-JEPA "but we modify it to use an $$\ell_1$$ regression, which we found to be more stable" (Sec. 3.1). The paper then gives a "theoretical motivation" for why the stop-gradient and EMA prevent collapse. It ignores $$\Delta$$ and takes one-dimensional representations. Write $$Y = f_{\bar\theta}(y)$$ for the target, a random number, and $$e = f_\theta(x)$$ for the context embedding. The argument has two steps, and the paper states the result of each in one line. We fill them in.

### Step 1: the best L1 predictor is the conditional median

Fix the context, so $$e$$ is known, and look for the best constant guess $$c$$ of $$Y$$. The expected loss is $$\E\lvert Y - c\rvert$$ (conditional on $$e$$). The derivative of $$\lvert Y - c\rvert$$ in $$c$$ is $$-1$$ when $$Y > c$$ and $$+1$$ when $$Y < c$$, so

$$
\frac{d}{dc}\,\E\lvert Y - c\rvert = \Pr(Y < c) - \Pr(Y > c).
$$

This is negative while fewer than half the values lie below $$c$$, and positive once more than half do. So the loss is smallest where half the mass lies on each side: at the **median**. Doing this for every value of $$e$$ gives the paper's statement:

<div class="box result" markdown="1">
<p class="box-title">Optimal predictors (V-JEPA Sec. 3.1, and the L2 analogue)</p>

$$
P^\star_{L1}(e) = \operatorname{median}(Y \mid e), \qquad P^\star_{L2}(e) = \E[Y \mid e].
$$

The minimum losses are the expected spread of $$Y$$ around them:

$$
\min_P \E\lvert P(e) - Y\rvert = \E_e\,\mathrm{MAD}(Y \mid e), \qquad \min_P \E\,(P(e) - Y)^2 = \E_e\,\mathrm{Var}(Y \mid e).
$$

V-JEPA calls $$\mathrm{MAD}$$ the "median absolute deviation". The quantity in the formula is the average absolute distance from the conditional median, $$\E\big[\lvert Y - \operatorname{median}(Y\mid e)\rvert \,\big\vert\, e\big]$$.

</div>

The L2 case follows the same way: $$\frac{d}{dc}\E(Y-c)^2 = 2(c - \E Y)$$, which is zero at the mean.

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
To stand where the total walking distance to everyone in a street is smallest, stand at the middle person: moving either way brings you closer to fewer than half and farther from more than half. Squared distance punishes the far-away people more, so it pulls you toward them, to the average.

</div>

### Step 2: the encoder's gradient, with an optimal predictor

Now let the encoder weights $$\theta$$ vary. Write $$L(\theta, P)$$ for the loss with predictor $$P$$, and $$L^\star(\theta) = \min_P L(\theta, P) = L(\theta, P^\star_\theta)$$ for the loss with the best predictor for the current encoder. The paper says that substituting the optimal predictor and "evaluating the expected gradient of the encoder gives"

$$
\nabla_\theta\, \E\big\lvert P^\star(f_\theta(x)) - Y\big\rvert = \nabla_\theta\, \E\,\mathrm{MAD}\big(Y \mid f_\theta(x)\big).
$$

The step it skips is the **envelope theorem**. By the chain rule, the total change of $$L^\star$$ has two parts: the direct effect of $$\theta$$, and the effect through the best predictor moving:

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

### What the result says, and what it does not

**What it says.** With the target fixed, the encoder is pushed to lower the conditional spread of the target. The spread falls as the context keeps more of what predicts $$Y$$:

| context encoder $$e$$ | $$\mathrm{sd}(Y \mid e)$$ | min L1, exact | min L1, sampled |
|---|---|---|---|
| constant (collapsed) | 1.500 | 1.197 | 1.197 |
| keeps $$s_1$$ | 1.118 | 0.892 | 0.890 |
| keeps $$s_1$$ and $$s_2$$ | 0.500 | 0.399 | 0.398 |

In the paper's words: "the encoder must learn to capture as much information about the video as possible to minimize the deviation of the target."

**What it does not say.** The argument treats $$Y$$ as fixed. But $$Y = f_{\bar\theta}(y)$$ is produced by the target encoder, which follows $$\theta$$. If both encoders collapse to a constant, $$\mathrm{MAD} = 0$$, the smallest possible value: the trivial solution again. The paper does not claim the argument rules this out. It states a **hypothesis**: "incorporating an exponential moving average to compute the representation of y ensures that the predictor evolves faster than the encoder and remains close to optimal, thereby preventing collapse" (Sec. 3.1). It credits the analysis to Grill et al. (BYOL), adapted to the L1 loss.

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
If the answer key is fixed, the only way to score well is to read the question carefully: the student learns. If the student also writes the answer key, the easiest perfect score is a blank key and blank answers. The EMA keeps the key from following the student too quickly, but it is a heuristic, not a proof.

</div>

## 6. LLM-JEPA: two views of the same knowledge

LLM-JEPA adds a JEPA term to a language model's usual loss (eq. 2):

$$
\mathcal L_{\text{LLM-JEPA}} = \underbrace{\sum_{\ell=2}^{L}\mathcal L_{\text{LLM}}\big(\text{Text}_{1:\ell-1}, \text{Text}_\ell\big)}_{\text{generative}} \;+\; \lambda\cdot \underbrace{d\big(\operatorname{Pred}(\operatorname{Enc}(\text{Text})),\ \operatorname{Enc}(\text{Code})\big)}_{\text{JEPA}} .
$$

- $$\mathcal L_{\text{LLM}}$$ is next-token cross-entropy (eq. 1): predict token $$\ell$$ from tokens $$1$$ to $$\ell - 1$$.
- $$\operatorname{Enc}$$ is the language model itself; the embedding of a sequence is "the hidden_state of the last token from the last layer".
- $$\operatorname{Pred}$$ is the same model run on $$k$$ appended `[PRED]` tokens; $$k = 0$$ is the identity (§3).
- $$d$$ is a cosine distance, since "it is now widely accepted in vision to leverage the cosine similarity", and $$\lambda \ge 0$$ weights the two terms.

The pairs are "different views of the same underlying knowledge": a natural-language description and the regular expression or SQL query it describes (Sec. 3.1). Unlike masked patches of one image, Text and Code are two separate renderings of one underlying thing. Part 9 shows why this difference, **good views** versus **bad views**, decides whether two encoders end up aligned.

The paper adds no separate anti-collapse term; the generative term stays in the loss. Our reading: a constant last-token embedding would hurt next-token prediction, so the generative term discourages collapse indirectly. The paper does not make this argument itself.

## 7. Research link: Δ as a target-sequence token

In my brain MRI project, idea C trains a JEPA whose context is one acquisition and whose target is another acquisition of the same anatomy: T1 as context, a registered FLAIR as target. The predictor has to know *which* sequence to predict, so it gets a target-sequence token. In this post's terms that token is $$\Delta$$, and §3's example says what happens without it: the predictor can only predict the average over sequences, and the encoder receives no signal about how they differ.

## What to carry forward

- **A JEPA is a conditional prediction in embedding space.** Context encoder, predictor, conditioning variable $$\Delta$$, target encoder, distance, and something against collapse. I-JEPA, V-JEPA and LLM-JEPA are choices of these parts.
- **With an optimal predictor, the loss is the target's conditional spread.** Variance for L2, absolute deviation around the median for L1. Lowering it teaches the encoder only while the target cannot simply become constant. Part 5 is about the methods that prevent collapse.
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
| $$m$$ | EMA momentum, 0.996 to 1.0 in I-JEPA |
| $$B_i$$, $$M$$ | target block $$i$$ (set of patches), number of target blocks |
| $$s_{y_j}$$, $$\hat s_{y_j}$$ | target embedding of patch $$j$$, its prediction |
| $$Y$$, $$e$$ | target embedding and context embedding as random variables (§5) |
| $$P^\star$$, $$L^\star$$ | optimal predictor, loss with the optimal predictor |
| $$\mathrm{MAD}(Y\mid e)$$ | $$\E\big[\lvert Y - \operatorname{median}(Y\mid e)\rvert \,\big\vert\, e\big]$$ |
| $$\lambda$$, $$k$$ | LLM-JEPA term weight, number of `[PRED]` tokens |

</div>

Next: [Collapse, and how the LeCun family prevents it](/blog/2026/prh-jepa-5-collapse/) derives VICReg and Barlow Twins as whitening in disguise and shows how to monitor collapse without labels.
