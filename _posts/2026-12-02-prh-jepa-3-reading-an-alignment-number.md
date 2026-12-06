---
title: "PRH and JEPA, part 3: reading an alignment number"
description: "The Platonic Representation Hypothesis reports alignment of 0.16. Is that a lot? This post derives the chance level of mutual nearest neighbours, builds a permutation null, and shows on real data how N, κ, network width and fitted rotations move the number."
tags: [JEPA, Representation learning, Math notes]
math: true
---

{% include series-prh-jepa.html current=3 %}

[Part 1](/blog/2026/prh-jepa-1-what-prh-claims/) ended with a question the PRH paper leaves open itself: its cross-modal alignment "only reaches a score of 0.16" out of 1. Is that a lot or a little? A number means nothing without something to compare it to. This post builds those comparison points:

- what the score would be **by pure chance**;
- how much it **wobbles** when you change the data;
- what **inflates** it: the number of samples, the number of neighbours, the width of the network, and maps fitted on the data.

Everything is checked on real data. The post ends with a checklist for reading any alignment number, which we will reuse for the JEPA theorem paper later in the series.

**The story of this post in one paragraph.** An alignment score is a count of shared neighbours, and counts can be high for reasons that have nothing to do with two models learning the same world. Some overlap happens by pure chance, and we can compute exactly how much. Beyond chance, the score also moves with things the experimenter chooses: how many items, how many neighbours, how wide the network is even before training, how many layers were tried, and whether a map was fitted on the same pairs it is scored on. The tension to keep in mind: **"above chance" is a low bar, and "meaningful" is a high one.** Each section adds one reference point between them, and the checklist at the end collects them. Part 10 uses that checklist to read the JEPA theorem paper's numbers.

<!--more-->

**Code:** every number in this post comes from [`post3_alignment_numbers.py`](https://github.com/luumsk/luumsk.github.io/blob/main/assets/code/prh-jepa/post3_alignment_numbers.py) (NumPy and scikit-learn, runs in about ten seconds).

**One analogy for the whole post.** Two people each write, for everyone in a town, a list of that person's 10 closest friends. The alignment score is how much their lists agree. Each section asks: how much would two such lists agree even if neither writer knew anything about friendship?

## 1. A testbed: two halves of a digit

We need two "modalities" that look at the same objects but see different things. Take the 1,797 handwritten digits that come with scikit-learn (8×8 pixel images) and cut each one down the middle:

- modality 1 sees only the **left half** (32 pixels);
- modality 2 sees only the **right half** (32 pixels).

Both halves come from the same digit, but neither one fully determines the other, much like a photo and its caption. As encoders we first use the raw pixels themselves, and later untrained random networks.

Using the PRH's protocol ($$N = 1024$$ pairs, $$\kappa = 10$$ neighbours, cosine similarity; [part 1, §3](/blog/2026/prh-jepa-1-what-prh-claims/)), the mutual nearest-neighbour alignment between the two halves is

$$
m_{\text{NN}}(\text{left}, \text{right}) = 0.197 .
$$

That is raw pixels, with no learning at all, and the score is already higher than the PRH's 0.16. So the size of a score alone tells us little. We need to know what it would be by chance, how much it varies, and what else pushes it up or down.

## 2. The chance level, derived

Suppose the two representations have nothing to do with each other. Then item $$i$$'s neighbours in the second space, $$S(\psi_i)$$, are just $$\kappa$$ items picked at random from the other $$N - 1$$, regardless of its neighbours $$S(\phi_i)$$ in the first space. How large would the overlap be?

**The average.** Write the overlap as a count: for each neighbour $$j$$ of $$\phi_i$$, add 1 if $$j$$ is also a neighbour of $$\psi_i$$.

$$
\big\lvert S(\phi_i)\cap S(\psi_i)\big\rvert = \sum_{j \in S(\phi_i)} \mathbf 1\big[j \in S(\psi_i)\big].
$$

Here $$\mathbf 1[\cdot]$$ is an **indicator**: 1 if the condition holds, 0 otherwise. Each indicator is 1 with probability $$\kappa/(N-1)$$, because $$S(\psi_i)$$ is $$\kappa$$ items out of $$N-1$$. The average of a sum is the sum of the averages (linearity of expectation), so the expected overlap is $$\kappa \cdot \kappa/(N-1)$$. Divide by $$\kappa$$ and average over all items:

<div class="box result" markdown="1">
<p class="box-title">Chance level of mutual κ-NN</p>

$$
\E\big[m_{\text{NN}}\big] = \frac{\kappa}{N - 1}.
$$

For the PRH protocol: $$10/1023 = 0.0098$$. In plain words: two unrelated models share about 1% of their neighbours.

</div>

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
Two writers who know nothing about the town each pick 10 "closest friends" for a person at random from 1,024 people. On average their picks share only 0.1 people. Any overlap much larger than that needs an explanation.

</div>

**The spread.** The overlap of one item follows a **hypergeometric distribution**: the distribution of how many marked balls you get when you draw $$\kappa$$ balls, without putting them back, from an urn of $$N-1$$ balls of which $$\kappa$$ are marked. Its variance is

$$
\mathrm{Var}\,\big\lvert S(\phi_i)\cap S(\psi_i)\big\rvert = \kappa\,\frac{\kappa}{N-1}\,\Big(1 - \frac{\kappa}{N-1}\Big)\,\frac{N-1-\kappa}{N-2} .
$$

For $$\kappa = 10$$ and $$N = 1024$$, one item's score (overlap divided by $$\kappa$$) has standard deviation 0.031. If the items were independent, averaging 1,024 of them would shrink that to $$0.031/\sqrt{1024} \approx 0.0010$$.

**What this says about 0.16.** It is about 16 times the chance level, and more than 130 standard deviations above it (using the spread 0.0011 measured in §3). So the PRH's alignment is certainly not noise. But "not noise" is a low bar: the two digit halves clear it too.

## 3. The permutation null

The formula above assumes that, without a real link, neighbour sets are perfectly random. Real embeddings can break that assumption. For example, some items, called **hubs**, are a neighbour of unusually many others. A **permutation null** avoids the assumption. It keeps each space exactly as it is, and only breaks the link between them:

1. Shuffle the pairs: draw a random permutation $$p$$, and pair item $$i$$ of space 1 with item $$p(i)$$ of space 2.
2. Recompute $$m_{\text{NN}}$$ with these false pairs.
3. Repeat $$B$$ times. The $$B$$ scores show what "no real link" looks like: the **null distribution**.

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
Keep both lists exactly as written, but shuffle the names at the top of the second writer's lists, so each list now describes the wrong person. Each list still has its own shape (popular people stay popular), but the link between the two writers is broken. Any agreement that survives the shuffle is coincidence, which is exactly what we want to measure.

</div>

On the digit halves, with $$B = 1000$$, the null has mean $$0.0098$$ and standard deviation $$0.0011$$, matching the formula of §2. Two useful numbers follow:

- **p-value**: the fraction of shuffles that score at least as high as the real pairing, $$\big(1 + \#\{\text{null} \ge \text{observed}\}\big)/(1 + B) = 1/1001 \approx 0.001$$. No shuffle came close, and $$1/(B+1)$$ is the smallest p-value that $$B$$ shuffles can ever give.
- **Calibrated score**: $$(m - \mu_0)/(1 - \mu_0)$$, where $$\mu_0$$ is the null mean. It rescales the score so that chance is 0 and perfect agreement is 1. For the halves it is $$0.189$$. At $$N = 1024$$ the correction is small. When chance is high (small $$N$$, large $$\kappa$$, see §5), it matters.

In code, the only subtle step is translating neighbour indices after the shuffle:

```python
for _ in range(1000):
    p = rng.permutation(N)                   # item i <-> item p[i]
    b_shuffled = np.argsort(p)[b[p]]         # neighbours of p[i], renamed
    null.append(mnn(a, b_shuffled, k))
```

`a` and `b` hold each item's neighbour indices in the two spaces. Item $$i$$'s false partner is $$p(i)$$, whose neighbours are `b[p[i]]`. Those are space-2 indices, and `np.argsort(p)` (the inverse permutation) renames them to the space-1 items they are falsely paired with.

## 4. Chance is not uncertainty

The permutation null answers one question: *is there any alignment at all?* It does not answer another: *is model A more aligned than model B?* For that, we need to know how much the score changes when we use different items.

Drawing 30 different subsets of 1,024 digits (out of 1,797) gives scores from 0.184 to 0.206, with standard deviation **0.0054**: five times the null's 0.0011. The subsets overlap, so this even understates the variation between truly independent samples.

<div class="box def" markdown="1">
<p class="box-title">Rule</p>
To compare two models, score both on the **same items**, and estimate the uncertainty by resampling the items (the **bootstrap**: redraw the items with replacement and recompute), not by shuffling the pairs. At $$N = 1024$$ and $$\kappa = 10$$, a difference of about 0.01 between two models is within what you get just from picking different items.

</div>

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
The shuffle tells you whether the two writers agree at all. It does not tell you how much their agreement would change if you had asked about a different 1,024 townspeople. To claim that one pair of writers agrees more than another pair, you need that second answer, and you get it by redrawing the townspeople.

</div>

## 5. What moves the number

### N and κ

The score of the same two digit halves, averaged over 5 random subsets for each $$N$$ (one run for $$N = 1797$$, the full set). In brackets: the score divided by the chance level $$\kappa/(N-1)$$.

| $$N$$ | $$\kappa = 1$$ | $$\kappa = 10$$ | $$\kappa = 50$$ |
|---|---|---|---|
| 128 | 0.163 (20.6×) | 0.329 (4.2×) | 0.461 (1.2×) |
| 256 | 0.115 (29.3×) | 0.292 (7.4×) | 0.343 (1.7×) |
| 512 | 0.079 (40.1×) | 0.247 (12.6×) | 0.334 (3.4×) |
| 1024 | 0.058 (59.5×) | 0.192 (19.7×) | 0.313 (6.4×) |
| 1797 | 0.057 (102.9×) | 0.162 (29.1×) | 0.275 (9.9×) |

The table shows two trends that pull in opposite directions:

- **With more items, the raw score falls.** With 1,023 other items to choose from, the 10 nearest are a very tight neighbourhood, much tighter than the 10 nearest out of 127. Tight neighbourhoods depend on fine details, and fine details are exactly where the two halves of a digit disagree.
- **With more items, the score rises relative to chance.** The chance level falls even faster than the score.

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
"Who are your 10 closest friends?" means something very different in a village of 128 people than in a town of 1,797. In the town, the 10 closest are a tiny, very specific circle, so two writers must agree on fine details to match. But a match there is also far less likely by luck.

</div>

At $$N = 128$$ and $$\kappa = 50$$, a score of 0.46 is barely above its chance level of 0.39. So a score only means something together with its $$N$$ and $$\kappa$$, and two models can only be compared with the same $$N$$, $$\kappa$$ and items.

### Width, without any learning

Now replace the raw pixels with an **untrained** one-layer network, $$\phi(x) = \mathrm{ReLU}(W^\top x)$$. Its weights $$W \in \R^{d\times w}$$ are random Gaussian numbers, and $$w$$ is the number of hidden units (the **width**). We compare two such networks built from different random seeds.

<figure>
<svg viewBox="0 0 640 310" role="img" aria-label="Line chart of mutual 10-NN alignment against network width from 4 to 4096, log scale. Two untrained networks on the same input rise from 0.02 to 0.94. Untrained networks on the left and right halves rise from 0.02 to 0.20 and level off at the raw-pixel value of 0.20." style="width:100%;height:auto;color:var(--text);font:12px system-ui,sans-serif">
  <g stroke="currentColor" opacity="0.15"><path d="M70 250 H600 M70 195 H600 M70 140 H600 M70 85 H600 M70 30 H600"/></g>
  <g fill="currentColor" opacity="0.75" text-anchor="end"><text x="62" y="254">0</text><text x="62" y="199">0.25</text><text x="62" y="144">0.5</text><text x="62" y="89">0.75</text><text x="62" y="34">1</text></g>
  <g fill="currentColor" opacity="0.75" text-anchor="middle"><text x="80" y="270">4</text><text x="180" y="270">16</text><text x="280" y="270">64</text><text x="380" y="270">256</text><text x="480" y="270">1024</text><text x="580" y="270">4096</text><text x="330" y="295">width w (hidden units, log scale)</text></g>
  <text x="18" y="140" fill="currentColor" opacity="0.75" text-anchor="middle" transform="rotate(-90 18 140)">mutual 10-NN</text>
  <path d="M70 206.7 H600" stroke="currentColor" stroke-dasharray="4 4" opacity="0.5"/>
  <text x="596" y="224" fill="currentColor" opacity="0.75" text-anchor="end" font-size="11">raw pixels, left vs right: 0.197</text>
  <path d="M70 247.8 H600" stroke="currentColor" stroke-dasharray="2 4" opacity="0.5"/>
  <text x="596" y="243" fill="currentColor" opacity="0.75" text-anchor="end" font-size="11">chance: 0.0098</text>
  <polyline fill="none" stroke-width="2" style="stroke:var(--demo-tp, #1f6fd1)" points="80,245.4 180,199.4 280,127.5 380,80.4 480,55.5 580,44.3"/>
  <polyline fill="none" stroke-width="2" style="stroke:var(--demo-fn, #e82f81)" points="80,245.2 180,226.9 280,212.8 380,208.9 480,206.4 580,205.3"/>
  <g style="fill:var(--demo-tp, #1f6fd1);stroke:var(--bg)" stroke-width="2">
    <circle cx="80" cy="245.4" r="5"><title>width 4, same input: 0.021</title></circle><circle cx="180" cy="199.4" r="5"><title>width 16, same input: 0.230</title></circle>
    <circle cx="280" cy="127.5" r="5"><title>width 64, same input: 0.557</title></circle><circle cx="380" cy="80.4" r="5"><title>width 256, same input: 0.771</title></circle>
    <circle cx="480" cy="55.5" r="5"><title>width 1024, same input: 0.884</title></circle><circle cx="580" cy="44.3" r="5"><title>width 4096, same input: 0.935</title></circle>
  </g>
  <g style="fill:var(--demo-fn, #e82f81);stroke:var(--bg)" stroke-width="2">
    <circle cx="80" cy="245.2" r="5"><title>width 4, left vs right: 0.022</title></circle><circle cx="180" cy="226.9" r="5"><title>width 16, left vs right: 0.105</title></circle>
    <circle cx="280" cy="212.8" r="5"><title>width 64, left vs right: 0.169</title></circle><circle cx="380" cy="208.9" r="5"><title>width 256, left vs right: 0.187</title></circle>
    <circle cx="480" cy="206.4" r="5"><title>width 1024, left vs right: 0.198</title></circle><circle cx="580" cy="205.3" r="5"><title>width 4096, left vs right: 0.203</title></circle>
  </g>
  <g fill="currentColor"><text x="268" y="108" text-anchor="end">two random nets, same input</text><text x="300" y="186">random nets, left half vs right half</text></g>
  <g transform="translate(82 12)">
    <rect width="12" height="3" y="-4" style="fill:var(--demo-tp, #1f6fd1)"/><text x="18" y="0" fill="currentColor">same input</text>
    <rect x="110" width="12" height="3" y="-4" style="fill:var(--demo-fn, #e82f81)"/><text x="128" y="0" fill="currentColor">left vs right</text>
  </g>
</svg>
<figcaption>Mutual 10-NN between two untrained one-layer ReLU networks with different random weights, N = 1024 digits. Hover a point for its value.</figcaption>
</figure>

| width $$w$$ | 4 | 16 | 64 | 256 | 1024 | 4096 |
|---|---|---|---|---|---|---|
| same input | 0.021 | 0.230 | 0.557 | 0.771 | 0.884 | 0.935 |
| left vs right | 0.022 | 0.105 | 0.169 | 0.187 | 0.198 | 0.203 |

Two networks that have learned nothing agree more and more as they get wider: from 0.02 to 0.94 on the same input.

**Why wider random networks agree.** A random network's kernel is an average over its hidden units:

$$
\frac1w\big\langle\phi(x), \phi(x')\big\rangle = \frac1w\sum_{j=1}^{w}\mathrm{ReLU}(u_j^\top x)\,\mathrm{ReLU}(u_j^\top x'),
$$

where $$u_j$$ is column $$j$$ of $$W$$, the weights of hidden unit $$j$$. These $$w$$ terms are independent random draws of the same kind. By the **law of large numbers**, an average of many such draws settles down to its expected value, here a fixed kernel:

$$
k_\infty(x, x') = \E_u\big[\mathrm{ReLU}(u^\top x)\,\mathrm{ReLU}(u^\top x')\big].
$$

The **central limit theorem** adds that the remaining random wobble shrinks like $$1/\sqrt w$$. Two networks with different seeds both settle on the *same* $$k_\infty$$, so their neighbourhoods agree more and more as $$w$$ grows. And $$k_\infty$$ depends only on the inputs themselves. That is why the left-versus-right curve levels off at the raw-pixel score: a wide random network just passes on the geometry of its input, and adds nothing.

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
Two writers who know nothing about friendship both guess "friends are people who live nearby", reading the same street map. Each glances at a few random streets (hidden units); with 4 glances their guesses are noisy, with 4,096 they are stable. So their lists agree more and more as they look harder, yet neither learned anything about friendship: they only copied the map. That is a wide random network.

</div>

<div class="box def" markdown="1">
<p class="box-title">Rule</p>
Alignment that grows with model size can come from width alone, without any learning. So the right baseline for a trained model is an untrained model of the same architecture and size. The PRH's Fig. 2 does include randomly initialized models as a group.

</div>

### Taking a maximum over layers

The PRH computes alignment for every pair of layers and reports the highest score (App. C). The best of many tries is higher than a typical single try, even when nothing real is going on. How much higher? Suppose the null scores of the $$n_{\text{cmp}}$$ comparisons were independent Gaussians with mean $$\mu_0$$ and standard deviation $$s$$. The **union bound** says the chance that at least one of them exceeds $$\mu_0 + st$$ is at most $$n_{\text{cmp}}$$ times the chance for a single one, $$\Pr(\max > \mu_0 + st) \le n_{\text{cmp}}\,e^{-t^2/2}$$. This becomes small once $$t$$ passes $$\sqrt{2\ln n_{\text{cmp}}}$$, which puts the expected maximum near

$$
\E\big[\max\big] \approx \mu_0 + s\sqrt{2\ln n_{\text{cmp}}}.
$$

For 24 × 24 = 576 layer pairs, with $$\mu_0 = 0.0098$$ and $$s = 0.0011$$, this gives 0.0137, and a direct simulation gives 0.0132. That is an inflation of about 0.003, negligible next to scores of 0.16. So picking the best layer pair is not what drives the PRH's numbers. It is still worth checking whenever a score is the best of many tries.

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
Ask 576 pairs of writers who know nothing about the town, and report only the pair whose lists overlap most. That pair will look better than chance, even though none of them knows anything. Reporting the best of many tries makes chance look better than it is.

</div>

## 6. Fitted rotations need held-out pairs

Mutual nearest neighbours fit nothing to the data. Other protocols first **fit a map** between the two spaces on some paired data, then score how well it matches items. The JEPA theorem paper does this. It fits an orthogonal Procrustes rotation ([part 0, §6](/blog/2026/prh-jepa-0-toolkit/)) on validation pairs, then reports **R@1** (recall at 1): the fraction of items whose closest match, after the rotation, is their true partner.

A rotation in $$\R^{k}$$ has $$k(k-1)/2$$ free parameters, which is 2,016 for $$k = 64$$. That is a lot of freedom. Here is what it does with two sets of 64-dimensional embeddings that are **completely unrelated** (independent random noise):

| pairs used to fit | R@1 on those pairs | chance | R@1 on 1,000 new pairs |
|---|---|---|---|
| 16 | 1.000 | 0.063 | 0.004 |
| 64 | 1.000 | 0.016 | 0.000 |
| 128 | 0.992 | 0.008 | 0.002 |
| 1,024 | 0.079 | 0.001 | 0.002 |

With up to about $$2k$$ pairs, the rotation lines up unrelated points with their "partners" almost perfectly. This is **overfitting**: the map memorizes the pairs it was fitted on. On new pairs it is at chance level every time (0.000 to 0.004, against a chance of 0.001).

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
Suppose you may redraw the second writer's notes with thousands of adjustable knobs, using a few people whose lists you know should match. You can make those few match perfectly, even between lists written about two different towns. Only people you never tuned on reveal whether the lists really agree.

</div>

<div class="box def" markdown="1">
<p class="box-title">Rule</p>
A score computed through a fitted map only means something on pairs the map never saw (**held-out** pairs), and its chance level is $$1/N_{\text{test}}$$. The JEPA theorem paper fits its rotation on validation pairs and does not select anything using the test pairs (Sec. 3.2). Post 10 reads its numbers with this in mind.

</div>

## A checklist for any alignment number

1. **Which metric**, and what does it ignore? ([part 1](/blog/2026/prh-jepa-1-what-prh-claims/))
2. **Which $$N$$ and $$\kappa$$**, and were all models scored on the same items?
3. **The chance level**: $$\kappa/(N-1)$$ for mutual κ-NN, or a permutation null.
4. **The uncertainty**: resample the items before calling one model more aligned than another.
5. **The baseline**: an untrained network of the same size.
6. **Selection**: is the score the best of many layers, seeds or settings?
7. **Fitted maps**: scored on held-out pairs only, with chance $$1/N_{\text{test}}$$.

Applied to the PRH's 0.16: it is 16 times chance and more than 130 null standard deviations above it, so the alignment is real. It was measured at $$N = 1024$$ and $$\kappa = 10$$, as the best over layer pairs. How much the two models share beyond that is the open question the authors themselves point out. The JEPA theorem paper later in the series reports its main results with the same protocol (mutual 10-NN on 1,024 WIT pairs), so this checklist carries over directly.

<div class="box notation" markdown="1">
<p class="box-title">Notation in this post</p>

| Symbol | Meaning |
|---|---|
| $$N$$, $$\kappa$$ | number of paired items, number of neighbours |
| $$S(\phi_i)$$, $$S(\psi_i)$$ | neighbour sets of item $$i$$ in the two spaces |
| $$\kappa/(N-1)$$ | chance level of $$m_{\text{NN}}$$ |
| $$p$$, $$B$$ | random permutation (false pairing), number of permutations |
| $$\mu_0$$, $$s$$ | mean and standard deviation of the null |
| $$(m - \mu_0)/(1-\mu_0)$$ | calibrated score |
| $$\phi(x) = \mathrm{ReLU}(W^\top x)$$, $$w$$ | untrained one-layer network, its width |
| $$u_j$$, $$k_\infty$$ | weights of hidden unit $$j$$, the infinite-width kernel |
| $$n_{\text{cmp}}$$ | number of comparisons the maximum is taken over |
| R@1 | fraction of items whose closest match after mapping is their true partner |

</div>

Next: Part II of the series starts with JEPA itself. [Post 4](/blog/2026/prh-jepa-4-jepa-first-principles/) explains what a JEPA learns: to guess a summary of the hidden part of an input from the visible part, why its loss rewards keeping information, and why the same loss also rewards collapse.
