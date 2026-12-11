---
title: "JEPA in figures: a visual introduction"
description: "A figure-first introduction to Joint-Embedding Predictive Architectures, following Yann LeCun's position paper: energy-based self-supervised learning, the JEPA architecture with its latent variable, collapse and the four training criteria, hierarchical JEPA, and how I-JEPA, V-JEPA and LLM-JEPA instantiate the idea."
tags: [JEPA, Self-supervised learning, Representation learning]
math: true
read_time: 12
---

A **Joint-Embedding Predictive Architecture** (JEPA) learns by predicting the *representation* of one part of the input from the representation of another part, not the part itself. This post explains the idea mostly in figures, following the paper that introduced it: Yann LeCun, [*A Path Towards Autonomous Machine Intelligence*](https://openreview.net/forum?id=BZ5a1r-kVsf) (2022).

<!--more-->

One running example comes from the paper itself: **a car approaching a fork in the road**. We observe the car before the fork ($$x$$) and want to relate it to the car a few seconds later ($$y$$).

## 1. What is a JEPA?

**What it is.** A JEPA is a **model architecture for self-supervised learning**. It has three parts:

- two **encoders**, one for $$x$$ and one for $$y$$, which turn each input into a representation, $$s_x$$ and $$s_y$$;
- a **predictor**, which maps $$s_x$$ to a guess $$\tilde s_y$$, optionally with a **latent variable** $$z$$ for what $$x$$ cannot tell us;
- an **energy**, the distance between $$\tilde s_y$$ and $$s_y$$, which scores how well $$x$$ and $$y$$ fit together.

**What it does.** It sees one part of the input ($$x$$) and not another ($$y$$), for example the next seconds of a video or a masked image region. There are no labels; the data supervises itself. It learns to **predict the representation of $$y$$ from the representation of $$x$$**:

- the energy is **low** when $$x$$ and $$y$$ fit together and **high** when they don't;
- it **never generates $$y$$** itself: "it does not actually predict $$y$$, but predicts the representation of $$y$$";
- so the $$y$$ encoder is free to **drop details that can't be predicted**, such as the trees along the road.

<div class="box def" markdown="1">
<p class="box-title">What is the energy?</p>

The energy is **one number for a pair $$(x, y)$$**: how badly $$y$$ fits $$x$$.

- **Low energy:** $$y$$ fits $$x$$. The car before the fork, then the car on the left branch.
- **High energy:** $$y$$ does not fit $$x$$. The car before the fork, then the car in the grass.

In a JEPA it is just a **distance**. Encode both inputs, predict $$s_y$$ from $$s_x$$, and measure how far the guess is from the real $$s_y$$. A close guess means low energy.

It is a score, not a probability: it does not have to sum to 1 over all $$y$$. Training makes it low on real pairs from the data. The hard part is keeping it high elsewhere (§4).

</div>

Why score pairs instead of predicting $$y$$? Because "there may be an infinite number of $$y$$ that are compatible with a given $$x$$". A score, the energy $$F(x, y)$$, can accept all of them.

<figure>
<svg viewBox="0 0 760 396" role="img" aria-label="One observed x, a car before a fork, and three candidate continuations y: the car on the left branch, on the right branch, or off the road between them. The energy F(x, y) is low for both branches and high for leaving the road. Below: a model that predicts a single y by averaging the two branches puts the car between them, off the road." style="width:100%;height:auto;color:var(--text);font:13px system-ui,sans-serif">
  <defs><marker id="jf1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0 L10 5 L0 10 z" fill="currentColor"/></marker></defs>
  <rect x="20" y="132" width="170" height="64" rx="8" fill="none" stroke="currentColor" stroke-opacity="0.25"/>
  <path d="M30 164.0 H90 L180 147 M90 164.0 L180 181" fill="none" stroke-linecap="round" stroke-linejoin="round" style="stroke:var(--surface-2)" stroke-width="13"/>
  <path d="M30 164.0 H90 L180 147 M90 164.0 L180 181" fill="none" stroke="currentColor" stroke-opacity="0.35" stroke-width="1" stroke-dasharray="4 4"/>
  <rect x="48" y="158.0" width="20" height="12" rx="3" style="fill:var(--pink-num)"/>
  <text x="105.0" y="122" text-anchor="middle" font-weight="600" style="fill:var(--pink-num)">x: what we see</text><text x="105.0" y="216" text-anchor="middle" font-size="12" style="fill:var(--text-2)">a car before a fork</text>
  <text x="385.0" y="18" text-anchor="middle" font-weight="600" style="fill:var(--demo-tp, #1f6fd1)">possible y</text><text x="600" y="18" font-weight="600" fill="currentColor">energy F(x, y)</text>
  <rect x="300" y="44" width="170" height="64" rx="8" fill="none" stroke="currentColor" stroke-opacity="0.25"/>
  <path d="M310 76.0 H370 L460 59 M370 76.0 L460 93" fill="none" stroke-linecap="round" stroke-linejoin="round" style="stroke:var(--surface-2)" stroke-width="13"/>
  <path d="M310 76.0 H370 L460 59 M370 76.0 L460 93" fill="none" stroke="currentColor" stroke-opacity="0.35" stroke-width="1" stroke-dasharray="4 4"/>
  <rect x="428" y="56" width="20" height="12" rx="3" style="fill:var(--demo-tp, #1f6fd1)"/>
  <path d="M196 164.0 C240 164.0 250 76.0 294 76.0" fill="none" stroke="currentColor" stroke-width="1.2" marker-end="url(#jf1)"/>
  <text x="304" y="38" font-size="11" style="fill:var(--text-2)">left branch</text>
  <rect x="600" y="67.0" width="16" height="18" rx="4" style="fill:var(--primary)"/><text x="600" y="102.0" font-size="12" fill="currentColor">low: compatible</text>
  <rect x="300" y="132" width="170" height="64" rx="8" fill="none" stroke="currentColor" stroke-opacity="0.25"/>
  <path d="M310 164.0 H370 L460 147 M370 164.0 L460 181" fill="none" stroke-linecap="round" stroke-linejoin="round" style="stroke:var(--surface-2)" stroke-width="13"/>
  <path d="M310 164.0 H370 L460 147 M370 164.0 L460 181" fill="none" stroke="currentColor" stroke-opacity="0.35" stroke-width="1" stroke-dasharray="4 4"/>
  <rect x="428" y="172" width="20" height="12" rx="3" style="fill:var(--demo-tp, #1f6fd1)"/>
  <path d="M196 164.0 C240 164.0 250 164.0 294 164.0" fill="none" stroke="currentColor" stroke-width="1.2" marker-end="url(#jf1)"/>
  <text x="304" y="126" font-size="11" style="fill:var(--text-2)">right branch</text>
  <rect x="600" y="155.0" width="18" height="18" rx="4" style="fill:var(--primary)"/><text x="600" y="190.0" font-size="12" fill="currentColor">low: compatible</text>
  <rect x="300" y="220" width="170" height="64" rx="8" fill="none" stroke="currentColor" stroke-opacity="0.25"/>
  <path d="M310 252.0 H370 L460 235 M370 252.0 L460 269" fill="none" stroke-linecap="round" stroke-linejoin="round" style="stroke:var(--surface-2)" stroke-width="13"/>
  <path d="M310 252.0 H370 L460 235 M370 252.0 L460 269" fill="none" stroke="currentColor" stroke-opacity="0.35" stroke-width="1" stroke-dasharray="4 4"/>
  <rect x="414" y="246.0" width="20" height="12" rx="3" style="fill:var(--demo-tp, #1f6fd1)"/>
  <path d="M196 164.0 C240 164.0 250 252.0 294 252.0" fill="none" stroke="currentColor" stroke-width="1.2" marker-end="url(#jf1)"/>
  <text x="304" y="214" font-size="11" style="fill:var(--text-2)">off the road</text>
  <rect x="600" y="243.0" width="120" height="18" rx="4" style="fill:var(--pink)"/><text x="600" y="278.0" font-size="12" fill="currentColor">high: not compatible</text>
  <path d="M20 310 H740" stroke="currentColor" stroke-opacity="0.25" stroke-dasharray="4 4"/>
  <rect x="300" y="322" width="170" height="64" rx="8" fill="none" stroke="currentColor" stroke-opacity="0.25"/>
  <path d="M310 354.0 H370 L460 337 M370 354.0 L460 371" fill="none" stroke-linecap="round" stroke-linejoin="round" style="stroke:var(--surface-2)" stroke-width="13"/>
  <path d="M310 354.0 H370 L460 337 M370 354.0 L460 371" fill="none" stroke="currentColor" stroke-opacity="0.35" stroke-width="1" stroke-dasharray="4 4"/>
  <rect x="414" y="348.0" width="20" height="12" rx="3" fill="none" style="stroke:var(--pink)" stroke-width="1.6" stroke-dasharray="3 2"/>
  <rect x="428" y="334" width="20" height="12" rx="3" style="fill:var(--demo-tp, #1f6fd1)" opacity="0.25"/><rect x="428" y="362" width="20" height="12" rx="3" style="fill:var(--demo-tp, #1f6fd1)" opacity="0.25"/>
  <text x="20" y="348" font-weight="600" fill="currentColor">Predict one y instead?</text><text x="20" y="368" font-size="12" style="fill:var(--text-2)">it must pick one branch</text><text x="20" y="384" font-size="12" style="fill:var(--text-2)">or average them:</text>
  <text x="600" y="350" font-size="12" fill="currentColor">average of left and right</text><text x="600" y="368" font-size="12" style="fill:var(--pink-num)">= a car off the road</text>
</svg>
<figcaption>One observed x and several possible y. The energy scores each pair: low for both branches, high for leaving the road. A model that must output a single y can only pick one branch or average them, and the average is a car between the branches, which is not a possible future.</figcaption>
</figure>

**Key idea.** The general principle: learn representations $$s_x = g_x(x)$$ and $$s_y = g_y(y)$$ such that

1. $$s_x$$ and $$s_y$$ are **maximally informative** about $$x$$ and $$y$$, and
2. $$s_y$$ can **easily be predicted** from $$s_x$$.

These two pull against each other: a trade-off between "making the evolution of the world predictable in the representation space, and capturing as much information as possible about the world state in the representation".

## 2. Generative vs joint-embedding vs JEPA

<figure>
<svg viewBox="-10 0 680 290" role="img" aria-label="Three architectures. Joint-embedding: x and y each go through an encoder and the energy is the distance between the two representations. Generative latent-variable: x goes through an encoder and a predictor that also takes a latent z, and the output is compared with y itself. JEPA: x goes through an encoder and a predictor that takes a latent z; y goes through its own encoder; the energy is the distance between the predicted and the actual representation of y." style="width:100%;height:auto;color:var(--text);font:12px system-ui,sans-serif">
  <defs><marker id="jf2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0 L10 5 L0 10 z" fill="currentColor"/></marker></defs>
  <g fill="currentColor" text-anchor="middle" font-weight="600"><text x="110" y="16">(a) joint-embedding</text><text x="330" y="16">(b) generative (latent variable)</text><text x="550" y="16">(c) JEPA</text></g>
  <g transform="translate(0 0)">
    <rect x="40" y="28" width="140" height="48" rx="8" style="fill:var(--primary-tonal);stroke:var(--primary);stroke-width:1.5"/><text x="110" y="49" text-anchor="middle" fill="currentColor">D(s<tspan baseline-shift="sub" font-size="9">x</tspan>, s<tspan baseline-shift="sub" font-size="9">y</tspan>)</text><text x="110" y="67" text-anchor="middle" font-size="10" fill="currentColor">representations</text>
    <rect x="46.0" y="146" width="58" height="28" rx="6" fill="none" stroke="currentColor" stroke-width="1.2"/><text x="75.0" y="164.0" text-anchor="middle" fill="currentColor">Enc</text>
    <rect x="116.0" y="146" width="58" height="28" rx="6" fill="none" stroke="currentColor" stroke-width="1.2"/><text x="145.0" y="164.0" text-anchor="middle" fill="currentColor">Enc</text>
    <g fill="none" stroke="currentColor" stroke-width="1.2" marker-end="url(#jf2)"><path d="M75 208 V176"/><path d="M75 146 V80"/><path d="M145 208 V176"/><path d="M145 146 V80"/></g>
    <text x="75" y="224" text-anchor="middle" fill="currentColor">x</text><text x="145" y="224" text-anchor="middle" fill="currentColor">y</text>
  </g>
  <g transform="translate(220 0)">
    <rect x="40" y="28" width="140" height="48" rx="8" style="fill:var(--pink);fill-opacity:0.16;stroke:var(--pink);stroke-width:1.5"/><text x="110" y="49" text-anchor="middle" fill="currentColor">D(y, ỹ)</text><text x="110" y="67" text-anchor="middle" font-size="10" fill="currentColor">pixels / tokens</text>
    <rect x="46.0" y="146" width="58" height="28" rx="6" fill="none" stroke="currentColor" stroke-width="1.2"/><text x="75.0" y="164.0" text-anchor="middle" fill="currentColor">Enc</text>
    <rect x="46.0" y="100" width="58" height="28" rx="6" fill="none" stroke="currentColor" stroke-width="1.2"/><text x="75.0" y="118.0" text-anchor="middle" fill="currentColor">Pred</text>
    <text x="10" y="118" text-anchor="end" font-weight="600" fill="currentColor">z</text>
    <g fill="none" stroke="currentColor" stroke-width="1.2" marker-end="url(#jf2)"><path d="M75 208 V176"/><path d="M75 146 V130"/><path d="M75 100 V80"/><path d="M14 114 H43.0"/><path d="M145 208 V80"/></g>
    <text x="75" y="224" text-anchor="middle" fill="currentColor">x</text><text x="145" y="224" text-anchor="middle" fill="currentColor">y</text>
  </g>
  <g transform="translate(440 0)">
    <rect x="40" y="28" width="140" height="48" rx="8" style="fill:var(--primary-tonal);stroke:var(--primary);stroke-width:1.5"/><text x="110" y="49" text-anchor="middle" fill="currentColor">D(s<tspan baseline-shift="sub" font-size="9">y</tspan>, s̃<tspan baseline-shift="sub" font-size="9">y</tspan>)</text><text x="110" y="67" text-anchor="middle" font-size="10" fill="currentColor">representations</text>
    <rect x="46.0" y="146" width="58" height="28" rx="6" fill="none" stroke="currentColor" stroke-width="1.2"/><text x="75.0" y="164.0" text-anchor="middle" fill="currentColor">Enc</text>
    <rect x="46.0" y="100" width="58" height="28" rx="6" fill="none" stroke="currentColor" stroke-width="1.2"/><text x="75.0" y="118.0" text-anchor="middle" fill="currentColor">Pred</text>
    <text x="10" y="118" text-anchor="end" font-weight="600" fill="currentColor">z</text>
    <rect x="116.0" y="146" width="58" height="28" rx="6" fill="none" stroke="currentColor" stroke-width="1.2"/><text x="145.0" y="164.0" text-anchor="middle" fill="currentColor">Enc</text>
    <g fill="none" stroke="currentColor" stroke-width="1.2" marker-end="url(#jf2)"><path d="M75 208 V176"/><path d="M75 146 V130"/><path d="M75 100 V80"/><path d="M14 114 H43.0"/><path d="M145 208 V176"/><path d="M145 146 V80"/></g>
    <text x="75" y="224" text-anchor="middle" fill="currentColor">x</text><text x="145" y="224" text-anchor="middle" fill="currentColor">y</text>
  </g>
  <g text-anchor="middle" font-size="11">
    <text x="110" y="254" style="fill:var(--pink-num)" font-weight="600">can collapse:</text><text x="110" y="270" style="fill:var(--text-2)">constant, equal codes</text>
    <text x="330" y="254" style="fill:var(--pink-num)" font-weight="600">can collapse:</text><text x="330" y="270" style="fill:var(--text-2)">z carries too much information</text>
    <text x="550" y="254" style="fill:var(--pink-num)" font-weight="600">can collapse:</text><text x="550" y="270" style="fill:var(--text-2)">either way</text>
  </g>
</svg>
<figcaption>Teal: the energy is measured between representations. Pink: between y and its reconstruction. z is a latent variable.</figcaption>
</figure>

| | predicts | many compatible y through | collapses when |
|---|---|---|---|
| joint-embedding | nothing; compares $$s_x$$, $$s_y$$ | encoder invariance | encoders ignore inputs: $$s_x = s_y =$$ constant |
| generative, latent variable | $$y$$ itself | the latent $$z$$ | $$z$$ is too "large", e.g. same dimension as $$y$$ |
| **JEPA** | **$$s_y$$ from $$s_x$$** | **invariance and $$z$$** | **either of the above** |

**Key idea.** A JEPA is "a combination of the Joint Embedding Architecture and the Latent-Variable Generative Architecture". It is **non-generative**: it "does not actually predict $$y$$, but predicts the representation of $$y$$". A plain deterministic predictor of $$y$$ cannot collapse, but it outputs one $$y$$ per $$x$$ and cannot represent several compatible futures.

Why not just generate $$y$$? "It is essentially impossible to predict every pixel value of every future frame. The details of the texture on a carpet, the leaves of a tree moving in the wind, or the ripples on a pond, cannot be predicted accurately". A JEPA can leave such details out of $$s_y$$.

## 3. The architecture

<figure>
<svg viewBox="0 0 760 290" role="img" aria-label="JEPA architecture. x goes through encoder x to s_x, then the predictor, which also takes the latent variable z, outputs the predicted representation s-tilde-y. y goes through encoder y to s_y. The energy is the distance D between s_y and the prediction." style="width:100%;height:auto;color:var(--text);font:13px system-ui,sans-serif">
  <defs><marker id="jf3" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 z" fill="currentColor"/></marker></defs>
  <g stroke="currentColor" stroke-width="1.3">
    <rect x="20" y="42" width="66" height="40" rx="8" style="fill:var(--pink);fill-opacity:0.16;stroke:var(--pink)"/>
    <rect x="20" y="218" width="66" height="40" rx="8" style="fill:var(--demo-tp, #1f6fd1);fill-opacity:0.16;stroke:var(--demo-tp, #1f6fd1)"/>
    <rect x="130" y="36" width="130" height="52" rx="9" style="fill:var(--surface-2)"/>
    <rect x="130" y="212" width="130" height="52" rx="9" style="fill:var(--surface-2)"/>
    <rect x="350" y="36" width="130" height="52" rx="9" style="fill:var(--primary-tonal);stroke:var(--primary)" stroke-width="2"/>
    <rect x="590" y="118" width="150" height="64" rx="9" fill="none"/>
  </g>
  <circle cx="415" cy="150" r="22" style="fill:var(--surface-2);stroke:var(--primary)" stroke-width="2" stroke-dasharray="4 3"/>
  <g fill="currentColor" text-anchor="middle">
    <text x="53" y="67" font-weight="600">x</text><text x="53" y="243" font-weight="600">y</text>
    <text x="195" y="58" font-weight="600">encoder</text><text x="195" y="76">Enc<tspan baseline-shift="sub" font-size="10">x</tspan></text>
    <text x="195" y="234" font-weight="600">encoder</text><text x="195" y="252">Enc<tspan baseline-shift="sub" font-size="10">y</tspan></text>
    <text x="415" y="58" font-weight="600">predictor</text><text x="415" y="76">Pred(s<tspan baseline-shift="sub" font-size="10">x</tspan>, z)</text>
    <text x="415" y="156" font-weight="700">z</text>
    <text x="665" y="144" font-weight="600">energy</text><text x="665" y="164">D(s<tspan baseline-shift="sub" font-size="10">y</tspan>, s̃<tspan baseline-shift="sub" font-size="10">y</tspan>)</text>
  </g>
  <g fill="none" stroke="currentColor" stroke-width="1.4" marker-end="url(#jf3)">
    <path d="M86 62 H126"/><path d="M260 62 H346"/><path d="M415 128 V92"/><path d="M480 62 H665 V114"/>
    <path d="M86 238 H126"/><path d="M260 238 H665 V186"/>
  </g>
  <g fill="currentColor" font-size="12"><text x="292" y="54">s<tspan baseline-shift="sub" font-size="9">x</tspan></text><text x="540" y="54">s̃<tspan baseline-shift="sub" font-size="9">y</tspan> (prediction)</text><text x="440" y="230">s<tspan baseline-shift="sub" font-size="9">y</tspan></text></g>
  <g font-size="12" style="fill:var(--text-2)" text-anchor="end"><text x="386" y="146">latent: what x cannot tell</text><text x="386" y="162">about y (inferred, not observed)</text></g>
  <g font-size="12" style="fill:var(--text-2)"><text x="130" y="186">the two encoders may differ:</text><text x="130" y="202">x and y can be video and audio</text></g>
</svg>
<figcaption>The energy is the prediction error in representation space.</figcaption>
</figure>

<div class="box def" markdown="1">
<p class="box-title">The JEPA energy</p>

$$
E_w(x, y, z) = D\big(s_y,\ \operatorname{Pred}(s_x, z)\big), \qquad F_w(x, y) = \min_{z \in \mathcal Z} E_w(x, y, z)
$$

$$s_x, s_y$$: representations of $$x$$ and $$y$$. $$z$$: a **latent variable**, "information necessary to predict $$s_y$$ that is not present in $$s_x$$". It is not given; it is **inferred** by finding the $$z$$ that best explains $$y$$.

</div>

<figure>
<svg viewBox="0 0 720 250" role="img" aria-label="A car drives toward a fork in the road. The road splits into a left (upper) and a right (lower) branch. The observed future y has the car on the left branch. Predicting with z = 0, left, gives low energy; z = 1, right, gives high energy. Trees along the road are irrelevant details the encoders can ignore." style="width:100%;height:auto;color:var(--text);font:13px system-ui,sans-serif">
  <g fill="none" stroke-linecap="round" stroke-linejoin="round">
    <path d="M20 140 H300 L420 60 H560 M300 140 L420 220 H560" style="stroke:var(--surface-2)" stroke-width="40"/>
    <path d="M20 140 H300 L420 60 H560 M300 140 L420 220 H560" stroke="currentColor" stroke-width="1.2" stroke-dasharray="8 8" opacity="0.4"/>
  </g>
  <g style="fill:var(--green)" fill-opacity="0.55">
    <circle cx="60" cy="96" r="13"/><circle cx="110" cy="92" r="10"/><circle cx="170" cy="98" r="12"/><circle cx="90" cy="186" r="12"/><circle cx="470" cy="140" r="13"/><circle cx="505" cy="132" r="10"/>
  </g>
  <text x="140" y="74" text-anchor="middle" style="fill:var(--text-2)" font-size="12">trees: irrelevant detail</text>
  <!-- car x -->
  <rect x="150" y="128" width="44" height="24" rx="6" style="fill:var(--pink)"/>
  <text x="172" y="176" text-anchor="middle" style="fill:var(--pink-num)" font-weight="600">x: before the fork</text>
  <!-- left branch: observed y -->
  <rect x="500" y="48" width="44" height="24" rx="6" style="fill:var(--demo-tp, #1f6fd1)"/>
  <text x="522" y="34" text-anchor="middle" style="fill:var(--demo-tp, #1f6fd1)" font-weight="600">y: car took the left branch</text>
  <!-- right branch: alternative -->
  <rect x="500" y="208" width="44" height="24" rx="6" fill="none" style="stroke:var(--text-2)" stroke-width="1.5" stroke-dasharray="4 3"/>
  <g font-size="12" fill="currentColor">
    <text x="580" y="64" font-weight="600">z = 0 (left)</text><text x="580" y="80" style="fill:var(--text-2)">prediction matches s<tspan baseline-shift="sub" font-size="9">y</tspan></text><text x="580" y="96" style="fill:var(--primary)" font-weight="600">low energy</text>
    <text x="580" y="214" font-weight="600">z = 1 (right)</text><text x="580" y="230" style="fill:var(--text-2)">prediction misses s<tspan baseline-shift="sub" font-size="9">y</tspan></text><text x="580" y="246" style="fill:var(--pink-num)" font-weight="600">high energy</text>
  </g>
</svg>
<figcaption>The paper's example. s<sub>x</sub> and s<sub>y</sub> keep the car's position, orientation and velocity and ignore "the trees bordering the road or the texture of the sidewalk". z is a binary latent: left or right. Minimizing over z picks z = 0.</figcaption>
</figure>

**Key idea.** A JEPA has two ways to deal with the many possible $$y$$:

- **Encoder invariance.** If many $$y$$ map to the same $$s_y$$ (the same car, different trees), they all get the same energy.
- **The latent variable $$z$$.** Varying $$z$$ over its set gives a set of plausible predictions, one per possible future.

Simpler variants exist: no predictor at all (the two representations must be equal), or a fixed predictor with no latent.

## 4. Training a JEPA, and collapse

Training must give the energy the right shape: **low on training pairs, higher everywhere else**. Pushing the energy of training pairs down is easy. The hard part is keeping it up elsewhere. Otherwise the energy landscape **collapses**: it becomes "flat", the same low energy for every $$y$$.

Take one $$x$$, the car before the fork, and look at the energy of three possible $$y$$: the left branch, the right branch, and the car in the grass. A healthy JEPA gives low energy to the branches and high energy to the grass. A collapsed JEPA gives low energy to all three. The energy alone looks the same for every kind of collapse. The difference is *which part breaks*: the encoders (the representations carry too little) or the latent $$z$$ (it carries too much). To see it, look inside, at where the three $$y$$ land in the space of $$s_y$$ and where the predictions land:

<figure>
<svg viewBox="0 0 760 660" role="img" aria-label="Energy for one x, the car before the fork, and three candidate y: left branch, right branch, car in the grass. Each panel shows where the three y land in the space of s_y, where the predictions land, and the resulting energies. (a) Healthy: predictions at the two branches, grass far away, so grass gets high energy. (b) Complete collapse: all three y map to the same s_y, so all energies are zero. (c) Dimensional collapse: s_y uses one direction only, grass lands next to left, so grass gets low energy. (d) Collapse through z: s_y is fine, but the predictions for all z cover the whole space, so all energies are zero." style="width:100%;height:auto;color:var(--text);font:13px system-ui,sans-serif">
  <g transform="translate(0 0)">
  <rect x="0" y="0" width="372" height="300" rx="10" style="fill:var(--surface-2)"/>
  <text x="186.0" y="22" text-anchor="middle" font-weight="600" fill="currentColor">(a) healthy</text>
  <g text-anchor="middle" font-size="11" style="fill:var(--text-2)"><text x="186.0" y="40" >predictions sit at the two branches;</text><text x="186.0" y="55" >grass is far from both</text></g>
  <rect x="16" y="74" width="150" height="150" rx="6" style="fill:var(--bg)" stroke="currentColor" stroke-opacity="0.25"/>
  <path d="M91 185 L62 126" fill="none" stroke="currentColor" stroke-opacity="0.6" stroke-dasharray="2 3"/><text x="63" y="162" font-size="11" font-weight="600" fill="currentColor">E</text>
  <text x="91.0" y="240" text-anchor="middle" font-size="11" style="fill:var(--text-2)">space of s<tspan baseline-shift="sub" font-size="8">y</tspan></text>
  <circle cx="54" cy="116" r="12" fill="none" style="stroke:var(--primary)" stroke-width="2" stroke-dasharray="3 2.5"/>
  <circle cx="128" cy="116" r="12" fill="none" style="stroke:var(--primary)" stroke-width="2" stroke-dasharray="3 2.5"/>
  <circle cx="54" cy="116" r="5" style="fill:var(--demo-tp, #1f6fd1)"/>
  <text x="54" y="98" text-anchor="middle" font-size="10.5" fill="currentColor">left</text>
  <circle cx="128" cy="116" r="5" style="fill:var(--demo-tp, #1f6fd1)"/>
  <text x="128" y="98" text-anchor="middle" font-size="10.5" fill="currentColor">right</text>
  <circle cx="91" cy="192" r="5" style="fill:var(--pink)"/>
  <text x="91" y="216" text-anchor="middle" font-size="10.5" fill="currentColor">grass</text>
  <path d="M200 84 V206 H364" fill="none" stroke="currentColor" stroke-opacity="0.5"/>
  <g font-size="10" style="fill:var(--text-2)" text-anchor="end"><text x="196" y="90" >high</text><text x="196" y="152.0" font-weight="600" fill="currentColor">E</text><text x="196" y="206" >low</text></g>
  <rect x="208" y="203.0" width="28" height="3.0" rx="2" style="fill:var(--demo-tp, #1f6fd1)"><title>left: energy low</title></rect>
  <text x="222" y="198" text-anchor="middle" font-size="10" style="fill:var(--text-2)">≈0</text>
  <text x="222" y="221" text-anchor="middle" font-size="11" fill="currentColor">left</text>
  <rect x="266" y="107.4" width="28" height="98.6" rx="2" style="fill:var(--pink)"><title>grass: energy high</title></rect>
  <text x="280" y="221" text-anchor="middle" font-size="11" fill="currentColor">grass</text>
  <rect x="324" y="203.0" width="28" height="3.0" rx="2" style="fill:var(--demo-tp, #1f6fd1)"><title>right: energy low</title></rect>
  <text x="338" y="198" text-anchor="middle" font-size="10" style="fill:var(--text-2)">≈0</text>
  <text x="338" y="221" text-anchor="middle" font-size="11" fill="currentColor">right</text>
  <text x="186.0" y="262" text-anchor="middle" font-size="12" font-weight="600" style="fill:var(--text-2)">grass: high energy, rejected</text>
  <text x="186.0" y="280" text-anchor="middle" font-size="11" style="fill:var(--text-2)">the energy carries information</text>
  </g>
  <g transform="translate(388 0)">
  <rect x="0" y="0" width="372" height="300" rx="10" style="fill:var(--surface-2)"/>
  <text x="186.0" y="22" text-anchor="middle" font-weight="600" fill="currentColor">(b) complete collapse</text>
  <g text-anchor="middle" font-size="11" style="fill:var(--text-2)"><text x="186.0" y="40" >the encoders map every input</text><text x="186.0" y="55" >to the same vector</text></g>
  <rect x="16" y="74" width="150" height="150" rx="6" style="fill:var(--bg)" stroke="currentColor" stroke-opacity="0.25"/>
  <text x="91" y="178" text-anchor="middle" font-size="10.5" fill="currentColor">left = right = grass</text>
  <text x="91.0" y="240" text-anchor="middle" font-size="11" style="fill:var(--text-2)">space of s<tspan baseline-shift="sub" font-size="8">y</tspan></text>
  <circle cx="91" cy="149" r="12" fill="none" style="stroke:var(--primary)" stroke-width="2" stroke-dasharray="3 2.5"/>
  <circle cx="89" cy="149" r="5" style="fill:var(--demo-tp, #1f6fd1)"/>
  <circle cx="93" cy="149" r="5" style="fill:var(--demo-tp, #1f6fd1)"/>
  <circle cx="91" cy="149" r="5" style="fill:var(--pink)"/>
  <path d="M200 84 V206 H364" fill="none" stroke="currentColor" stroke-opacity="0.5"/>
  <g font-size="10" style="fill:var(--text-2)" text-anchor="end"><text x="196" y="90" >high</text><text x="196" y="152.0" font-weight="600" fill="currentColor">E</text><text x="196" y="206" >low</text></g>
  <rect x="208" y="203.0" width="28" height="3.0" rx="2" style="fill:var(--demo-tp, #1f6fd1)"><title>left: energy low</title></rect>
  <text x="222" y="198" text-anchor="middle" font-size="10" style="fill:var(--text-2)">≈0</text>
  <text x="222" y="221" text-anchor="middle" font-size="11" fill="currentColor">left</text>
  <rect x="266" y="203.0" width="28" height="3.0" rx="2" style="fill:var(--pink)"><title>grass: energy low</title></rect>
  <text x="280" y="198" text-anchor="middle" font-size="10" style="fill:var(--text-2)">≈0</text>
  <text x="280" y="221" text-anchor="middle" font-size="11" fill="currentColor">grass</text>
  <rect x="324" y="203.0" width="28" height="3.0" rx="2" style="fill:var(--demo-tp, #1f6fd1)"><title>right: energy low</title></rect>
  <text x="338" y="198" text-anchor="middle" font-size="10" style="fill:var(--text-2)">≈0</text>
  <text x="338" y="221" text-anchor="middle" font-size="11" fill="currentColor">right</text>
  <text x="186.0" y="262" text-anchor="middle" font-size="12" font-weight="600" style="fill:var(--pink-num)">grass: low energy, accepted</text>
  <text x="186.0" y="280" text-anchor="middle" font-size="11" style="fill:var(--text-2)">all three y have the same s<tspan baseline-shift="sub" font-size="8">y</tspan></text>
  </g>
  <g transform="translate(0 316)">
  <rect x="0" y="0" width="372" height="300" rx="10" style="fill:var(--surface-2)"/>
  <text x="186.0" y="22" text-anchor="middle" font-weight="600" fill="currentColor">(c) dimensional collapse</text>
  <g text-anchor="middle" font-size="11" style="fill:var(--text-2)"><text x="186.0" y="40" >the encoders use only one direction:</text><text x="186.0" y="55" >grass and left get almost the same s<tspan baseline-shift="sub" font-size="8">y</tspan></text></g>
  <rect x="16" y="74" width="150" height="150" rx="6" style="fill:var(--bg)" stroke="currentColor" stroke-opacity="0.25"/>
  <path d="M24 149 H158" stroke="currentColor" stroke-opacity="0.35" stroke-width="1.5"/><text x="91" y="202" text-anchor="middle" font-size="10" style="fill:var(--text-2)">the one direction used</text>
  <text x="91.0" y="240" text-anchor="middle" font-size="11" style="fill:var(--text-2)">space of s<tspan baseline-shift="sub" font-size="8">y</tspan></text>
  <circle cx="53" cy="149" r="12" fill="none" style="stroke:var(--primary)" stroke-width="2" stroke-dasharray="3 2.5"/>
  <circle cx="128" cy="149" r="12" fill="none" style="stroke:var(--primary)" stroke-width="2" stroke-dasharray="3 2.5"/>
  <circle cx="50" cy="149" r="5" style="fill:var(--demo-tp, #1f6fd1)"/>
  <text x="50" y="129" text-anchor="middle" font-size="10.5" fill="currentColor">left</text>
  <circle cx="62" cy="149" r="5" style="fill:var(--pink)"/>
  <text x="62" y="175" text-anchor="middle" font-size="10.5" fill="currentColor">grass</text>
  <circle cx="128" cy="149" r="5" style="fill:var(--demo-tp, #1f6fd1)"/>
  <text x="128" y="129" text-anchor="middle" font-size="10.5" fill="currentColor">right</text>
  <path d="M200 84 V206 H364" fill="none" stroke="currentColor" stroke-opacity="0.5"/>
  <g font-size="10" style="fill:var(--text-2)" text-anchor="end"><text x="196" y="90" >high</text><text x="196" y="152.0" font-weight="600" fill="currentColor">E</text><text x="196" y="206" >low</text></g>
  <rect x="208" y="203.0" width="28" height="3.0" rx="2" style="fill:var(--demo-tp, #1f6fd1)"><title>left: energy low</title></rect>
  <text x="222" y="198" text-anchor="middle" font-size="10" style="fill:var(--text-2)">≈0</text>
  <text x="222" y="221" text-anchor="middle" font-size="11" fill="currentColor">left</text>
  <rect x="266" y="199.0" width="28" height="7.0" rx="2" style="fill:var(--pink)"><title>grass: energy low</title></rect>
  <text x="280" y="194.04" text-anchor="middle" font-size="10" style="fill:var(--text-2)">≈0</text>
  <text x="280" y="221" text-anchor="middle" font-size="11" fill="currentColor">grass</text>
  <rect x="324" y="203.0" width="28" height="3.0" rx="2" style="fill:var(--demo-tp, #1f6fd1)"><title>right: energy low</title></rect>
  <text x="338" y="198" text-anchor="middle" font-size="10" style="fill:var(--text-2)">≈0</text>
  <text x="338" y="221" text-anchor="middle" font-size="11" fill="currentColor">right</text>
  <text x="186.0" y="262" text-anchor="middle" font-size="12" font-weight="600" style="fill:var(--pink-num)">grass: low energy, accepted</text>
  <text x="186.0" y="280" text-anchor="middle" font-size="11" style="fill:var(--text-2)">the feature “off the road” was lost</text>
  </g>
  <g transform="translate(388 316)">
  <rect x="0" y="0" width="372" height="300" rx="10" style="fill:var(--surface-2)"/>
  <text x="186.0" y="22" text-anchor="middle" font-weight="600" fill="currentColor">(d) collapse through z</text>
  <g text-anchor="middle" font-size="11" style="fill:var(--text-2)"><text x="186.0" y="40" >s<tspan baseline-shift="sub" font-size="8">y</tspan> is fine, but z can say anything:</text><text x="186.0" y="55" >some z always makes the prediction fit</text></g>
  <rect x="16" y="74" width="150" height="150" rx="6" style="fill:var(--bg)" stroke="currentColor" stroke-opacity="0.25"/>
  <rect x="20" y="78" width="142" height="142" rx="4" style="fill:var(--primary-tonal);stroke:var(--primary)" stroke-width="2" stroke-dasharray="3 2.5"/><text x="91" y="156" text-anchor="middle" font-size="10" style="fill:var(--primary)">Pred(s<tspan baseline-shift="sub" font-size="8">x</tspan>, z) for all z</text>
  <text x="91.0" y="240" text-anchor="middle" font-size="11" style="fill:var(--text-2)">space of s<tspan baseline-shift="sub" font-size="8">y</tspan></text>
  <circle cx="54" cy="116" r="5" style="fill:var(--demo-tp, #1f6fd1)"/>
  <text x="54" y="98" text-anchor="middle" font-size="10.5" fill="currentColor">left</text>
  <circle cx="128" cy="116" r="5" style="fill:var(--demo-tp, #1f6fd1)"/>
  <text x="128" y="98" text-anchor="middle" font-size="10.5" fill="currentColor">right</text>
  <circle cx="91" cy="192" r="5" style="fill:var(--pink)"/>
  <text x="91" y="216" text-anchor="middle" font-size="10.5" fill="currentColor">grass</text>
  <path d="M200 84 V206 H364" fill="none" stroke="currentColor" stroke-opacity="0.5"/>
  <g font-size="10" style="fill:var(--text-2)" text-anchor="end"><text x="196" y="90" >high</text><text x="196" y="152.0" font-weight="600" fill="currentColor">E</text><text x="196" y="206" >low</text></g>
  <rect x="208" y="203.0" width="28" height="3.0" rx="2" style="fill:var(--demo-tp, #1f6fd1)"><title>left: energy low</title></rect>
  <text x="222" y="198" text-anchor="middle" font-size="10" style="fill:var(--text-2)">≈0</text>
  <text x="222" y="221" text-anchor="middle" font-size="11" fill="currentColor">left</text>
  <rect x="266" y="203.0" width="28" height="3.0" rx="2" style="fill:var(--pink)"><title>grass: energy low</title></rect>
  <text x="280" y="198" text-anchor="middle" font-size="10" style="fill:var(--text-2)">≈0</text>
  <text x="280" y="221" text-anchor="middle" font-size="11" fill="currentColor">grass</text>
  <rect x="324" y="203.0" width="28" height="3.0" rx="2" style="fill:var(--demo-tp, #1f6fd1)"><title>right: energy low</title></rect>
  <text x="338" y="198" text-anchor="middle" font-size="10" style="fill:var(--text-2)">≈0</text>
  <text x="338" y="221" text-anchor="middle" font-size="11" fill="currentColor">right</text>
  <text x="186.0" y="262" text-anchor="middle" font-size="12" font-weight="600" style="fill:var(--pink-num)">grass: low energy, accepted</text>
  <text x="186.0" y="280" text-anchor="middle" font-size="11" style="fill:var(--text-2)">predictions cover the whole space</text>
  </g>
  <circle cx="40" cy="642" r="5" style="fill:var(--demo-tp, #1f6fd1)"/>
  <circle cx="54" cy="642" r="5" style="fill:var(--pink)"/>
  <text x="66" y="646" font-size="11.5" fill="currentColor">s<tspan baseline-shift="sub" font-size="8">y</tspan> of a candidate y</text>
  <circle cx="245" cy="642" r="9" fill="none" style="stroke:var(--primary)" stroke-width="2" stroke-dasharray="3 2.5"/>
  <text x="262" y="646" font-size="11.5" fill="currentColor">a prediction Pred(s<tspan baseline-shift="sub" font-size="8">x</tspan>, z)</text>
  <rect x="460" y="633" width="12" height="14" rx="2" style="fill:var(--text-2)"/>
  <text x="480" y="646" font-size="11.5" fill="currentColor">energy E = distance to the nearest prediction</text>
</svg>
<figcaption>Energy for one x, the car before the fork, and three candidate y. The square is the space of s<sub>y</sub>; the energy of a y is its distance to the nearest prediction. (a) The predictions sit at the two branches and grass is far away. (b) The encoders give every input the same vector, so every y is predicted perfectly. (c) The encoders keep only one direction; grass and left differ only in a lost direction, so they land together. (d) The representations are fine, but z is so rich that the set of predictions covers the whole space. In (b) and (c) the encoders are broken; in (d) the latent is. The energy looks the same in all three: low for every y.</figcaption>
</figure>

| collapse | what happens | prevented by |
|---|---|---|
| informational collapse of the representations, complete (b) | $$s_x$$, $$s_y$$ constant: the same vector for every input | maximizing the information in $$s_x$$ and $$s_y$$ |
| informational collapse of the representations, dimensional (c) | $$s_x$$, $$s_y$$ weakly informative: they vary along only a few directions | maximizing the information in $$s_x$$ and $$s_y$$ |
| collapse through the latent (d) | the predictor ignores $$s_x$$ and copies $$z$$ | limiting the information in $$z$$: make it "discrete, low-dimensional, sparse, or noisy" |

Training pushes the energy **down** on training pairs. Something must also keep it **up** on everything else. There are two families of methods:

- **Contrastive:** also show the model *wrong* pairs (contrastive samples) and push their energy up. The energy only rises where a wrong pair was placed. To cover the whole space, the number of wrong pairs "may grow exponentially with the dimension".
- **Regularized:** add a term that limits how much of the space can have low energy. Pushing the training pairs down then leaves the rest high, with no wrong pairs needed. The paper argues for this family.

<figure>
<svg viewBox="0 0 760 290" role="img" aria-label="Energy over y for one fixed x. Left, contrastive: the energy is pushed down at the four training points and pulled up only at two contrastive samples; elsewhere, for example at the far left and far right, it stays low. Right, regularized: the energy is pushed down at the training points and a regularizer limits the low-energy region, so the energy is high everywhere except narrow wells at the data." style="width:100%;height:auto;color:var(--text);font:13px system-ui,sans-serif">
  <defs><marker id="jfA1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0 L10 5 L0 10 z" fill="currentColor"/></marker><marker id="jfA2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0 L10 5 L0 10 z" style="fill:var(--pink)"/></marker></defs>
  <g fill="currentColor" font-weight="600" text-anchor="middle"><text x="195" y="22">contrastive</text><text x="565" y="22">regularized</text></g>
  <path d="M40 50 V210 H350" fill="none" stroke="currentColor" stroke-width="1" opacity="0.5"/>
  <path d="M40.0 177.0 L41.0 177.0 L42.1 177.0 L43.1 177.0 L44.1 177.0 L45.2 177.0 L46.2 177.0 L47.2 177.0 L48.3 177.0 L49.3 177.0 L50.3 177.0 L51.4 177.0 L52.4 177.0 L53.4 177.0 L54.5 177.0 L55.5 177.0 L56.5 177.0 L57.6 177.0 L58.6 177.0 L59.6 177.0 L60.7 177.0 L61.7 177.0 L62.7 177.0 L63.8 177.0 L64.8 177.0 L65.8 177.0 L66.9 177.0 L67.9 177.0 L68.9 177.0 L70.0 177.0 L71.0 177.0 L72.0 177.0 L73.1 177.0 L74.1 177.0 L75.1 177.0 L76.2 177.0 L77.2 177.0 L78.2 177.0 L79.3 177.0 L80.3 177.0 L81.3 177.0 L82.4 177.0 L83.4 177.0 L84.4 177.0 L85.5 177.0 L86.5 177.0 L87.5 177.0 L88.6 177.0 L89.6 177.0 L90.6 177.0 L91.7 177.0 L92.7 177.0 L93.7 177.0 L94.8 177.0 L95.8 177.0 L96.8 177.0 L97.9 177.0 L98.9 177.0 L99.9 177.0 L101.0 177.0 L102.0 177.0 L103.0 177.0 L104.1 177.0 L105.1 177.0 L106.1 177.1 L107.2 177.1 L108.2 177.1 L109.2 177.2 L110.3 177.3 L111.3 177.5 L112.3 177.7 L113.4 178.0 L114.4 178.3 L115.4 178.9 L116.5 179.5 L117.5 180.3 L118.5 181.3 L119.6 182.5 L120.6 183.9 L121.6 185.5 L122.7 187.3 L123.7 189.2 L124.7 191.3 L125.8 193.4 L126.8 195.4 L127.8 197.3 L128.9 199.1 L129.9 200.5 L130.9 201.6 L132.0 202.4 L133.0 202.6 L134.0 202.5 L135.1 201.9 L136.1 201.0 L137.1 199.7 L138.2 198.3 L139.2 196.7 L140.2 195.2 L141.3 193.7 L142.3 192.5 L143.3 191.6 L144.4 191.0 L145.4 190.7 L146.4 190.9 L147.5 191.5 L148.5 192.4 L149.5 193.5 L150.6 194.9 L151.6 196.3 L152.6 197.7 L153.7 199.0 L154.7 200.1 L155.7 200.8 L156.8 201.0 L157.8 200.8 L158.8 200.1 L159.9 198.9 L160.9 197.1 L161.9 194.9 L163.0 192.2 L164.0 189.2 L165.0 186.0 L166.1 182.5 L167.1 178.8 L168.1 175.0 L169.2 171.1 L170.2 167.2 L171.2 163.2 L172.3 159.1 L173.3 154.9 L174.3 150.7 L175.4 146.4 L176.4 141.9 L177.4 137.4 L178.5 132.8 L179.5 128.0 L180.5 123.3 L181.6 118.4 L182.6 113.7 L183.6 108.9 L184.7 104.3 L185.7 99.9 L186.7 95.8 L187.8 91.9 L188.8 88.4 L189.8 85.4 L190.9 82.8 L191.9 80.7 L192.9 79.2 L194.0 78.3 L195.0 78.0 L196.0 78.3 L197.1 79.2 L198.1 80.7 L199.1 82.8 L200.2 85.4 L201.2 88.4 L202.2 91.9 L203.3 95.7 L204.3 99.9 L205.3 104.3 L206.4 108.9 L207.4 113.5 L208.4 118.2 L209.5 123.0 L210.5 127.6 L211.5 132.1 L212.6 136.5 L213.6 140.7 L214.6 144.7 L215.7 148.5 L216.7 152.1 L217.7 155.5 L218.8 158.6 L219.8 161.6 L220.8 164.5 L221.9 167.2 L222.9 169.9 L223.9 172.5 L225.0 175.1 L226.0 177.8 L227.0 180.4 L228.1 183.1 L229.1 185.8 L230.1 188.5 L231.2 191.1 L232.2 193.6 L233.2 195.9 L234.3 197.9 L235.3 199.6 L236.3 200.9 L237.4 201.8 L238.4 202.2 L239.4 202.2 L240.5 201.7 L241.5 200.8 L242.5 199.6 L243.6 198.2 L244.6 196.7 L245.6 195.1 L246.7 193.7 L247.7 192.5 L248.7 191.6 L249.8 191.0 L250.8 190.8 L251.8 191.0 L252.9 191.6 L253.9 192.5 L254.9 193.7 L256.0 195.1 L257.0 196.7 L258.0 198.2 L259.1 199.6 L260.1 200.8 L261.1 201.7 L262.2 202.2 L263.2 202.2 L264.2 201.8 L265.3 200.9 L266.3 199.6 L267.3 197.9 L268.4 195.9 L269.4 193.6 L270.4 191.1 L271.5 188.5 L272.5 185.8 L273.5 183.1 L274.6 180.4 L275.6 177.8 L276.6 175.1 L277.7 172.5 L278.7 169.9 L279.7 167.2 L280.8 164.5 L281.8 161.6 L282.8 158.6 L283.9 155.5 L284.9 152.1 L285.9 148.5 L287.0 144.7 L288.0 140.7 L289.0 136.5 L290.1 132.1 L291.1 127.6 L292.1 123.0 L293.2 118.2 L294.2 113.5 L295.2 108.9 L296.3 104.3 L297.3 99.9 L298.3 95.7 L299.4 91.9 L300.4 88.4 L301.4 85.4 L302.5 82.8 L303.5 80.7 L304.5 79.2 L305.6 78.3 L306.6 78.0 L307.6 78.3 L308.7 79.2 L309.7 80.7 L310.7 82.8 L311.8 85.4 L312.8 88.4 L313.8 91.9 L314.9 95.7 L315.9 99.9 L316.9 104.3 L318.0 108.9 L319.0 113.5 L320.0 118.2 L321.1 122.9 L322.1 127.6 L323.1 132.1 L324.2 136.4 L325.2 140.6 L326.2 144.5 L327.3 148.2 L328.3 151.6 L329.3 154.8 L330.4 157.7 L331.4 160.3 L332.4 162.6 L333.5 164.7 L334.5 166.6 L335.5 168.2 L336.6 169.6 L337.6 170.8 L338.6 171.9 L339.7 172.8 L340.7 173.6 L341.7 174.2 L342.8 174.7 L343.8 175.2 L344.8 175.6 L345.9 175.9 L346.9 176.1 L347.9 176.3 L349.0 176.4 L350.0 176.6" fill="none" style="stroke:var(--primary)" stroke-width="2.2"/>
  <g fill="currentColor" font-size="11" style="fill:var(--text-2)"><text x="34" y="58" text-anchor="end">high</text><text x="34" y="210" text-anchor="end">low</text><text x="350" y="226" text-anchor="end">y →</text><text x="34" y="134" text-anchor="end">E</text></g>
  <path d="M133.0 172.6 V194.6" stroke="currentColor" stroke-width="1.5" marker-end="url(#jfA1)"/><circle cx="133.0" cy="202.6" r="4.2" fill="currentColor"><title>training pair: energy pushed down</title></circle>
  <path d="M157.8 170.8 V192.8" stroke="currentColor" stroke-width="1.5" marker-end="url(#jfA1)"/><circle cx="157.8" cy="200.8" r="4.2" fill="currentColor"><title>training pair: energy pushed down</title></circle>
  <path d="M238.4 172.2 V194.2" stroke="currentColor" stroke-width="1.5" marker-end="url(#jfA1)"/><circle cx="238.4" cy="202.2" r="4.2" fill="currentColor"><title>training pair: energy pushed down</title></circle>
  <path d="M263.2 172.2 V194.2" stroke="currentColor" stroke-width="1.5" marker-end="url(#jfA1)"/><circle cx="263.2" cy="202.2" r="4.2" fill="currentColor"><title>training pair: energy pushed down</title></circle>
  <path d="M195.0 112.0 V87.0" style="stroke:var(--pink)" stroke-width="1.6" marker-end="url(#jfA2)"/><circle cx="195.0" cy="78.0" r="4.5" style="fill:var(--bg);stroke:var(--pink)" stroke-width="2"><title>contrastive sample: energy pulled up</title></circle>
  <path d="M306.6 112.0 V87.0" style="stroke:var(--pink)" stroke-width="1.6" marker-end="url(#jfA2)"/><circle cx="306.6" cy="78.0" r="4.5" style="fill:var(--bg);stroke:var(--pink)" stroke-width="2"><title>contrastive sample: energy pulled up</title></circle>
  <path d="M40.0 196 H102.0" style="stroke:var(--pink)" stroke-width="3" stroke-dasharray="4 3"/>
  <path d="M331.4 196 H350.0" style="stroke:var(--pink)" stroke-width="3" stroke-dasharray="4 3"/>
  <text x="43.1" y="186" font-size="11" style="fill:var(--pink-num)">still low</text>
  <path d="M410 50 V210 H720" fill="none" stroke="currentColor" stroke-width="1" opacity="0.5"/>
  <path d="M410.0 81.0 L411.0 81.0 L412.1 81.0 L413.1 81.0 L414.1 81.0 L415.2 81.0 L416.2 81.0 L417.2 81.0 L418.3 81.0 L419.3 81.0 L420.3 81.0 L421.4 81.0 L422.4 81.0 L423.4 81.0 L424.5 81.0 L425.5 81.0 L426.5 81.0 L427.6 81.0 L428.6 81.0 L429.6 81.0 L430.7 81.0 L431.7 81.0 L432.7 81.0 L433.8 81.0 L434.8 81.0 L435.8 81.0 L436.9 81.0 L437.9 81.0 L438.9 81.0 L440.0 81.0 L441.0 81.0 L442.0 81.0 L443.1 81.0 L444.1 81.0 L445.1 81.0 L446.2 81.0 L447.2 81.0 L448.2 81.0 L449.3 81.0 L450.3 81.0 L451.3 81.0 L452.4 81.0 L453.4 81.0 L454.4 81.0 L455.5 81.0 L456.5 81.0 L457.5 81.0 L458.6 81.0 L459.6 81.0 L460.6 81.0 L461.7 81.0 L462.7 81.0 L463.7 81.0 L464.8 81.1 L465.8 81.1 L466.8 81.1 L467.9 81.2 L468.9 81.3 L469.9 81.4 L471.0 81.6 L472.0 81.9 L473.0 82.2 L474.1 82.7 L475.1 83.3 L476.1 84.0 L477.2 85.0 L478.2 86.2 L479.2 87.8 L480.3 89.6 L481.3 91.9 L482.3 94.7 L483.4 98.0 L484.4 101.8 L485.4 106.2 L486.5 111.2 L487.5 116.8 L488.5 123.0 L489.6 129.7 L490.6 136.9 L491.6 144.5 L492.7 152.3 L493.7 160.2 L494.7 168.0 L495.8 175.6 L496.8 182.8 L497.8 189.5 L498.9 195.3 L499.9 200.3 L500.9 204.3 L502.0 207.0 L503.0 207.0 L504.0 207.0 L505.1 207.0 L506.1 207.0 L507.1 207.0 L508.2 205.2 L509.2 202.7 L510.2 200.2 L511.3 197.8 L512.3 195.7 L513.3 194.0 L514.4 193.0 L515.4 192.6 L516.4 193.0 L517.5 194.0 L518.5 195.7 L519.5 197.8 L520.6 200.2 L521.6 202.7 L522.6 205.2 L523.7 207.0 L524.7 207.0 L525.7 207.0 L526.8 207.0 L527.8 207.0 L528.8 207.0 L529.9 204.3 L530.9 200.3 L531.9 195.3 L533.0 189.5 L534.0 182.8 L535.0 175.6 L536.1 168.0 L537.1 160.2 L538.1 152.3 L539.2 144.5 L540.2 136.9 L541.2 129.7 L542.3 123.0 L543.3 116.8 L544.3 111.2 L545.4 106.2 L546.4 101.8 L547.4 98.0 L548.5 94.7 L549.5 91.9 L550.5 89.6 L551.6 87.8 L552.6 86.2 L553.6 85.0 L554.7 84.0 L555.7 83.3 L556.7 82.7 L557.8 82.2 L558.8 81.9 L559.8 81.6 L560.9 81.4 L561.9 81.3 L562.9 81.2 L564.0 81.2 L565.0 81.1 L566.0 81.1 L567.1 81.1 L568.1 81.1 L569.1 81.1 L570.2 81.1 L571.2 81.1 L572.2 81.2 L573.3 81.2 L574.3 81.3 L575.3 81.4 L576.4 81.6 L577.4 81.9 L578.4 82.2 L579.5 82.7 L580.5 83.3 L581.5 84.0 L582.6 85.0 L583.6 86.2 L584.6 87.8 L585.7 89.6 L586.7 91.9 L587.7 94.7 L588.8 98.0 L589.8 101.8 L590.8 106.2 L591.9 111.2 L592.9 116.8 L593.9 123.0 L595.0 129.7 L596.0 136.9 L597.0 144.5 L598.1 152.3 L599.1 160.2 L600.1 168.0 L601.2 175.6 L602.2 182.8 L603.2 189.5 L604.3 195.3 L605.3 200.3 L606.3 204.3 L607.4 207.0 L608.4 207.0 L609.4 207.0 L610.5 207.0 L611.5 207.0 L612.5 207.0 L613.6 205.2 L614.6 202.7 L615.6 200.2 L616.7 197.8 L617.7 195.7 L618.7 194.0 L619.8 193.0 L620.8 192.6 L621.8 193.0 L622.9 194.0 L623.9 195.7 L624.9 197.8 L626.0 200.2 L627.0 202.7 L628.0 205.2 L629.1 207.0 L630.1 207.0 L631.1 207.0 L632.2 207.0 L633.2 207.0 L634.2 207.0 L635.3 204.3 L636.3 200.3 L637.3 195.3 L638.4 189.5 L639.4 182.8 L640.4 175.6 L641.5 168.0 L642.5 160.2 L643.5 152.3 L644.6 144.5 L645.6 136.9 L646.6 129.7 L647.7 123.0 L648.7 116.8 L649.7 111.2 L650.8 106.2 L651.8 101.8 L652.8 98.0 L653.9 94.7 L654.9 91.9 L655.9 89.6 L657.0 87.8 L658.0 86.2 L659.0 85.0 L660.1 84.0 L661.1 83.3 L662.1 82.7 L663.2 82.2 L664.2 81.9 L665.2 81.6 L666.3 81.4 L667.3 81.3 L668.3 81.2 L669.4 81.1 L670.4 81.1 L671.4 81.1 L672.5 81.0 L673.5 81.0 L674.5 81.0 L675.6 81.0 L676.6 81.0 L677.6 81.0 L678.7 81.0 L679.7 81.0 L680.7 81.0 L681.8 81.0 L682.8 81.0 L683.8 81.0 L684.9 81.0 L685.9 81.0 L686.9 81.0 L688.0 81.0 L689.0 81.0 L690.0 81.0 L691.1 81.0 L692.1 81.0 L693.1 81.0 L694.2 81.0 L695.2 81.0 L696.2 81.0 L697.3 81.0 L698.3 81.0 L699.3 81.0 L700.4 81.0 L701.4 81.0 L702.4 81.0 L703.5 81.0 L704.5 81.0 L705.5 81.0 L706.6 81.0 L707.6 81.0 L708.6 81.0 L709.7 81.0 L710.7 81.0 L711.7 81.0 L712.8 81.0 L713.8 81.0 L714.8 81.0 L715.9 81.0 L716.9 81.0 L717.9 81.0 L719.0 81.0 L720.0 81.0" fill="none" style="stroke:var(--primary)" stroke-width="2.2"/>
  <g fill="currentColor" font-size="11" style="fill:var(--text-2)"><text x="404" y="58" text-anchor="end">high</text><text x="404" y="210" text-anchor="end">low</text><text x="720" y="226" text-anchor="end">y →</text><text x="404" y="134" text-anchor="end">E</text></g>
  <path d="M503.0 177.0 V199.0" stroke="currentColor" stroke-width="1.5" marker-end="url(#jfA1)"/><circle cx="503.0" cy="207.0" r="4.2" fill="currentColor"><title>training pair: energy pushed down</title></circle>
  <path d="M527.8 177.0 V199.0" stroke="currentColor" stroke-width="1.5" marker-end="url(#jfA1)"/><circle cx="527.8" cy="207.0" r="4.2" fill="currentColor"><title>training pair: energy pushed down</title></circle>
  <path d="M608.4 177.0 V199.0" stroke="currentColor" stroke-width="1.5" marker-end="url(#jfA1)"/><circle cx="608.4" cy="207.0" r="4.2" fill="currentColor"><title>training pair: energy pushed down</title></circle>
  <path d="M633.2 177.0 V199.0" stroke="currentColor" stroke-width="1.5" marker-end="url(#jfA1)"/><circle cx="633.2" cy="207.0" r="4.2" fill="currentColor"><title>training pair: energy pushed down</title></circle>
  <path d="M410.0 72 H720.0" style="stroke:var(--text-2)" stroke-dasharray="2 4" stroke-width="1"/>
  <text x="565.0" y="66" font-size="11" text-anchor="middle" style="fill:var(--text-2)">high everywhere else, with no extra samples</text>
  <g text-anchor="middle" font-size="12">
    <text x="195" y="250" fill="currentColor">push training pairs <tspan font-weight="600">down</tspan>, pull <tspan style="fill:var(--pink-num)" font-weight="600">wrong pairs</tspan> up</text>
    <text x="195" y="268" style="fill:var(--text-2)">energy rises only where a wrong pair was placed</text>
    <text x="565" y="250" fill="currentColor">push training pairs <tspan font-weight="600">down</tspan>, limit the low-energy volume</text>
    <text x="565" y="268" style="fill:var(--text-2)">the low region "shrink-wraps" the data</text>
  </g>
</svg>
<figcaption>Energy over y for one fixed x, drawn in 1-D. Dots: training pairs. Left: the energy goes up only at the two wrong pairs; the far left and far right were never sampled and stay low, so the model would accept them. Right: the regularizer leaves room for only a small low-energy region, so the energy is low just around the data.</figcaption>
</figure>

For a JEPA, the regularized approach becomes **four criteria**:

<figure>
<svg viewBox="0 0 760 310" role="img" aria-label="The JEPA diagram annotated with the four training criteria: 1, maximize the information in s_x; 2, maximize the information in s_y; 3, minimize the prediction error; 4, minimize the information in the latent z." style="width:100%;height:auto;color:var(--text);font:13px system-ui,sans-serif">
  <defs><marker id="jf7" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 z" fill="currentColor"/></marker></defs>
  <g stroke="currentColor" stroke-width="1.3">
    <rect x="20" y="42" width="66" height="40" rx="8" style="fill:var(--pink);fill-opacity:0.16;stroke:var(--pink)"/>
    <rect x="20" y="218" width="66" height="40" rx="8" style="fill:var(--demo-tp, #1f6fd1);fill-opacity:0.16;stroke:var(--demo-tp, #1f6fd1)"/>
    <rect x="130" y="36" width="130" height="52" rx="9" style="fill:var(--surface-2)"/>
    <rect x="130" y="212" width="130" height="52" rx="9" style="fill:var(--surface-2)"/>
    <rect x="350" y="36" width="130" height="52" rx="9" style="fill:var(--primary-tonal);stroke:var(--primary)" stroke-width="2"/>
    <rect x="575" y="118" width="178" height="64" rx="9" fill="none"/>
  </g>
  <circle cx="415" cy="150" r="22" style="fill:var(--surface-2);stroke:var(--primary)" stroke-width="2" stroke-dasharray="4 3"/>
  <g fill="currentColor" text-anchor="middle">
    <text x="53" y="67" font-weight="600">x</text><text x="53" y="243" font-weight="600">y</text>
    <text x="195" y="67" font-weight="600">Enc<tspan baseline-shift="sub" font-size="10">x</tspan></text>
    <text x="195" y="243" font-weight="600">Enc<tspan baseline-shift="sub" font-size="10">y</tspan></text>
    <text x="415" y="67" font-weight="600">Pred</text>
    <text x="415" y="156" font-weight="700">z</text>
    <text x="665" y="146" font-weight="600">D(s<tspan baseline-shift="sub" font-size="10">y</tspan>, s̃<tspan baseline-shift="sub" font-size="10">y</tspan>)</text>
  </g>
  <g fill="none" stroke="currentColor" stroke-width="1.4" marker-end="url(#jf7)">
    <path d="M86 62 H126"/><path d="M260 62 H346"/><path d="M415 128 V92"/><path d="M480 62 H665 V114"/>
    <path d="M86 238 H126"/><path d="M260 238 H665 V186"/>
  </g>
  <g font-size="13" font-weight="600">
    <g style="fill:var(--green)"><circle cx="304" cy="26" r="11"/><circle cx="304" cy="202" r="11"/></g>
    <g fill="#fff" text-anchor="middle"><text x="304" y="31">1</text><text x="304" y="207">2</text></g>
    <text x="130" y="112" style="fill:var(--green)">maximize information in s<tspan baseline-shift="sub" font-size="9">x</tspan></text>
    <text x="130" y="290" style="fill:var(--green)">maximize information in s<tspan baseline-shift="sub" font-size="9">y</tspan></text>
    <circle cx="586" cy="166" r="8" style="fill:var(--primary)"/><text x="586" y="170" fill="#fff" text-anchor="middle" font-size="10">3</text>
    <text x="598" y="170" style="fill:var(--primary)" font-size="11">minimize prediction error</text>
    <circle cx="370" cy="150" r="11" style="fill:var(--pink)"/><text x="370" y="155" fill="#fff" text-anchor="middle">4</text>
    <text x="354" y="155" style="fill:var(--pink-num)" text-anchor="end">minimize information in z</text>
  </g>
</svg>
<figcaption>Criteria 1, 2 and 4 "collectively prevent a collapse of the energy function". Criterion 3 is the energy itself.</figcaption>
</figure>

**VICReg** (Variance-Invariance-Covariance Regularization) is a regularized method that meets these criteria. Each representation first goes through an **expander** network to a larger embedding $$v$$. The loss has three terms. They differ in **what they compare**:

<figure>
<svg viewBox="0 0 760 270" role="img" aria-label="A batch of embeddings for the x side and the y side, as tables with one row per sample and one column per component. Invariance compares the same row in the two tables. Variance looks at one column. Covariance looks at a pair of columns." style="width:100%;height:auto;color:var(--text);font:13px system-ui,sans-serif">
  <rect x="80" y="66" width="25" height="25" rx="3" fill="currentColor" fill-opacity="0.24"><title>x side: sample 1, component 1</title></rect>
  <rect x="107" y="66" width="25" height="25" rx="3" fill="currentColor" fill-opacity="0.11"><title>x side: sample 1, component 2</title></rect>
  <rect x="134" y="66" width="25" height="25" rx="3" fill="currentColor" fill-opacity="0.16"><title>x side: sample 1, component 3</title></rect>
  <rect x="161" y="66" width="25" height="25" rx="3" fill="currentColor" fill-opacity="0.14"><title>x side: sample 1, component 4</title></rect>
  <rect x="188" y="66" width="25" height="25" rx="3" fill="currentColor" fill-opacity="0.16"><title>x side: sample 1, component 5</title></rect>
  <rect x="80" y="93" width="25" height="25" rx="3" fill="currentColor" fill-opacity="0.34"><title>x side: sample 2, component 1</title></rect>
  <rect x="107" y="93" width="25" height="25" rx="3" fill="currentColor" fill-opacity="0.37"><title>x side: sample 2, component 2</title></rect>
  <rect x="134" y="93" width="25" height="25" rx="3" fill="currentColor" fill-opacity="0.28"><title>x side: sample 2, component 3</title></rect>
  <rect x="161" y="93" width="25" height="25" rx="3" fill="currentColor" fill-opacity="0.22"><title>x side: sample 2, component 4</title></rect>
  <rect x="188" y="93" width="25" height="25" rx="3" fill="currentColor" fill-opacity="0.24"><title>x side: sample 2, component 5</title></rect>
  <rect x="80" y="120" width="25" height="25" rx="3" fill="currentColor" fill-opacity="0.38"><title>x side: sample 3, component 1</title></rect>
  <rect x="107" y="120" width="25" height="25" rx="3" fill="currentColor" fill-opacity="0.10"><title>x side: sample 3, component 2</title></rect>
  <rect x="134" y="120" width="25" height="25" rx="3" fill="currentColor" fill-opacity="0.28"><title>x side: sample 3, component 3</title></rect>
  <rect x="161" y="120" width="25" height="25" rx="3" fill="currentColor" fill-opacity="0.09"><title>x side: sample 3, component 4</title></rect>
  <rect x="188" y="120" width="25" height="25" rx="3" fill="currentColor" fill-opacity="0.16"><title>x side: sample 3, component 5</title></rect>
  <rect x="80" y="147" width="25" height="25" rx="3" fill="currentColor" fill-opacity="0.29"><title>x side: sample 4, component 1</title></rect>
  <rect x="107" y="147" width="25" height="25" rx="3" fill="currentColor" fill-opacity="0.16"><title>x side: sample 4, component 2</title></rect>
  <rect x="134" y="147" width="25" height="25" rx="3" fill="currentColor" fill-opacity="0.30"><title>x side: sample 4, component 3</title></rect>
  <rect x="161" y="147" width="25" height="25" rx="3" fill="currentColor" fill-opacity="0.09"><title>x side: sample 4, component 4</title></rect>
  <rect x="188" y="147" width="25" height="25" rx="3" fill="currentColor" fill-opacity="0.22"><title>x side: sample 4, component 5</title></rect>
  <rect x="80" y="174" width="25" height="25" rx="3" fill="currentColor" fill-opacity="0.18"><title>x side: sample 5, component 1</title></rect>
  <rect x="107" y="174" width="25" height="25" rx="3" fill="currentColor" fill-opacity="0.34"><title>x side: sample 5, component 2</title></rect>
  <rect x="134" y="174" width="25" height="25" rx="3" fill="currentColor" fill-opacity="0.23"><title>x side: sample 5, component 3</title></rect>
  <rect x="161" y="174" width="25" height="25" rx="3" fill="currentColor" fill-opacity="0.13"><title>x side: sample 5, component 4</title></rect>
  <rect x="188" y="174" width="25" height="25" rx="3" fill="currentColor" fill-opacity="0.20"><title>x side: sample 5, component 5</title></rect>
  <rect x="80" y="201" width="25" height="25" rx="3" fill="currentColor" fill-opacity="0.36"><title>x side: sample 6, component 1</title></rect>
  <rect x="107" y="201" width="25" height="25" rx="3" fill="currentColor" fill-opacity="0.30"><title>x side: sample 6, component 2</title></rect>
  <rect x="134" y="201" width="25" height="25" rx="3" fill="currentColor" fill-opacity="0.10"><title>x side: sample 6, component 3</title></rect>
  <rect x="161" y="201" width="25" height="25" rx="3" fill="currentColor" fill-opacity="0.21"><title>x side: sample 6, component 4</title></rect>
  <rect x="188" y="201" width="25" height="25" rx="3" fill="currentColor" fill-opacity="0.31"><title>x side: sample 6, component 5</title></rect>
  <rect x="270" y="66" width="25" height="25" rx="3" fill="currentColor" fill-opacity="0.21"><title>y side: sample 1, component 1</title></rect>
  <rect x="297" y="66" width="25" height="25" rx="3" fill="currentColor" fill-opacity="0.33"><title>y side: sample 1, component 2</title></rect>
  <rect x="324" y="66" width="25" height="25" rx="3" fill="currentColor" fill-opacity="0.14"><title>y side: sample 1, component 3</title></rect>
  <rect x="351" y="66" width="25" height="25" rx="3" fill="currentColor" fill-opacity="0.26"><title>y side: sample 1, component 4</title></rect>
  <rect x="378" y="66" width="25" height="25" rx="3" fill="currentColor" fill-opacity="0.11"><title>y side: sample 1, component 5</title></rect>
  <rect x="270" y="93" width="25" height="25" rx="3" fill="currentColor" fill-opacity="0.34"><title>y side: sample 2, component 1</title></rect>
  <rect x="297" y="93" width="25" height="25" rx="3" fill="currentColor" fill-opacity="0.31"><title>y side: sample 2, component 2</title></rect>
  <rect x="324" y="93" width="25" height="25" rx="3" fill="currentColor" fill-opacity="0.32"><title>y side: sample 2, component 3</title></rect>
  <rect x="351" y="93" width="25" height="25" rx="3" fill="currentColor" fill-opacity="0.30"><title>y side: sample 2, component 4</title></rect>
  <rect x="378" y="93" width="25" height="25" rx="3" fill="currentColor" fill-opacity="0.25"><title>y side: sample 2, component 5</title></rect>
  <rect x="270" y="120" width="25" height="25" rx="3" fill="currentColor" fill-opacity="0.36"><title>y side: sample 3, component 1</title></rect>
  <rect x="297" y="120" width="25" height="25" rx="3" fill="currentColor" fill-opacity="0.12"><title>y side: sample 3, component 2</title></rect>
  <rect x="324" y="120" width="25" height="25" rx="3" fill="currentColor" fill-opacity="0.16"><title>y side: sample 3, component 3</title></rect>
  <rect x="351" y="120" width="25" height="25" rx="3" fill="currentColor" fill-opacity="0.20"><title>y side: sample 3, component 4</title></rect>
  <rect x="378" y="120" width="25" height="25" rx="3" fill="currentColor" fill-opacity="0.08"><title>y side: sample 3, component 5</title></rect>
  <rect x="270" y="147" width="25" height="25" rx="3" fill="currentColor" fill-opacity="0.15"><title>y side: sample 4, component 1</title></rect>
  <rect x="297" y="147" width="25" height="25" rx="3" fill="currentColor" fill-opacity="0.17"><title>y side: sample 4, component 2</title></rect>
  <rect x="324" y="147" width="25" height="25" rx="3" fill="currentColor" fill-opacity="0.13"><title>y side: sample 4, component 3</title></rect>
  <rect x="351" y="147" width="25" height="25" rx="3" fill="currentColor" fill-opacity="0.13"><title>y side: sample 4, component 4</title></rect>
  <rect x="378" y="147" width="25" height="25" rx="3" fill="currentColor" fill-opacity="0.32"><title>y side: sample 4, component 5</title></rect>
  <rect x="270" y="174" width="25" height="25" rx="3" fill="currentColor" fill-opacity="0.19"><title>y side: sample 5, component 1</title></rect>
  <rect x="297" y="174" width="25" height="25" rx="3" fill="currentColor" fill-opacity="0.34"><title>y side: sample 5, component 2</title></rect>
  <rect x="324" y="174" width="25" height="25" rx="3" fill="currentColor" fill-opacity="0.29"><title>y side: sample 5, component 3</title></rect>
  <rect x="351" y="174" width="25" height="25" rx="3" fill="currentColor" fill-opacity="0.37"><title>y side: sample 5, component 4</title></rect>
  <rect x="378" y="174" width="25" height="25" rx="3" fill="currentColor" fill-opacity="0.18"><title>y side: sample 5, component 5</title></rect>
  <rect x="270" y="201" width="25" height="25" rx="3" fill="currentColor" fill-opacity="0.28"><title>y side: sample 6, component 1</title></rect>
  <rect x="297" y="201" width="25" height="25" rx="3" fill="currentColor" fill-opacity="0.30"><title>y side: sample 6, component 2</title></rect>
  <rect x="324" y="201" width="25" height="25" rx="3" fill="currentColor" fill-opacity="0.36"><title>y side: sample 6, component 3</title></rect>
  <rect x="351" y="201" width="25" height="25" rx="3" fill="currentColor" fill-opacity="0.32"><title>y side: sample 6, component 4</title></rect>
  <rect x="378" y="201" width="25" height="25" rx="3" fill="currentColor" fill-opacity="0.12"><title>y side: sample 6, component 5</title></rect>
  <g fill="currentColor" text-anchor="middle" font-weight="600"><text x="146.5" y="36">x side (prediction)</text><text x="336.5" y="36">y side</text></g>
  <g font-size="11" style="fill:var(--text-2)"><text x="80" y="54">components →</text><text x="72" y="146.0" text-anchor="end">samples</text><text x="72" y="160.0" text-anchor="end">↓</text><text x="146.5" y="246" text-anchor="middle">one batch</text><text x="336.5" y="246" text-anchor="middle">one batch</text></g>
  <g fill="none" style="stroke:var(--primary)" stroke-width="2.4"><rect x="77" y="118" width="139" height="29" rx="4"/><rect x="267" y="118" width="139" height="29" rx="4"/><path d="M221 132.5 H262" stroke-dasharray="3 3"/></g>
  <text x="241.5" y="112" text-anchor="middle" font-weight="700" style="fill:var(--primary)">1</text>
  <rect x="294" y="63" width="29" height="166" rx="4" fill="none" style="stroke:var(--green)" stroke-width="2.4"/>
  <text x="308.5" y="264" text-anchor="middle" font-weight="700" style="fill:var(--green)">2</text>
  <rect x="348" y="63" width="56" height="166" rx="4" fill="none" style="stroke:var(--pink)" stroke-width="2.4"/>
  <text x="376" y="264" text-anchor="middle" font-weight="700" style="fill:var(--pink-num)">3</text>
  <circle cx="445" cy="87" r="10" style="fill:var(--primary)"/><text x="445" y="91" text-anchor="middle" font-weight="700" font-size="12" style="fill:var(--bg)">1</text>
  <text x="463" y="92" fill="currentColor" font-size="15"><tspan font-weight="600">Invariance</tspan>: same sample, x vs y</text>
  <text x="463" y="112" font-size="13.5" style="fill:var(--text-2)">→ close: y is predicted from x</text>
  <circle cx="445" cy="147" r="10" style="fill:var(--green)"/><text x="445" y="151" text-anchor="middle" font-weight="700" font-size="12" style="fill:var(--bg)">2</text>
  <text x="463" y="152" fill="currentColor" font-size="15"><tspan font-weight="600">Variance</tspan>: one component</text>
  <text x="463" y="172" font-size="13.5" style="fill:var(--text-2)">across the batch → spread out, never constant</text>
  <circle cx="445" cy="207" r="10" style="fill:var(--pink-num)"/><text x="445" y="211" text-anchor="middle" font-weight="700" font-size="12" style="fill:var(--bg)">3</text>
  <text x="463" y="212" fill="currentColor" font-size="15"><tspan font-weight="600">Covariance</tspan>: two components</text>
  <text x="463" y="232" font-size="13.5" style="fill:var(--text-2)">across the batch → uncorrelated, not copies</text>
</svg>
<figcaption>Each table holds one batch: one row per sample, one column per component. Invariance compares rows across the two sides. Variance and covariance look at columns within one side and are applied to both sides. VICReg is "contrastive over components", while classical contrastive methods are contrastive over samples and need many of them.</figcaption>
</figure>

| term | compares | pushes towards | without it |
|---|---|---|---|
| **invariance** | the x side and the y side **of the same sample** | a small prediction error | nothing links $$x$$ and $$y$$: features are not predictive |
| **variance** | **one component** across the samples of a batch | a standard deviation above a threshold | every input maps to the same vector (**complete collapse**) |
| **covariance** | **two different components** across the batch | zero covariance | all components copy one feature (**dimensional collapse**) |

<div class="box def" markdown="1">
<p class="box-title">The three VICReg terms, for a batch of N samples</p>

$$
\ell_{\text{inv}} = \frac1N \sum_{i} D\big(s_{y,i},\, \tilde s_{y,i}\big),
\qquad
\ell_{\text{var}} = \frac1d \sum_{j} \max\big(0,\ \gamma - \operatorname{std}_i(v_{ij})\big),
\qquad
\ell_{\text{cov}} = \frac1d \sum_{j \ne k} C_{jk}^2
$$

$$i$$ indexes samples, $$j, k$$ index components, $$d$$ is the embedding size, $$\gamma$$ is the threshold, $$\tilde s_y$$ is the prediction from $$x$$, and $$C$$ is the covariance matrix of $$v$$ over the batch.

</div>

**Why the name "invariance"?** In the simplest version the predictor is the identity, $$x$$ and $$y$$ are two distorted views of the same content, and $$D = \lVert s_y - s_x \rVert^2$$. The representation then becomes **invariant** to the distortion.

**Why all three?** The invariance term alone is satisfied by a constant output. Variance stops that, but every component could still be the same feature. Covariance stops that.

**Key idea.** A loss that only asks for good predictions is minimized by a flat energy. Training a JEPA means asking for **predictable *and* informative** representations, with a latent that is **as small as possible**.

## 5. How a JEPA learns a representation

The training criteria force a **trade-off between completeness and predictability**. Each piece of information in $$y$$ ends up in one of three places:

<figure>
<svg viewBox="0 0 720 170" role="img" aria-label="The information in y, the scene after the fork, split into three parts. Predictable from x (the car's position and velocity): kept in s_y and predicted from s_x. Not predictable from x but needed (left or right): pushed into the latent z. Unpredictable and irrelevant (leaves, sidewalk texture): removed by the invariance of the encoder." style="width:100%;height:auto;color:var(--text);font:13px system-ui,sans-serif">
  <text x="20" y="22" fill="currentColor" font-weight="600">information in y (the scene after the fork)</text>
  <rect x="20" y="36" width="330" height="40" rx="4" style="fill:var(--primary)"/>
  <rect x="352" y="36" width="150" height="40" rx="4" style="fill:var(--pink)"/>
  <rect x="504" y="36" width="196" height="40" rx="4" style="fill:var(--text-2)" fill-opacity="0.45"/>
  <g fill="#fff" font-weight="600" text-anchor="middle"><text x="185" y="61">predictable from x</text><text x="427" y="61">not predictable</text></g>
  <text x="602" y="61" text-anchor="middle" fill="currentColor" font-weight="600">irrelevant detail</text>
  <g font-size="12" fill="currentColor">
    <text x="20" y="102">position, orientation, velocity</text><text x="20" y="120" style="fill:var(--primary)" font-weight="600">→ kept in s<tspan baseline-shift="sub" font-size="9">y</tspan>, predicted from s<tspan baseline-shift="sub" font-size="9">x</tspan></text>
    <text x="352" y="102">left or right?</text><text x="352" y="120" style="fill:var(--pink-num)" font-weight="600">→ pushed into z</text>
    <text x="504" y="102">leaves, sidewalk texture</text><text x="504" y="120" style="fill:var(--text-2)" font-weight="600">→ removed by encoder invariance</text>
  </g>
  <text x="20" y="156" font-size="12" style="fill:var(--text-2)">The training criteria keep the ignored part as small as possible.</text>
</svg>
<figcaption>"A JEPA will learn abstract representations that make the world predictable. Unpredictable details will be eliminated by the invariance properties of the encoder, or will be pushed into the predictor's latent variable".</figcaption>
</figure>

What gets kept is decided "implicitly by the architectures of the encoders and predictor", which act as an inductive bias. To steer it towards a task, the paper suggests adding prediction heads on $$\tilde s_y$$ for variables known to be relevant.

What could such a system learn from video? The paper's **hypothesis** is a ladder of concepts, each made easy by the one before:

<figure>
<svg viewBox="0 0 760 330" role="img" aria-label="The paper's hypothesis as a ladder, from bottom to top: edges and contours, learned by predicting a patch from its neighbours; depth, by predicting a view from a nearby viewpoint; occlusion and rigid objects, easy once depth is known; object permanence, because hidden objects reappear; animate versus inanimate, because inanimate objects are easy to predict; intuitive physics, from longer-term predictions of objects." style="width:100%;height:auto;color:var(--text);font:13px system-ui,sans-serif">
  <defs><marker id="jfL" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0 L10 5 L0 10 z" fill="currentColor"/></marker></defs>
  <rect x="70" y="280" width="200" height="38" rx="8" stroke-width="1.3" style="fill:var(--primary-tonal);stroke:var(--primary)"/>
  <text x="170.0" y="304.0" text-anchor="middle" font-weight="600" fill="currentColor">edges, contours</text>
  <text x="288" y="304.0" font-size="12.5" style="fill:var(--text-2)">predict a small patch from the patches around it</text>
  <path d="M170.0 279 V269" stroke="currentColor" stroke-width="1.3" marker-end="url(#jfL)"/>
  <rect x="70" y="228" width="200" height="38" rx="8" stroke-width="1.3" style="fill:var(--primary-tonal);stroke:var(--primary)"/>
  <text x="170.0" y="252.0" text-anchor="middle" font-weight="600" fill="currentColor">depth</text>
  <text x="288" y="252.0" font-size="12.5" style="fill:var(--text-2)">predict a view from a slightly different viewpoint</text>
  <path d="M170.0 227 V217" stroke="currentColor" stroke-width="1.3" marker-end="url(#jfL)"/>
  <rect x="70" y="176" width="200" height="38" rx="8" stroke-width="1.3" style="fill:var(--primary-tonal);stroke:var(--primary)"/>
  <text x="170.0" y="200.0" text-anchor="middle" font-weight="600" fill="currentColor">occlusion, rigid objects</text>
  <text x="288" y="200.0" font-size="12.5" style="fill:var(--text-2)">easy once depth is known</text>
  <path d="M170.0 175 V165" stroke="currentColor" stroke-width="1.3" marker-end="url(#jfL)"/>
  <rect x="70" y="124" width="200" height="38" rx="8" stroke-width="1.3" style="fill:var(--primary-tonal);stroke:var(--primary)"/>
  <text x="170.0" y="148.0" text-anchor="middle" font-weight="600" fill="currentColor">object permanence</text>
  <text x="288" y="148.0" font-size="12.5" style="fill:var(--text-2)">objects hidden behind others reappear</text>
  <path d="M170.0 123 V113" stroke="currentColor" stroke-width="1.3" marker-end="url(#jfL)"/>
  <rect x="70" y="72" width="200" height="38" rx="8" stroke-width="1.3" style="fill:var(--primary-tonal);stroke:var(--primary)"/>
  <text x="170.0" y="96.0" text-anchor="middle" font-weight="600" fill="currentColor">animate vs inanimate</text>
  <text x="288" y="96.0" font-size="12.5" style="fill:var(--text-2)">inanimate objects have easy-to-predict paths</text>
  <path d="M170.0 71 V61" stroke="currentColor" stroke-width="1.3" marker-end="url(#jfL)"/>
  <rect x="70" y="20" width="200" height="38" rx="8" stroke-width="1.3" style="fill:var(--primary-tonal);stroke:var(--primary)"/>
  <text x="170.0" y="44.0" text-anchor="middle" font-weight="600" fill="currentColor">intuitive physics</text>
  <text x="288" y="44.0" font-size="12.5" style="fill:var(--text-2)">stability, gravity, momentum: longer-term predictions of objects</text>
  <path d="M36 312 V24" stroke="currentColor" stroke-opacity="0.5" marker-end="url(#jfL)"/>
  <text transform="translate(26 168) rotate(-90)" text-anchor="middle" font-size="11" style="fill:var(--text-2)">more abstract, longer-term</text>
  <text x="288" y="14" font-size="11" font-weight="600" style="fill:var(--text-2)">WHY IT CAN BE LEARNED</text>
</svg>
<figcaption>The paper's hypothesis, not a result. Read from the bottom up: each concept makes the next one easy to learn, and the higher ones need predictions further into the future.</figcaption>
</figure>

### Hierarchical JEPA (H-JEPA)

Detailed representations predict well in the short term; long-term prediction needs coarser, more abstract ones. H-JEPA **stacks JEPAs**:

<figure>
<svg viewBox="0 40 760 295" role="img" aria-label="H-JEPA over time. Bottom: observations x0 to x6. JEPA-1 encodes each into a detailed representation s and predicts one step ahead; its predictions become less reliable after a few steps. JEPA-2 pools JEPA-1 representations over windows of three steps into abstract representations h, and predicts from one window to the next, much further ahead." style="width:100%;height:auto;color:var(--text);font:13px system-ui,sans-serif">
  <defs><marker id="jf12" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0 L10 5 L0 10 z" fill="currentColor"/></marker><marker id="jf12p" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 0 L10 5 L0 10 z" style="fill:var(--pink)"/></marker><marker id="jf12t" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0 L10 5 L0 10 z" style="fill:var(--primary)"/></marker></defs>
  <rect x="48" y="262" width="44" height="28" rx="6" stroke="currentColor" stroke-width="1.1" style="fill:var(--surface-2)"/><text x="70" y="281" text-anchor="middle" fill="currentColor">x₀</text>
  <path d="M70 262 V214" stroke="currentColor" stroke-width="1.1" marker-end="url(#jf12)"/>
  <rect x="48" y="184" width="44" height="28" rx="6" stroke-width="1.4" style="fill:var(--primary-tonal);stroke:var(--primary)"/><text x="70" y="203" text-anchor="middle" fill="currentColor">s₀</text>
  <rect x="128" y="262" width="44" height="28" rx="6" stroke="currentColor" stroke-width="1.1" style="fill:var(--surface-2)"/><text x="150" y="281" text-anchor="middle" fill="currentColor">x₁</text>
  <path d="M150 262 V214" stroke="currentColor" stroke-width="1.1" marker-end="url(#jf12)"/>
  <rect x="128" y="184" width="44" height="28" rx="6" stroke-width="1.4" style="fill:var(--primary-tonal);stroke:var(--primary)"/><text x="150" y="203" text-anchor="middle" fill="currentColor">s₁</text>
  <rect x="208" y="262" width="44" height="28" rx="6" stroke="currentColor" stroke-width="1.1" style="fill:var(--surface-2)"/><text x="230" y="281" text-anchor="middle" fill="currentColor">x₂</text>
  <path d="M230 262 V214" stroke="currentColor" stroke-width="1.1" marker-end="url(#jf12)"/>
  <rect x="208" y="184" width="44" height="28" rx="6" stroke-width="1.4" style="fill:var(--primary-tonal);stroke:var(--primary)"/><text x="230" y="203" text-anchor="middle" fill="currentColor">s₂</text>
  <rect x="288" y="262" width="44" height="28" rx="6" stroke="currentColor" stroke-width="1.1" style="fill:var(--surface-2)"/><text x="310" y="281" text-anchor="middle" fill="currentColor">x₃</text>
  <path d="M310 262 V214" stroke="currentColor" stroke-width="1.1" marker-end="url(#jf12)"/>
  <rect x="288" y="184" width="44" height="28" rx="6" stroke-width="1.4" style="fill:var(--primary-tonal);stroke:var(--primary)"/><text x="310" y="203" text-anchor="middle" fill="currentColor">s₃</text>
  <rect x="368" y="262" width="44" height="28" rx="6" stroke="currentColor" stroke-width="1.1" style="fill:var(--surface-2)"/><text x="390" y="281" text-anchor="middle" fill="currentColor">x₄</text>
  <path d="M390 262 V214" stroke="currentColor" stroke-width="1.1" marker-end="url(#jf12)"/>
  <rect x="368" y="184" width="44" height="28" rx="6" stroke-width="1.4" style="fill:var(--primary-tonal);stroke:var(--primary)"/><text x="390" y="203" text-anchor="middle" fill="currentColor">s₄</text>
  <rect x="448" y="262" width="44" height="28" rx="6" stroke="currentColor" stroke-width="1.1" style="fill:var(--surface-2)"/><text x="470" y="281" text-anchor="middle" fill="currentColor">x₅</text>
  <path d="M470 262 V214" stroke="currentColor" stroke-width="1.1" marker-end="url(#jf12)"/>
  <rect x="448" y="184" width="44" height="28" rx="6" stroke-width="1.4" style="fill:var(--primary-tonal);stroke:var(--primary)"/><text x="470" y="203" text-anchor="middle" fill="currentColor">s₅</text>
  <rect x="528" y="262" width="44" height="28" rx="6" stroke="currentColor" stroke-width="1.1" style="fill:var(--surface-2)"/><text x="550" y="281" text-anchor="middle" fill="currentColor">x₆</text>
  <path d="M550 262 V214" stroke="currentColor" stroke-width="1.1" marker-end="url(#jf12)"/>
  <rect x="528" y="184" width="44" height="28" rx="6" stroke-width="1.4" style="fill:var(--primary-tonal);stroke:var(--primary)"/><text x="550" y="203" text-anchor="middle" fill="currentColor">s₆</text>
  <path d="M93 198 H125" style="stroke:var(--primary)" stroke-width="1.6" stroke-opacity="1" marker-end="url(#jf12t)" />
  <path d="M173 198 H205" style="stroke:var(--primary)" stroke-width="1.6" stroke-opacity="1" marker-end="url(#jf12t)" />
  <path d="M253 198 H285" style="stroke:var(--primary)" stroke-width="1.6" stroke-opacity="0.75" marker-end="url(#jf12t)" />
  <path d="M333 198 H365" style="stroke:var(--primary)" stroke-width="1.6" stroke-opacity="0.5" marker-end="url(#jf12t)" />
  <path d="M413 198 H445" style="stroke:var(--primary)" stroke-width="1.6" stroke-opacity="0.32" marker-end="url(#jf12t)" />
  <path d="M493 198 H525" style="stroke:var(--primary)" stroke-width="1.6" stroke-opacity="0.2" marker-end="url(#jf12t)" />
  <path d="M48 300 H580" stroke="currentColor" stroke-opacity="0.5" marker-end="url(#jf12)"/><text x="586" y="304" font-size="11" style="fill:var(--text-2)">time</text>
  <text x="48" y="322" font-size="11" style="fill:var(--primary)">JEPA-1 predicts step by step: accurate for a few steps</text>
  <text x="572" y="322" text-anchor="end" font-size="11" style="fill:var(--text-2)">then the details become unpredictable</text>
  <path d="M48 180 V172 H252 V180" fill="none" style="stroke:var(--pink)" stroke-width="1.5"/>
  <path d="M150.0 172 V112" style="stroke:var(--pink)" stroke-width="1.3" marker-end="url(#jf12p)"/>
  <text x="156.0" y="150" font-size="11" style="fill:var(--pink-num)">pool</text>
  <rect x="110.0" y="78" width="80" height="32" rx="7" stroke-width="1.5" style="fill:var(--pink);fill-opacity:0.16;stroke:var(--pink)"/><text x="150.0" y="99" text-anchor="middle" fill="currentColor">h₁</text>
  <path d="M288 180 V172 H492 V180" fill="none" style="stroke:var(--pink)" stroke-width="1.5"/>
  <path d="M390.0 172 V112" style="stroke:var(--pink)" stroke-width="1.3" marker-end="url(#jf12p)"/>
  <text x="396.0" y="150" font-size="11" style="fill:var(--pink-num)">pool</text>
  <rect x="350.0" y="78" width="80" height="32" rx="7" stroke-width="1.5" style="fill:var(--pink);fill-opacity:0.16;stroke:var(--pink)"/><text x="390.0" y="99" text-anchor="middle" fill="currentColor">h₂</text>
  <path d="M192.0 94 H346.0" style="stroke:var(--pink)" stroke-width="1.8" marker-end="url(#jf12p)"/>
  <text x="270.0" y="68" text-anchor="middle" font-size="12" style="fill:var(--pink-num)">predict a whole window ahead</text>
  <path d="M432.0 94 H490.0" style="stroke:var(--pink)" stroke-width="1.8" stroke-dasharray="4 3" marker-end="url(#jf12p)"/>
  <g font-size="12"><text x="612" y="88" style="fill:var(--pink-num)" font-weight="600">JEPA-2</text><text x="612" y="104" style="fill:var(--text-2)">abstract, long-term:</text><text x="612" y="120" style="fill:var(--text-2)">route, arrival time</text>
  <text x="612" y="190" style="fill:var(--primary)" font-weight="600">JEPA-1</text><text x="612" y="206" style="fill:var(--text-2)">detailed, short-term:</text><text x="612" y="222" style="fill:var(--text-2)">exact path, next seconds</text>
  <text x="612" y="281" style="fill:var(--text-2)">observations</text></g>
</svg>
<figcaption>JEPA-1 works on every time step and predicts one step ahead, which is accurate only for a short time. JEPA-2 takes JEPA-1's representations, pools them over a window ("temporal pooling … to coarse-grain the representation"), and predicts a whole window ahead. The paper's driving example: steering and pedals predict the car's exact path for a few seconds, but for the whole trip only an abstract prediction works, such as arriving within a predictable time. Training "can be performed level-wise or globally".</figcaption>
</figure>

**Key idea.** A JEPA does not learn "everything about $$y$$". It learns what makes the world **predictable at its level of abstraction**. Stacking levels trades detail for prediction horizon, which the paper sees as the basis for hierarchical planning.

## 6. I-JEPA, V-JEPA, LLM-JEPA

Later papers from LeCun's group turned the template into working models. All three keep the core idea, predicting $$s_y$$ from $$s_x$$, but make different choices from the position paper:

- The predictor is told **where** the target is (mask tokens with positional embeddings, or `[PRED]` tokens). There is no inferred latent $$z$$.
- I-JEPA and V-JEPA prevent collapse with an **exponential-moving-average (EMA) target encoder and a stop-gradient**, not with the information criteria above.

**I-JEPA (images).** Predict the representations of several target blocks from one context block of the same image.

<figure>
<img src="/assets/img/posts/jepa-in-figures/ijepa-fig3.png" alt="I-JEPA architecture: a context block goes through the context encoder f_theta; the predictor g_phi, conditioned on positional mask tokens, predicts the representation of each target block; targets come from the target encoder f_theta-bar applied to the full image; an L2 loss compares them." style="width:62%;display:block;margin:0 auto;background:#fff;border-radius:8px;padding:8px">
<figcaption>Source: Assran et al., <a href="https://arxiv.org/abs/2301.08243"><em>Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture</em></a> (CVPR 2023), Fig. 3. The target encoder's weights are an exponential moving average of the context encoder's.</figcaption>
</figure>

<figure>
<img src="/assets/img/posts/jepa-in-figures/ijepa-fig4.png" alt="Examples of I-JEPA's masking: for four images, the original, the context block and four target blocks." style="width:62%;display:block;margin:0 auto;background:#fff;border-radius:8px;padding:8px">
<figcaption>Source: Assran et al. (2023), Fig. 4. Four target blocks (scale 0.15–0.2) and one context block (scale 0.85–1.0) with the target regions removed: targets are "relatively semantic", the context "informative, yet sparse".</figcaption>
</figure>

**V-JEPA (video).** The same idea in space and time: mask spatio-temporal blocks (about 90% of the clip) and predict their representations.

<figure>
<img src="/assets/img/posts/jepa-in-figures/vjepa-fig3.png" alt="V-JEPA architecture: a binary mask removes tokens before the x-encoder; mask tokens are concatenated and the predictor outputs predictions for the masked tokens; the y-encoder output, restricted to masked tokens and under stop-gradient, is the target; an L1 loss compares them." style="width:100%;display:block;margin:0 auto;background:#fff;border-radius:8px;padding:8px">
<figcaption>Source: Bardes et al., <a href="https://arxiv.org/abs/2404.08471"><em>Revisiting Feature Prediction for Learning Visual Representations from Video</em></a> (2024), Fig. 3. An L1 loss, which the authors "found to be more stable", with a stop-gradient on the target.</figcaption>
</figure>

**LLM-JEPA (text and code).** Two *views* of the same knowledge, a description in English (Text) and the code it describes (Code), are encoded by the same LLM. A JEPA term is added to the usual next-token loss.

<figure>
<img src="/assets/img/posts/jepa-in-figures/llmjepa-fig2.png" alt="LLM-JEPA: Text and Code are encoded; a predictor maps Enc(Text) to a prediction, compared with Enc(Code) by a distance D. Right: example pairs from NL-RX-SYNTH (natural language to regular expression) and Spider (natural language to SQL)." style="width:100%;display:block;margin:0 auto;background:#fff;border-radius:8px;padding:8px">
<figcaption>Source: Huang, LeCun & Balestriero, <a href="https://arxiv.org/abs/2509.14252"><em>LLM-JEPA: Large Language Models Meet Joint Embedding Predictive Architectures</em></a> (2025), Fig. 2.</figcaption>
</figure>

$$
\mathcal L_{\text{LLM-JEPA}} = \underbrace{\mathcal L_{\text{LLM}}}_{\text{next-token}} \;+\; \lambda\cdot \underbrace{d\big(\operatorname{Pred}(\operatorname{Enc}(\text{Text})),\ \operatorname{Enc}(\text{Code})\big)}_{\text{JEPA}}
$$

| | I-JEPA | V-JEPA | LLM-JEPA |
|---|---|---|---|
| x → y | context block → target blocks | visible → masked tubes | Text → Code |
| encoders | target encoder = EMA of context encoder | same | the same LLM (last-token hidden state) |
| predictor gets | positional mask tokens | spatio-temporal mask tokens | $$k$$ `[PRED]` tokens |
| distance $$D$$ | L2 | L1 | cosine |
| against collapse | EMA + stop-gradient | EMA + stop-gradient | trained with the next-token loss |

## 7. Open questions

<!-- To be added. -->

## What not to forget

- **SSL as energy.** Learn whether $$x$$ and $$y$$ are compatible, $$F(x, y)$$, rather than predicting $$y$$: several $$y$$ can fit one $$x$$.
- **JEPA predicts representations.** $$E = D(s_y, \operatorname{Pred}(s_x, z))$$, minimized over the latent $$z$$, which holds what $$x$$ cannot tell about $$y$$.
- **Collapse means a flat energy.** It comes from uninformative representations or from a latent that can explain anything.
- **Four criteria, not contrastive samples.** Maximize the information in $$s_x$$ and $$s_y$$, make $$s_y$$ predictable, minimize the information in $$z$$. VICReg is one implementation.
- **Abstraction is the point.** Unpredictable details are dropped by encoder invariance or pushed into $$z$$. H-JEPA stacks levels for longer horizons.
