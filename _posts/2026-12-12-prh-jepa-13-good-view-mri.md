---
title: "PRH and JEPA, part 13: what is a good view of a brain MRI? A checklist"
description: "How to apply the theory of this series to a new domain, in seven steps, with brain MRI as the running example: name the state and the nuisances, check what your views share, pick an objective inside the theory, monitor the right numbers, and measure alignment without fooling yourself. Each step checked on a small simulated world of anatomy and scanners."
tags: [JEPA, Representation learning, Math notes]
math: true
---

{% include series-prh-jepa.html current=13 %}

This is the last post of the series. Parts 0–12 built the tools: what alignment numbers mean, what a JEPA learns, why good views align and bad views do not, and where the theory stops. This post turns them into a **checklist** for anyone who wants to train a JEPA in a new domain and know what it will learn.

The running example is brain MRI. The world state is a patient's anatomy. The same anatomy can be imaged with different **sequences** (T1, T2, FLAIR, ...), on different scanners, at different sites. That makes MRI a clean test case: one world, several "modalities", and strong nuisances.

The checklist has seven steps. Each step points to the post it comes from and is checked on a small simulated world.

**The story of this post in one paragraph.** A JEPA learns whatever its two views reliably share (part 9). Masked patches of one MRI scan share the patient's anatomy, but they also share everything about the scan: the scanner, the site, the bias field. So a plain MRI JEPA can spend a large part of its embedding on the scanner, and nothing in its loss, its rank or its spread will show it. Worse, if alignment is then measured on scans from the same session, the shared scanner makes the encoder look well aligned. The checklist follows the series to avoid both traps: name the nuisances, choose views that do not share them, stay inside the theory if you want its guarantees, monitor the nuisance directly, and **evaluate on pairs that do not share the nuisance either**. The simulated world makes each trap visible with exact numbers.

<!--more-->

The theory comes from Balestriero & LeCun, [*Proving and Improving the PRH with JEPAs*](https://arxiv.org/abs/2610.39302) (parts 6–11), and from the LeCun group's JEPA papers (parts 4, 5, 7, 12). The MRI reading is ours.

**Code:** every number in this post comes from [`post13_checklist.py`](https://github.com/luumsk/luumsk.github.io/blob/main/assets/code/prh-jepa/post13_checklist.py) (NumPy and SciPy, runs in a few seconds).

**One analogy for the whole post.** A patient's anatomy is a building, and each scan is a photograph of it. The scanner is the camera: every photo it takes carries its colour cast and lens, whatever building is in front of it.

## The simulated world

We need a world where we know the truth: what is anatomy and what is scanner. A real MRI simulation is far beyond a blog post, so we use a **linear stand-in** that keeps only the structure that matters.

<div class="box example" markdown="1">
<p class="box-title">A linear world of anatomy and scanners</p>
- **Anatomy** (the world state): $$z\sim\mathcal N(0, I_4)$$, one per patient.
- **Scanner** (the nuisance): $$s\sim\mathcal N(0, I_2)$$, one per scan session.
- **A scan** with sequence $$m\in\{\text{T1}, \text{FLAIR}\}$$: $$x = A_m z + 2B_m s + 0.5\,e$$ in $$\R^{12}$$, where $$A_m, B_m$$ are fixed random matrices and $$e$$ is independent noise.

The scanner term is strong on purpose: in real data, scanner and site effects are often large.

</div>

The encoder is linear, $$f(x) = W^\top x$$ with $$W\in\R^{12\times4}$$, whitened, with an identity predictor. On positive pairs $$(u, v)$$, its loss is $$2k - 2\tr(W^\top C_{uv}W)$$ (the expansion of [part 5, §5](/blog/2026/prh-jepa-5-collapse/)), subject to $$W^\top C_{uu}W = I$$. Maximizing a trace under that constraint is a **generalized eigenvalue problem**, so the best $$W$$ can be computed exactly. No training run is needed, and there is no optimizer noise.

## Step 1. Name the state and the nuisances

*From [part 9, §2](/blog/2026/prh-jepa-9-good-bad-views/).*

Write down what you want the representation to describe (the **state**) and what varies without changing it (the **nuisances**). For brain MRI:

| | examples |
|---|---|
| state | anatomy, tissue, pathology of one patient at one time |
| scan-level nuisance | scanner model, field strength, site, sequence parameters, coil, bias field |
| image-level nuisance | head position, field of view, noise, motion |

The word "nuisance" depends on the goal. For aligning sequences or sites, the scanner is a nuisance. For a quality-control tool, the scanner may be exactly what you want to detect. Part 12 made the same point for world models: a robot must know its own camera angle.

## Step 2. Check what your two views share

*From [part 9, §3](/blog/2026/prh-jepa-9-good-bad-views/) (Prop. 3).*

A JEPA learns whatever its two views reliably share. If a nuisance is shared by both views, the encoder can spend directions on it, and Prop. 3 says it will when that nuisance survives the corruption better than the weakest state direction does ($$\beta_1 > \alpha_k$$). So for each nuisance in step 1, ask: **do my two views share it?**

- **Masked patches of one scan** share everything about that scan: scanner, site, bias field, field of view.
- **Two scans of one patient on the same scanner** (for example, two sequences from one session) still share the scanner.
- **Two scans of one patient on different scanners** share only the anatomy (and whatever the scanners have in common).

<div class="box example" markdown="1">
<p class="box-title">Example: three view designs, k = 4 directions</p>

| view design | anatomy-explained fraction $$\rho$$ (T1 / FLAIR) | share of embedding variance from the scanner |
|---|---|---|
| masked copies of one scan | 0.519 / 0.520 | 0.496 / 0.494 |
| same patient, same scanner | 0.538 / 0.536 | 0.483 / 0.488 |
| same patient, different scanners | 0.899 / 0.939 | 0.001 / 0.001 |

With masked copies, about half of the embedding describes the scanner. Pairing two scans of the same patient does **not** help if they come from the same scanner. Only the cross-scanner design removes the scanner. Its $$\rho$$ is still below 1, because each scan's own noise $$e$$ is also a nuisance that the views do not share, and the encoder spends a little on it.

</div>

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
If the two photos in every training pair come from the same camera, the easiest thing for them to agree on is often the camera's colour cast, not the building. Taking the two photos on different days (masked copies vs. two sequences in one session) does not help while the camera stays the same. To learn only the building, pair photos taken with different cameras.

</div>

## Step 3. Think about how dense your data are

*From [part 9, §4](/blog/2026/prh-jepa-9-good-bad-views/) (Theorem 4) and [part 10, §5](/blog/2026/prh-jepa-10-experiments/).*

Bad views connect different observations of a state only through chains of overlapping corruptions, so they need **dense** data. Good views connect all observations of a state in one step, and in the paper's synthetic world they align from one sample per state. Medical imaging datasets are small compared with web data. That is an argument for good views, even if fewer of them are available: the paper's scaling law found that a share of good views can replace a large amount of extra data.

## Step 4. Choose an objective, and know whether the theory covers it

*From [part 7](/blog/2026/prh-jepa-7-lejepa-sigreg/), [part 8](/blog/2026/prh-jepa-8-platonic-theorem/), [part 11](/blog/2026/prh-jepa-11-scope/) and [part 12](/blog/2026/prh-jepa-12-world-model/).*

| objective | inside the theory? |
|---|---|
| identity predictor + whitening (VICReg/Barlow Twins in the limit) | yes (Prop. 1) |
| identity predictor + SIGReg (LeJEPA) | yes, with uniqueness assumed |
| learned predictor + EMA target + stop-gradient (I-JEPA, V-JEPA) | no |
| predictor conditioned on a token (e.g. "predict the FLAIR") or an action | no |

"Not covered" does not mean "worse": I-JEPA and V-JEPA work well. It means the theory makes no prediction about them, so you cannot use it to explain or debug them. If you want the theorem's guarantees, use an identity predictor and treat two sequences of one patient as two **views**, not as an input and a target.

## Step 5. Monitor training with the right numbers

*From [part 5, §8](/blog/2026/prh-jepa-5-collapse/).*

Log on a fixed held-out batch:

- **RankMe** and the **spread** (mean standard deviation per dimension), together. RankMe catches dimensional collapse, the spread catches complete collapse.
- **A metadata probe**: how well a linear model predicts the scanner or site from the embedding. This needs scanner labels, which most MRI datasets record anyway.

<div class="box example" markdown="1">
<p class="box-title">Example: what each monitor sees</p>
On 2,000 T1 scans from different scanners:

| view design | RankMe (of 4) | mean std | scanner $$R^2$$ |
|---|---|---|---|
| masked copies | 4.00 | 0.980 | 0.489 |
| same patient, same scanner | 4.00 | 1.005 | 0.477 |
| same patient, different scanners | 4.00 | 1.011 | 0.002 |

RankMe and the spread are perfect for all three designs: none of them collapsed. They cannot tell that half of the first two embeddings describe the scanner. Only the metadata probe sees it.

</div>

## Step 6. Measure alignment without fooling yourself

*From [part 3](/blog/2026/prh-jepa-3-reading-an-alignment-number/) and [part 10](/blog/2026/prh-jepa-10-experiments/).*

To check whether two sequences' encoders agree, compare their embeddings of the same patients. The usual rules apply: report the chance level ($$\kappa/(N-1)$$ for mutual $$\kappa$$-NN), fit any map on separate pairs and score it on held-out ones, and use several seeds. There is one more rule, specific to nuisances: **the evaluation pairs must not share the nuisance either.**

<div class="box example" markdown="1">
<p class="box-title">Example: T1 encoder vs FLAIR encoder, 1,000 held-out patients</p>
Each sequence's encoder is trained separately. A rotation is fitted on 2,000 other patients. Chance: mutual 10-NN 0.010, R@1 0.001.

| view design | scanner in eval pairs | mutual 10-NN | held-out error | R@1 |
|---|---|---|---|---|
| masked copies | different | 0.017 | 5.57 | 0.004 |
| masked copies | **same** | **0.113** | 1.85 | 0.031 |
| same patient, same scanner | different | 0.016 | 5.83 | 0.003 |
| same patient, same scanner | **same** | **0.097** | 2.05 | 0.026 |
| same patient, different scanners | different | 0.106 | 1.30 | 0.031 |
| same patient, different scanners | same | 0.102 | 1.31 | 0.035 |

Evaluated on T1 and FLAIR from the same session, the masked-copy encoders look as aligned as the good ones (0.113 vs 0.106), and even slightly better. That alignment is about the scanner, not the anatomy: on pairs from different scanners it drops to 0.017, barely above chance. The cross-scanner encoders give the same answer either way.

</div>

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
To test whether two encoders agree on the building, do not compare photos taken with the same camera: they match on the colour cast even when the encoders know nothing about the building. Compare photos from different cameras, and only agreement about the building is left.

</div>

## Step 7. Read the result with the theory

*From [part 9, §2](/blog/2026/prh-jepa-9-good-bad-views/) (Theorem 3) and [part 10, §2](/blog/2026/prh-jepa-10-experiments/).*

If you have several scans per patient, you can estimate the anatomy-explained fraction $$\rho$$ directly, as the paper did with five captions per image. Theorem 3 then gives a floor on the alignment error: $$2k(1 - \min_m\rho_m)$$. A low $$\rho$$ means the error cannot be small, whatever else you change.

| view design | $$\rho$$ (T1 / FLAIR) | Theorem 3 floor | measured held-out error |
|---|---|---|---|
| masked copies | 0.519 / 0.520 | 3.85 | 5.57 |
| same patient, same scanner | 0.538 / 0.536 | 3.71 | 5.83 |
| same patient, different scanners | 0.899 / 0.939 | 0.80 | 1.30 |

The floors hold and come in the same order as the errors. As in the paper's experiments, they are not tight.

## The checklist

| step | question | from |
|---|---|---|
| 1 | What is the state? What are the nuisances, for this goal? | part 9 |
| 2 | For each nuisance, do my two views share it? | part 9 (Prop. 3) |
| 3 | Is my data dense enough for bad views, or do I need good ones? | parts 9–10 (Thm. 4) |
| 4 | Is my objective inside the theory (identity predictor, whitening or SIGReg)? | parts 7, 8, 11, 12 |
| 5 | Am I logging RankMe, spread, and a probe on nuisance metadata? | part 5 |
| 6 | Is alignment chance-corrected, held out, and measured on pairs that do not share the nuisance? | parts 3, 10 |
| 7 | What does $$\rho$$ say about the best possible alignment? | parts 9–10 (Thm. 3) |

## What the series covered

After the 14 posts, a reader should be able to:

- derive why a whitened JEPA learns the top eigenvectors of its positive-pair graph (parts 6, 8);
- predict from a view design whether an encoder will keep a nuisance such as the scanner (part 9);
- choose between an EMA objective and a whitening or SIGReg objective, knowing which one the theory covers (parts 5, 7, 11);
- name the assumptions behind each result, and say which ones an experiment does not meet (parts 10, 11);
- compute and calibrate an alignment score, and know what it can and cannot show (parts 1, 3);
- monitor training without labels (part 5);
- read a new PRH or JEPA paper and find which assumption it relaxes.

The toolkit of [part 0](/blog/2026/prh-jepa-0-toolkit/) collects the mathematics they all rely on.

<div class="box notation" markdown="1">
<p class="box-title">Notation in this post</p>

| Symbol | Meaning |
|---|---|
| $$z$$, $$s$$, $$e$$ | anatomy (state), scanner (nuisance), per-scan noise |
| $$x = A_mz + 2B_ms + 0.5e$$ | a scan of sequence $$m$$ in the linear stand-in |
| $$W$$, $$f(x) = W^\top x$$ | linear encoder |
| $$C_{uu}$$, $$C_{uv}$$ | covariance of one view, cross-covariance of the two views |
| $$\rho$$ | anatomy-explained fraction (Theorem 3) |
| scanner $$R^2$$ | fraction of embedding variance a linear probe explains from the scanner |

</div>

This is the end of the series. Thank you for reading.
