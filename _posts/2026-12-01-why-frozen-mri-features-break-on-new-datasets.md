---
title: "Why frozen MRI features break on new datasets"
description: "Why frozen features from brain MRI foundation models break on a new dataset: the information is there, but it points in a different direction in each dataset. And why broadly pretrained models beat brain-specific ones."
tags: [Medical AI, Foundation models]
---

Take a brain MRI foundation model, freeze it, and train a simple classifier on its features. Inside one dataset, it can tell a T1 scan from a FLAIR scan very well. Give it a scan from a hospital it has never seen and its accuracy often falls by almost half. Everyone who works with public MRI data has seen this. Our new paper asks **why** it happens, and the answer was not the one we expected.

<!--more-->

## The question

Brain MRI foundation models are usually pretrained on a pool of public datasets. Each of those datasets is small, comes from one study, and covers one disease or age group: a tumour dataset, a multiple sclerosis dataset, a healthy-volunteer dataset. Scanners, contrasts and preprocessing all differ between them.

We already knew two things:

1. Frozen features from these models **transfer badly** to a new dataset.
2. The features **remember which dataset** a scan came from. A classifier can guess the source dataset from them with very high accuracy.

So the usual story is: *the model encodes the dataset instead of the content, so remove the dataset signal and the problem goes away.* We wanted to test that story properly.

To do that we needed a label that every scan has, in every dataset. Disease labels don't work, because each dataset has its own disease. The **MRI sequence** does work: every scan is a T1, T1 with contrast, T2 or FLAIR. It is a simple, global property of the image, which makes it a fair test. If a model can't carry *this* across datasets, it won't carry anything harder.

## What we did

We collected **17 public adult brain MRI datasets** (4,167 scans: tumour, MS, stroke, epilepsy, dementia, Parkinson's and healthy volunteers) and **8 frozen models**. Some are simple baselines (hand-picked image statistics, a randomly initialised CNN, MedicalNet, SwinUNETR). Two are brain-specific foundation models (BrainIAC and BrainFM). Two are broadly pretrained medical foundation models trained on CT, MRI and PET of the whole body (3DINO and SAM-Med3D).

The test is simple: train a linear classifier to predict the sequence on 16 datasets, then test it on the 17th one, which it has never seen. Repeat for every dataset.

Then we checked three possible explanations for the failure:

- **The features encode the dataset.** Does a model that separates datasets well transfer worse?
- **Each dataset is shifted.** Maybe every dataset sits in a slightly different place in feature space. If so, subtracting each dataset's average should fix it.
- **The directions differ.** Maybe the *difference* between T1 and FLAIR points one way in dataset A and another way in dataset B.

<figure>
<svg viewBox="0 0 640 230" role="img" aria-label="Two panels. In dataset A, T1 scans sit on the left and FLAIR scans on the right, so the T1-to-FLAIR arrow points right. In dataset B, T1 scans sit at the bottom and FLAIR scans at the top, so the arrow points up. A classifier that learned 'FLAIR is to the right' from A fails on B." style="width:100%;height:auto;color:var(--text);font:14px system-ui,sans-serif">
  <defs><marker id="mri-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1" opacity="0.35">
    <rect x="10" y="30" width="290" height="180" rx="8"/>
    <rect x="340" y="30" width="290" height="180" rx="8"/>
  </g>
  <text x="155" y="20" text-anchor="middle" fill="currentColor" font-weight="600">Dataset A</text>
  <text x="485" y="20" text-anchor="middle" fill="currentColor" font-weight="600">Dataset B</text>
  <!-- Dataset A: T1 left (filled), FLAIR right (hollow) -->
  <g fill="currentColor">
    <circle cx="70" cy="110" r="5"/><circle cx="85" cy="125" r="5"/><circle cx="60" cy="130" r="5"/><circle cx="80" cy="98" r="5"/><circle cx="95" cy="112" r="5"/>
  </g>
  <g fill="none" stroke="currentColor" stroke-width="1.8">
    <circle cx="220" cy="110" r="5"/><circle cx="235" cy="125" r="5"/><circle cx="210" cy="130" r="5"/><circle cx="230" cy="98" r="5"/><circle cx="245" cy="112" r="5"/>
  </g>
  <line x1="110" y1="115" x2="200" y2="115" stroke="currentColor" stroke-width="2" marker-end="url(#mri-arrow)"/>
  <text x="78" y="160" text-anchor="middle" fill="currentColor">T1</text>
  <text x="228" y="160" text-anchor="middle" fill="currentColor">FLAIR</text>
  <!-- Dataset B: T1 bottom (filled), FLAIR top (hollow) -->
  <g fill="currentColor">
    <circle cx="475" cy="175" r="5"/><circle cx="490" cy="188" r="5"/><circle cx="465" cy="190" r="5"/><circle cx="500" cy="172" r="5"/><circle cx="485" cy="165" r="5"/>
  </g>
  <g fill="none" stroke="currentColor" stroke-width="1.8">
    <circle cx="475" cy="62" r="5"/><circle cx="490" cy="75" r="5"/><circle cx="465" cy="78" r="5"/><circle cx="500" cy="60" r="5"/><circle cx="485" cy="52" r="5"/>
  </g>
  <line x1="485" y1="155" x2="485" y2="92" stroke="currentColor" stroke-width="2" marker-end="url(#mri-arrow)"/>
  <text x="540" y="185" fill="currentColor">T1</text>
  <text x="540" y="70" fill="currentColor">FLAIR</text>
</svg>
<figcaption>Figure 1. A sketch of the real failure. Inside each dataset T1 and FLAIR are easy to separate, but the line that separates them points a different way. A classifier trained on A learns "FLAIR is to the right" and gets B wrong. Moving B's whole cloud won't help, because the arrow is rotated, not shifted.</figcaption>
</figure>

To measure the third explanation we use a score we call **direction consistency**: for each dataset, compute how each sequence differs from that dataset's average, and check (with cosine similarity) how well those directions agree with the directions in the other datasets.

## What we found

**1. The information is there. It just doesn't travel.** Inside a single dataset every model recognises the sequence well (balanced accuracy 0.84–0.97). On an unseen dataset, the baselines and both brain-specific models drop to **0.44–0.55**. Only 3DINO (**0.72**) and SAM-Med3D (**0.69**) keep most of it.

**2. Encoding the dataset is not the problem.** 3DINO is the *best* model at telling datasets apart, and also the best at transfer. A randomly initialised version of the same network is the worst at telling datasets apart, and transfers poorly anyway.

**3. It is not a shift either.** Subtracting each dataset's mean did not significantly improve transfer for any model. Even an "oracle" version that cheats by using the test labels did not help.

**4. The direction is what matters.** Direction consistency tracks transfer closely (Spearman ρ = 0.60 across 110 model–dataset pairs). The baselines score 0.11–0.21; 3DINO and SAM-Med3D score 0.45–0.48. Consistency is necessary but not enough on its own: BrainIAC is also consistent (0.46) but still transfers poorly, because the differences between its sequences are small compared with the spread within each one. And because this score can be computed on the training datasets alone, it ranks models by how well they will transfer *before* you deploy them (ρ = 0.69). There is even a label-free version for an unlabelled new dataset, although it is less accurate.

**5. Removing the dataset signal makes things worse.** We tried four standard tools for erasing dataset information (INLP, LEACE, CORAL and domain-adversarial training). Out of 32 model–method combinations, **none** significantly improved transfer, and seven made it significantly worse. The reason follows from finding 4: the directions that tell datasets apart *contain* the dataset-specific sequence directions. Erase one and you erase the other.

**6. Broad beats brain-specific.** Compared with a randomly initialised CNN, the two broadly pretrained models improve transfer on all 10 test datasets (+0.23 and +0.20). The two brain-specific foundation models do not do significantly better than the random network (+0.01 and +0.06). A random-weight copy of 3DINO's architecture reaches only 0.50, so the gain comes from what it learned, not from its architecture.

## Why it matters

- **For people using foundation models:** don't trust within-dataset accuracy. Test on a held-out *dataset*, not a held-out split, and check direction consistency before you build on a model.
- **For people building them:** consistency is decided when the features are learned. No correction we tried could turn an inconsistent model into a consistent one. After any correction, none of the other six models got past 0.57, while uncorrected 3DINO reached 0.72.
- **For the field:** "brain-specific" does not automatically mean "better for the brain." Our reading is that a wider, more varied pretraining set forces a model to encode contrast in a way that doesn't depend on where the scan came from. With only two models per group, that is still a hypothesis.

## Limitations and what's next

The MRI sequence is an easy, global label, and it is the only one shared by all 17 datasets. We repeated the analysis with patient sex (10 datasets) and the picture was weaker and partly different: there, part of the failure *is* a simple shift, and centring helps. We only tested linear classifiers on frozen features, so fine-tuning may behave differently. And with 10 test datasets and 11 representations, the statistics have limited power. The natural next step is to test the same idea on clinical labels such as lesions and disease, and to look for pretraining objectives that make consistency a goal rather than a lucky side effect.

---

📄 Paper: [abstract & BibTeX](/papers/mri-foundation-models-cross-dataset-failure/) · [arXiv](https://arxiv.org/abs/2610.13027) · 💻 Code: [GitHub](https://github.com/BrainFM/brainfm-profiler/tree/main/representation_utility)
