---
title: "PRH and JEPA, part 10: the experiments behind the theorem"
description: "Balestriero & LeCun test their theorem on image and text encoders trained separately. Good views beat bad views and next-token prediction, trimming is the setting that matters, a 109M text JEPA beats 72B language models, and alignment follows a scaling law. Each result read with the checklist of part 3, and matched to the theorem it tests."
tags: [JEPA, Representation learning, Math notes]
math: true
---

{% include series-prh-jepa.html current=10 %}

Parts [8](/blog/2026/prh-jepa-8-platonic-theorem/) and [9](/blog/2026/prh-jepa-9-good-bad-views/) derived what the theory predicts. This post reads the experiments of the same paper, and asks what each one shows.

**The story of this post in one paragraph.** The theorem cannot be tested as stated: no real world is finite, no caption is a one-to-one rendering of a photo, and no training run reaches the population optimum. What *can* be tested is the ranking it predicts. Train text encoders that differ only in their positive pairs, never show them an image, and compare each with a vision model. Part 9 says good views should align best, and that bad views and next-token prediction should trail. That ranking holds in every comparison, from Flickr captions to web text, and the size of each effect is read with part 3's checklist. The tension to keep in mind is between **support and proof**: each experiment supports a prediction of the theory, but each also breaks some of its assumptions, and the summary table in §8 lists which.

For each result we ask two questions:

- **Does the number mean something?** We use the checklist of [part 3](/blog/2026/prh-jepa-3-reading-an-alignment-number/): the chance level, the spread across seeds, whether fitted maps are scored on held-out pairs, and whether the result was selected among many.
- **What does it test?** Which theorem the experiment speaks to, and which of that theorem's assumptions the experiment does not meet.

In short: good views come first in every comparison reported, by margins several times the seed spread. Bad views and next-token prediction sit close together on Flickr, but not everywhere (§7). The experiments sit outside the idealized setting of the theorem in known ways, and the paper says so. Part 11 builds its list of open problems from these departures.

<!--more-->

The source is Balestriero & LeCun, [*Proving and Improving the PRH with JEPAs*](https://arxiv.org/abs/2610.39302), Sections 3–5 and Appendices B–C. All measured values below are the paper's. The script only recomputes derived numbers: chance levels, ratios and bounds.

**Code:** every derived number comes from [`post10_experiments.py`](https://github.com/luumsk/luumsk.github.io/blob/main/assets/code/prh-jepa/post10_experiments.py) (NumPy only, runs instantly).

**One analogy for the whole post.** As in parts 8 and 9, the image encoder and the text encoder are two mapmakers of the same city who never meet. The experiments check how well their maps line up after one turn, and which way of preparing the description-mapmaker's clues makes the maps line up best.

## 1. The protocol

<div class="box def" markdown="1">
<p class="box-title">Setup (Balestriero & LeCun, Sec. 3)</p>
- **One recipe for everything.** Image and text encoders are trained separately, both with the LeJEPA objective ([part 7](/blog/2026/prh-jepa-7-lejepa-sigreg/)) and SIGReg weight $$\lambda = 0.02$$. No encoder ever sees the other modality.
- **Data.** Flickr30k: 29k training images, five captions each.
- **Encoders.** Images: a ViT-S/16 trained on 2 large and 6 small crops. Text: a 12-layer BERT of width 384 (33M parameters, "BERT-S"), trained from scratch.
- **Three text encoders that differ only in their positives:**
  - *masked spans* (bad-view JEPA): 8 views of **one** caption, each cut to a random span, with 15% of tokens masked;
  - *caption views* (good-view JEPA): 8 views from **different** captions of the same image, cut and masked the same way;
  - *next-token prediction*: the same BERT, made causal, with a softmax head.
- **Metrics.** Mutual 10-NN on the 1,000 test pairs, which fits nothing. And image→caption R@1 and R@5 through one orthogonal map fitted on the 1,014 validation pairs. Three seeds for each comparison.

</div>

**Checklist.** For mutual 10-NN at $$N = 1000$$, chance is $$\kappa/(N-1) = 0.0100$$ (part 3, §2). For R@1 among 1,000 captions, chance is 0.001. The rotation is fitted on validation pairs and scored on test pairs, as part 3, §6 requires. Intervals are mean ± half-range over the three seeds.

**Fit to the theory.** Two assumptions hold: the predictor is the identity and the loss is rotation-invariant (LeJEPA). Several do not:

- the world is not finite and fixed;
- renderings are not one-to-one, since "a caption sees only part of a photograph";
- training reaches a finite-sample solution, not the population optimum;
- uniqueness under SIGReg is assumed (part 8, §5).

Also, both image encoders, the paper's own and DINOv2, are bad-view JEPAs: their positives are crops of one photo (Sec. 2.3).

## 2. Good views align, bad views and next-token do not

<div class="box result" markdown="1">
<p class="box-title">Table 1 (Sec. 3.1): image JEPA vs each text encoder, Flickr, epoch 199</p>

| text encoder | mutual 10-NN | R@1 | × chance (mNN, R@1) |
|---|---|---|---|
| good-view JEPA | .062 ± .003 | .044 ± .002 | 6.2×, 44× |
| bad-view JEPA | .047 ± .001 | .027 ± .002 | 4.7×, 27× |
| next-token | .042 ± .001 | .021 ± .002 | 4.2×, 21× |
| next-token, caption pairs | .043 ± .001 | .023 ± .003 | 4.3×, 23× |
| chance | .010 | .001 | |

R@5 follows the same order: .133, .095, .077 and .083.

</div>

**Reading.** Every encoder is far above chance, although none of them ever saw an image. The gap between good and bad views is .015 in mutual 10-NN and .017 in R@1. The seed half-ranges are only .001–.003. The paper adds that the ranking "holds in every seed". With only three seeds, that per-seed ordering is the stronger evidence.

**The control.** One more run trains next-token prediction on two captions of the same image, `[CLS] a [SEP] b [SEP]`. It sees exactly the information that good views use. Yet it "barely moves": .042 → .043 in mutual 10-NN, .021 → .023 in R@1. So the gain comes from using the captions as JEPA **views**, not from knowing that they describe the same image.

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
Hand the description-mapmaker two descriptions of the same street. Asking them to copy out the second one word for word (next-token prediction) is not the same as asking what the two descriptions agree on (a good-view JEPA). Copying still spends effort on every word choice, and only the agreement is about the street.

</div>

**Theory tested.** Prop. 3 (good views spend no direction on the nuisance) and the heuristic reading of Prop. 4 (next-token prediction behaves like bad views). As that reading predicts, masked spans and next-token prediction nearly coincide.

### Measuring the nuisance directly

Every Flickr image has five captions: five nuisances for one state. So the scene-explained fraction $$\rho$$ of Theorem 3 can be estimated (Sec. 3.1). With the top $$k = 32$$ principal directions:

| text encoder | $$\rho$$ | Theorem 3 bound $$2k(1-\rho)$$ | measured best-rotation error vs DINOv2 |
|---|---|---|---|
| good-view JEPA | .804 | 12.6 | 33.5 |
| bad-view JEPA | .655 | 22.1 | 39.4 |
| next-token | .608 | 25.1 | 40.3 |

(From the rounded $$\rho$$ the script gets 12.5, 22.1 and 25.1; the paper uses unrounded values.) Every bound holds, and the bounds come in the same order as the measured errors. They are far from tight. Theorem 3 counts only the nuisance, while the other departures listed in §1 also add error.

### Where alignment lives

After the best rotation, the correlation between image and text embeddings is 0.70 along the first principal direction of the text embedding. It falls to about 0.1 by the 60th direction. Before training, it is near zero everywhere (Fig. 6). This matches the block version of Theorem 2: the leading directions, which have larger gaps, align best. The paper adds a caveat of its own: noise in the low-variance directions "would produce the same trend".

### With a stronger image encoder

The numbers above are small partly because of the image side: a ViT-S trained on 29k images. Training it five times longer raises its mutual 10-NN with the good-view text JEPA from .065 to .077 (one seed). To look at the text side alone, Sec. 3.4 pairs each text encoder with a frozen DINOv2 ViT-B/14 (Table 2: final checkpoints, no selection on test pairs, rotation fitted on the 1,014 validation pairs):

| text encoder | mutual 10-NN | R@1 |
|---|---|---|
| good-view JEPA | .232 ± .006 | .246 ± .015 |
| bad-view JEPA | .132 ± .001 | .133 ± .007 |
| next-token | .122 ± .001 | .118 ± .002 |
| next-token, caption pairs | .132 ± .002 | .137 ± .004 |
| Qwen2.5-0.5B (pretrained) | .098 | .135 |
| all-mpnet-base-v2 (a billion sentence pairs) | .189 | .300 |
| CLIP B/32 text (400M image–text pairs) | .167 | .320 |

The good-view JEPA retrieves about twice as well as the bad-view JEPA ($$.246/.133 = 1.85$$). Its neighbourhoods agree with DINOv2's more than those of the two encoders trained on pairs, but those two still retrieve better. The paper's reading is that retrieval is limited by how well the rotation is estimated from 1k pairs: fitting it on all 30k Flickr pairs raises the good-view JEPA to .346, against .48–.49 for the two reference encoders. A good-view JEPA trained on web text closes most of that gap (.464, §5).

## 3. Trimming is the setting that matters

Sec. 3.2 changes one setting of the good-view text JEPA at a time. Each version is scored against frozen DINOv2: R@1 through a rotation fitted on validation pairs, at the last epoch, with no selection on test pairs.

- **Trimming.** Using whole captions as views gives .185, against .246 for the default: $$(.246 - .185)/.246 = 24.8\%$$ lower, "a quarter of the alignment".
- **Everything else** (masking, number of views, batch size, width, schedule) moves the mean by at most .016. The default's own seeds range from .230 to .260. Every run that does not collapse lands between .18 and .28, far above the bad-view JEPA (.13) and next-token prediction (.12).
- **Stability.** Without gradient clipping, 3 of the 36 runs with the default SIGReg weight collapse suddenly, between epochs 20 and 60. Gradient clipping prevents most collapses.

**Theory tested.** A good view should keep only what two observations share. Cutting a caption to a span removes words that the other caption does not have, which lowers the nuisance share. Theorem 3 says that share costs alignment. The ablation fits this reading, but it does not measure $$\rho$$ for each setting.

**Checklist.** About twenty settings are compared, so the largest difference among them is partly a matter of selection (part 3, §5). Still, the trimming effect, .061, is twice the full width of the default's seed range (.030), and no other change comes close.

## 4. Good views on both sides

Videos give several observations of one scene in **both** modalities: different frames of a clip (good image views) and different captions (good text views). On MSR-VTT (Sec. 3.3), mutual 10-NN between image and text JEPAs is (chance .01):

| image views | text views | mutual 10-NN |
|---|---|---|
| good (frames) | good (captions) | .067 |
| bad (crops of one frame) | good | .059 |
| good | bad (spans of one caption) | .043 |
| bad | bad | .039 |

The ordering is the same in each seed. In the other direction, frozen DINOv2, whose own positives are crops, agrees more with the image JEPA trained on crops than with the one trained on frames: .144 against .132, in every seed. **Theory tested:** Theorem 2. Alignment follows how similar the two kernels are, whichever kernel that is.

## 5. Scale: 42× fewer samples, and 109M against 72B

The text JEPA is now trained on web text: each Recap-DataComp image has an alt-text and two recaptions, and those three texts are its views. It is scored on WIT-1024, the PRH paper's own benchmark, against frozen DINOv2 ViT-B. Chance there is $$10/1023 = .0098$$.

**42 times fewer samples (Sec. 4.2).** With the same 109M encoder and texts from the same corpus, the good-view JEPA reaches .109 after 21.6M samples. Next-token prediction reaches .111 after 900M samples. $$900/21.6 = 41.7$$. The paper also counts 14 times fewer text tokens, since a good-view sample reads three texts, and 435 times fewer unique images. Two points from the paper qualify this:

- No earlier next-token checkpoint was scored. The next-token model may have reached .109 before 900M samples. So 42× is an upper estimate of the gap (our reading).
- Each run uses the recipe of its own scale.

At equal sample counts the comparison is direct: at 21.6M samples, with the 33M encoder, .108 against .071.

**A 109M text JEPA against language models (Table 3, WIT-1024, mutual 10-NN with DINOv2 ViT-B):**

| text encoder | mutual 10-NN | × chance |
|---|---|---|
| good-view JEPA, 109M | .184 | 18.8 |
| Qwen2.5-72B | .154 | 15.8 |
| Llama-3-70B | .151 | 15.4 |
| CLIP B/32 text encoder | .124 | 12.7 |
| all-mpnet-base-v2 | .118 | 12.1 |
| next-token, same 109M encoder and texts | .111 | 11.4 |
| bad-view JEPA, same encoder and texts | .088 | 9.0 |

The JEPA has $$72\text{B}/109\text{M} \approx 660$$ times fewer parameters. The paper lists three caveats:

- A fourth seed, trained with twice the effective SIGReg weight, reaches only .121. All four seeds average .168, still above every language model. The three reported seeds therefore average $$(4\times.168 - .121)/3 = .184$$.
- Most of these texts were written by a recaptioner that sees images through CLIP ViT-L/14. So the text side had indirect contact with a vision model.
- At least 43 of the 1,024 WIT captions also appear among the training alt-texts. Removing them changes none of the nine text models checked by more than .002.

**Theory tested.** The heuristic reading of Prop. 4 and Theorem 4. Next-token prediction links descriptions of one scene only through long chains of shared continuations, so it needs much denser data. Good views link them in one step.

## 6. A scaling law for alignment

With one recipe (BERT-S on the Recap texts), each training item uses good views with probability $$q$$ and bad views otherwise. Training uses the texts of $$N$$ images, for $$M$$ samples in total (Sec. 4.4):

$$
\text{R@1} = a + d\log M + b\log\Big(1 + q^{\alpha}M^{\beta}N^{\gamma}/c\Big) .
$$

The first two terms are a floor set by the bad views, which rises with $$\log M$$. The third term is the extra gain from good views.

- **Fit.** 45 grid cells, up to 80M samples, with RMSE .007.
- **Prediction before training.** 85 new runs at random $$(q, M)$$ were predicted with RMSE .0093. Two seeds of the same run differ by .0096. So the law predicts an unseen run about as well as a second seed of that run would.
- **Trade-off.** At fixed $$N$$, alignment stays constant when $$q^\alpha M^\beta$$ does, i.e. $$q\propto M^{-\beta/\alpha}$$. The paper reports $$q\propto M^{-0.30}$$. So ten times more samples give the same R@1 with half the fraction of good views ($$10^{-0.30} = 0.50$$); twice as many samples, with 0.81 times as many. The number of distinct images matters little ($$\gamma = .19$$).
- **Where it fails.** At 320M samples, four times its longest fitted run, the law overestimates runs with good views: .418 observed against .455 predicted at $$q = 1$$, and .348 against .389 at $$q = .1$$. Those misses are about 4 times the RMSE. The run without good views is predicted well (.338 against .337). These runs pass over the same images 31 times, and the law has no term for repeated data.

The paper is explicit about what the law is: its exponents "are poorly identified", and it is "an empirical summary of one recipe, not a consequence of Theorem 4".

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
Good views are a shortcut and extra samples are the long road. Both lead to the same alignment. With this recipe, halving the share of good views costs about ten times more training.

</div>

## 7. Using the rotation

**A captioner built from one rotation (Sec. 5.1).** A decoder is trained on text only: it learns to rebuild each caption from that caption's frozen JEPA embedding. To caption an image, embed it with frozen DINOv2, apply the rotation, and decode. The rotation is the only part fitted on image–caption pairs.

The decoder is trained with Gaussian noise added to its input, and the noise level is computed, not tuned. After the rotation, an image and its caption have mean cosine $$c\approx.3$$. Noise of relative size $$\sigma$$ leaves an expected cosine of $$(1+\sigma^2)^{-1/2}$$. Setting the two equal gives $$\sigma = (c^{-2}-1)^{1/2} \approx 3.18$$ at $$c = .30$$ (3.30 at .29, 2.86 at .33). The paper uses $$\sigma = 3$$, and transfer peaks there (Fig. 13). The captioner reaches CIDEr .396 on Flickr (on a 0–1 scale), nine times a random rotation. The best configuration changes several parts at once: a language model fine-tuned on text only as the decoder, a text JEPA trained on web text, DINOv2 ViT-g and DINOv3 ViT-L as image encoders, a map fitted on all 30k Flickr pairs, and a consensus of 32 sampled captions. It reaches .838 on COCO. Still, only the map is fitted on image–caption pairs.

The most direct test of "equal up to a rotation" compares maps fitted on the same 30k Flickr pairs. A free linear map does a little better on Flickr (CIDEr .531 against .504) but loses a fifth on COCO (.635 against .802). A map that can fit anything fits Flickr; a rotation, which can only turn one space onto the other, carries over to new images.

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
Lay one map on the other. If you may stretch and bend it as well as turn it, you can make it fit the landmarks you checked, whether or not the maps agree. If you may only turn it and it fits anyway, the two maps really had the same shape, and it will fit landmarks you never checked: here, new images.

</div>

**Alignment with no pairs at all (Sec. 5.2).** Prop. 2 says that means and covariances cannot find the rotation, but the shape of a finite sample can. The paper reuses a published pair-free method (Schnaus et al.) with its code and protocol unchanged. Its 109M good-view JEPA reaches 64.4% top-5 zero-shot accuracy on ImageNet-100. The best number in that method's own paper is 56%, and Qwen3-8B, rerun under identical conditions, reaches 47.6%. Next-token prediction on the same texts fails in half of its runs.

Here bad views and next-token prediction do **not** sit together. The bad-view JEPA aligns well too (FOSCTTM .026 against .018 for good views, where 0 is perfect and .5 is chance), so on COCO, in the paper's words, "the contrast is between JEPAs and next-token prediction". On Flickr, whose unpaired pools are smaller, only good-view JEPAs leave chance: with no pair, the 109M good-view JEPA retrieves the right caption first for 16.4% ± 10.4% of test images (chance 0.1%), and every other text encoder tested stays at or below 0.3%.

## 8. Summary: experiment, theorem, assumptions

| experiment | tests | main departures from the theory |
|---|---|---|
| Table 1, Flickr | Prop. 3; Prop. 4 (heuristic) | partial renderings; finite samples; the image side uses bad views |
| frozen DINOv2 (Table 2) | none named; isolates the text side | rotation fitted on only 1k pairs limits R@1 |
| $$\rho$$ measurement | Theorem 3 | $$\rho$$ estimated from 5 captions per image, top 32 directions |
| alignment by direction | Theorem 2 (block version) | noise in low-variance directions would give the same trend |
| trimming ablation | Theorem 3, via the nuisance share | $$\rho$$ not measured per setting; many settings compared |
| MSR-VTT | Theorem 2 | small data (7k clips) |
| 42× and 109M vs 72B | Theorem 4, Prop. 4 (heuristic) | different recipes per scale; no early next-token checkpoint; CLIP-based recaptioner |
| scaling law | none directly | "empirical summary of one recipe" |
| captioner, pair-free | Prop. 2, Theorem 1 | 768 vs 384 dimensions need a map with orthonormal rows (220,992 free parameters), outside the theory |

## What to carry forward

- **The predicted ranking holds everywhere it was tested.** Good views beat bad views and next-token prediction in every seed, by margins several times the seed spread, from Flickr captions to web text and against several vision models.
- **The views matter, not the information.** Next-token prediction on the same caption pairs barely improves. Trimming, which removes nuisance, matters more than any other setting.
- **The experiments sit outside the idealized theorem in known ways.** The paper names them. Part 11 collects them, with what it would take to remove each one.

<div class="box notation" markdown="1">
<p class="box-title">Notation in this post</p>

| Symbol | Meaning |
|---|---|
| mutual 10-NN, R@1, R@5 | neighbour overlap without fitting; retrieval through one fitted rotation |
| $$\kappa/(N-1)$$, $$1/N$$ | chance levels of mutual κ-NN and R@1 |
| $$\rho$$ | scene-explained fraction (Theorem 3, part 9) |
| $$q$$, $$M$$, $$N$$ | fraction of good views, samples seen, images whose texts are used |
| $$a, d, b, c, \alpha, \beta, \gamma$$ | scaling-law parameters (eq. 7) |
| $$c$$ (§7), $$\sigma$$ | cosine left after the rotation, decoder noise level |

</div>

Next: [Scope: what the theorem covers](/blog/2026/prh-jepa-11-scope/) collects every limit the paper states, and what would have to be proved or measured to remove each one.
