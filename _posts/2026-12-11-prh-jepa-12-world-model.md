---
title: "PRH and JEPA, part 12: JEPA as a world model"
description: "V-JEPA 2-AC turns a frozen video JEPA into a world model: a predictor that takes actions, trained to predict the next frame's representation, and used to plan robot movements by minimizing a distance to a goal. How it is trained, how it plans, a toy version that runs in NumPy, and why the PRH theory does not reach this setting yet."
tags: [JEPA, Representation learning, Math notes]
math: true
---

{% include series-prh-jepa.html current=12 %}

So far the predictor of a JEPA has been either the identity (the setting of the theorem) or a network that fills in masked patches ([part 4](/blog/2026/prh-jepa-4-jepa-first-principles/)). LeCun's original motivation for JEPAs was different: a **world model**, a system that predicts what will happen next if it takes an action. This short post looks at one such model, V-JEPA 2-AC.

- **Training:** keep a pretrained video encoder frozen, and train a predictor to map (current representation, action) to the next frame's representation.
- **Planning:** to reach a goal image, search for the actions whose predicted representation is closest to the goal's representation.
- **Theory:** this is exactly the case the PRH theorem leaves out, for three separate reasons.

We build a toy version in NumPy to see each step work.

**The story of this post in one paragraph.** Everything so far has been about representations that agree across modalities. A world model wants something else: a representation in which it can predict the effect of its own actions, and so plan. V-JEPA 2-AC builds one in two stages. A video JEPA first learns to see; a second network, the predictor, then learns what the robot's actions do to what it sees. To plan, it imagines the outcome of candidate actions in representation space and picks the ones whose imagined outcome is closest to a goal picture. This is exactly the JEPA the theorem leaves out: the predictor is learned and takes actions, the encoder uses bad views, and the camera viewpoint, a nuisance for alignment, is information the robot needs. The tension the post ends on is **aligning versus acting**: a representation that is good for one may not be good for the other.

<!--more-->

The source is Assran et al., [*V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning*](https://arxiv.org/abs/2506.09985), Sections 2.1, 3 and 4. For the theory side, Balestriero & LeCun, [*Proving and Improving the PRH with JEPAs*](https://arxiv.org/abs/2610.39302), Section 2.

**Code:** every toy number in this post comes from [`post12_world_model.py`](https://github.com/luumsk/luumsk.github.io/blob/main/assets/code/prh-jepa/post12_world_model.py) (NumPy only, runs in about a second).

**One analogy for the whole post.** Think of someone using an unfamiliar kitchen. They already know what kitchens look like. They learn what their hand does to things on the counter. Then, to put a cup in the sink, they picture the result of a few possible moves and pick the one that looks most like "cup in the sink".

## 1. Two stages

**Stage 1: a video JEPA.** V-JEPA 2 is trained like V-JEPA (part 4, §7): predict the representation of masked parts of a video from the visible parts, with an L1 loss, a stop-gradient, and a target encoder that is a moving average of the encoder (Sec. 2.1, eq. 1). It is trained on over a million hours of internet video.

**Stage 2: an action-conditioned predictor.** The encoder is then **frozen**. A new predictor learns how actions change the representation (Sec. 3.1). The data are about 62 hours of robot-arm videos from the Droid dataset, with no reward and no task labels: "we only use the raw video and end-effector state signals". The **end-effector** is the robot's hand. At each frame $$k$$:

- $$z_k = E(x_k)$$ is the frozen encoder's representation of frame $$x_k$$ (a $$16\times16\times1408$$ feature map);
- $$s_k \in \R^7$$ is the hand's state: 3 numbers for position, 3 for orientation, 1 for the gripper;
- $$a_k = s_{k+1} - s_k$$ is the **action**: the change in hand state between two frames.

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
Stage 1 is knowing what kitchens look like: what matters in a scene. Stage 2 is learning what your own hand *does* to things on the counter. Because the seeing part is frozen, the second stage only has to learn the effect of actions in an already meaningful space.

</div>

## 2. Training the predictor

The predictor $$P_\phi$$ is a transformer of about 300M parameters. It reads the sequence of actions, hand states and frame representations, and predicts the next representation. Two losses are used (Sec. 3.1).

<div class="box def" markdown="1">
<p class="box-title">V-JEPA 2-AC losses (Assran et al., eq. 2–4)</p>
**Teacher forcing.** At every step, predict the next representation from the *true* past:

$$
\mathcal L_{\text{teacher-forcing}}(\phi) = \frac1T\sum_{k=1}^{T}\big\lVert\hat z_{k+1} - z_{k+1}\big\rVert_1,
\qquad \hat z_{k+1} = P_\phi\big((a_t, s_t, z_t)_{t\le k}\big), \quad T = 15.
$$

**Rollout.** Feed the predictor's own outputs back in, and compare only the end:

$$
\mathcal L_{\text{rollout}}(\phi) = \big\lVert P_\phi(a_{1:T}, s_1, z_1) - z_{T+1}\big\rVert_1, \quad T = 2.
$$

**Total:** $$\mathcal L(\phi) = \mathcal L_{\text{teacher-forcing}} + \mathcal L_{\text{rollout}}$$, minimized over the predictor's weights $$\phi$$ only.

</div>

Why the second loss? At planning time the model must predict several steps ahead *without* seeing the true frames, so its own errors are fed back in and can grow. The rollout loss trains the predictor on that situation, "reducing error accumulation during rollouts" (Fig. 6).

<div class="box example" markdown="1">
<p class="box-title">Toy world model: a point that moves</p>
The "robot" is a point $$p$$ in the square $$[-1, 1]^2$$. An action $$a$$ (each coordinate at most 0.2) moves it: $$p' = p + a$$, clipped to the square. A **frozen** random encoder maps a position to 32 numbers, $$z = \tanh(Wp + b)$$. A predictor $$P(z, a) = z + \text{features}(z, a)\,V$$ is fitted on 20,000 one-step transitions. (For a closed-form fit we use squared error, where V-JEPA 2-AC uses L1; we also omit the rollout loss.)

On held-out transitions, the predictor's one-step error is 0.0039 per dimension, against 0.0795 for the baseline "nothing moves" ($$z' = z$$). Now feed its predictions back in, as a rollout:

| steps predicted | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| rollout error | 0.0028 | 0.0049 | 0.0125 | 0.1200 |

The error grows about 40-fold over 8 steps. This is the accumulation the rollout loss is meant to reduce.

</div>

## 3. Planning: minimizing an energy

Given a picture of the goal, $$x_g$$, the model searches for actions (Sec. 3.2). Encode the current frame and the goal, $$z_k$$ and $$z_g$$. For a candidate action sequence $$\hat a_{1:T}$$, roll the predictor forward and measure how far the imagined result is from the goal:

<div class="box def" markdown="1">
<p class="box-title">Goal-conditioned energy (Assran et al., eq. 5)</p>

$$
E(\hat a_{1:T};\ z_k, s_k, z_g) = \big\lVert P(\hat a_{1:T};\ s_k, z_k) - z_g\big\rVert_1,
\qquad a^\star_{1:T} = \arg\min_{\hat a_{1:T}} E .
$$

</div>

This is the energy view of [part 4, §1](/blog/2026/prh-jepa-4-jepa-first-principles/) used in reverse. During training, the energy scores whether two inputs fit together. During planning, the model *chooses* the input, the actions, that makes the energy low.

The minimum is found with the **cross-entropy method** (CEM), a simple search without gradients: sample many action sequences from a Gaussian, keep the best few, refit the Gaussian to them, and repeat (Fig. 7). The robot then executes only the first action, observes the new frame, and plans again. This is **receding-horizon control**, also called model-predictive control.

```python
for _ in range(iters):                                    # cross-entropy method, horizon 1
    a = np.clip(mean + std * r.normal(size=(samples, 2)), -AMAX, AMAX)   # sample actions
    e = np.abs(predict(np.repeat(z[None], samples, 0), a) - zg).sum(1)   # energy, eq. 5
    best = a[np.argsort(e)[:elite]]                       # keep the lowest-energy ones
    mean, std = best.mean(0), best.std(0) + 1e-4          # refit the Gaussian
```

<div class="box example" markdown="1">
<p class="box-title">Toy planning</p>
**One step.** Start at (0, 0), goal at (0, −0.1). Over a 41 × 41 grid of actions, the energy is lowest at $$a = (0.00, -0.10)$$, exactly the true action (energy 0.067). Doing nothing costs 2.523, and the opposite action (0, +0.1) costs 5.128. The paper reports the same shape for its real robot: the energy "achieves its minimum near the ground-truth action" and is "relatively smooth and locally convex".

**Closed loop.** 20 random start–goal pairs, mean distance 0.895 apart. Plan one step with CEM (200 samples, 20 kept, 10 rounds), execute, repeat 15 times. Mean final distance: 0.004. All 20 episodes end within 0.05 of the goal.

</div>

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
To put the cup in the sink, you picture a few possible moves, ask of each "what would I see after this?", and keep the moves whose result looks most like the goal. The model does the same, but it never imagines pixels, only representations, which is much cheaper. Then it makes one move, looks again, and re-plans.

</div>

## 4. What the paper reports

The robot experiments use two Franka arms in two labs, with goals given as images, and no training data from those labs (Sec. 4).

<div class="box result" markdown="1">
<p class="box-title">Zero-shot manipulation, average over 2 labs (Table 2, success out of 10 trials per lab)</p>

| task | Octo (behaviour cloning) | V-JEPA 2-AC |
|---|---|---|
| reach | 100% | 100% |
| grasp: cup / box | 15% / 0% | 65% / 25% |
| reach with object: cup / box | 15% / 70% | 75% / 75% |
| pick and place: cup / box | 15% / 10% | 80% / 65% |

</div>

Compared with Cosmos, a world model that generates video, planning is much faster: "4 minutes to compute a single action" for Cosmos against "only 16 seconds per action" for V-JEPA 2-AC, with ten times more samples (Table 3). The main difference between the two is that V-JEPA 2-AC predicts representations, while Cosmos generates video.

**Limits the paper states (Sec. 4.3).**

- **Camera position.** The model must infer the direction of the hand's axes from a single camera, "without any explicit camera calibration". The authors "manually tried different camera positions before settling on one that worked well".
- **Long horizons.** Errors accumulate in long rollouts (as in the toy), and the number of possible action sequences grows exponentially with the horizon.
- **Image goals.** Goals must be given as pictures, not, for example, in words.

## 5. Why the PRH theory does not reach this setting

The theorem of [part 8](/blog/2026/prh-jepa-8-platonic-theorem/) needs an identity predictor, shared positives and good views. A world model differs on all three.

1. **The predictor is learned and takes actions.** The theorem paper excludes this case by name: JEPAs "used as world models predict one embedding from the other through a learned predictor, often conditioned on an action, which our analysis does not cover" (Sec. 2.1). [Part 11, §4](/blog/2026/prh-jepa-11-scope/) showed that even a linear predictor changes which eigenvectors are learned.
2. **The encoder is a bad-view JEPA.** V-JEPA 2 is trained on masked parts of one video, i.e. corruptions of one observation, with a moving-average target ([part 9](/blog/2026/prh-jepa-9-good-bad-views/)). That puts it outside Prop. 1 as well.
3. **The nuisance becomes the signal.** The theory treats the camera's viewpoint as a nuisance, something to ignore. But the paper itself adds: "It is a nuisance only for alignment: a world model that acts through a camera must track its viewpoint." V-JEPA 2-AC's camera sensitivity shows this. A representation that aligns well across modalities and a representation that is good for control may want opposite things.

**What it would take.** A theory of JEPAs with a learned predictor conditioned on an extra variable (an action, a position, a time step), and a way to split the representation into a part shared across modalities and a part kept for acting.

**Research link.** My idea C predicts a FLAIR scan from a T1 scan with a "target-sequence" token, i.e. a predictor conditioned on an extra variable, like here. By point 1 above, that is also outside the theorem. The version that is inside it treats T1 and FLAIR of one patient as two **views** with an identity predictor. Part 13 compares the two.

## What to carry forward

- **A world model is a JEPA whose predictor takes actions.** Train it on one-step predictions (teacher forcing) plus a short rollout, with a frozen encoder.
- **Planning is energy minimization.** Search for actions whose imagined representation is closest to the goal's, execute the first one, re-plan. Errors grow with the horizon.
- **The PRH theorem does not cover it.** The predictor is learned and conditioned, the encoder uses bad views, and the viewpoint is signal rather than nuisance.

<div class="box notation" markdown="1">
<p class="box-title">Notation in this post</p>

| Symbol | Meaning |
|---|---|
| $$x_k$$, $$z_k = E(x_k)$$ | frame $$k$$, its representation by the frozen encoder |
| $$s_k$$, $$a_k$$ | hand (end-effector) state, action $$= s_{k+1} - s_k$$ |
| $$P_\phi$$, $$\hat z_{k+1}$$ | action-conditioned predictor, its prediction |
| $$T$$ | number of steps (training sequence or planning horizon) |
| $$x_g$$, $$z_g$$ | goal image, its representation |
| $$E(\hat a_{1:T})$$ | goal-conditioned energy (eq. 5) |
| $$p$$, $$a$$ (toy) | position of the point, its move |

</div>

Next: [What is a good view of a brain MRI?](/blog/2026/prh-jepa-13-good-view-mri/) applies the series to my own research: which views, which objective, and what to measure.
