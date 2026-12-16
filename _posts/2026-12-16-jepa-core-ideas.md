---
title: "JEPA, explained simply: predicting the gist instead of the pixels"
cover: /assets/img/posts/covers/jepa-core-ideas.jpg
description: "A plain-language introduction to Joint-Embedding Predictive Architectures (JEPAs): what they predict, how they are built, how they can cheat, what happens when the future is uncertain, how they connect to planning, and why a low training loss is not the same as understanding."
tags: [JEPA, Self-supervised learning, Representation learning]
math: true
---

Watch a video of someone walking. To guess what happens next, you need to know how the body is moving. You do not need to know where every strand of hair will be. A model trained to redraw every pixel of the next frame has to care about the hair anyway. A **JEPA** (Joint-Embedding Predictive Architecture) tries a different deal: it predicts a short learned *summary* of what is hidden, not the hidden pixels themselves.

This post explains the idea without heavy maths:

- **What a JEPA predicts**, and how it is built.
- **How it can cheat**, and the tricks used to stop that.
- **What it does when the future is uncertain**, and how it connects to planning and robots.
- **Why a low training loss is not the same as understanding**, and what to test instead.

<!--more-->

If you want the full derivations, the [PRH and JEPA series](/blog/2026/prh-jepa-4-jepa-first-principles/) has them. Here the goal is the intuition, kept accurate. Every example below (the walker, the ball, the fork, the doors, the falling object) is a thought experiment, not a reported experiment.

**One analogy for the whole post.** Imagine a student taking short notes on a film. Part of the film is hidden. The student writes notes on the visible scenes and must guess the notes for the hidden scene. The twist: the student also gets to invent the note-taking style. Short notes can skip the colour of every curtain. That is the good part. But notes that always say "something happens" are never wrong. That is the danger.

## 1. The idea: predict the summary, not the pixels

Two words first:

- An **observation** is the raw input: an image, a video clip, a piece of text.
- An **embedding** (or representation) is a list of numbers that a neural network computes from that input. Think of it as the network's notes on the input.

A JEPA hides part of the input, looks at the rest, and predicts the **embedding** of the hidden part. Yann LeCun, who proposed the architecture, puts it this way: a JEPA "does not actually predict $$y$$, but predicts the representation of $$y$$" ([LeCun, 2022](https://openreview.net/forum?id=BZ5a1r-kVsf), end of Sec. 4.3). The [V-JEPA paper](https://arxiv.org/abs/2404.08471) gives the reason: predicting in this summary space gives "the flexibility to eliminate irrelevant or unpredictable pixel-level details".

Here is how it compares with the two other big families of self-supervised learning (learning without human labels):

| Approach | What it learns to do |
|---|---|
| reconstruction / generation | fill in the missing pixels, or write the next word |
| contrastive learning | pull embeddings of related inputs together, push unrelated ones apart |
| JEPA | predict the embedding of the hidden part from the visible part |

These are training goals, not walls between models. One system can mix them, generative models can also learn good summaries, and a JEPA can be given a decoder. Also, "joint embedding" does not mean "contrastive": some methods compare embeddings without any pushing apart.

> **In the analogy:** the student is graded on notes, not on a redrawn film. Short notes *may* skip the curtains. Nothing *guarantees* that what gets skipped was unimportant.

## 2. How a JEPA is built

A JEPA has three parts:

- a **context encoder**, which writes notes on the visible part;
- a **target encoder**, which writes notes on the hidden part;
- a **predictor**, which guesses the hidden part's notes from the visible part's notes.

Training simply makes the guess close to the real target notes. In I-JEPA, "close" means a small squared distance; V-JEPA uses an absolute (L1) distance instead.

<figure>
<svg viewBox="0 0 640 250" role="img" aria-label="JEPA diagram. The visible part x goes through the context encoder. The predictor takes its output s_x, plus the conditioning c and an optional latent z, and outputs a guess. The hidden part y goes through the target encoder to give s_y. A distance compares the guess with s_y. A stop-gradient mark on the target branch means the loss does not change the target encoder directly. A dashed arrow labelled EMA shows the target encoder's weights being slowly copied from the context encoder." style="width:100%;height:auto;color:var(--text);font:13px system-ui,sans-serif">
  <defs><marker id="jc-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0 L10 5 L0 10 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.4">
    <rect x="20" y="40" width="70" height="34" rx="5"/>
    <rect x="130" y="40" width="110" height="34" rx="5"/>
    <rect x="290" y="40" width="120" height="34" rx="5"/>
    <rect x="20" y="170" width="70" height="34" rx="5"/>
    <rect x="130" y="170" width="110" height="34" rx="5"/>
    <rect x="470" y="100" width="130" height="40" rx="5"/>
    <path d="M90 57 H128" marker-end="url(#jc-a)"/>
    <path d="M240 57 H288" marker-end="url(#jc-a)"/>
    <path d="M410 57 H500 V98" marker-end="url(#jc-a)"/>
    <path d="M90 187 H128" marker-end="url(#jc-a)"/>
    <path d="M240 187 H500 V142" marker-end="url(#jc-a)"/>
    <path d="M330 12 V38" marker-end="url(#jc-a)"/>
    <path d="M370 12 V38" marker-end="url(#jc-a)"/>
  </g>
  <path d="M185 76 V168" fill="none" stroke-width="1.6" stroke-dasharray="5 4" marker-end="url(#jc-a)" style="stroke:var(--demo-tp, #1f6fd1)"/>
  <g fill="currentColor">
    <text x="55" y="62" text-anchor="middle">x</text>
    <text x="185" y="62" text-anchor="middle">context encoder</text>
    <text x="350" y="62" text-anchor="middle">predictor</text>
    <text x="55" y="192" text-anchor="middle">y</text>
    <text x="185" y="192" text-anchor="middle">target encoder</text>
    <text x="535" y="125" text-anchor="middle">distance</text>
    <text x="264" y="50" text-anchor="middle">s<tspan dy="4" font-size="10">x</tspan></text>
    <text x="455" y="50" text-anchor="middle">ŝ<tspan dy="4" font-size="10">y</tspan></text>
    <text x="300" y="180" text-anchor="middle">s<tspan dy="4" font-size="10">y</tspan></text>
    <text x="330" y="10" text-anchor="middle">c</text>
    <text x="370" y="10" text-anchor="middle">z</text>
  </g>
  <g style="fill:var(--demo-fn, #e82f81)"><text x="260" y="226">✕ stop-gradient: no gradient into the target branch</text></g>
  <path d="M372 187 l8 -8 m-8 0 l8 8" fill="none" stroke-width="2" style="stroke:var(--demo-fn, #e82f81)"/>
  <g style="fill:var(--demo-tp, #1f6fd1)"><text x="195" y="128">EMA of weights</text><text x="195" y="144">(not a gradient)</text></g>
</svg>
<figcaption>A JEPA. The visible part x and the hidden part y each get an encoder; the predictor guesses the hidden part's embedding. The red cross and the blue dashed arrow are explained in section 5.</figcaption>
</figure>

In one line, the predictor's guess is

$$
\hat s_y = \text{predictor}(s_x,\ c,\ z),
$$

where $$s_x$$ is the embedding of the visible part, $$\hat s_y$$ the guess for the hidden part's embedding $$s_y$$, and $$c$$ and $$z$$ are two extra inputs that are easy to confuse:

| Input | What it is | Known in advance? | Example |
|---|---|---|---|
| $$c$$, conditioning | which part to predict | yes | "the patch in the top-left corner" |
| $$a$$, action (section 9) | what an agent will do | yes, the agent picks it | "move the arm 2 cm left" |
| $$z$$, latent variable (section 6) | an unknown that picks one possible outcome | no | "suppose the car turns left" |

One practical detail: for images, I-JEPA does not feed the hidden patch to the target encoder on its own. It encodes the **whole image** and then reads off the embedding at the hidden positions ([Assran et al., 2023](https://arxiv.org/abs/2301.08243), Sec. 3).

> **In the analogy:** the student sees the visible scenes, is told which minute to predict ($$c$$), and may be allowed to assume how an open plot point turns out ($$z$$).

## 3. What gets kept: abstraction

Picture a video of a rolling ball. Every frame contains the ball's position, motion blur, colour, texture, lighting and camera noise. To forecast where the ball goes, a good summary might keep position and speed and drop the rest. That is the *hope*. It is not proof that a trained JEPA actually finds those variables.

**Abstraction** means keeping the differences that matter for some purpose and ignoring the others. What a JEPA keeps depends on the prediction task, the data, how things are hidden, the network design and any extra rules.

This leads to the first of three questions that run through this post: **is "predictable" the same as "meaningful"?** No.

- A static background is easy to predict and usually unimportant.
- A child stepping onto the road is hard to predict and very important.
- Importance depends on the task: if the next job is sorting balls by colour, colour is the one thing that matters, yet a motion-prediction task is free to throw it away.

> **In the analogy:** notes that skip the curtains are fine for following the plot, and useless if the next assignment asks what colour the curtains were.

## 4. The cheap trick: collapse

Here is the catch at the heart of JEPAs. The model writes *both* the guess and the answer it is graded against. So it can cheat: if both encoders output the **same vector for every input**, the predictor just copies it and every guess is perfect. The training loss is zero, and the model has learned nothing.

This is **collapse**. There are two versions:

- **Complete collapse**: everything maps to one point.
- **Dimensional collapse**: the embeddings still vary, but only along a few directions, so most of the numbers carry no information.

People use several defences, and they work in different ways:

- an **extra predictor** on one side only, so the two branches are not mirror images;
- **stop-gradient** and a **slowly updated target** (next section);
- an explicit rule that the embeddings must **vary across inputs**. [VICReg](https://arxiv.org/abs/2105.04906) does this with a "variance" penalty (each number must spread out across a batch) and a "covariance" penalty (different numbers must not just repeat each other).

I-JEPA and V-JEPA do not use VICReg's penalties; they rely on the defences in the next section.

One warning applies to the rest of the post. Avoiding collapse only shows that the embeddings **change with the input**. That is needed for anything useful. It does not show that they capture concepts, causes, or what a robot needs to act.

> **In the analogy:** writing "something happens" for every scene earns a perfect score. A rule that notes for different scenes must differ blocks the empty notebook, but it does not make the notes good.

## 5. Stop-gradient and the slow-moving target

These two mechanisms are often mentioned together, but they do different things (they are the red cross and the blue arrow in the figure).

**Stop-gradient** means the training signal is not allowed to change the target encoder directly. The target notes are used for grading, but the loss cannot rewrite them to match the guess.

**EMA** (exponential moving average) means the target encoder is a slowly updated copy of the context encoder. After each training step, its weights move a tiny bit towards the context encoder's weights. With the common setting of 0.996, each step keeps 99.6% of the old target and mixes in 0.4% of the current context encoder. Both I-JEPA and V-JEPA also increase this number to 1.0 by the end of training, which freezes the target (I-JEPA starts at 0.996, V-JEPA at 0.998).

Why does this help? V-JEPA states its explanation as a hypothesis: the slow target "ensures that the predictor evolves faster than the encoder and remains close to optimal, thereby preventing collapse" ([Bardes et al., 2024](https://arxiv.org/abs/2404.08471), Sec. 3.1). In practice these recipes train well. But the cheat from section 4 still gets zero loss on paper, and V-JEPA says so itself: the plain objective "would admit a trivial solution". These tricks make training stable in the published setups. They are not a mathematical guarantee that collapse cannot happen.

> **In the analogy:** stop-gradient means the student cannot rewrite the answer notebook during the exam. EMA means the answer notebook is slowly copied over from the student's own notes, a little each day.

## 6. When the future can go two ways

Picture a car approaching a fork in the road. Half the time it goes left, half the time right. What should the model predict?

If the model is graded with a **squared distance** (as in I-JEPA), the best single guess is the **average** of the possible outcomes. That is a standard fact about squared error. And the average of "left" and "right" is a point between the two branches, where no car ever ends up.

<figure>
<svg viewBox="0 0 520 285" role="img" aria-label="Top-down view of a road that splits into a left and a right branch. A blue car drives up the road towards the fork. Faded blue cars on each branch show the two real futures, each with a 50 percent chance. A red car between the two branches, on the grass, shows the squared-error best guess: the average of the two futures, which is off the road." style="width:100%;height:auto;color:var(--text);font:13px system-ui,sans-serif">
  <defs>
    <symbol id="jc-car" viewBox="-14 -24 28 48" overflow="visible">
      <rect x="-14" y="-15" width="5" height="9" rx="1.5" fill="#222"/>
      <rect x="9" y="-15" width="5" height="9" rx="1.5" fill="#222"/>
      <rect x="-14" y="7" width="5" height="9" rx="1.5" fill="#222"/>
      <rect x="9" y="7" width="5" height="9" rx="1.5" fill="#222"/>
      <rect x="-11" y="-22" width="22" height="44" rx="7"/>
      <path d="M-8 -9 Q0 -13 8 -9 L7 -3 Q0 -5 -7 -3 Z" fill="#cfe3f5" opacity="0.9"/>
      <path d="M-7 11 Q0 9 7 11 L8 15 Q0 18 -8 15 Z" fill="#cfe3f5" opacity="0.8"/>
      <rect x="-9" y="-21" width="4" height="2.5" rx="1" fill="#fff6c2"/>
      <rect x="5" y="-21" width="4" height="2.5" rx="1" fill="#fff6c2"/>
    </symbol>
  </defs>
  <rect x="0" y="0" width="520" height="285" rx="8" fill="#5a9e4b" opacity="0.18"/>
  <path d="M260 290 V215 L70 25 M260 215 L450 25" fill="none" stroke="#9aa0a6" stroke-width="54" stroke-linejoin="round"/>
  <path d="M260 290 V215 L70 25 M260 215 L450 25" fill="none" stroke="#4d5259" stroke-width="46" stroke-linejoin="round"/>
  <path d="M260 290 V215 L70 25 M260 215 L450 25" fill="none" stroke="#f2f2f2" stroke-width="2" stroke-dasharray="10 9"/>
  <use href="#jc-car" x="-14" y="-24" width="28" height="48" transform="translate(260 248)" style="fill:var(--demo-tp, #1f6fd1)"><title>the car now, before the fork</title></use>
  <use href="#jc-car" x="-14" y="-24" width="28" height="48" transform="translate(125 75) rotate(-45)" style="fill:var(--demo-tp, #1f6fd1)" opacity="0.55"><title>future 1: turns left (50%)</title></use>
  <use href="#jc-car" x="-14" y="-24" width="28" height="48" transform="translate(395 75) rotate(45)" style="fill:var(--demo-tp, #1f6fd1)" opacity="0.55"><title>future 2: turns right (50%)</title></use>
  <ellipse cx="260" cy="100" rx="24" ry="32" fill="none" stroke-width="1.6" stroke-dasharray="4 3" style="stroke:var(--demo-fn, #e82f81)"/>
  <use href="#jc-car" x="-14" y="-24" width="28" height="48" transform="translate(260 100)" style="fill:var(--demo-fn, #e82f81)"><title>squared-error best guess: the average, on the grass</title></use>
  <g fill="currentColor" font-weight="600">
    <text x="70" y="150" text-anchor="middle">left</text><text x="70" y="166" text-anchor="middle" font-weight="400">50%</text>
    <text x="450" y="150" text-anchor="middle">right</text><text x="450" y="166" text-anchor="middle" font-weight="400">50%</text>
    <text x="300" y="258">the car now</text>
  </g>
  <g style="fill:var(--demo-fn, #e82f81)" font-weight="600" text-anchor="middle">
    <text x="260" y="34">average guess</text>
    <text x="260" y="50" font-weight="400">off the road</text>
  </g>
</svg>
<figcaption>With squared error, the best single guess is the average future. With two branches, the average lies between them, where no car ends up.</figcaption>
</figure>

With an **absolute (L1) distance**, as in V-JEPA, the best guess is the **median** instead: it picks the more likely branch if there is one, and is undecided on a perfect 50/50 split. Either way, a single guess cannot describe two futures at once.

Two cautions. First, these facts are about the best possible predictor for a *fixed* pair of encoders; real training changes everything at once. Second, an embedding is not a picture, so "the average" in embedding space need not correspond to any real scene. We cannot say the model predicts "driving straight", only that it predicts something in between.

**One fix: a latent variable.** LeCun's design lets the predictor take an extra input $$z$$ that picks *which* future to predict: "assume left" or "assume right" (Sec. 4.2 and 4.4). This is an option, not part of every JEPA; I-JEPA and V-JEPA do not use one. It also does not work for free. Just feeding in random noise does not make a network learn several futures. And if $$z$$ is allowed to see the answer, it can simply leak it. That is why LeCun's fourth training rule is to "minimize the information content of the latent variable $$z$$" (Sec. 4.5).

Finally, two kinds of uncertainty should be kept apart: not knowing **which outcome** will happen (which branch), and not knowing enough because of **limited data or a limited model**. A low training loss measures neither.

> **In the analogy:** if the hidden scene can end two ways, the safest single note is a blend of both endings, which describes a scene that never happens. A latent lets the student write "if the hero turns left: ...".

## 7. The energy view

LeCun describes JEPAs as **energy-based models**. An **energy** is just a score of how well two things fit together: low means compatible, high means incompatible. For a JEPA, the energy is the distance between the predicted embedding and the real one. With a latent variable, you try every allowed value of $$z$$ and keep the best score: "the overall energy is obtained by minimizing over $$z$$" (LeCun, Sec. 4.4).

In the fork example this gives a nice result. With $$z$$ = "left" or "right", both real futures get a perfect (zero) energy, and the impossible "straight on" gets a high one. A predictor that only outputs the average does the opposite: "straight on" is its best match.

Two warnings:

- **An energy is not a probability.** Turning scores into probabilities needs extra work that JEPAs are not trained to do.
- **Low energy does not mean "possible" or "safe".** If the encoder has collapsed or ignores important details, very different situations get similar embeddings, and therefore similar low energies.

> **In the analogy:** the energy is the grade. A good grade means the notes fit. If the notebook is nearly empty, everything fits.

## 8. Masking: making a task without labels

Where do the "visible" and "hidden" parts come from, with no labels? From **masking**: hide part of the input and ask the model to predict its embedding from the rest.

- **I-JEPA** (images) hides several fairly large blocks and shows the model one big, "sufficiently informative (spatially distributed)" context block. The paper reports that this **multi-block** masking helps the model learn semantic features (Sec. 3 and Table 6).
- **V-JEPA** (video) hides regions across both space and time and predicts their embeddings (Sec. 3).

How you mask shapes what is learned. Tiny holes can be filled by looking at the neighbouring pixels. Big holes force the model to use wider context. Too little context makes the task impossible. And filling a hole in a video is not the same as forecasting the future: if later frames are visible, the model can peek ahead.

"No labels" also does not mean "no choices". How the data are cut up, which pairs are formed, and how the model is evaluated afterwards all shape the result. Masking is also just one recipe: LLM-JEPA (section 11) pairs two *views* of the same content instead.

> **In the analogy:** cut one second from the film and the student just interpolates. Cut a whole scene and the student has to follow the plot. Show the ending and the student is not predicting anything.

## 9. Actions, world models and planning

So far the model filled in a hidden part of a fixed input. A **world model** answers a different question: *if I do this, what happens next?* For a JEPA, that means predicting the next embedding from the current embedding **and an action**. A robot can then plan: try candidate actions in its head, predict where each one leads, and pick the one whose predicted embedding is closest to the embedding of a goal image.

[V-JEPA 2](https://arxiv.org/abs/2506.09985) includes a published example, **V-JEPA 2-AC** (Sec. 3):

- it keeps the pretrained video encoder **frozen** and trains a new action-aware predictor;
- the training data are under 62 hours of unlabelled robot-arm videos, together with the arm's positions and movements;
- to act, it tries many action sequences, keeps the one whose predicted outcome is closest to the goal image, carries out the first action, looks again and repeats.

The paper is open about its limits (Sec. 4.3). The model is sensitive to where the camera is placed, because it must work out the direction of movement from the image alone. And for long plans, "autoregressive prediction suffers from error accumulation": small errors grow as predictions are chained together, while the number of possible plans explodes.

More generally:

- one image may not be enough; a robot may need memory or its own body sensors;
- a plan is only as good as the predictions it chains together;
- "close to the goal in embedding space" only helps if the embedding keeps the details that matter for the goal;
- a model trained on watched videos does not automatically know what *its own* actions would cause.

A JEPA trained only on still images is not, by itself, a world model for a robot.

> **In the analogy:** now the student also directs: "if I tell the actor to step left, what will the next scene look like?". Trying several directions and keeping the best is planning.

## 10. Thinking at several levels: H-JEPA

People plan at several levels at once: "get to the door" (big picture), "walk around the table" (middle), "move this leg" (fine detail). LeCun's proposal, **Hierarchical JEPA** (H-JEPA, Sec. 4.6–4.7), stacks JEPAs in the same way: higher levels predict more abstract states over longer times.

| Level | What it tracks | What it predicts |
|---|---|---|
| low | joint angles | the next fraction of a second of movement |
| middle | body pose, obstacles | getting around the table |
| high | room, goal | reaching the doorway |

The coarse levels can skip detail they do not need. But choosing good levels, time spans and links between them is unsolved. LeCun himself lists "whether a Hierarchical JEPA can be built and trained from videos" as an open question (Sec. 8.1). H-JEPA is a research direction, not a finished route to human-like intelligence.

## 11. The JEPA family at a glance

The same idea shows up in several published models. This is a selection to match this post, not a complete list or a ranking.

| Model | Input | Predicts | Note |
|---|---|---|---|
| [I-JEPA](https://arxiv.org/abs/2301.08243) (2023) | images | embeddings of hidden image blocks | slow-moving target |
| [V-JEPA](https://arxiv.org/abs/2404.08471) (2024) | video | embeddings of hidden space-time regions | slow-moving target, L1 distance |
| [V-JEPA 2](https://arxiv.org/abs/2506.09985) (2025) | video | the same, at larger scale | pretraining |
| V-JEPA 2-AC (2025) | video + robot actions | embedding of the next frame | used for planning |
| [LLM-JEPA](https://arxiv.org/abs/2509.14252) (2025) | paired texts, e.g. a description and its code | embedding of the other view | added on top of the usual next-word loss |
| [H-JEPA](https://openreview.net/forum?id=BZ5a1r-kVsf) (2022) | any | states at several levels | a proposal |

LLM-JEPA deserves a note: it does **not** replace next-word prediction. It keeps the normal language-model loss and adds a JEPA term "to improve the abstraction capabilities" of the model (Sec. 3). Its design is its own, not a copy of I-JEPA's slow-moving target.

## 12. Can a JEPA predict well but decide badly?

**Yes.** A summary can keep everything its training task needs while blurring together situations that need different actions.

Imagine two doors that look the same. One is locked, one is not. In the training videos nobody ever touches them, so "both doors stay still" is a perfect prediction. A summary that treats the two doors as identical scores perfectly, and then fails when a robot has to choose how to get through.

Two cases need to be kept apart:

1. **The clue was there, and the model threw it away.** A small lock indicator was visible, or an earlier failed attempt was in view, but the encoder ignored it. That is a failure of the summary, for this task.
2. **The clue was never there.** The doors look identical and nobody has tried them. No summary of that image can tell them apart. The robot needs memory, another sensor, a test push, or to keep both possibilities in mind.

A tiny worked example: say each door is locked half the time, and the robot can either "open" (works only if unlocked) or "use the key" (always works, but on an unlocked door it wastes time, so it earns only half the reward). If the robot can tell the doors apart, it always picks the best action. If it cannot, its best move is to always use the key, and it loses a quarter of the possible value. No mix of the two actions does better. In general, if two situations look the same to the model and need *different* best actions, a model with no memory cannot get both right.

Data where someone actually tries the doors *could* reveal the difference, if the model keeps that information. Videos of the world going by do not show what would happen under actions nobody took. And being good at predicting one step ahead does not make a model good at long plans.

**What to check:** test the summary together with the planner. Look for situations it confuses, actions it has never seen, missing information, and consequences several steps ahead.

## 13. Does a low loss mean it learned concepts?

**Not by itself.** Many different internal strategies can fit the same training data.

First, what do we mean by a **concept**? A useful working definition: something the model has learned that keeps working across a stated range of new tasks or situations.

Picture a model predicting a falling object. One model might memorize familiar trajectories, or notice that a certain background tends to go with a certain fall. Another might capture how position and speed relate. Both can fit the training videos. The second *may* generalize better to new starting points, but that has to be tested. And even a physics-like model can fail outside what it saw: learning something like gravity says nothing about a gust of wind.

There are two different kinds of ambiguity here:

- **Same information, different coordinates.** For the squared-distance loss, rotating all the embeddings together (and adjusting the predictor to match) leaves the loss exactly the same. So the loss cannot prefer one set of coordinates over another. This loses no information and is no sign of poor understanding. It just means that "embedding number 7 = the concept *speed*" is not something the loss promises. (This holds for the plain squared loss. An L1 loss or VICReg-style penalties do care about the coordinates.)
- **Different information that happens to work.** A shortcut and a real regularity can both fit the training data and then behave differently on new data. This is the more serious problem.

More varied environments, interventions and good design choices can help rule out shortcuts, but whether they are enough has to be shown case by case. A well-known result by [Locatello et al. (2019)](https://arxiv.org/abs/1811.12359) shows that, without built-in assumptions about the model and data, untangling the true factors of variation without labels is not possible in general. That is a warning about assumptions, not a proof that JEPAs cannot learn concepts.

**What to check:** test on held-out factors and new combinations, test what happens under interventions, and design tests that separate a shortcut from the real regularity. A low loss and a good linear probe are evidence, not proof.

## The three questions side by side

| Question | What it is about | How to check |
|---|---|---|
| What does the summary keep? (section 3) | relevance | test for the information each task needs |
| Can an agent act on it? (section 12) | enough for decisions | test control, not just prediction |
| Will it transfer? (section 13) | structure | test new factors, combinations and interventions |

These are three different properties, and the training loss measures none of them directly. Separating them is not a criticism of JEPAs. It makes it clearer what to test.

## How to tell whether a JEPA worked

"Understanding" is not something we can measure directly. In practice it means passing specific tests, and any claim only covers the tests that were run. A practical checklist:

1. **Did it collapse?** Check that the embeddings vary across inputs and use many directions, not just that the loss went down.
2. **What did it keep?** Probe for the information your task needs, including things the training task did not reward.
3. **How does it handle uncertainty?** On inputs with several possible outcomes, does it average, pick one, or use a latent?
4. **Can a planner use it?** Measure success at the actual task, not only prediction error.
5. **Does it transfer?** Try new combinations, new conditions and interventions.

## Key takeaways

- **A JEPA predicts a learned summary, not the raw input.** That lets it skip unpredictable detail, and also lets it skip detail you might need later.
- **A perfect loss can mean the model learned nothing.** Collapse is the built-in shortcut; stop-gradient, a slow-moving target and variance penalties make training stable in practice, but are not guarantees.
- **Predictable, useful for action, and transferable are three different things.** Test each one directly.

The promise of JEPAs is real but conditional: with well-chosen masks or views, good data and protection against collapse, a JEPA *can* learn summaries that keep what is predictable and useful while skipping what is not. Each "with" in that sentence is something to test.

## Further reading

- Yann LeCun, [*A Path Towards Autonomous Machine Intelligence*](https://openreview.net/forum?id=BZ5a1r-kVsf) (2022): the original JEPA, energy and H-JEPA proposal.
- Assran et al., [*I-JEPA*](https://arxiv.org/abs/2301.08243) (2023): JEPA for images.
- Bardes et al., [*V-JEPA*](https://arxiv.org/abs/2404.08471) (2024): JEPA for video.
- Assran et al., [*V-JEPA 2*](https://arxiv.org/abs/2506.09985) (2025): larger video JEPA, and V-JEPA 2-AC for robot planning.
- Huang, LeCun & Balestriero, [*LLM-JEPA*](https://arxiv.org/abs/2509.14252) (2025): a JEPA term added to language models.
- Bardes, Ponce & LeCun, [*VICReg*](https://arxiv.org/abs/2105.04906) (2022): variance and covariance penalties against collapse.
- Locatello et al., [*Challenging Common Assumptions in the Unsupervised Learning of Disentangled Representations*](https://arxiv.org/abs/1811.12359) (2019).
- For the full maths: [PRH and JEPA, part 4](/blog/2026/prh-jepa-4-jepa-first-principles/) and [part 5](/blog/2026/prh-jepa-5-collapse/).
