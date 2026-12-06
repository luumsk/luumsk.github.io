---
title: "PRH and JEPA, part 0: the linear algebra toolkit"
description: "Study notes on the Platonic Representation Hypothesis and JEPA start here: the nine pieces of linear algebra and probability that every later proof uses, each with a worked example."
tags: [JEPA, Representation learning, Math notes]
math: true
---

{% include series-prh-jepa.html current=0 %}

This series works through the math of the **Platonic Representation Hypothesis** (PRH) and of **Joint-Embedding Predictive Architectures** (JEPAs), up to the 2026 theorem by Balestriero and LeCun that connects the two. The PRH says that models trained on different kinds of data end up organizing the world in the same way. JEPAs are a family of models that learn by predicting one view of the data from another. The proofs behind both reuse the same nine mathematical tools. This post explains each tool once, in plain words and with a small worked example, so later posts can use them without stopping.

**The story of the series in one paragraph.** Two models trained on different data may learn the same picture of the world, but drawn in their own coordinates. To say "the same", we need a way to compare pictures that ignores the coordinates: tables of similarities (sections 1–2) and rotations (sections 4 and 6). To say *why* they would be the same, we need to know what a JEPA learns. Under a whitening constraint that rules out collapse (section 3), it learns the top eigenvectors of the graph its training pairs draw on the world's states (sections 5, 7 and 8). Those eigenvectors are unique up to a rotation when the graph has a spectral gap, and that is the Platonic Representation Theorem of part 8. The question that runs through the whole series is: **the same up to what?** Up to a rotation is a strong claim; up to any invertible matrix is a weak one.

<!--more-->

**Code:** every number in this post comes from [`post0_toolkit.py`](https://github.com/luumsk/luumsk.github.io/blob/main/assets/code/prh-jepa/post0_toolkit.py) (NumPy only, runs in under a second).

**One analogy for the whole post.** Think of an encoder as a mapmaker drawing a map of a city: each input is a landmark, its embedding is where the landmark goes on the page. Two models are two mapmakers. Every tool below answers a question about such maps: how to compare them, when they are the same map turned on the page, and what makes a mapmaker draw one map and not another.

**How the tools fit together.**

| question | tools |
|---|---|
| how do we compare two maps drawn in different coordinates? | Gram matrices, centering (§1–2); the turn that lines them up, Procrustes (§6) |
| what does "the same map, turned" mean? | rotations and "unique up to rotation" (§4) |
| how do we stop a mapmaker drawing every landmark on one spot? | covariance and whitening (§3) |
| which map does a JEPA draw? | eigenvectors and Ky Fan (§5), weighted inner products (§7), the pairing graph (§8) |
| how does LeJEPA check the shape of the map? | characteristic functions (§9) |

## Notation for the whole series

The papers use different letters for the same things, so we fix one convention here and keep it.

| Symbol | Meaning |
|---|---|
| $$z \in Z$$, $$p(z)$$ | a state of the world, and how likely it is (a finite set of states) |
| $$x = g_m(z)$$ | what modality $$m$$ (images, text, ...) observes when the world is in state $$z$$ |
| $$f : X \to \R^k$$ | an encoder: it turns an input into a vector of $$k$$ numbers; $$k$$ is always the embedding dimension |
| $$\kappa$$ | the number of neighbours in a nearest-neighbour metric |
| $$N$$ | the number of samples or states |
| $$\langle a, b \rangle$$ | inner product $$a^\top b$$ |
| $$\E_p$$ | average (expectation) under the distribution $$p$$ |
| $$I_k$$, $$\mathbf 1$$ | the $$k \times k$$ identity matrix, the vector of all ones |

Both PRH papers use $$k$$ for the number of neighbours. Here that is $$\kappa$$, so $$k$$ always means the embedding dimension.

## 1. Inner products, Gram matrices and traces

*Why we need it: the PRH compares models through tables of similarities between inputs, and these are those tables.*

For vectors $$a, b \in \R^d$$, the **inner product** (dot product) is $$\langle a, b\rangle = a^\top b = \sum_{i=1}^d a_i b_i$$. It is large when the vectors point the same way. The **norm** $$\lVert a\rVert = \sqrt{\langle a, a\rangle}$$ is the length of $$a$$, and $$\langle a,b\rangle / (\lVert a\rVert\,\lVert b\rVert)$$ is the cosine of the angle between them.

Encode $$N$$ inputs with an encoder $$f$$, and stack the resulting vectors (the **embeddings**) as rows of a matrix $$F \in \R^{N\times k}$$. The **Gram matrix**

$$
G = F F^\top \in \R^{N \times N}, \qquad G_{ij} = \langle f(x_i), f(x_j) \rangle
$$

is the table of dot products between every pair of inputs. It records how similar the encoder thinks any two inputs are. In post 1 this table is called the **kernel** of the representation.

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
A Gram matrix is the table of distances printed in the corner of a road map. It does not record *where* each landmark sits on the page, only how close every two landmarks are. That is what makes it useful: two maps drawn in completely different coordinates can still be compared through their tables.

</div>

The **trace** $$\tr(A) = \sum_i A_{ii}$$ is the sum of the diagonal. Two facts about it do most of the algebra in this series:

- **Cyclic property:** $$\tr(AB) = \tr(BA)$$ whenever both products exist. So inside a trace, matrices can be rotated around: $$\tr(ABC) = \tr(CAB) = \tr(BCA)$$.
- **Frobenius inner product:** $$\langle A, B\rangle_F = \tr(A^\top B) = \sum_{i,j} A_{ij}B_{ij}$$. This is the ordinary dot product, applied to two matrices read as long lists of numbers. The matching length is $$\lVert A\rVert_F^2 = \tr(A^\top A)$$.

*Used in:* post 1 (kernels, CKA), and every proof from post 6 onwards.

## 2. Centering

*Why we need it: similarity metrics should not change when every embedding is shifted by the same amount.*

The mean embedding is $$\mu = \frac1N \sum_i f(x_i)$$. **Centering** means subtracting it from every embedding, so the cloud of points sits around the origin. This can be written as one matrix product:

$$
F_c = H F, \qquad H = I_N - \tfrac{1}{N}\mathbf 1 \mathbf 1^\top .
$$

$$H$$ is the **centering matrix**. Three properties follow directly from its definition:

- $$H\mathbf 1 = 0$$: it removes anything that is the same for all rows.
- $$H^\top = H$$: it is symmetric.
- $$H^2 = H$$: centering twice is the same as centering once.

The Gram matrix of the centered embeddings is $$F_cF_c^\top = HFF^\top H = HGH$$.

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
Centering puts the middle of the city at the middle of the page. If every landmark is shifted by the same amount (say, every image is a bit bright), that shared shift says nothing about how landmarks *differ*, so we remove it before comparing maps.

</div>

One identity we need in post 1: for two Gram matrices $$K$$ and $$L$$,

$$
\langle HKH,\, HLH\rangle_F = \tr(HKH\,HLH) = \tr(KHLH),
$$

using $$H^\top = H$$, then $$H^2 = H$$, then the cyclic property.

*Used in:* post 1 (CKA).

## 3. Covariance and whitening

*Why we need it: whitening is how JEPAs stop their embeddings from collapsing to a single point.*

For a random vector $$h \in \R^k$$, the **covariance** is

$$
C = \E\big[(h - \E h)(h - \E h)^\top\big] \in \R^{k\times k}.
$$

The diagonal of $$C$$ holds the **variance** of each coordinate (how much it spreads out). The off-diagonal entries hold the **covariances** (how much two coordinates move together). $$C$$ is symmetric and **positive semidefinite**: for any direction $$a$$, $$a^\top C a = \mathrm{Var}(a^\top h) \ge 0$$, because a variance can never be negative.

<div class="box def" markdown="1">
<p class="box-title">Definition: whitened</p>
An embedding $$h$$ is **whitened** if $$\E h = 0$$ and $$\E\,hh^\top = I_k$$. In plain words: every coordinate has mean 0 and variance 1, and no two coordinates are correlated. The cloud of points is a round ball, not a stretched ellipse.

</div>

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
A whitened map uses the whole page: it is spread out equally in every direction, not squashed into a thin strip, and its two axes say different things. A mapmaker who draws every landmark on one spot (collapse), or along one street (dimensional collapse), cannot produce such a map. No direction is wasted, and no direction dominates.

</div>

To whiten an embedding, center it and multiply by $$C^{-1/2}$$: $$\tilde h = C^{-1/2}(h - \E h)$$. Then $$\mathrm{Cov}(\tilde h) = C^{-1/2}\,C\,C^{-1/2} = I_k$$. Section 5 shows how to compute $$C^{-1/2}$$.

<div class="box example" markdown="1">
<p class="box-title">Example: whitening a 2D cloud by hand</p>
Let $$C = \begin{pmatrix}5&4\\4&5\end{pmatrix}$$. Its eigenvalues are 9 and 1, with eigenvectors $$\tfrac{1}{\sqrt2}(1,1)$$ and $$\tfrac{1}{\sqrt2}(1,-1)$$. So the cloud is an ellipse whose long axis lies along the diagonal and is 3 times longer than its short axis ($$\sqrt 9 = 3$$). Shrinking each axis by its own standard deviation gives

$$
W = C^{-1/2} = \frac13\begin{pmatrix}2&-1\\-1&2\end{pmatrix}, \qquad WCW = I_2 .
$$

The point $$(3,3)$$ on the long axis maps to $$W(3,3)^\top = (1,1)$$: it is pulled in by a factor of 3. The point $$(1,-1)$$ on the short axis stays where it is.

</div>

<figure>
<svg viewBox="0 0 660 215" role="img" aria-label="Three panels. Left: an ellipse tilted 45 degrees, long axis three times the short axis, with one point on each axis. Middle: after whitening, a circle with both points on it. Right: the same circle after a rotation; the points have moved but the circle is unchanged." style="width:100%;height:auto;color:var(--text);font:13px system-ui,sans-serif">
  <defs><marker id="t0-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1" opacity="0.3">
    <path d="M30 105 H180 M105 30 V180"/><path d="M265 105 H385 M325 45 V165"/><path d="M485 105 H605 M545 45 V165"/>
  </g>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <ellipse cx="105" cy="105" rx="90" ry="30" transform="rotate(-45 105 105)" style="fill:var(--primary-tonal)"/>
    <circle cx="325" cy="105" r="30" style="fill:var(--primary-tonal)"/>
    <circle cx="545" cy="105" r="30" style="fill:var(--primary-tonal)"/>
    <path d="M200 105 H252" marker-end="url(#t0-arrow)"/><path d="M405 105 H470" marker-end="url(#t0-arrow)"/>
  </g>
  <g stroke="none">
    <circle cx="168.6" cy="41.4" r="5" style="fill:var(--primary)"/><circle cx="126.2" cy="126.2" r="5" style="fill:var(--pink-num)"/>
    <circle cx="346.2" cy="83.8" r="5" style="fill:var(--primary)"/><circle cx="346.2" cy="126.2" r="5" style="fill:var(--pink-num)"/>
    <circle cx="552.8" cy="76" r="5" style="fill:var(--primary)"/><circle cx="574" cy="112.8" r="5" style="fill:var(--pink-num)"/>
  </g>
  <g fill="currentColor" text-anchor="middle">
    <text x="226" y="95">W</text><text x="437" y="95">any Q</text>
    <text x="105" y="205">covariance C</text><text x="325" y="205">W h: whitened</text><text x="545" y="205">Q W h: still whitened</text>
  </g>
</svg>
<figcaption>Whitening turns the ellipse into a circle. Rotating the circle gives another whitened embedding, so whitening alone never picks one set of axes. The coloured dots track two points.</figcaption>
</figure>

Whitening is the **anti-collapse** constraint used throughout the series. **Collapse** is the failure where an encoder maps every input to the same vector. Then $$C = 0$$, and the embedding cannot be whitened. In **dimensional collapse**, the embeddings vary along only a few directions, so $$\mathrm{rank}(C) < k$$. That cannot be whitened either. Requiring whitened embeddings therefore rules out both failures.

*Used in:* posts 5, 6, 8 and 9.

## 4. Rotations, and "unique up to rotation"

*Why we need it: the main theorem of the series says that different models learn the same thing "up to a rotation".*

The **orthogonal group** is the set of all rotation-like matrices:

$$
O(k) = \{ Q \in \R^{k\times k} : Q^\top Q = I_k \}.
$$

It contains true rotations ($$\det Q = 1$$) and mirror reflections ($$\det Q = -1$$). The papers call both "rotations", and so will we. An orthogonal matrix keeps dot products unchanged, $$\langle Qa, Qb\rangle = a^\top Q^\top Q b = \langle a, b\rangle$$, so it keeps all lengths, distances and angles. It moves the whole cloud of points rigidly, without stretching it. Two consequences come up constantly:

1. **Rotating every embedding leaves the Gram matrix unchanged:** $$(FQ^\top)(FQ^\top)^\top = F Q^\top Q F^\top = FF^\top$$. So any method that only looks at the Gram matrix cannot tell $$f$$ from $$Qf$$.
2. **A rotated whitened embedding is still whitened:** $$\E\,(Qh)(Qh)^\top = Q\,I_k\,Q^\top = I_k$$ (right panel of the figure).

So if a training objective only rewards whitened embeddings with a certain Gram matrix, then every rotated copy $$Qh^\star$$ of a solution $$h^\star$$ is also a solution. The set of all rotated copies, $$\{Qh^\star : Q \in O(k)\}$$, is called the **orbit** of $$h^\star$$.

<div class="box def" markdown="1">
<p class="box-title">Definition: unique up to rotation</p>
The solutions of a problem are **unique up to rotation** if they form exactly one orbit: every solution is $$Qh^\star$$ for some $$Q \in O(k)$$, and every such $$Qh^\star$$ is a solution. In plain words: all solutions are the same arrangement of points, only turned differently. For $$k = 1$$, $$O(1) = \{+1, -1\}$$, so this means "unique up to sign", as with an eigenvector.

</div>

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
Two maps of the same city, one drawn with north at the top and one with east at the top, are the same map. Every distance and every neighbourhood is identical; only the page is turned. "Unique up to rotation" means all solutions are the same map turned differently. "Up to $$GL(k)$$" would also allow a *stretched* map, where distances change.

</div>

The **general linear group** $$GL(k)$$ is the set of all invertible $$k\times k$$ matrices. It also contains matrices that stretch and shear, which change dot products. So "unique up to $$GL(k)$$" is a much weaker statement than "unique up to $$O(k)$$": two solutions may then differ by a stretch, not only by a turn. Post 9 shows that next-token prediction pins down its embedding only up to $$GL(k)$$.

*Used in:* every post from 1 to 13. The Platonic Representation Theorem is a statement about one orbit.

## 5. Eigenvectors, the Rayleigh quotient and Ky Fan

*Why we need it: a whitened JEPA turns out to solve an eigenvector problem, and Ky Fan's principle tells us its solution.*

A symmetric matrix $$A \in \R^{N\times N}$$ ($$A^\top = A$$) can be written as

$$
A = U\Lambda U^\top = \sum_{i=1}^N \lambda_i u_i u_i^\top ,
$$

where $$\lambda_1 \ge \dots \ge \lambda_N$$ are its **eigenvalues** (real numbers), and the **eigenvectors** $$u_i$$ are orthonormal: unit length and at right angles to each other (the columns of $$U \in O(N)$$). Each eigenvector is a direction that $$A$$ only stretches, by the factor $$\lambda_i$$. Functions of a matrix act on its eigenvalues: $$A^{-1/2} = U\Lambda^{-1/2}U^\top$$, which is how $$W$$ was computed in section 3.

**Rayleigh quotient.** How large can $$u^\top A u$$ be for a unit vector $$u$$? Write $$u$$ in the eigenvector basis, $$u = \sum_i c_i u_i$$ with $$\sum_i c_i^2 = 1$$. Then

$$
u^\top A u = \sum_{i=1}^N \lambda_i c_i^2 \;\le\; \lambda_1 .
$$

This is a weighted average of the eigenvalues, with weights $$c_i^2$$ that sum to 1, so it can never exceed the largest eigenvalue $$\lambda_1$$. It reaches $$\lambda_1$$ exactly when all the weight sits on that eigenvalue, that is, when $$u$$ is a top eigenvector. In the example of section 3, $$u = (1,0)$$ gives $$u^\top C u = 5 \le 9$$.

The same argument works for $$k$$ directions at once:

<div class="box result" markdown="1">
<p class="box-title">Ky Fan maximum principle</p>
For any $$V \in \R^{N\times k}$$ with orthonormal columns,

$$
\tr(V^\top A V) \;\le\; \lambda_1 + \dots + \lambda_k ,
$$

with equality exactly when the columns of $$V$$ span a top-$$k$$ eigenspace of $$A$$. If $$\lambda_k > \lambda_{k+1}$$, that space is unique, and the maximizers are exactly $$V = U_k Q$$ with $$Q \in O(k)$$, where $$U_k$$ holds the top $$k$$ eigenvectors.

In plain words: to capture as much of $$A$$ as possible with $$k$$ directions, pick its top $$k$$ eigenvectors. Any rotation of them works equally well.

</div>

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
A mapmaker allowed only $$k$$ directions on the page should spend them on the directions that matter most, ranked by eigenvalue, as PCA keeps the directions of largest variance. If directions $$k$$ and $$k+1$$ matter equally, there is no reason to draw one rather than the other, and different mapmakers may draw different maps.

</div>

*Why it holds.* Write $$\tr(V^\top A V) = \sum_i \lambda_i w_i$$ with weights $$w_i = \lVert V^\top u_i\rVert^2$$. Each weight lies between 0 and 1 (it is the squared length of a unit vector projected onto a subspace), and the weights add up to $$\sum_i w_i = \tr(V^\top V) = k$$. The best way to spend a total weight of $$k$$, with at most 1 per eigenvalue, is to put weight 1 on the $$k$$ largest eigenvalues and 0 on the rest. The condition $$\lambda_k > \lambda_{k+1}$$ rules out a tie at position $$k$$.

The difference $$\delta = \lambda_k - \lambda_{k+1}$$ is the **spectral gap** at $$k$$. Without a gap ($$\delta = 0$$), there is a tie, many different $$k$$-dimensional subspaces maximize the trace equally well, and uniqueness up to rotation fails.

*Used in:* posts 6 and 8. A whitened JEPA turns out to maximize exactly such a trace.

## 6. The SVD and orthogonal Procrustes

*Why we need it: to compare two models that agree "up to rotation", we have to find that rotation.*

Every matrix $$M$$ has a **singular value decomposition** (SVD) $$M = U\Sigma V^\top$$, where $$U$$ and $$V$$ are orthogonal and $$\Sigma$$ is diagonal with entries $$\sigma_i \ge 0$$, the **singular values**. The **nuclear norm** is their sum, $$\lVert M\rVert_* = \sum_i \sigma_i$$.

**The Procrustes problem.** Two models embed the same $$n$$ items: their embeddings are the columns of $$X, Y \in \R^{k\times n}$$. Which rotation best maps one set onto the other?

$$
\min_{R \in O(k)} \lVert Y - RX\rVert_F^2 .
$$

Expanding the square, and using $$\lVert RX\rVert_F = \lVert X\rVert_F$$ (rotations keep lengths),

$$
\lVert Y - RX\rVert_F^2 = \lVert Y\rVert_F^2 + \lVert X\rVert_F^2 - 2\tr(R^\top M), \qquad M = YX^\top .
$$

The first two terms don't depend on $$R$$, so we need to make $$\tr(R^\top M)$$ as large as possible. Take the SVD $$M = U\Sigma V^\top$$ and set $$Z = V^\top R^\top U$$, which is again orthogonal. Then

$$
\tr(R^\top U\Sigma V^\top) = \tr(V^\top R^\top U\,\Sigma) = \tr(Z\Sigma) = \sum_i Z_{ii}\,\sigma_i \;\le\; \sum_i \sigma_i ,
$$

because no entry of an orthogonal matrix is larger than 1 in absolute value. Equality holds when $$Z = I$$, which gives:

<div class="box result" markdown="1">
<p class="box-title">Orthogonal Procrustes</p>
The best rotation is $$R = UV^\top$$, where $$YX^\top = U\Sigma V^\top$$. The largest achievable $$\tr(R^\top YX^\top)$$ is $$\lVert YX^\top\rVert_*$$. If $$X$$ has rank $$k$$, the solution is unique.

</div>

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
Lay one map on top of the other and turn it until the landmarks line up. Procrustes finds that turn. It needs landmarks known on both maps (pairs), and at least $$k$$ of them in general position, to pin the turn down.

</div>

The script checks this: for three points rotated by 60°, $$UV^\top$$ recovers exactly that rotation.

*Used in:* post 8 ($$k$$ paired examples fix the rotation), post 9 (the nuclear norm in the nuisance bound), and post 10 (retrieval through a fitted rotation).

## 7. Inner products weighted by a distribution

*Why we need it: in the theorem, embeddings are functions on world states, and common states should count more than rare ones.*

Let the world be a finite set of states $$Z = \{z_1, \dots, z_N\}$$ with probabilities $$p(z) > 0$$. A function $$h : Z \to \R$$ is just a list of $$N$$ numbers, one per state. The natural inner product between two such functions weights each state by how often it occurs:

$$
\langle h, h'\rangle_p = \sum_{z} p(z)\,h(z)\,h'(z) = \E_p[h\,h'], \qquad \lVert h\rVert_p^2 = \E_p[h^2].
$$

The space of these functions, with this inner product, is written $$L^2(p)$$. In matrix form, with $$D = \diag(p)$$ the diagonal matrix of probabilities,

$$
\langle h, h'\rangle_p = h^\top D\, h' = (D^{1/2}h)^\top (D^{1/2}h').
$$

So multiplying by $$D^{1/2}$$ turns the weighted inner product into the ordinary dot product in $$\R^N$$. That is why $$D^{1/2}$$ and $$D^{-1/2}$$ appear all over the theorem in post 8.

An embedding $$h : Z \to \R^k$$ has $$k$$ coordinate functions $$h_1, \dots, h_k$$. In this language:

- **centered** means $$\langle h_j, \mathbf 1\rangle_p = 0$$ for every $$j$$ (each coordinate has mean 0);
- **whitened** means $$\langle h_i, h_j\rangle_p = 1$$ if $$i = j$$ and $$0$$ otherwise.

So a whitened embedding is the same thing as $$k$$ orthonormal functions that are all orthogonal to the constant function.

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
A busy district matters more on a city map than an empty field: states that occur often count more than rare ones. Being "orthogonal to the constant" just means having mean 0, and "orthonormal" means unit variance and no correlation, which is whitening again.

</div>

*Used in:* posts 6, 8 and 9.

## 8. Graphs, Markov matrices and the spectral gap

*Why we need it: a JEPA's training pairs form a graph on the world's states, and what the JEPA learns is read off this graph.*

A **positive-pair distribution** $$\pi(z, z')$$ says how often states $$z$$ and $$z'$$ are shown to the model as a matching pair. It is symmetric, and its marginals are $$p$$: $$\sum_{z'} \pi(z, z') = p(z)$$. Think of it as a weighted graph on the states: the more often two states are paired, the heavier the edge between them. Write $$\Pi$$ for the $$N\times N$$ matrix of $$\pi$$. Two matrices are built from it:

- The **Markov matrix** $$T = D^{-1}\Pi$$. Row $$z$$ lists where a random step from $$z$$ leads, $$\pi(z' \mid z)$$, so every row sums to 1. Applied to a function, $$(Th)(z) = \E[h(z') \mid z]$$: it replaces the value at $$z$$ by the average value at $$z$$'s partners.
- The **normalized kernel** $$K_\pi = D^{-1/2}\Pi D^{-1/2}$$. It is symmetric, and it has the same eigenvalues as $$T$$, because $$T = D^{-1/2}K_\pi D^{1/2}$$.

Averaging a constant gives the same constant ($$T\mathbf 1 = \mathbf 1$$), so the top eigenvalue is $$\mu_0 = 1$$, with the constant function as eigenfunction. The other eigenvalues $$1 \ge \mu_1 \ge \mu_2 \ge \dots$$ describe how the graph splits into groups: an eigenvalue close to 1 belongs to a function that barely changes across edges, which separates groups joined by few edges. The eigenfunctions of $$T$$ are $$\phi_i = D^{-1/2}v_i$$, where the $$v_i$$ are the orthonormal eigenvectors of $$K_\pi$$. By section 7, the $$\phi_i$$ are orthonormal in $$L^2(p)$$.

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
Picture the city's districts joined by streets, with heavy traffic inside each neighbourhood and one narrow bridge between two of them. A walker moves freely inside a neighbourhood but rarely crosses the bridge. The eigenfunctions with eigenvalues close to 1 are the patterns the walker hardly changes: roughly constant inside each neighbourhood, different across the bridge. A large spectral gap means the neighbourhoods stand out clearly, and every good mapmaker will draw them apart.

</div>

<div class="box example" markdown="1">
<p class="box-title">Example: a four-state world</p>
Take $$\Pi = \frac{1}{13}\begin{pmatrix}2&1&0&0\\1&2&0.5&0\\0&0.5&2&1\\0&0&1&2\end{pmatrix}$$: two tightly linked pairs $$\{z_1,z_2\}$$ and $$\{z_3,z_4\}$$, joined by one weak edge. The row sums give $$p = \tfrac{1}{13}(3,\,3.5,\,3.5,\,3)$$. The eigenvalues of $$K_\pi$$ are

$$
\mu_0 = 1,\quad \mu_1 = 0.878,\quad \mu_2 = 0.381,\quad \mu_3 = 0.217 ,
$$

and the first non-constant eigenfunction is $$\phi_1 \approx (-1.21,\,-0.77,\,0.77,\,1.21)$$ (up to sign). It has mean 0 and variance 1 under $$p$$: $$\sum_z p(z)\phi_1(z)^2 = 1$$. Its sign splits the world exactly at the weak edge. The gap after $$k = 1$$ is $$\mu_1 - \mu_2 = 0.497$$, which is large, so this one-dimensional embedding is unique up to sign.

</div>

<figure>
<svg viewBox="0 0 640 140" role="img" aria-label="Four states in a row. States 1 and 2 are joined by a thick edge, states 3 and 4 by a thick edge, and states 2 and 3 by a thin edge. Below each state is its value of the first eigenfunction: minus 1.21, minus 0.77, plus 0.77, plus 1.21." style="width:100%;height:auto;color:var(--text);font:13px system-ui,sans-serif">
  <g stroke="currentColor" fill="none">
    <path d="M100 55 H250" stroke-width="5"/><path d="M250 55 H390" stroke-width="1.5" stroke-dasharray="4 4"/><path d="M390 55 H540" stroke-width="5"/>
  </g>
  <g stroke="currentColor" stroke-width="1.5">
    <circle cx="100" cy="55" r="22" style="fill:var(--surface-2)"/><circle cx="250" cy="55" r="22" style="fill:var(--surface-2)"/>
    <circle cx="390" cy="55" r="22" style="fill:var(--surface-2)"/><circle cx="540" cy="55" r="22" style="fill:var(--surface-2)"/>
  </g>
  <g fill="currentColor" text-anchor="middle">
    <text x="100" y="60">z₁</text><text x="250" y="60">z₂</text><text x="390" y="60">z₃</text><text x="540" y="60">z₄</text>
    <text x="175" y="45" font-size="12">1</text><text x="320" y="45" font-size="12">0.5</text><text x="465" y="45" font-size="12">1</text>
  </g>
  <g text-anchor="middle" font-weight="500">
    <text x="100" y="110" style="fill:var(--pink-num)">−1.21</text><text x="250" y="110" style="fill:var(--pink-num)">−0.77</text>
    <text x="390" y="110" style="fill:var(--primary)">+0.77</text><text x="540" y="110" style="fill:var(--primary)">+1.21</text>
  </g>
  <text x="20" y="110" fill="currentColor" font-size="12">φ₁</text>
</svg>
<figcaption>The graph of the example (edge labels are off-diagonal weights; every state also pairs with itself with weight 2). The first eigenfunction is positive on one side of the weak edge and negative on the other.</figcaption>
</figure>

*Used in:* post 6 (a JEPA learns these eigenfunctions), and posts 8 and 9 (the gap decides whether the solution is unique, and how stable it is).

## 9. Characteristic functions

*Why we need it: LeJEPA checks whether embeddings look Gaussian, and it does so with characteristic functions.*

The **characteristic function** of a real random variable $$X$$ is

$$
\varphi_X(t) = \E\big[e^{itX}\big] = \E[\cos tX] + i\,\E[\sin tX], \qquad t \in \R .
$$

It is a kind of fingerprint of the distribution. It exists for every distribution, satisfies $$\lvert\varphi_X(t)\rvert \le 1$$ and $$\varphi_X(0) = 1$$, and it **determines the distribution**: two variables with the same $$\varphi$$ have the same distribution. For a standard Gaussian, $$\varphi(t) = e^{-t^2/2}$$.

<div class="box intuition" markdown="1">
<p class="box-title">Intuition</p>
The map analogy does not fit here, so a different one: the characteristic function probes a distribution with waves of every frequency $$t$$ and records how it responds, a bit like identifying a bell by the tones it rings. Two distributions that respond identically at every frequency are the same distribution.

</div>

From a sample $$x_1, \dots, x_n$$ we get the **empirical characteristic function** $$\hat\varphi(t) = \frac1n\sum_j e^{itx_j}$$. It is a plain average, so it is easy to differentiate and cheap to compute across many GPUs.

<div class="box example" markdown="1">
<p class="box-title">Example</p>
For the sample $$\{-1, +1\}$$, $$\hat\varphi(t) = \tfrac12(e^{-it} + e^{it}) = \cos t$$. At $$t = 1$$ this is $$0.540$$, while a Gaussian would give $$e^{-1/2} = 0.607$$. The gap between the two curves measures how far the sample is from Gaussian.

</div>

*Used in:* post 7. LeJEPA's SIGReg compares $$\hat\varphi$$ of projected embeddings with $$e^{-t^2/2}$$.

## Summary

| Tool | Main fact | Where it returns |
|---|---|---|
| Gram matrix | $$G = FF^\top$$ is unchanged by rotations | post 1 |
| Centering | $$\langle HKH, HLH\rangle_F = \tr(KHLH)$$ | post 1 |
| Whitening | $$\E h = 0$$, $$\E hh^\top = I_k$$; rules out collapse | posts 5, 6, 8 |
| $$O(k)$$ | rotations keep Gram matrices and whitening | every post |
| Ky Fan | top-$$k$$ eigenvectors maximize $$\tr(V^\top AV)$$; unique up to $$O(k)$$ if there is a gap | posts 6, 8 |
| Procrustes | best rotation $$R = UV^\top$$ | posts 8, 9, 10 |
| $$L^2(p)$$ | $$\langle h,h'\rangle_p = h^\top D h'$$ | posts 6, 8, 9 |
| Markov matrix | $$T = D^{-1}\Pi$$, $$K_\pi = D^{-1/2}\Pi D^{-1/2}$$, $$\mu_0 = 1$$ | posts 6, 8, 9 |
| Characteristic function | $$\varphi(t) = \E e^{itX}$$ determines the distribution | post 7 |

Next: [what the Platonic Representation Hypothesis claims, and how alignment is measured](/blog/2026/prh-jepa-1-what-prh-claims/).
