---
title: "PRH and JEPA, part 0: the linear algebra toolkit"
description: "Study notes on the Platonic Representation Hypothesis and JEPA start here: the nine pieces of linear algebra and probability that every later proof uses, each with a worked example."
tags: [JEPA, Representation learning, Math notes]
math: true
---

{% include series-prh-jepa.html current=0 %}

This series works through the math of the **Platonic Representation Hypothesis** (PRH) and of **Joint-Embedding Predictive Architectures** (JEPAs). It goes all the way to the 2026 theorem by Balestriero and LeCun that connects the two. The proofs in that theorem use the same nine tools again and again. This post collects them in one place, so later posts can derive their results without stopping to explain the tools. Each section gives a definition, a worked example and the posts that use it.

<!--more-->

## Notation for the whole series

The papers disagree on notation, so we fix one convention here and keep it.

| Symbol | Meaning |
|---|---|
| $$z \in Z$$, $$p(z)$$ | a state of the world, and its probability (a finite set of states) |
| $$x = g_m(z)$$ | the observation of $$z$$ in modality $$m$$ (pixels, tokens, ...) |
| $$f : X \to \R^k$$ | an encoder; $$k$$ is always the embedding dimension |
| $$\kappa$$ | the number of neighbours in a nearest-neighbour metric |
| $$N$$ | the number of samples or states |
| $$\langle a, b \rangle$$ | inner product $$a^\top b$$ |
| $$\E_p$$ | expectation under the distribution $$p$$ |
| $$I_k$$, $$\mathbf 1$$ | the $$k \times k$$ identity matrix, the all-ones vector |

Both PRH papers use $$k$$ for the number of neighbours; here it is $$\kappa$$, so $$k$$ can mean the embedding dimension only.

## 1. Inner products, Gram matrices and traces

For vectors $$a, b \in \R^d$$, the **inner product** is $$\langle a, b\rangle = a^\top b = \sum_{i=1}^d a_i b_i$$. The **norm** is $$\lVert a\rVert = \sqrt{\langle a, a\rangle}$$, and the cosine of the angle between them is $$\langle a,b\rangle / (\lVert a\rVert\,\lVert b\rVert)$$.

Encode $$N$$ inputs with an encoder $$f$$ and stack the embeddings as rows of a matrix $$F \in \R^{N\times k}$$. The **Gram matrix**

$$
G = F F^\top \in \R^{N \times N}, \qquad G_{ij} = \langle f(x_i), f(x_j) \rangle
$$

lists every pairwise inner product. In post 1 this matrix is called the **kernel** of the representation.

Two facts about the **trace** $$\tr(A) = \sum_i A_{ii}$$ do most of the algebra in this series:

- **Cyclic property:** $$\tr(AB) = \tr(BA)$$ whenever both products are defined. Consequently $$\tr(ABC) = \tr(CAB) = \tr(BCA)$$.
- **Frobenius inner product:** $$\langle A, B\rangle_F = \tr(A^\top B) = \sum_{i,j} A_{ij}B_{ij}$$. It treats a matrix as one long vector. The norm is $$\lVert A\rVert_F^2 = \tr(A^\top A)$$.

*Used in:* post 1 (kernels, CKA), and every proof from post 6 onwards.

## 2. Centering

The mean embedding is $$\mu = \frac1N \sum_i f(x_i)$$. Subtracting it from every row can be written as one matrix product:

$$
F_c = H F, \qquad H = I_N - \tfrac{1}{N}\mathbf 1 \mathbf 1^\top .
$$

$$H$$ is the **centering matrix**. Three properties follow from its definition:

- $$H\mathbf 1 = 0$$: it removes constants.
- $$H^\top = H$$.
- $$H^2 = H$$: centering twice changes nothing.

The Gram matrix of the centered embeddings is $$F_cF_c^\top = HFF^\top H = HGH$$.

One identity we need in post 1: for two Gram matrices $$K$$ and $$L$$,

$$
\langle HKH,\, HLH\rangle_F = \tr(HKH\,HLH) = \tr(KHLH),
$$

using $$H^\top = H$$, then $$H^2 = H$$, then the cyclic property.

*Used in:* post 1 (CKA).

## 3. Covariance and whitening

For a random vector $$h \in \R^k$$, the **covariance** is

$$
C = \E\big[(h - \E h)(h - \E h)^\top\big] \in \R^{k\times k}.
$$

The diagonal holds the variance of each coordinate, and the off-diagonal entries hold the covariances between coordinates. $$C$$ is symmetric and positive semidefinite, because for any direction $$a$$, $$a^\top C a = \mathrm{Var}(a^\top h) \ge 0$$.

<div class="box def" markdown="1">
<p class="box-title">Definition: whitened</p>
An embedding $$h$$ is **whitened** if $$\E h = 0$$ and $$\E\,hh^\top = I_k$$. Every coordinate has mean 0 and variance 1, and no two coordinates are correlated.
</div>

To whiten, center and multiply by $$C^{-1/2}$$: $$\tilde h = C^{-1/2}(h - \E h)$$. Then $$\mathrm{Cov}(\tilde h) = C^{-1/2}\,C\,C^{-1/2} = I_k$$. Section 5 shows how to compute $$C^{-1/2}$$.

<div class="box example" markdown="1">
<p class="box-title">Example: whitening a 2D cloud by hand</p>
Let $$C = \begin{pmatrix}5&4\\4&5\end{pmatrix}$$. Its eigenvalues are 9 and 1, with eigenvectors $$\tfrac{1}{\sqrt2}(1,1)$$ and $$\tfrac{1}{\sqrt2}(1,-1)$$. So the cloud is an ellipse whose long axis lies along the diagonal and is 3 times longer than its short axis ($$\sqrt 9 = 3$$). Dividing each eigen-direction by its standard deviation gives

$$
W = C^{-1/2} = \frac13\begin{pmatrix}2&-1\\-1&2\end{pmatrix}, \qquad WCW = I_2 .
$$

The point $$(3,3)$$ on the long axis maps to $$W(3,3)^\top = (1,1)$$, so it is pulled in by a factor of 3. The point $$(1,-1)$$ on the short axis maps to itself.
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

Whitening is the **anti-collapse** constraint used throughout the series. A collapsed encoder maps everything to one point, so $$C = 0$$ and it cannot be whitened. A dimensionally collapsed one has $$\mathrm{rank}(C) < k$$, so it cannot be whitened either.

*Used in:* posts 5, 6, 8 and 9.

## 4. Rotations, and "unique up to rotation"

The **orthogonal group** is

$$
O(k) = \{ Q \in \R^{k\times k} : Q^\top Q = I_k \}.
$$

It contains rotations ($$\det Q = 1$$) and reflections ($$\det Q = -1$$). The papers call both "rotations", and so will we. An orthogonal matrix preserves inner products, $$\langle Qa, Qb\rangle = a^\top Q^\top Q b = \langle a, b\rangle$$, and therefore preserves lengths, distances and angles. Two consequences come up constantly:

1. **Rotating every embedding leaves the Gram matrix unchanged:** $$(FQ^\top)(FQ^\top)^\top = F Q^\top Q F^\top = FF^\top$$. Any method that only looks at the Gram matrix cannot tell $$f$$ from $$Qf$$.
2. **A rotated whitened embedding is still whitened:** $$\E\,(Qh)(Qh)^\top = Q\,I_k\,Q^\top = I_k$$ (right panel of the figure).

So when a training objective only rewards whitened embeddings with a certain Gram structure, every rotation $$Qh^\star$$ of a solution $$h^\star$$ is also a solution. The set $$\{Qh^\star : Q \in O(k)\}$$ is the **orbit** of $$h^\star$$.

<div class="box def" markdown="1">
<p class="box-title">Definition: unique up to rotation</p>
The solutions of a problem are **unique up to rotation** if they form exactly one orbit: every solution is $$Qh^\star$$ for some $$Q \in O(k)$$, and every such $$Qh^\star$$ is a solution. For $$k = 1$$, $$O(1) = \{+1, -1\}$$, so this means "unique up to sign", as with an eigenvector.
</div>

The **general linear group** $$GL(k)$$ is the set of all invertible $$k\times k$$ matrices. It is much larger than $$O(k)$$, and its elements stretch and shear, so they do not preserve inner products. "Unique up to $$GL(k)$$" is therefore a much weaker statement than "unique up to $$O(k)$$". Post 9 shows that next-token prediction only identifies its embedding up to $$GL(k)$$.

*Used in:* every post from 1 to 13. The Platonic Representation Theorem is a statement about one orbit.

## 5. Eigenvectors, the Rayleigh quotient and Ky Fan

A symmetric matrix $$A \in \R^{N\times N}$$ ($$A^\top = A$$) can be written as

$$
A = U\Lambda U^\top = \sum_{i=1}^N \lambda_i u_i u_i^\top ,
$$

where $$\lambda_1 \ge \dots \ge \lambda_N$$ are real eigenvalues and the eigenvectors $$u_i$$ are orthonormal (the columns of $$U \in O(N)$$). Matrix functions act on the eigenvalues: $$A^{-1/2} = U\Lambda^{-1/2}U^\top$$, which is how $$W$$ was computed in section 3.

**Rayleigh quotient.** For a unit vector $$u$$, expand it in the eigenbasis, $$u = \sum_i c_i u_i$$ with $$\sum_i c_i^2 = 1$$. Then

$$
u^\top A u = \sum_{i=1}^N \lambda_i c_i^2 \;\le\; \lambda_1 .
$$

This is a weighted average of the eigenvalues, with weights $$c_i^2$$ that sum to 1, so it is at most $$\lambda_1$$. It reaches $$\lambda_1$$ exactly when all the weight sits on eigenvalue $$\lambda_1$$. In the example of section 3, $$u = (1,0)$$ gives $$u^\top C u = 5 \le 9$$.

The same argument works for $$k$$ directions at once.

<div class="box result" markdown="1">
<p class="box-title">Ky Fan maximum principle</p>
For any $$V \in \R^{N\times k}$$ with orthonormal columns,

$$
\tr(V^\top A V) \;\le\; \lambda_1 + \dots + \lambda_k ,
$$

with equality exactly when the columns of $$V$$ span a top-$$k$$ eigenspace of $$A$$. If $$\lambda_k > \lambda_{k+1}$$, that space is unique, and the maximizers are exactly $$V = U_k Q$$ with $$Q \in O(k)$$, where $$U_k$$ holds the top $$k$$ eigenvectors.
</div>

*Why it holds.* Write $$\tr(V^\top A V) = \sum_i \lambda_i w_i$$ with $$w_i = \lVert V^\top u_i\rVert^2$$. Each $$w_i$$ lies in $$[0,1]$$ (it is the squared length of a projection of a unit vector), and $$\sum_i w_i = \tr(V^\top V) = k$$. Maximizing a sum of the $$\lambda_i$$ with such weights means giving weight 1 to the $$k$$ largest eigenvalues and weight 0 to the rest. The gap condition rules out ties at position $$k$$.

The difference $$\delta = \lambda_k - \lambda_{k+1}$$ is the **spectral gap** at $$k$$. Without a gap ($$\delta = 0$$), many different $$k$$-dimensional subspaces maximize the trace, and uniqueness up to rotation fails.

*Used in:* posts 6 and 8. A whitened JEPA turns out to maximize exactly such a trace.

## 6. The SVD and orthogonal Procrustes

Every matrix $$M$$ has a **singular value decomposition** $$M = U\Sigma V^\top$$, where $$U$$ and $$V$$ are orthogonal and $$\Sigma$$ is diagonal with entries $$\sigma_i \ge 0$$. The **nuclear norm** is $$\lVert M\rVert_* = \sum_i \sigma_i$$.

**Procrustes problem.** Two sets of embeddings describe the same $$n$$ items: the columns of $$X, Y \in \R^{k\times n}$$. Find the rotation that best maps one onto the other:

$$
\min_{R \in O(k)} \lVert Y - RX\rVert_F^2 .
$$

Expanding the square, and using $$\lVert RX\rVert_F = \lVert X\rVert_F$$,

$$
\lVert Y - RX\rVert_F^2 = \lVert Y\rVert_F^2 + \lVert X\rVert_F^2 - 2\tr(R^\top M), \qquad M = YX^\top .
$$

So we maximize $$\tr(R^\top M)$$. Take the SVD $$M = U\Sigma V^\top$$ and set $$Z = V^\top R^\top U$$, which is orthogonal. Then

$$
\tr(R^\top U\Sigma V^\top) = \tr(V^\top R^\top U\,\Sigma) = \tr(Z\Sigma) = \sum_i Z_{ii}\,\sigma_i \;\le\; \sum_i \sigma_i ,
$$

because every entry of an orthogonal matrix has absolute value at most 1. Equality holds at $$Z = I$$, which gives

<div class="box result" markdown="1">
<p class="box-title">Orthogonal Procrustes</p>
The best rotation is $$R = UV^\top$$, where $$YX^\top = U\Sigma V^\top$$. The largest achievable $$\tr(R^\top YX^\top)$$ is $$\lVert YX^\top\rVert_*$$. If $$X$$ has rank $$k$$, the solution is unique.
</div>

Check it in NumPy. With `X = [[1,0,2],[0,1,1]]` and `Y = Q @ X` for a 60° rotation `Q`, `U, s, Vt = np.linalg.svd(Y @ X.T)` gives `U @ Vt == Q`.

*Used in:* post 8 ($$k$$ paired examples fix the rotation), post 9 (the nuclear norm in the nuisance bound), and post 10 (retrieval through a fitted rotation).

## 7. Inner products weighted by a distribution

Let the world be a finite set $$Z = \{z_1, \dots, z_N\}$$ with probabilities $$p(z) > 0$$. A function $$h : Z \to \R$$ is just a list of $$N$$ numbers. The natural inner product between two such functions weights each state by how often it occurs:

$$
\langle h, h'\rangle_p = \sum_{z} p(z)\,h(z)\,h'(z) = \E_p[h\,h'], \qquad \lVert h\rVert_p^2 = \E_p[h^2].
$$

The space of these functions with this inner product is written $$L^2(p)$$. In matrix form, with $$D = \diag(p)$$,

$$
\langle h, h'\rangle_p = h^\top D\, h' = (D^{1/2}h)^\top (D^{1/2}h').
$$

The substitution $$h \mapsto D^{1/2}h$$ turns $$L^2(p)$$ into ordinary $$\R^N$$ with the ordinary dot product. That is why $$D^{1/2}$$ and $$D^{-1/2}$$ appear all over the theorem in post 8.

An embedding $$h : Z \to \R^k$$ has $$k$$ coordinate functions $$h_1, \dots, h_k$$. In this language:

- **centered** means $$\langle h_j, \mathbf 1\rangle_p = 0$$ for every $$j$$;
- **whitened** means $$\langle h_i, h_j\rangle_p = 1$$ if $$i = j$$ and $$0$$ otherwise.

So a whitened embedding is the same thing as $$k$$ orthonormal functions, all orthogonal to the constant function.

*Used in:* posts 6, 8 and 9.

## 8. Graphs, Markov matrices and the spectral gap

A **positive-pair distribution** $$\pi(z, z')$$ is a symmetric joint probability over pairs of states whose marginals are $$p$$: $$\sum_{z'} \pi(z, z') = p(z)$$. Think of it as a weighted graph on the states: the more often two states form a positive pair, the heavier the edge between them. Write $$\Pi$$ for the $$N\times N$$ matrix of $$\pi$$. Two matrices are built from it:

- The **Markov matrix** $$T = D^{-1}\Pi$$. Row $$z$$ is the conditional distribution $$\pi(z' \mid z)$$, so every row sums to 1. Applied to a function, $$(Th)(z) = \E[h(z') \mid z]$$: it averages $$h$$ over the partners of $$z$$.
- The **normalized kernel** $$K_\pi = D^{-1/2}\Pi D^{-1/2}$$. It is symmetric, and it has the same eigenvalues as $$T$$, because $$T = D^{-1/2}K_\pi D^{1/2}$$.

Since $$T\mathbf 1 = \mathbf 1$$, the top eigenvalue is $$\mu_0 = 1$$, with the constant function as eigenfunction. The remaining eigenvalues $$1 \ge \mu_1 \ge \mu_2 \ge \dots$$ describe how the graph splits into groups. The eigenfunctions of $$T$$ are $$\phi_i = D^{-1/2}v_i$$, where the $$v_i$$ are the orthonormal eigenvectors of $$K_\pi$$. By section 7, the $$\phi_i$$ are orthonormal in $$L^2(p)$$.

<div class="box example" markdown="1">
<p class="box-title">Example: a four-state world</p>
Take $$\Pi = \frac{1}{13}\begin{pmatrix}2&1&0&0\\1&2&0.5&0\\0&0.5&2&1\\0&0&1&2\end{pmatrix}$$: two tightly linked pairs $$\{z_1,z_2\}$$ and $$\{z_3,z_4\}$$, joined by one weak edge. The row sums give $$p = \tfrac{1}{13}(3,\,3.5,\,3.5,\,3)$$. The eigenvalues of $$K_\pi$$ are

$$
\mu_0 = 1,\quad \mu_1 = 0.878,\quad \mu_2 = 0.381,\quad \mu_3 = 0.217 ,
$$

and the first non-constant eigenfunction is $$\phi_1 \approx (-1.21,\,-0.77,\,0.77,\,1.21)$$ (up to sign). It is centered and has unit variance under $$p$$: $$\sum_z p(z)\phi_1(z)^2 = 1$$. Its sign splits the world at the weak edge. The gap after $$k = 1$$ is $$\mu_1 - \mu_2 = 0.497$$, which is large, so this one-dimensional embedding is unique up to sign.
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

*Used in:* post 6 (a JEPA learns these eigenfunctions), and posts 8 and 9 (the gap decides uniqueness and how stable the eigenfunctions are).

## 9. Characteristic functions

The **characteristic function** of a real random variable $$X$$ is

$$
\varphi_X(t) = \E\big[e^{itX}\big] = \E[\cos tX] + i\,\E[\sin tX], \qquad t \in \R .
$$

It exists for every distribution, satisfies $$\lvert\varphi_X(t)\rvert \le 1$$ and $$\varphi_X(0) = 1$$, and it **determines the distribution**: two variables with the same $$\varphi$$ have the same law. For a standard Gaussian, $$\varphi(t) = e^{-t^2/2}$$.

From a sample $$x_1, \dots, x_n$$ we get the **empirical characteristic function** $$\hat\varphi(t) = \frac1n\sum_j e^{itx_j}$$. It is a plain average, so it is differentiable and cheap to compute across GPUs.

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
| Characteristic function | $$\varphi(t) = \E e^{itX}$$ determines the law | post 7 |

Next: [what the Platonic Representation Hypothesis claims, and how alignment is measured](/blog/2026/prh-jepa-1-what-prh-claims/).
