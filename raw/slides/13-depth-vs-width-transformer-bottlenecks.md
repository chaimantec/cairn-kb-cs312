---
title: "Lecture 9 — Depth vs. Width & Transformer Bottlenecks (slide deck)"
lecture: 9
slides: 51
source_pdf: https://deep-learning-alchemy.github.io/assets/slides/lecture_09.pdf
numbering: "the deck prints no slide numbers; slide N = PDF page N (1-51)"
figure_audit: "Transcribed by Claude Sonnet 5.6. Claude Opus 5.6 compared all 51 slides with page renders on 2026-12-27, and the charts, tables and diagrams of slides 13, 15-18, 20, 27-30, 38, 40, 41, 43, 47 and 48 at higher zoom; one description was corrected (the shading on slide 43). Values not printed on a chart are read by eye and approximate."
images: "32 slides are rendered and shown under their headings (5, 6, 11-20, 26-30, 33-35, 37, 38, 40, 41 and 43-50). Not rendered: title and text-only slides (1-3, 7, 10, 23, 31, 51); slides 4 and 9, whose pasted abstracts are transcribed; slides 21, 22 and 36, whose equations are; the outline slides 8, 24 and 32, whose thumbnails are described under slide 8; slide 25, which repeats figures of slides 12 and 15; slide 39, which repeats the diagram of slide 35; and slide 42, which repeats slide 51 of Lecture 8."
---

# Lecture 9 — Depth vs. Width & Transformer Bottlenecks: slide-by-slide

Text and figures of the Stanford CS312 "Deep Learning Alchemy" (Fall 2026) Lecture 9 deck, "Architecture 2: Expressivity", by Tatsunori Hashimoto, transcribed from page images of the deck. Cite these as "slide N", which is PDF page N. Diagrams, photographs, screenshots and plots are described in prose since the KB is read as text. Printed typos are kept as printed. Values read by eye from charts are approximate.

Companion pages: [wiki page for this lecture](../../wiki/13-depth-vs-width-transformer-bottlenecks.md) · [transcript](../transcripts/13-depth-vs-width-transformer-bottlenecks.md)

## Contents

| Slides | Section |
| ------ | ------- |
| 1–3 | Title, reminders and the question of expressivity |
| 4–7 | Universal approximation and why it is not enough |
| 8–9 | Lecture outline; what a theory of expressivity should say |
| 10–14 | Part 1: depth separations (Telgarsky, folding, radial functions) |
| 15–18 | Depth vs width in practice: language models, vision, on-device models |
| 19–23 | Mixture of experts and routing; summary |
| 24–31 | Part 2: realized expressivity, linear regions, low frequency bias |
| 32–34 | Part 3: expressivity and bottlenecks in transformers |
| 35–38 | The softmax (output head) bottleneck |
| 39–41 | The low-rank bottleneck in attention |
| 42–48 | Sequential tasks: SSMs vs transformers, shortcuts and their brittleness |
| 49–51 | Complexity classes, chain of thought, recap |

---

## Slide 1 — Lecture 9

Title page:

Lecture 9
Architecture 2: Expressivity

CS312
Tatsu H

## Slide 2 — Reminders

**Reminders**

**A5 (Capacity)** due Tue 11/10, 1pm

**Quiz** Tue 11/10, in class

**Old quiz:** make sure to put your rationales/citations in *each subpart*

## Slide 3 — Today’s lecture: expressivity

**Today’s lecture: expressivity**

**Last two lectures: training a model by thinking about signal propagation**

**Today**: building more powerful and expressive neural networks.

What is expressivity?

- *Theoretical:* what functions can a neural network represent?
- *Practical*: what functions does a neural network prefer to represent?

## Slide 4 — A classic result on the expressivity of neural nets

**A classic result on the expressivity of neural nets**

**Classic result:** ‘neural nets are universal function approximators’

**Figure:** a scanned title page. "Continuous Valued Neural Networks with Two Hidden Layers are Sufficient", George Cybenko, Department of Computer Science, Tufts University, Medford, MA 02155, March 1988. "ABSTRACT":

> In this paper we demonstrate that continuous valued neural networks with two hidden layers and any fixed continuous sigmoidal nonlinearity can approximate any continuous function arbitrarily well on a compact set. This mathematical result confirms the common belief that two hidden layers in a feedforward net are sufficient for most applications.

## Slide 5 — Universal approximation: one hidden layer is enough

![Slide 5 — Universal approximation: one hidden layer is enough](../images/13-depth-vs-width-transformer-bottlenecks/slide-5.png)

**Universal approximation: one hidden layer is enough**

**We’ll give a slightly different proof for the general (non polynomial) activations**

For any $\sigma$ that is not polynomial, $f(x) \approx \sum_{i=1}^{N} a_i \thinspace \sigma(w_i^{\top} x + b_i)$ for every continuous $f$ on a compact set

$$\hat{g}(t) = g(t_0) + s_0 \thinspace \sigma(t - t_0) + \sum_{i=1}^{N-1} (s_i - s_{i-1}) \thinspace \sigma(t - t_i)$$

- **Simple case of a ReLU:** decompose the space into a grid, add up and down slopes to get the individual ReLUs.
- **Why not a polynomial**: polynomial units only sum to polynomials of the same degree

**Figure:** two small line charts with linear axes, x labelled "t" (ticks 0.0, 0.5, 1.0). Values are read by eye.

- Left, "Hinges at each knot": y from -1.2 to 1.2. Four series, each flat at 0 until its knot and a straight line after it.
  - Blue: starts rising at $t = 0$, about 0.95 at $t = 1$.
  - Orange: leaves 0 at $t = 0.25$ and falls to about -1.2 at $t = 1$.
  - Green: leaves 0 at $t = 0.5$ and falls to about -0.36 at $t = 1$.
  - Dark red: leaves 0 at $t = 0.75$ and rises to about 0.3 at $t = 1$.
- Right, "Sum of hinges": y from 0.0 to 1.0. Two curves and five black knot dots.
  - Grey thick curve: a smooth function that peaks near $t = 0.3$ and dips to about 0.3 near $t = 0.9$.
  - Dark red: the piecewise linear interpolant through the dots, at about (0, 0.66), (0.25, 0.89), (0.5, 0.72), (0.75, 0.37) and (1, 0.33).

Citation: Leshno et al. 1993; Pinkus 1999

## Slide 6 — Step 2: from one input to d inputs

![Slide 6 — Step 2: from one input to d inputs](../images/13-depth-vs-width-transformer-bottlenecks/slide-6.png)

**Step 2: from one input to d inputs**

**Write the multivariate input as a polynomial, each monomial power is approximated 1d**

$$P(x) = \sum_{j=1}^{J} c_j \thinspace (w_j^{\top} x)^{k_j} \quad \Longrightarrow \quad f(x) \approx \sum_{j=1}^{J} c_j \thinspace \hat{g}_ {k_j}(w_j^{\top} x)$$

- **Weierstrass approximation**: f is close to a polynomial P, and $P = \Sigma_j \thinspace c_j \thinspace (w_j^{\top} x)^{kj}$
- **Replace each power** by its 1-D hinge interpolant ĝ

Other activations: sigmoids (Cybenko; no size), any non-polynomial σ via derivatives in w (Leshno)

**Figure:** a network diagram, left to right. A box $x \in \mathbb{R}^d$ fans out to boxes $w_1^{\top} x$, $w_2^{\top} x$, dots, $w_J^{\top} x$. Each feeds its own box: "ĝ₁: N hinges", "ĝ₂: N hinges", dots, "ĝ_J: N hinges". Their outputs, with weights labelled $c_1$ to $c_J$, meet in a circle marked $\Sigma$, whose output is $f(x)$.

*Printed slip: "approximated 1d" apparently lacks a word ("approximated in 1d").*

Citation: Cybenko 1989; Hornik 1991; Leshno et al. 1993

## Slide 7 — Is the lecture over? no

**Is the lecture over? no**

**Representability with (near) infinite units is not particularly interesting.**

grid construction: $(L/\varepsilon)^d$ units,
lower bound on 1−Lipschitz functions: $\gtrsim \varepsilon^{-d/2}$ weights

**The size might be very big!** the grid needs $(L/\varepsilon)^d$ units this is exponentially bad in dimension, and for accurate approx, will blow up very badly

**The representability may not actually appear in practice** it may be very brittle (near measure zero), or it may be a very difficult to find minimum.

The rest of this lecture: a refined understanding of expressiveness.

*Printed slip: "it may be a very difficult to find minimum" has a stray "a".*

Citation: Yarotsky 2017

## Slide 8 — Lecture today

**Lecture today**

**Part 1**
**Depth vs width expressivity**

**Part 2**
**Realized expressivity**

**Part 3**
**Expressivity in practice**

**Figure:** three thumbnails, one under each part. All three figures return later in the deck.

- Under Part 1: a pasted line drawing captioned "Figure 1: $f$ crosses more than $g$." A thick blue zigzag $f$ crosses a horizontal line more often than a thick red triangle $g$, with hatched areas where the two lie on opposite sides.
- Under Part 2: a chart titled "1-D ReLU nets at random init: regions ∝ #neurons, not 2^depth (cf. Hanin & Rolnick 2019, Thm 1)". x "total hidden neurons", $2^4$ to $2^8$; y "linear regions on [−1, 1]", $2^3$ to $2^8$; both logarithmic (base 2). Four series: depth 1 (grey circles), depth 2 (blue squares), depth 4 (green triangles), depth 8 (red diamonds), and a black dashed reference line "1 region per neuron". Depths 1 and 2 run just below the reference line, depth 4 slightly lower, and depth 8 lowest, from about $2^{2.3}$ at $2^4$ neurons to about $2^{7.2}$ at $2^8$.
- Under Part 3: a heatmap of numbers. Columns 1, 2, 3, 4, 5, 6, 7, 8, 12, 16; darker blue is lower.

| | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 12 | 16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dyck | 99.3 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| $\text{Grid}_ 9$ | 92.2 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| $C_2$ | 77.6 | 99.8 | 99.9 | 100 | 100 | 99.5 | 100 | 99.7 | 100 | 100 |
| $C_3$ | 54.6 | 94.6 | 96.7 | 99.4 | 100 | 100 | 99.8 | 100 | 100 | 100 |
| $C_2^3$ | 65.0 | 77.9 | 99.9 | 97.9 | 100 | 99.8 | 98.2 | 99.9 | 95.9 | 80.6 |
| $D_6$ | 25.4 | 27.2 | 47.4 | 75.2 | 100 | 100 | 100 | 100 | 100 | 100 |
| $D_8$ | 45.6 | 98.0 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| $Q_8$ | 31.6 | 49.2 | 59.6 | 60.4 | 73.5 | 99.3 | 100 | 100 | 100 | 100 |
| $A_5$ | 12.5 | 23.1 | 32.5 | 46.7 | 71.2 | 98.8 | 100 | 100 | 100 | 100 |
| $S_5$ | 7.9 | 11.8 | 14.6 | 19.7 | 26.0 | 28.4 | 32.8 | 51.8 | 97.2 | 99.9 |

## Slide 9 — What should a theory of expressivity have?

**What should a theory of expressivity have?**

**Figure:** two pasted paper title pages.

Left, the same Cybenko page as on slide 4: "Continuous Valued Neural Networks with Two Hidden Layers are Sufficient", March 1988, with the same abstract.

Right, "Benefits of depth in neural networks", Matus Telgarsky, mtelgars@cs.ucsd.edu, University of Michigan, Ann Arbor. "Abstract":

> For any positive integer $k$, there exist neural networks with $\Theta(k^3)$ layers, $\Theta(1)$ nodes per layer, and $\Theta(1)$ distinct parameters which can not be approximated by networks with $\mathcal{O}(k)$ layers unless they are exponentially large — they must possess $\Omega(2^k)$ nodes. This result is proved here for a class of nodes termed *semi-algebraic gates* which includes the common choices of ReLU, maximum, indicator, and piecewise polynomial functions, therefore establishing benefits of depth against not just standard networks with ReLU gates, but also convolutional networks with ReLU and maximization gates, sum-product networks, and boosted decision trees (in this last case with a stronger separation: $\Omega(2^{k^3})$ total tree nodes are required).

**Keywords:** Neural networks, representation, approximation, depth hierarchy.

Under the left page:

Can we approximate it with infinite neurons?

**Not useful** – unrealistically strong (and no useful prescriptions)

Under the right page:

Which networks are *more* expressive?

Deep vs wide

## Slide 10 — Telgarsky’s theorem 1: depth k³ vs width 2ᵏ

**Telgarsky’s theorem 1: depth k³ vs width 2ᵏ**

Consider a standard multilayer ReLU network
**A shallow networks cannot match a deep one unless they are exponentially wide**

depth $2k^3 + 8$, width 3 vs depth $\le k$, width $\lt 2^k$:

$$\int_{[0,1]^d} \vert f - g \vert \thinspace dx \ge \frac{1}{64}$$

**Exponentially more neurons needed in the shallow model!**

The gap is a constant fraction of the domain

Holds for any semi-algebraic gate (ReLU, max, piecewise polynomials)

*Printed slip: "A shallow networks" should read "A shallow network" or "Shallow networks".*

Citation: Telgarsky 2016

## Slide 11 — Proof: depth allows for ‘high frequency’ constructions

![Slide 11 — Proof: depth allows for ‘high frequency’ constructions](../images/13-depth-vs-width-transformer-bottlenecks/slide-11.png)

**Proof: depth allows for ‘high frequency’ constructions**

**Two layers of ReLUs can fold [0, 1] onto itself**

$$f(z) = \sigma(2\sigma(z) - 4\sigma(z - 0.5)) = \min(2z, \thinspace 2 - 2z) \text{ on } [0,1]$$

$$f^k = f \circ f \circ \cdots \circ f \text{:} \qquad 2^{k-1} \text{ teeth,} \qquad 2^k \text{ pieces,} \qquad 2k \text{ ReLUs}$$

**Figure:** four line charts of sawtooth functions, each with x from 0 to 1 and y from 0 to 1 (linear), one blue series each, every tooth rising from 0 to 1 and falling back to 0.

- "k = 1: 1 tooth": one triangle peaking at $x = 0.5$.
- "k = 2: 2 teeth": peaks at 0.25 and 0.75.
- "k = 3: 4 teeth": four evenly spaced triangles.
- "k = 4: 8 teeth": eight evenly spaced triangles.

**This is hard for a shallow net to approximate!**

- A one-hidden-layer net with w units is a sum of w hinges: at most w + 1 pieces on a line
- To match $f^k$ it needs $\mathbf{w \ge 2^k}$. Deep: 2k units. Wide: $2^k$ units

Citation: Telgarsky 2016

## Slide 12 — No shallow approximation is possible

![Slide 12 — No shallow approximation is possible](../images/13-depth-vs-width-transformer-bottlenecks/slide-12.jpg)

**No shallow approximation is possible**

**Basic argument**

- A function with few linear pieces crosses a horizontal line few times
- The sawtooth crosses ½ exactly 2^k times.
- If g crosses far fewer times than f, then on a constant fraction of the teeth g is on the wrong side, so ∫|f − g| is bounded below.

$\text{Cr}(g) \le 2 \left( \frac{2m}{l} \right)^{l}$ ($l$ layers, $m$ ReLUs) $\qquad \text{Cr}(f^k) = 2^k + 1$

$$\int_0^1 \vert f^k - g \vert \ge 2^{k-2} \cdot \frac{2^{-k}}{4} = \frac{1}{16} \qquad \text{whenever } \text{Cr}(g) \le 2^{k-2}$$

**Figure:** the drawing "Figure 1: $f$ crosses more than $g$.", as on slide 8. A horizontal line is crossed by a thick blue zigzag labelled $f$ and by a thick red two-segment peak labelled $g$; regions where $f$ is below the line while $g$ is above are hatched. Thin black lines continue both functions to either side.

Citation: Telgarsky 2016

## Slide 13 — In d dimensions, similar folding arguments

![Slide 13 — In d dimensions, similar folding arguments](../images/13-depth-vs-width-transformer-bottlenecks/slide-13.jpg)

**In d dimensions, similar folding arguments**

**There’s a more general ‘folding’ mechanism that exponentially increases expressivity**

**Figure:** four pasted illustrations.

- A folding sketch, panel "(a)": "1. Fold along the vertical axis" (a square with a double-headed arrow across a dashed line), "2. Fold along the horizontal axis" (the half-width rectangle), "3." (the quarter-size square). Below it, a diagram of "Input Space" (four coloured quadrants $S_1$ to $S_4$, each holding a smaller copy of four cells $S'_ 1$ to $S'_ 4$), mapped by arrows to "First Layer Space" (four cells $S'_ 1$ to $S'_ 4$) and then to "Second Layer Space" (a single diagonal line).
- A stack of three planes: the top plane is cut into red, yellow, cyan, green and blue regions; the middle plane holds three smaller partial copies of that pattern and the bottom plane five, linked upward by dashed curves.
- A square drawn as a diamond, holding two classes of points (blue crosses and red circles) separated by a wavy green boundary, with a dashed vertical fold line and a double-headed arrow across it.
- The same sheet folded along that line, so that the two halves of the point pattern overlap.

The embedded image behind the last two illustrations is wider than the page shows: it holds a third panel (the sheet folded again) that lies off the right edge and is not visible on the slide.

$$\sharp\text{regions} = \Omega\left( \left( \frac{n}{n_0} \right)^{(L-1) \thinspace n_0} n^{n_0} \right) \qquad \text{vs} \qquad O(N^{n_0}) \text{ for one layer of } N \text{ units}$$

L hidden layers, width n, input dim n0

Citation: Montúfar, Pascanu, Cho & Bengio 2014

## Slide 14 — Exponential separation even between 2 and 3 layers

![Slide 14 — Exponential separation even between 2 and 3 layers](../images/13-depth-vs-width-transformer-bottlenecks/slide-14.jpg)

**Exponential separation even between 2 and 3 layers**

**A radial function: easy with 3 layers, exponentially hard with 2**

- A 2-layer net is a sum of ridges, no obvious radial symmetry. A 3 layer net can approximate this
- A radially symmetric sine/cosine requires exponentially many units in 2 layers, but not 3

3 layers: width $\text{poly}(d)$ $\qquad$ 2 layers: width $\ge c \thinspace e^{cd}$ to reach error $\lt c$

**Figure:** three square heatmaps in red, white and blue, with no axes or colour bar, under the heading "Matching the radial oscillations with ridges takes exponentially many of them in d; a third layer does it with poly(d) width".

- "one ridge σ(wᵀx): constant along d − 1 directions": parallel diagonal stripes.
- "a 2-layer net = a sum of ridges (5 shown)": an irregular blotchy interference pattern.
- "Eldan & Shamir's target g(‖x‖): radial, many oscillations": concentric rings that fade toward the edges.

Citation: Eldan & Shamir 2016

## Slide 15 — Depth vs width empirically

![Slide 15 — Depth vs width empirically](../images/13-depth-vs-width-transformer-bottlenecks/slide-15.jpg)

**Depth vs width empirically**

**LM loss depends mostly on param count, not shape**

- Can have very deep or very wide networks (see aspect ratio) without breaking the model
- Only truly destructive choice is 0 or 1 layer models

**Figure:** left, a line chart. x "Aspect Ratio ($d_{\text{model}} / n_{\text{layer}}$)", logarithmic, labelled at $10^1$, $10^2$, $10^3$. The y axis has faint horizontal gridlines but no label and no tick values, so only relative heights (higher is presumably worse loss) can be read. Three series; positions are read by eye. The printed annotation "A wide range of architectures achieve similar performance" has two vertical black marker lines, at aspect ratios of about 9 and 320; these are not series.

- "50M Params" (blue circles), at ratios of about 4, 11, 32, 50, 90, 260, 390 and 720: falls from a moderate height to a minimum at about 50 to 90, then rises steeply.
- "274M Params" (orange crosses), at about 2.5, 25, 210 and 1700: slightly raised at 2.5, minimum at 25, a little higher at 210, then the highest point on the chart at 1700.
- "1.5B Params" (green stars), at about 3.7, 13, 33, 270 and 720: falls to a minimum at about 33, stays low to 270, then rises less than the other two.

**Figure:** middle and right, two line charts of "Test Loss" (logarithmic, 2 to 7) against parameter count (logarithmic). Values are read by eye, one colour per depth.

Middle, x "Parameters (with embedding)", about $2 \times 10^5$ to $1.5 \times 10^9$:

- 0 Layer (dark blue): 7.0 at $2 \times 10^5$, 6.4 at $8 \times 10^5$, 6.05 at $3 \times 10^6$, 5.9 at $10^7$, about 5.85 at $5 \times 10^7$ (plateaus).
- 1 Layer (purple): 6.4 at $4 \times 10^5$, 5.1 at $3 \times 10^6$, 4.4 at $1.4 \times 10^7$, 3.8 at $6.5 \times 10^7$, 3.55 at $1.5 \times 10^8$.
- 2 Layers (magenta): 5.9 at $8 \times 10^5$, 4.7 at $3.4 \times 10^6$, 3.85 at $1.5 \times 10^7$, 3.25 at $8 \times 10^7$, 3.0 at $2 \times 10^8$.
- 3 Layers (pink): 5.9 at $8 \times 10^5$, 4.65 at $3.4 \times 10^6$, 3.75 at $1.6 \times 10^7$, 3.1 at $9 \times 10^7$, 2.85 at $2.5 \times 10^8$.
- 6 Layers (orange): 3.95 at $8 \times 10^6$, 3.35 at $3 \times 10^7$, 2.9 at $1.3 \times 10^8$, 2.65 at $4 \times 10^8$, 2.4 at $1.5 \times 10^9$.
- $\gt$ 6 Layers (yellow): 3.15 at $5 \times 10^7$, 2.85 at $1.2 \times 10^8$, 2.6 at $3.5 \times 10^8$, 2.45 at $8 \times 10^8$, 2.33 at $1.5 \times 10^9$.

Right, x "Parameters (non-embedding)", about $8 \times 10^2$ to $1.5 \times 10^9$ (no 0 Layer series):

- 1 Layer: 6.4 at $8 \times 10^2$, 6.0 at $3 \times 10^3$, 5.1 at $5 \times 10^4$, 4.4 at $8 \times 10^5$, 3.8 at $1.3 \times 10^7$, 3.55 at $5 \times 10^7$.
- 2 Layers: 5.9 at $6 \times 10^3$, 4.9 at $5.5 \times 10^4$, 4.2 at $4 \times 10^5$, 3.5 at $6 \times 10^6$, 3.0 at $10^8$.
- 3 Layers: 5.95 at $9 \times 10^3$, 5.2 at $3.7 \times 10^4$, 4.35 at $3.4 \times 10^5$, 3.75 at $2.4 \times 10^6$, 3.1 at $4 \times 10^7$, 2.85 at $1.5 \times 10^8$.
- 6 Layers: 3.95 at $1.2 \times 10^6$, 3.35 at $10^7$, 2.9 at $8 \times 10^7$, 2.65 at $3 \times 10^8$, 2.4 at $1.3 \times 10^9$.
- $\gt$ 6 Layers: 3.15 at $2.5 \times 10^7$, 2.85 at $8 \times 10^7$, 2.6 at $3 \times 10^8$, 2.45 at $7 \times 10^8$, 2.33 at $1.5 \times 10^9$.

Citation: Kaplan et al. 2020

## Slide 16 — Depth vs width in vision

![Slide 16 — Depth vs width in vision](../images/13-depth-vs-width-transformer-bottlenecks/slide-16.png)

**Depth vs width in vision**

**Generally, fixed aspect ratio scaling is better than depth or width alone**

- **Wide ResNets**: 40 layers is better than 1001 at similar size
- **EfficientNet**: joint scaling (‘compound’) is better than either depth or width alone

**Figure:** left, a scatter plot, "Wide ResNets: 40 layers beat 1001". x "parameters (M)", logarithmic, 1 to 100; y "CIFAR-100 error (%)", linear, 18 to 28. Two series: "thin, 110–1202 layers" (grey circles) and "wide, 16–40 layers" (red squares). Point values are read by eye.

| Series | Model | Parameters (M), approx. | Error (%), approx. |
| --- | --- | --- | --- |
| thin | ResNet-110 | 1.7 | 25.2 |
| thin | pre-act-164 | 1.7 | 24.4 |
| thin | ResNet-1202 | 10 | 27.8 |
| thin | pre-act-1001 | 10 | 22.7 |
| wide | WRN-40-4 | 9 | 21.2 |
| wide | WRN-16-8 | 11 | 20.4 |
| wide | WRN-28-10 | 36 | 19.3 |

**Figure:** right, a grouped bar chart, "EfficientNet: at ~equal FLOPs". y "ImageNet top-1 (%)", linear, 75 to 82. Two series, ResNet-50 (light blue) and EfficientNet-B0 (darker blue), with printed values:

| Scaling | ResNet-50 | EfficientNet-B0 |
| --- | --- | --- |
| baseline | 76.0 | 77.3 |
| depth ×4 | 78.1 | 79.0 |
| width ×2 | 77.7 | 78.9 |
| resolution ×2 | 77.5 | 79.1 |
| compound | 78.8 | 81.1 |

Citation: Zagoruyko & Komodakis 2016; Tan & Le 2019

## Slide 17 — Depth vs width downstream

![Slide 17 — Depth vs width downstream](../images/13-depth-vs-width-transformer-bottlenecks/slide-17.jpg)

**Depth vs width downstream**

**But depth may matter more in thinking about downstream performance**

**Figure:** four line charts pasted from a paper, captioned "Figure 4: Scaling depth" (the left pair) and "Figure 5: Scaling width of FFN" (the right pair). In each pair, "(a) Upstream Neg. Log-PPL." has y "Negative Log-Perplexity" and "(b) Downstream Accuracy." has y "SuperGlue Accuracy"; all x axes are "FLOPS". The y axes are linear. The x axes are logarithmic. The images are low resolution: the mantissas of the x tick labels can be read but not their powers of ten. There is no legend; series are named by the labels on their points. Values are read by eye. Higher is better in all four.

Figure 4 (depth, the number after "NL"). x tick mantissas: 2.2, 4.4, 8.8, 1.8, 3.5, 7.0, each about double the one before. (a) y from -2.30 to -1.50; (b) y from 52 to 78.

| Series | Point label | (a) Neg. log-perplexity | (b) SuperGlue accuracy |
| --- | --- | --- | --- |
| Green | MoS- NL2 | -2.13 | 60.6 |
| Green | MoS- NL4 | -1.93 | 66.5 |
| Green | MoS- NL8 | -1.77 | 71.8 |
| Green | MoS- NL16 | -1.65 | 73.0 |
| Green | MoS- NL24 | -1.62 | 71.0 |
| Green | MoS- NL32 | -1.61 | 71.6 |
| Green | MoS- NL36 | -1.59 | 77.4 |
| Purple | NL2 | -2.17 | 55.2 |
| Purple | NL4 | -1.97 | 61.6 |
| Purple | NL8 | -1.81 | 69.1 |
| Purple | NL12 | -1.75 | 69.8 |
| Purple | NL16 | -1.71 | 73.4 |
| Purple | NL24 | -1.67 | 74.6 |
| Purple | NL32 | -1.64 | 72.9 |
| Purple | NL36 | -1.63 | 75.6 |
| Purple | NL48 | -1.62 | 75.4 |
| Red | Evolved NL2 | -2.27 | 52.9 |
| Red | Evolved NL4 | -2.03 | 63.2 |
| Red | Evolved NL8 | -1.87 | 69.0 |
| Red | Evolved NL16 | -1.75 | 72.6 |
| Red | Evolved NL24 | -1.72 | 74.1 |
| Red | Evolved NL36 | -1.67 | 77.0 |
| Blue | LConv NL2 | -2.19 | 56.0 |
| Blue | LConv NL4 | -1.98 | 61.9 |
| Blue | LConv NL8 | -1.90 | 62.6 |
| Blue | Lconv NL16 | -1.79 | 65.5 |
| Blue | LConv NL24 | -1.76 | 66.9 |
| Blue | LConv NL36 | -1.72 | 67.4 |

Figure 5 (FFN width, the number after "FF"). x tick mantissas: 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.4, 2.8, 3.2. (a) y from -1.92 to -1.64; (b) y from 64 to 75. The colours are assigned differently from Figure 4.

| Series | Point label | (a) Neg. log-perplexity | (b) SuperGlue accuracy |
| --- | --- | --- | --- |
| Blue | FF2K | -1.79 | 71.1 |
| Blue | FF6K | -1.70 | 71.3 |
| Blue | FF9K | -1.67 | 72.4 |
| Blue | FF12K | -1.65 | 73.5 |
| Red | Evolved FF6K | -1.75 | 71.2 |
| Red | Evolved FF9K | -1.72 | 73.5 |
| Red | Evolved FF12K | -1.70 | 74.0 |
| Green | LConv FF6K | -1.91 | 64.5 |
| Green | LConv FF9K | -1.85 | 64.8 |
| Green | LConv FF12K | -1.84 | 64.8 |

*Printed slip: one blue point label in Figure 4 reads "Lconv NL16", capitalised differently from the other "LConv" labels.*

Citation: Tay et al 2022

## Slide 18 — Aside: systems concerns and architecture shapes

![Slide 18 — Aside: systems concerns and architecture shapes](../images/13-depth-vs-width-transformer-bottlenecks/slide-18.png)

**Aside: systems concerns and architecture shapes**

**Systems concerns** (and constraints) lead to very different optima

In MobileLLM (small, on device model)

- Very deep networks (minor)
- Share embeddings (save params)
- Repeat weights (looping)

**Figure:** a horizontal bar chart. x "Accuracy", linear, ticks 42 to 52. Each row is a cumulative design step; a solid coloured bar has a printed accuracy, and a longer grey hatched bar behind it has no printed value and no legend (its ends are read by eye). A second overlay, headed "#Params (M)", is a dashed purple line of stars with printed parameter counts; its horizontal position is not on the accuracy scale. A red bracket labelled "MobileLLM" covers SwiGLU to GQA, and "MobileLLM-LS" labels the layer-share row.

| Row | Accuracy (printed) | Grey bar end, approx. | #Params (M), printed |
| --- | --- | --- | --- |
| Baseline | 42.6 | 47.4 | 134.1 |
| SwiGLU | 43.9 | 48.7 | 134.1 |
| Deep and thin | 44.8 | 49.8 | 135.0 |
| Embedding share | 44.6 | 49.2 | 118.6 |
| GQA | 45.0 | 49.9 | 124.6 |
| Layer share | 46.1 | 51.3 | 124.6 |
| Train on 1T token | 47.1 | 52.1 | 124.6 |

## Slide 19 — Advanced: more parameters without cost

![Slide 19 — Advanced: more parameters without cost](../images/13-depth-vs-width-transformer-bottlenecks/slide-19.png)

**Advanced: more parameters without cost**

**Figure:** a pasted diagram comparing a "Dense Model" and a "Sparse Model", each shown as a small block stack (input $x$, "Self-Attention", "Add + Normalize", a feed-forward layer, "Add + Normalize", output $y$) and an expanded view for two tokens, $x_1$ "The" and $x_2$ "Dog", with outputs $y_1$ and $y_2$ and skip connections around both sublayers.

- Dense Model: the feed-forward layer is "FFN Layer", and both tokens pass through a box marked "FFN".
- Sparse Model: the layer is "Sparse FFN Layer", and each token has a row "FFN 1", "FFN 2", "FFN 3", "FFN 4"; "The" is routed through FFN 2 and "Dog" through FFN 1.

[Fedus et al 2022]

Replace big feedforward with (many) big feedforward networks and a selector layer

You can increase the # experts without affecting FLOPs

## Slide 20 — Why MoE?

![Slide 20 — Why MoE?](../images/13-depth-vs-width-transformer-bottlenecks/slide-20.jpg)

**Why MoE?**

Same total compute as a dense model, but can have way more inactive parameters
Significant compute and memory wins

**Figure:** left, a line chart. x "Sparse Model Parameters", logarithmic, about $2 \times 10^8$ to $1.5 \times 10^{10}$; y "Test Loss", linear, 4.8 to 6.0. One series (blue, dashed with dots), each point labelled with its number of experts. Positions are read by eye.

| Label | Parameters, approx. | Test loss, approx. |
| --- | --- | --- |
| 1e | $2.2 \times 10^8$ | 6.00 |
| 2e | $2.8 \times 10^8$ | 5.88 |
| 4e | $3.9 \times 10^8$ | 5.70 |
| 8e | $6.2 \times 10^8$ | 5.50 |
| 16e | $1.1 \times 10^9$ | 5.29 |
| 32e | $2 \times 10^9$ | 5.13 |
| 64e | $3.8 \times 10^9$ | 5.02 |
| 128e | $7.4 \times 10^9$ | 4.92 |
| 256e | $1.5 \times 10^{10}$ | 4.85 |

**Figure:** right, a line chart. x "Training Step", linear, 0 to about 4.5 (multiplier "1e5"); y "Neg Log Perplexity", linear, -2.0 to -1.2. Five series, all rising steeply and then levelling. Values are read by eye at steps $10^5$, $2 \times 10^5$, $3 \times 10^5$ and at the end.

| Series | $10^5$ | $2 \times 10^5$ | $3 \times 10^5$ | End |
| --- | --- | --- | --- | --- |
| Switch-Base: 128e (blue) | -1.47 | -1.39 | -1.35 | -1.32 |
| Switch-Base: 64e (red) | -1.48 | -1.41 | -1.37 | -1.34 |
| Switch-Base: 32e (green) | -1.52 | -1.44 | -1.40 | -1.37 |
| Switch-Base: 16e (orange) | -1.55 | -1.48 | -1.44 | -1.41 |
| T5-Base (purple) | -1.69 | -1.62 | -1.59 | -1.56 |

[Fedus et al 2022]

## Slide 21 — Routing and sparse computation

**Routing and sparse computation**

How do we have ‘sparse layers’? Have a simple sparse gate as an inner product.

$$\mathbf{h}_ t^l = \sum_{i=1}^{N} \left( g_{i,t} \thinspace \text{FFN}_ i \left( \mathbf{u}_ t^l \right) \right) + \mathbf{u}_ t^l,$$

$$g_{i,t} = \begin{cases} s_{i,t}, & s_{i,t} \in \text{Topk}(\lbrace s_{j,t} \vert 1 \leqslant j \leqslant N \rbrace, K), \cr 0, & \text{otherwise,} \end{cases}$$

$$s_{i,t} = \text{Softmax}_ i \left( {\mathbf{u}_ t^l}^T \mathbf{e}_ i^l \right),$$

Blue labels with arrows: "Gating" points at $g_{i,t}$, and "Gates selected by a logistic regressor" points at $s_{i,t}$.

Used broadly across a large number of modern MoE based models, as well as other exotic ‘routing’ settings (h-nets)

[Dai et al 2024]

## Slide 22 — Heuristics to make experts evenly used

**Heuristics to make experts evenly used**

Systems efficiency requires even utilization of experts, but this is hard to optimize for

**Figure:** a pasted excerpt of a paper:

> For each Switch layer, this auxiliary loss is added to the total model loss during training. Given $N$ experts indexed by $i = 1$ to $N$ and a batch $\mathcal{B}$ with $T$ tokens, the auxiliary loss is computed as the scaled dot-product between vectors $f$ and $P$,

$$\text{loss} = \alpha \cdot N \cdot \sum_{i=1}^{N} f_i \cdot P_i \qquad (4)$$

> where $f_i$ is the fraction of tokens dispatched to expert $i$,

$$f_i = \frac{1}{T} \sum_{x \in \mathcal{B}} \mathbb{1}\lbrace \text{argmax} \thinspace p(x) = i \rbrace \qquad (5)$$

> and $P_i$ is the fraction of the router probability allocated for expert $i$, ²

$$P_i = \frac{1}{T} \sum_{x \in \mathcal{B}} p_i(x). \qquad (6)$$

From the Switch Transformer [Fedus et al 2022]

The derivative with respect to $p_i(x)$ is $\frac{\alpha N}{T^2} \sum 1_{argmax \thinspace p(x)=i}$, so more frequent use = stronger downweighting

## Slide 23 — Summary

**Summary**

**Beyond universal approximation**
We can prove when deeper models have provable advantage over shallow

**The nature of depth advantage**
Constructions rely on ‘oscillatory’ structures that are hard to capture.

**Depth advantage in practice**
In practice, what matters is the parameter count more than depth

**Getting more parameters**
*total* params and not just active ones are important

## Slide 24 — Lecture today

**Lecture today**

**Part 1**
**Depth vs width expressivity**

**Part 2**
**Realized expressivity**

**Part 3**
**Expressivity in practice**

**Figure:** the same outline and three thumbnails as slide 8: the "f crosses more than g" drawing, the chart of linear regions against total hidden neurons, and the heatmap. This repeat marks the start of Part 2.

## Slide 25 — Why don’t we see exponential depth advantage?

**Why don’t we see exponential depth advantage?**

**Figure:** two pasted figures side by side. Left, the drawing "Figure 1: $f$ crosses more than $g$.", as on slide 12. Right, the aspect-ratio chart of slide 15 (series "50M Params", "274M Params", "1.5B Params"; annotation "A wide range of architectures achieve similar performance"), without its x axis title.

**The theory:** exponential benefits to depth over width

**In practice:** relatively low dependence on depth

## Slide 26 — The sawtooth construction is fragile

![Slide 26 — The sawtooth construction is fragile](../images/13-depth-vs-width-transformer-bottlenecks/slide-26.jpg)

**The sawtooth construction is fragile**

**From Hanin and Rolnick:** adding a bit of noise collapses most of the sawtooth

**Figure:** two pasted line plots with linear axes, one blue series each, above a network diagram.

- Left plot: x 0.0 to 1.0, y 0.0 to 1.0. A dense sawtooth of about 32 teeth, each going from 0 to 1 and back.
- Right plot: x 0.0 to 1.0, y 0.0 to 1.2. A flat baseline at about 0.07 with only four narrow spikes, at about $x = 0.20$, 0.38, 0.68 and 0.88, each reaching about 1.09.
- Diagram: "Input x", then a chain of diamond-shaped two-unit blocks (input weights 1 and 1, output weights 2 and -4), repeated with a dashed gap, ending in "Sawtooth(x)".

**Why?:** Each layer has slope ±2, so noise at layer j is amplified $2^{k-j}$ times

$$\sup_x \vert f_\varepsilon^k(x) - f^k(x) \vert \approx 2^k \sigma \qquad \Longrightarrow \qquad \sigma \lesssim 2^{-k} \text{ is the max allowable noise to retain sawtooth}$$

Citation: Hanin & Rolnick 2019

## Slide 27 — Let’s count the complexity of models in practice

![Slide 27 — Let’s count the complexity of models in practice](../images/13-depth-vs-width-transformer-bottlenecks/slide-27.png)

**Let’s count the complexity of models *in practice***

**We can count the complexity of a network in a 1d-slice of the input space**

Consider only a 1d-slice of the input space $x = vt + c$. How ‘rich’ can the network be?

- On the first layer, find the ‘zeros’ of $Wvt + b$, which is the piecewise linear boundary
- On future layers, each interval is linear, so solve for zeros within the interval

**Figure:** three panels, with linear axes and four coloured lines (blue, orange, green, dark red) in each of the first two, one per unit shown. x "position t along the line", -1.0 to 1.0. Values are read by eye.

- "Layer 1: affine in t; zeros = 3 breakpoints": y from -5 to 2. Three black dots mark zero crossings at about $t = -0.34$, -0.14 and -0.03.
  - Blue: straight from about -0.25 at $t = -1$ to -4.6 at $t = 1$.
  - Orange: from -1.5 to 1.55.
  - Green: from 0.75 to -1.05.
  - Dark red: from 1.55 to -3.15.
- "Layer 2: affine on each piece; 4 new zeros": y from -2 to 4; the lines are now piecewise linear. Four red squares mark new zeros at about $t = -0.47$, 0.1, 0.56 and 0.76.
  - Dark red: 3.6 at $t = -1$, about 1.6 near 0, 2.2 at 1; never crosses zero.
  - Blue: 2.15 at $t = -1$, about 1.05 near 0, -0.8 at 1.
  - Orange: -1.65 at $t = -1$, about -0.05 near 0, 0.6 at 1.
  - Green: 1.8 at $t = -1$, about -0.6 near 0, 0.15 at 1.
- "8 regions on the line (exact)": a horizontal bar labelled "−1", "position t", "1", cut into eight coloured segments (blue, orange, green, dark red, purple, brown, pink, grey). Above the seven boundaries are markers in order: red square, black dot, black dot, black dot, red square, red square, red square. The segment widths are schematic relative to the breakpoint positions in the other two panels.

Citation: Hanin & Rolnick 2019

## Slide 28 — Model complexity at init (for a 1d slice)

![Slide 28 — Model complexity at init (for a 1d slice)](../images/13-depth-vs-width-transformer-bottlenecks/slide-28.png)

**Model complexity at init (for a 1d slice)**

**Along any line, the number of regions grows with neurons**

$$\mathbb{E} \thinspace \sharp\lbrace \text{regions along a line segment } I \rbrace \approx \vert I \vert \cdot \sharp\text{neurons} \cdot C_{\text{grad}} \thinspace C_{\text{bias}}$$

- For a 1 to 8 layer network, number of distinct regions grows *linearly* with the number of total neurons
- More consistent with the empirical ‘total neurons matter’ theory than the sawtooth constructions for depth vs width

**Figure:** a line chart, "Random ReLU nets (He init)". x "total hidden neurons", linear, 0 to 256; y "regions on [−1, 1]", linear, 0 to 256. Four series and a black dashed reference line "1 region per neuron" (the diagonal). Values are read by eye at the plotted points.

| Series | 16 | 32 | 64 | 128 | 256 |
| --- | --- | --- | --- | --- | --- |
| depth 1 (grey circles) | 14 | 27 | 51 | 102 | 201 |
| depth 2 (blue squares) | 13 | 26 | 50 | 96 | 190 |
| depth 4 (green triangles) | 9 | 22 | 40 | 89 | 175 |
| depth 8 (red diamonds) | 5 | 10 | 34 | 64 | 148 |

Citation: Hanin & Rolnick 2019

## Slide 29 — Complexity after training resembles those at init

![Slide 29 — Complexity after training resembles those at init](../images/13-depth-vs-width-transformer-bottlenecks/slide-29.jpg)

**Complexity after training resembles those at init**

**The complexity during 20 epochs of MNIST training is generally stable**

- Initial drop, and then stabilization to near-init values, no depth exponentials

**Figure:** two pasted line charts with the same y axis, "Number of regions over number of neurons", linear, ticks 0.80 to 1.10. The page shows no x axis labels or tick values on either (the pasted plots appear to be cut off at the bottom). The left chart spreads out the early part of training, and the right chart has the longer span, with that early part squeezed against the left edge. Eight series, one per architecture, labelled by hidden layer widths. Values are read by eye: left chart first point, extreme and last point, then the right chart's last point.

| Series (colour) | Left: start | Left: early extreme | Left: end | Right: end |
| --- | --- | --- | --- | --- |
| [16, 16, 16, 16] (red) | 0.99 | 1.11 (peak) | 0.95 | 0.955 |
| [32, 32, 32, 32] (orange) | 1.05 | none (falls) | 0.855 | 0.97 |
| [64, 64, 64, 64] (yellow) | 1.00 | 0.81 (low) | 0.82 | 1.00 |
| [128, 128, 128, 128] (green) | 0.99 | 0.78 (low) | 0.80 | 0.98 |
| [20, 20, 20] (cyan) | 1.03 | none (falls) | 0.925 | 1.00 |
| [40, 40, 40] (blue) | 0.995 | 1.02 (peak) | 0.86 | 0.985 |
| [60, 60, 60] (pink) | 1.00 | none (falls) | 0.89 | 0.98 |
| [80, 80, 80] (grey) | 1.04 | none (falls) | 0.87 | 0.98 |

**Figure:** three square pictures of a 2D slice of input space cut into many small coloured polygons, each with a few black dots: "Epoch 0: 9744 regions", "Epoch 1: 4196 regions" (visibly coarser) and "Epoch 20: 8541 regions".

(2d version of the 1d count method)

*Printed slip: the title's "those" should agree with the singular "Complexity" ("resembles that at init").*

Citation: Hanin & Rolnick 2019

## Slide 30 — Other observations: low frequency bias of deep nets

![Slide 30 — Other observations: low frequency bias of deep nets](../images/13-depth-vs-width-transformer-bottlenecks/slide-30.jpg)

**Other observations: low frequency bias of deep nets**

**In a mixture of different frequencies, low frequency is modeled first**
High frequencies need many regions or large weights;

- At init, relatively few regions
- GD grows the weights slowly.

**Figure:** left, a heatmap titled "|f̂(k)| / A_k during training". x "Adam step", categories 0, 100, 300, 1000, 3000, 10000, 30000; y "frequency k of target component", 5 to 50 in steps of 5; colour bar linear from 0.0 (white) to 1.0 (dark blue). Approximate values by colour:

| k | 0 | 100 | 300 | 1000 | 3000 | 10000 | 30000 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 50 | 0.0 | 0.0 | 0.0 | 0.05 | 0.1 | 0.2 | 0.3 |
| 45 | 0.0 | 0.0 | 0.05 | 0.05 | 0.1 | 0.1 | 0.2 |
| 40 | 0.0 | 0.0 | 0.05 | 0.1 | 0.1 | 0.15 | 0.3 |
| 35 | 0.0 | 0.0 | 0.05 | 0.1 | 0.2 | 0.25 | 0.4 |
| 30 | 0.0 | 0.0 | 0.05 | 0.0 | 0.1 | 0.2 | 0.3 |
| 25 | 0.0 | 0.0 | 0.05 | 0.15 | 0.25 | 0.3 | 0.5 |
| 20 | 0.0 | 0.05 | 0.1 | 0.15 | 0.25 | 0.35 | 0.45 |
| 15 | 0.0 | 0.05 | 0.1 | 0.2 | 0.3 | 0.45 | 0.4 |
| 10 | 0.0 | 0.1 | 0.15 | 0.3 | 0.4 | 0.6 | 0.8 |
| 5 | 0.05 | 0.1 | 0.15 | 0.4 | 0.65 | 1.0 | 1.0 |

**Figure:** right, a line plot titled "3×256 ReLU MLP, 200 points, full batch: low k first". x from 0 to 1, y about -5 to 5, both linear. Four series:

- "target: Σ sin(2πkz+φ), k = 5…50" (grey): a rapidly oscillating signal with swings of about ±4.5.
- "step 300" (pale blue): nearly flat, dipping to about -1.6 near $z = 0.04$ and close to 0 over most of the range.
- "step 3000" (blue): follows the target's swings up to about $z = 0.1$, coarser oscillation to about 0.45, then nearly flat.
- "step 30000" (dark red): tracks the target closely up to about $z = 0.45$; further right it follows only slower variation, between about -2 and 1.4.

Citation: Rahaman et al. 2019

## Slide 31 — Summary

**Summary**

**Complexity in theory:** exponential in depth
**Complexity in practice (?):** linear in neurons

**Main observation is that the exponential complexity is very brittle!**

- Any noise would propagate exponentially and break the sawtooth
- Learning high frequency functions require very large norms / gradients

*Printed slip: "Learning high frequency functions require" should read "requires".*

## Slide 32 — Lecture today

**Lecture today**

**Part 1**
**Depth vs width expressivity**

**Part 2**
**Realized expressivity**

**Part 3**
**Expressivity in practice**

**Figure:** the same outline and three thumbnails as slide 8: the "f crosses more than g" drawing, the chart of linear regions against total hidden neurons, and the heatmap. This repeat marks the start of Part 3.

## Slide 33 — Expressivity in transformers

![Slide 33 — Expressivity in transformers](../images/13-depth-vs-width-transformer-bottlenecks/slide-33.jpg)

**Expressivity in transformers**

**A more concrete set of examples..**

**Figure:** a diagram branching from one picture to two.

- Left, "Stacked ReLU networks": the "Epoch 0: 9744 regions" picture of slide 29. Two blue arrows lead from it to the right.
- Top right, "Architecture constraints": "Hidden states space (D)", a 2D scatter of blue points labelled $H_\theta$, passes through a yellow "LM Head" $W_\theta$ into "Log-probability space (V)", a 3D plot where "Model log-prob." points (blue) lie on a plane while "True log-prob." points (orange) spread off it.
- Bottom right, "Temporal dependence": three small circuit diagrams over a token sequence. One has three layers combining $\sigma_1$ to $\sigma_8$ pairwise in a tree into an output labelled $\delta(\cdot, \sigma_{1:8})$. One has a single layer adding $z_1$ to $z_6$ (of $z_1$ to $z_8$) to give $\text{sum}(z_{1:6}) \bmod p$. One has a single layer with a box "M" that copies a red diamond from an earlier position, among clubs and blank symbols.

## Slide 34 — Bottlenecks in transformers..

![Slide 34 — Bottlenecks in transformers..](../images/13-depth-vs-width-transformer-bottlenecks/slide-34.png)

**Bottlenecks in transformers..**

**Figure:** two pasted architecture diagrams.

- Left, bottom to top: "Inputs", "Token Embedding", "Transformer Block", dots, "Transformer Block", "Norm", "Linear (Output Embedding)", "Softmax", "Output Probabilities".
- Right, one block, from "Input tensor with shape (batch_size, seq_len, d_model)": "Norm", "Causal Multi-Head Self-Attention w/ RoPE", "Add"; then "Norm", "Position-Wise Feed-Forward", "Add"; to "Output tensor with shape (batch_size, seq_len, d_model)". Skip connections go around both sublayers to the "Add" nodes.

**What are limitations of transformers?**

- **Residual** – blocks can incrementally transform the residual stream
- **Embedding** – limited, but can be transformed by later layers.
- **Output embedding** - .. ?

## Slide 35 — A closer look at the transformer matmuls

![Slide 35 — A closer look at the transformer matmuls](../images/13-depth-vs-width-transformer-bottlenecks/slide-35.png)

**A closer look at the transformer matmuls**

**What are the matmuls? Lets look at the dimensions (for d8)..**

- Attention scores $QK^{\top}$: rank ≤ d_head = 64 \< n
- Readout: logits rank ≤ 512, with a 4096-word output vocab

**Figure:** a flow diagram. A grey bar, "residual stream $h \in \mathbb{R}^{512}$", runs left to right into "RMSNorm" and then "unembedding W ∈ ℝ^(4096 × 512)".

- Box "attention": "scores $QK^{\top}$" reads from the stream and "per-head output W_O" writes back. Red note below: "rank ≤ d_head = 64 < n" and "rank ≤ d_head per head".
- Box "MLP": a box holding $W_2 \thinspace \sigma(W_1 h)$ and "512 → 2048 → 512". Green note below: "‘full rank'".
- "× 8 blocks" beside the two boxes.
- Red note under the unembedding: "logits rank ≤ 512".

*Printed slip: "Lets look" should read "Let’s look". The slide gives the MLP's inner size as 2048; the d8 configuration on slide 43 of Lecture 1 gives 3.5 × 512 = 1792.*

Citation: Bhojanapalli et al. 2020

## Slide 36 — The softmax bottleneck (2018)

**The softmax bottleneck (2018)**

**The log probability matrix of a transformer *cannot have rank greater than d+1***

$$\text{rank}(HW^{\top}) \le d \thinspace \Rightarrow \thinspace \text{rank}(\underbrace{HW^{\top} - \log Z \thinspace \mathbf{1}^{\top}}_ {\text{logprobs}}) \le d + 1$$

**The most consequential bottleneck is at the output**

- There is a single output matmul (output unembed)
- At the end of the model, so no way to ‘increase’ expressiveness after
- This matmul is low rank (d << vocab)

Citation: Yang, Dai, Salakhutdinov & Cohen 2018, Kanai et al. 2018

## Slide 37 — A representation bottleneck is a gradient bottleneck

![Slide 37 — A representation bottleneck is a gradient bottleneck](../images/13-depth-vs-width-transformer-bottlenecks/slide-37.jpg)

**A representation bottleneck is a gradient bottleneck**

**Gradients are projected onto a d-dimensional subspace in the backward pass**
**95–99%** of the gradient norm is lost in GPT-2, Pythia, Llama-3 and Qwen-3

**Figure:** the same two-space diagram as on slide 33, shown forward and backward.

- Forward (left): "Hidden states space (D)" $H_\theta$, through the "LM Head" $W_\theta$, to "Log-probability space (V)", where "Model log-prob." points lie on a plane and "True log-prob." points spread off it.
- Backward (right): red arrows run from log-probability space back through the head. In log-probability space a long orange arrow, "Gradient", leaves the plane, and a short blue arrow, "*Visible* gradient", lies in it. Only the short blue arrow appears in hidden-state space.

This can cause problems for learning the entire network below the bottleneck, not just impact the top LM head part

Citation: Godey & Artzi 2026

## Slide 38 — Impacts of changing the head rank

![Slide 38 — Impacts of changing the head rank](../images/13-depth-vs-width-transformer-bottlenecks/slide-38.jpg)

**Impacts of changing the head rank**

**2B-scale models, head factored to rank D = 32 … 4096: higher rank trains much faster**

- Dramatic gaps between low and high rank (16x faster)

**Figure:** two line charts with linear axes, each with eight series coloured by rank on a logarithmic colour bar, from dark purple (32) to yellow (4096). Values are read by eye.

- Left: x "Training tokens (B)", about 0.5 to 10.5; y "Validation loss", 3.0 to 3.6; colour bar "Effective output dimension". Lower is better.
- Right: x "Training tokens (B)", about 5.5 to 11; y "Average score (weighted)", about 39 to 50, with three points per series; colour bar "Effective hidden dimension (D)". Higher is better.

| Rank D | Loss at 2B | 4B | 6B | 8B | 10B | Score at 5.6B | 8.5B | 11.1B |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 32 | above 3.6 | above 3.6 | 3.56 | 3.53 | 3.51 | 39.2 | 40.7 | 41.4 |
| 64 | 3.49 | 3.37 | 3.33 | 3.30 | 3.28 | 41.5 | 43.5 | 43.9 |
| 128 | 3.36 | 3.24 | 3.20 | 3.17 | 3.15 | 44.0 | 44.9 | 44.9 |
| 256 | 3.28 | 3.16 | 3.12 | 3.09 | 3.07 | 44.9 | 46.5 | 47.2 |
| 512 | 3.23 | 3.12 | 3.07 | 3.05 | 3.02 | 45.1 | 46.8 | 47.7 |
| 1024 | 3.21 | 3.09 | 3.05 | 3.02 | 3.00 | 46.0 | 47.8 | 48.5 |
| 2048 | 3.20 | 3.08 | 3.04 | 3.01 | 2.99 | 46.5 | 48.3 | 48.9 |
| 4096 | 3.19 | 3.08 | 3.03 | 3.01 | 2.99 | 46.5 | 48.7 | 49.4 |

Citation: Godey & Artzi 2026

## Slide 39 — The other bottleneck..

**The other bottleneck..**

**Attention scores are also low rank**
But, they happen in the middle of the network, and there are more copies
Will there be an impact?

**Figure:** the same flow diagram as on slide 35: residual stream $h \in \mathbb{R}^{512}$, "attention" (scores $QK^{\top}$, per-head output W_O; "rank ≤ d_head = 64 < n", "rank ≤ d_head per head") and "MLP", which holds $W_2 \thinspace \sigma(W_1 h)$ (512 → 2048 → 512; "‘full rank'"), "× 8 blocks", "RMSNorm", and "unembedding W ∈ ℝ^(4096 × 512)" with "logits rank ≤ 512".

Citation: Bhojanapalli et al. 2020

## Slide 40 — The low-rank bottleneck in attention

![Slide 40 — The low-rank bottleneck in attention](../images/13-depth-vs-width-transformer-bottlenecks/slide-40.jpg)

**The low-rank bottleneck in attention**

**A small d_head (< seq len) constrains the possible attention patterns**

**Figure:** two pasted line charts of "Perplexity" (linear; lower is better). Here $d_p$ is the head size, $h$ the number of heads and $d$ the model width; in the legends "-" repeats the prefix of the entry above. Values are read by eye.

Left, x "Width of the Feedforward layer" (linear: 512, 1024, 2048, 4096), y 34 to 46. Six series:

| Series | 512 | 1024 | 2048 | 4096 |
| --- | --- | --- | --- | --- |
| $d_p = d/h$, $h = 8$ (red, dashed, diamonds) | 45.6 | 42.8 | 40.0 | 36.9 |
| $d_p = d/h$, $h = 16$ (orange, solid, squares) | 45.1 | 42.6 | 39.8 | 36.9 |
| $d_p = d/h$, $h = 32$ (brown, dash-dot, circles) | 45.4 | 42.9 | 40.0 | 37.3 |
| $d_p = 32$, $h = 8$ (light blue, dash-dot, squares) | 45.3 | 42.7 | 40.0 | 36.8 |
| $d_p = 32$, $h = 16$ (teal, dashed, diamonds) | 42.5 | 40.4 | 38.0 | 35.6 |
| $d_p = 32$, $h = 32$ (blue, solid, circles) | 39.4 | 38.1 | 36.3 | 34.2 |

Right, x "Head size ($d_p$)" (logarithmic, base 2: $2^5$, $2^6$, $2^7$), y 33 to 41. Three series:

| Series | $2^5$ | $2^6$ | $2^7$ |
| --- | --- | --- | --- |
| FixedHead, $h = 8$ (light blue, dash-dot, squares) | 40.0 | 38.5 | 37.7 |
| FixedHead, $h = 16$ (teal, dashed, diamonds) | 38.0 | 36.8 | 35.8 |
| FixedHead, $h = 32$ (blue, solid, circles) | 36.3 | 34.6 | 33.4 |

| SQuAD F1 (BERT-large) | 8 heads | 12 heads | 16 heads | 32 heads |
| --- | --- | --- | --- | --- |
| **standard: d = 1024, d_head = d/h (336M)** | 90.89 | — | 90.61 | 90.45 |
| **fixed d_head = 128, d = 512** | 89.6 (168M) | 90.25 (193M) | 90.43 (218M) | 90.95 (319M) |

Citation: Bhojanapalli et al. 2020

## Slide 41 — Understanding the low rank attention bottleneck

![Slide 41 — Understanding the low rank attention bottleneck](../images/13-depth-vs-width-transformer-bottlenecks/slide-41.png)

**Understanding the low rank attention bottleneck**

**Retrieval is easy with low rank, but random, diffuse patterns are harder.**

- **One-hot row**: reachable with d_head ≈ 16 ≪ n = 128
- **Random diffuse row**: needs d_head ≥ n
- This may be why the impacts are some what muted. Many point retrieval tasks are easy even with low rank

**Figure:** a line chart. x "head dimension d_head (n = 128 keys)", logarithmic base 2: 2, 4, 8, 16, 32, 64, 128, 256. y "best KL(target ‖ row)", logarithmic, with tick labels "5.", "0.5", "0.05", "0.005" and "0.001". Three series and a vertical dashed reference line "d_head = n" at 128. The horizontal axis line is drawn at a KL of about 1. Values are read by eye.

| Series | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| one-hot row (point at j) (blue circles) | 3.2 | 2.2 | 0.12 | 0.0036 | 0.0012 | 0.0012 | 0.0009 | 0.0009 |
| two positions, equal weight (dark red squares) | 3.7 | 2.9 | 2.1 | 0.020 | 0.0032 | 0.0027 | 0.0020 | 0.0018 |
| random diffuse row (green triangles) | 0.98 | 0.97 | 0.93 | 0.80 | 0.62 | 0.30 | 0.079 | 0.027 |

*Printed slip: the lowest y tick is labelled "0.001" but sits one full decade below "0.005", the same spacing as between the other labels, so it marks 0.0005 (apparently rounded to three decimals). "some what" should read "somewhat".*

## Slide 42 — Sequence dependence beyond one step

**Sequence dependence beyond one step**

Lets look back one lecture. We thought about the capacity and power of SSMs..

**Figure:** left, a pasted scatter plot. x "Recurrent state size (bytes)", logarithmic base 2, labelled $2^{14}$ to $2^{22}$; y "Associative Recall Accuracy", linear, ticks 0.2 to 1.0. Six series, coloured as in the legend at right. Values are approximate.

- Attention, Full (dark blue): 1.0 at $2^{19}$ and $2^{21}$.
- Attention, Sliding (light blue): rises from about 0.07 at $2^{13}$ through 0.14, 0.31, 0.51, 0.65, 0.80 and 0.94 to 1.0 at $2^{20}$, one point per doubling.
- Linear attention, Based (brown-orange): from about 0.54 at $2^{12.5}$ and 0.71 at $2^{13.5}$ to about 0.97 at $2^{16}$ and 0.99 to 1.0 from $2^{17}$.
- SSM, Mamba (yellow): from about 0.57 at $2^{13}$ and 0.6 at $2^{14}$, to 0.75 to 0.8 at $2^{16}$, levelling at about 0.86 to 0.91 around $2^{18}$ to $2^{19}$.
- SSM, H3 (green): about 0.19 at $2^{13}$, 0.26 at $2^{15}$, 0.31 at $2^{17}$, 0.36 at $2^{19}$.
- Convolution, Hyena (dark red): about 0.20 at $2^{19}$, 0.34 at $2^{20}$, 0.46 at $2^{21}$, 0.51 at $2^{22}$.

**Figure:** right, a pasted schematic, "Associative Recall": the sequence "G4 C6 F1 B3 D2 A4" is compressed into a "Recurrent State", which with the query "C?" goes into "Model" and outputs 6. Below, the state of each family: Attention, a "KV-cache" of width "2d" by "Sequence length"; Linear attention, "d" by "Feature dim."; SSM, "d" by "State dim."; Convolution, "d" by "Filter width".

**What’s the (theoretical) expressiveness story for SSMs and Transformers?**

*Printed slip: "Lets look" should read "Let’s look".*

## Slide 43 — Capacity bottlenecks in RNNs/SSM

![Slide 43 — Capacity bottlenecks in RNNs/SSM](../images/13-depth-vs-width-transformer-bottlenecks/slide-43.png)

**Capacity bottlenecks in RNNs/SSM**

**Averaging q numbers identified by a ‘query position’ (q-sparse average)**

- **Attention** requires rank ≈ q log N. **RNN** needs Ω(N) bits of hidden state.

**Figure:** two rows of boxes. "attention": $z_1$ to $z_9$ and "query i", with arrows from the query box straight back to the highlighted $z_2$, $z_5$ and $z_7$. "RNN": $x_1$ to $x_9$ and "query", each passing only to the next by a small red arrowhead.

**Repeat a string of L tokens**

- **Attention** can do direct lookup, but **RNNs** require full storage

**Figure:** a row of tokens: ⟨bos⟩, a, b, c, d, e, f, ⟨copy⟩, a, b, c, d (the last d in red, the token to predict). An arrow runs from the second "b" back to the first "b". Both "b", "c" pairs are shaded blue, and the first and last "d" yellow.

Citation: Jelassi, Brandfonbrener, Kakade & Malach 2024 , Sanford, Hsu & Telgarsky 2023

## Slide 44 — Expressivity in ‘naturally sequential’ tasks

![Slide 44 — Expressivity in ‘naturally sequential’ tasks](../images/13-depth-vs-width-transformer-bottlenecks/slide-44.png)

**Expressivity in ‘naturally sequential’ tasks**

Maybe those tasks are unfair to the SSM. What about ‘naturally sequential’ tasks?

**Figure:** five example automata, each drawn with its state set $Q$ and input alphabet $\Sigma$.

- "parity counter": states even and odd; input 1 switches, input 0 stays. $Q = \lbrace \text{even}, \text{odd} \rbrace$, $\Sigma = \lbrace 0, 1 \rbrace$.
- "memory unit": states club and diamond; $\sigma_\clubsuit$ and $\sigma_\diamondsuit$ set the state, $\perp$ keeps it. $Q = \lbrace \clubsuit, \diamondsuit \rbrace$, $\Sigma = \lbrace \sigma_\clubsuit, \sigma_\diamondsuit, \perp \rbrace$.
- "1D gridworld": states 1 to 4 in a chain, moved by R and L, with the end states looping. $Q = \lbrace 1, 2, 3, 4 \rbrace$, $\Sigma = \lbrace L, R \rbrace$.
- A 2D grid with a dog and a path of arrows: $Q = \lbrace 1..3 \rbrace \times \lbrace 1..4 \rbrace$, $\Sigma = \lbrace \leftarrow, \rightarrow, \uparrow, \downarrow \rbrace$.
- A Rubik's cube turned by $\sigma_1$ or $\sigma_6$: $Q = \lbrace 54 \text{ stickers} \rbrace$, $\Sigma = \lbrace 6 \text{ face rotations} \rbrace$.

Example: parity counting using a finite state automata.

**Given the inputs (e.g. a bitstring), how many steps do we need to compute the answer?**

*Printed slip: "a finite state automata" should read "a finite state automaton".*

## Slide 45 — Low depth shortcuts

![Slide 45 — Low depth shortcuts](../images/13-depth-vs-width-transformer-bottlenecks/slide-45.jpg)

**Low depth shortcuts**

Even for such sequential tasks, transformers can do low-depth *approximations*

**Figure:** a pasted three-column diagram of ways to compute the final state $q_T$ from $q_0$ and inputs $\sigma_1, \ldots, \sigma_T$.

- "# steps = $T$", "definition of $\mathcal{A}$": a chain $q_0 \to q_1 \to q_2 \to q_3 \to \cdots \to q_T$, one input per step. Bracketed "efficient for RNNs".
- "# steps = $O(\log T)$", "associativity": inputs combined in a binary tree ($\sigma_{1:2}$, $\sigma_{3:4}$, $\sigma_{1:4}$, up to $\sigma_{1:T}$), then applied to $q_0$.
- "# steps = $\tilde{O}(\vert Q \vert^2)$", "Krohn-Rhodes theory": "[ This only applies to *solvable* $\mathcal{A}$ ]"; all inputs and $q_0$ feed one "Σ mod 2" node that gives $q_T$.

The last two columns are bracketed "efficient for Transformers\*", with the footnote "\*the MLPs are constrained to have poly($T$) size."

Suggests that even for ‘naturally sequential’ automata, transformers can model them well

Citation: Liu, Ash, Goel, Krishnamurthy & Zhang 2023

## Slide 46 — Example: parity computation

![Slide 46 — Example: parity computation](../images/13-depth-vs-width-transformer-bottlenecks/slide-46.jpg)

**Example: parity computation**

**Figure:** two diagrams.

- A chain from $q_0$ through $q_1$, $q_2$, $q_3$ to $q_T$, each step also taking $\sigma_t$, captioned "(a) the iterative solution $q_t = \delta(q_{t-1}, \sigma_t) = q_{t-1} \oplus \sigma_t$".
- $q_0$, $\sigma_1$, $\sigma_2$, $\sigma_3$, $\sigma_T$ all connected straight to $q_T$, captioned "(b) the parallel solution $q_t = (\sum_{\tau \le t} \sigma_\tau) \bmod 2$".

Computing parity by flipping bits (left). Count and do mod 2 (right).

More generally, for any *finite* automata, we can find a similar ‘low depth’ solution.

**Key idea –** every automata can be ‘represented’ as a sequence of matmuls, and associativity of matmuls means we can group them into a tree

*Printed slip: "any finite automata" and "every automata" should use the singular "automaton".*

## Slide 47 — Do transformers actually learn ‘shortcut’ low depth solns?

![Slide 47 — Do transformers actually learn ‘shortcut’ low depth solns?](../images/13-depth-vs-width-transformer-bottlenecks/slide-47.jpg)

**Do transformers actually learn ‘shortcut’ low depth solns?**

**On T=100 long sequences, of the 19 different semiautomata tested**

- 99% in-distribution accuracy on the task, with depths << T (left)
- In the gridworld automata (right), we expect uniform sum at the bottom, left boundary attention, then right boundary attention.

**Figure:** left, the accuracy heatmap of slide 8, with the same values (columns 1 to 16, rows Dyck to $S_5$). The columns are presumably depths, as the first bullet indicates; the picture itself does not label them.

**Figure:** right, three lower-triangular attention maps (dark purple is low, yellow is high), with no axis labels.

- The first: weight concentrated at the very first position in the top rows, fading to a nearly uniform dim value in later rows.
- The second, labelled ($q_t = 1$): attention jumps to a few single columns, drawn as yellow vertical stripes, with white dots marking certain positions on the diagonal.
- The third, labelled ($q_t = n$): the same kind of pattern, with black dots marking the positions.

Citation: Liu et al. 2023, Figs. 3a, 4

## Slide 48 — … but these strategies are brittle

![Slide 48 — … but these strategies are brittle](../images/13-depth-vs-width-transformer-bottlenecks/slide-48.jpg)

**… but these strategies are brittle**

**Parity by counting fails beyond the training length for transformers**

- Shortcut solutions make use of the training horizon, which may not generalize
- Recurrent models do generalize beyond the training duration, which can be beneficial

**Figure:** two pasted line charts, "Dyck Accuracy" (left) and $C_2$ accuracy (right), each against "Sequence Length" (linear, about 8 to 128), y linear from 0.7 to 1.0. A shared legend lists six series, "GPT" (blue), "GPT - Shifted positions" (light blue), "GPT - No positional encoding" (pink), "LSTM" (red), "Scratchpad" (green), "Scratchpad+recency" (orange dashed), plus "In distribution" (grey dashed), which is a vertical marker line at length 40 and not a series. Values are read by eye.

Dyck Accuracy:

| Series | 40 | 64 | 96 | 128 |
| --- | --- | --- | --- | --- |
| GPT | 1.00 | 0.86 | 0.73 | below 0.7 (leaves the plot near 107) |
| GPT - Shifted positions | 1.00 | 1.00 | 0.95 | 0.88 |
| GPT - No positional encoding | 1.00 | 1.00 | 0.98 | 0.93 |
| LSTM | 1.00 | 1.00 | 1.00 | 1.00 |
| Scratchpad | 1.00 | below 0.7 (leaves the plot near 61) | off the plot | off the plot |
| Scratchpad+recency | 1.00 | 1.00 | 1.00 | 1.00 |

$C_2$ Accuracy:

| Series | 40 | 64 | 96 | 128 |
| --- | --- | --- | --- | --- |
| GPT | 1.00 | 0.82 | 0.71 | below 0.7 (leaves the plot near 103) |
| GPT - Shifted positions | 1.00 | 0.92 | 0.78 | 0.71 |
| GPT - No positional encoding | 0.98 | 0.90 | 0.77 | 0.70 |
| LSTM | 1.00 | 1.00 | 1.00 | 1.00 |
| Scratchpad | 1.00 | 0.85 | 0.77 | 0.73 |
| Scratchpad+recency | 1.00 | 1.00 | 1.00 | 1.00 |

Citation: Liu et al. 2023

## Slide 49 — Hard limits to sequence expressibility

![Slide 49 — Hard limits to sequence expressibility](../images/13-depth-vs-width-transformer-bottlenecks/slide-49.png)

**Hard limits to sequence expressibility**

**There are precise complexity hierarchies in what sequence models can do**

- **Constant precision:** can’t even do parity (AC0)
- **Fixed depth transformer:** can do parity (TC0), but not all finite automata (if TC0 ≠ NC1)
- **Nonlinear RNN, growing depth transformer:** can do finite automata
- **Graph connectivity**: log(n) depth suffices
- **Getting to all of P**: poly(n) depth can, polylog depth cannot unless P=NC

**Figure:** a chain of five boxes joined by inclusion signs, $\text{AC}^0 \subset \text{TC}^0 \subseteq \text{NC}^1 \subseteq \text{L} \subseteq \text{P}$, with examples under each.

| Class | Text under the box |
| --- | --- |
| $\text{AC}^0$ | constant-precision transformers |
| $\text{TC}^0$ | parity, counting, majority; fixed-depth transformers, S4, Mamba |
| $\text{NC}^1$ | $S_5$ word problem (Barrington); any finite automaton; Boolean formulas |
| L | undirected graph connectivity |
| P | linear programming, circuit value, CFG membership |

Citation: Merrill & Sabharwal 2023 and Merrill, Petty & Sabharwal 2024

## Slide 50 — Chain of thought can substitute for depth

![Slide 50 — Chain of thought can substitute for depth](../images/13-depth-vs-width-transformer-bottlenecks/slide-50.png)

**Chain of thought can substitute for depth**

**Chain of thought produces n extra tokens before producing an answer**

- This pushes expressivity up as if we had depth
- With n extra tokens, can do all regular languages
- With poly(n) steps, can even do all of P (substitutes for depth)

**Figure:** four boxes of increasing height, left to right.

| Steps | Class | Note |
| --- | --- | --- |
| no CoT | $\text{TC}^0$ | parity yes; $S_5$ no |
| O(log n) steps | ⊆ L | no known problem it helps |
| O(n) steps | all regular languages | $S_5$, any automaton; ⊆ $\text{TIME}(n^2)$: not all CFLs |
| poly(n) steps | exactly P | e.g. graph connectivity ($O(n^2)$ steps) |

Citation: Merrill & Sabharwal 2024 and Li, Liu, Zhou & Ma 2024

## Slide 51 — Recap

**Recap**

**Theoretical expressivity**
Strong benefits to depth in generic (Telgarsky) and sequence (Merrill)
Transformers can approximate sequential computation cleanly

**Practical expressivity**
LMs do not use all of this exponential expressivity in practice
Many of the constructions are very brittle and sensitive

**Transformer specific**
Low rank bottlenecks in softmax + attention
