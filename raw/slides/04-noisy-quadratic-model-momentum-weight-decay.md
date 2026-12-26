---
title: Lecture 3 — Noisy Quadratic Model, Momentum & Weight Decay (slide deck)
lecture: 3
slides: 50
source_pdf: https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pdf
source_pptx: https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pptx
numbering: "the deck prints no slide numbers; slide N = PDF page N (1-50)"
figure_audit: "Transcribed by Claude Sonnet 5.6. All 50 slides were compared with page renders by Claude Opus 5.6 on 2026-12-27, dense charts at higher zoom and the eleven animations with frames of the GIFs in the .pptx. Printed text, equations and tables had no errors; the descriptions of slides 3, 12, 19, 23, 30, 36, 38, 40, 41 and 44 were corrected. Values not printed on a chart are read by eye and approximate."
animations: "Slides 5-8, 12, 19, 20, 23, 24, 36 and 38 hold animations. The PDF shows only their first frame; the paragraphs headed 'Full animation', and the images of these slides, use the finished animation from the course's .pptx. Slide 12's animation loops without settling, so its image is a frame from partway through."
images: "30 slides are rendered and shown under their headings (3, 5-8, 12, 13, 17, 19, 20, 22-24, 26, 27, 30, 31, 33-40, 42, 45-48). Not rendered: title, logistics and text-only slides (1, 2, 9, 11, 14, 25, 32, 49, 50); slides 15 and 29, which repeat the figures of 5, 13 and 26; and slides 4, 10, 16, 18, 21, 28, 41, 43 and 44, whose text, equations and algorithm are transcribed exactly below."
---

# Lecture 3 — Noisy Quadratic Model, Momentum & Weight Decay: slide-by-slide

Text and figures of the Stanford CS312 "Deep Learning Alchemy" (Fall 2026) Lecture 3 deck, by Tatsunori Hashimoto, transcribed from the page images of the PDF and, for animated slides, the deck's .pptx. Cite these as "slide N", which is PDF page N. Diagrams, photographs, screenshots and plots are described in prose since the KB is read as text. Printed typos are kept as printed.

Companion pages: [wiki page for this lecture](../../wiki/04-noisy-quadratic-model-momentum-weight-decay.md) · [transcript](../transcripts/04-noisy-quadratic-model-momentum-weight-decay.md)

## Contents

| Slides | Section |
| ------ | ------- |
| 1–2 | Title and logistics |
| 3–8 | Why optimizers matter; SGD, learning rate and batching, preconditioning, momentum |
| 9–10 | Questions studied, from SGD to AdamW |
| 11–15 | Why deep learning optimizers differ, Adam convergence, codesign, mindset, lecture plan |
| 16–20 | Noisy quadratic model: setup, dynamics, batch size and learning rate |
| 21–27 | Momentum in the NQM, damping, batch size, empirical results |
| 28–30 | Preconditioning, optimizer comparisons, NQM extensions |
| 31–32 | Limits of quadratics and NQM recap |
| 33–38 | Parameter norm growth, norm invariance, effective learning rate |
| 39–42 | Weight decay views and evidence, motivating a new optimizer |
| 43–47 | Hyperball and related ideas, results, hyperparameter transfer |
| 48–50 | Codesign, recap and conclusion |

---

## Slide 1 — Lecture 3

Title page:

Lecture 3

Optimizers 1: Invariances (and hyperparameters) (set in small capitals)

CS312

Tatsu H

## Slide 2 — Logistics

**Assignments and Quiz**

- A2 due Tuesday next week (~1.5 weeks)
- Q2 at same time

**Office hours and tutorials**

- Tutorial scheduling next week.
- If you know you’ll drop, please do it before then!

## Slide 3 — Optimization is central to training

![Slide 3 — Optimization is central to training](../images/04-noisy-quadratic-model-momentum-weight-decay/slide-3.jpg)

Training is about making the loss go down, and optimizers are what make that happen

A general purpose, robust improvements in optimizers would be *incredibly* valuable

**Left chart.** x axis "Training Data Set Size, Number of Chars (Log-scale)", ticks $2^{19}$, $2^{21}$, $2^{23}$, $2^{25}$, $2^{27}$; y axis "Minimum Validation Loss (Log-scale)", ticks 0.86, 0.93, 1.00, 1.08, 1.17, 1.26, 1.36, 1.47, 1.59. Two data series (solid) and two fitted trend lines (dashed). Values read by eye, approximate:

- Blue solid, "Depth-10 RHNs, SGD": about 1.62 at $2^{18.4}$, 1.43 at $2^{20.4}$, 1.29 at $2^{21.7}$, 1.16 at $2^{23.7}$, 1.01 at $2^{26}$, 0.97 at $2^{27}$.
- Orange solid, "Depth-10 RHNs, Adam": about 1.59 at $2^{18.4}$, 1.35 at $2^{20.4}$, 1.24 at $2^{21.7}$, 1.10 at $2^{23.7}$, where it stops.
- Green dashed, "Depth-10 RHNs, SGD Trend": from about 1.62 at $2^{18.4}$ to 0.93 at $2^{27}$. Annotated $\varepsilon(m) = 5.37\ m^{-0.094}$.
- Red dashed, "Depth-10 RHNs, Adam Trend": from about 1.57 at $2^{18.4}$ to 0.875 at $2^{27}$. Annotated $\varepsilon(m) = 5.25\ m^{-0.095}$.

**Right chart.** x axis "PFLOP/s-days", log scale, ticks $10^{-2}$, $10^{-1}$, $10^{0}$, $10^{1}$; y axis "LM loss (seqlen=8K)", also log scale, ticks 2.2 to 4.0 in steps of 0.2. The legend names two dashed trend lines. Behind them are several thin noisy run curves in blue, red and faded grey, each falling steeply from the top of the chart and flattening toward its trend line; they start at 4.0 between about $8 \times 10^{-3}$ and $10^{-1}$ and end between loss 2.7 and 2.35. Values read by eye, approximate:

- Blue dashed, "Muon": about 3.29 at $5 \times 10^{-3}$, 3.18 at $10^{-2}$, 2.83 at $10^{-1}$, 2.51 at $10^{0}$, 2.23 at $10^{1}$.
- Red dashed, "AdamW": about 3.48 at $5 \times 10^{-3}$, 3.35 at $10^{-2}$, 2.96 at $10^{-1}$, 2.61 at $10^{0}$, 2.30 at $10^{1}$.

## Slide 4 — A classic view of first order optimization

Optimization under a ‘first order’ oracle (access to function value + gradient)

A boxed excerpt from a text:

(i) A collection $\mathcal{F}$ of convex functions $f : \mathbb{R}^n \to \mathbb{R}$

(ii) A closed convex set $C \subset \mathbb{R}^n$ over which we optimize

(iii) A *stochastic gradient oracle*, which consists of a sample space $\mathcal{S}$, a gradient mapping

$$g : \mathbb{R}^n \times \mathcal{S} \times \mathcal{F} \to \mathbb{R}^n,$$

and (implicitly) a probability distributions $P$ on $\mathcal{S}$. The stochastic gradient oracle may be *queried* at a point $x$, and when queried, draws $S \sim P$ with the property that

$$\mathbb{E}[g(x, S, f)] \in \partial f(x). \qquad (5.1.1)$$

Depending on the scenario of the problem, the optimization procedure may be given access either to $S$ or simply the value of the stochastic gradient $g = g(x, S, f)$, and the goal is to use the sequence of observations $g(x_k, S_k, f)$, for $k = 1, 2, \ldots$, to optimize $f$.

Below the box: Many beautiful methods (mirror descent, frank wolfe, etc) that we will ignore in favor of Ugly ol minibatch stochastic gradient descent

Source printed at bottom right: https://web.stanford.edu/~jduchi/PCMIConvex/Duchi16.pdf

## Slide 5 — Different parts of an optimizer

![Slide 5 — Different parts of an optimizer](../images/04-noisy-quadratic-model-momentum-weight-decay/slide-5.jpg)

In a blue box: The basic “SGD update” is extremely simple

$$\theta_t = \theta_{t-1} - \eta\thinspace \nabla \ell_{\mathrm{t}}(\theta_{t-1})$$

But, important variations!

- Learning rate
- Batching
- Preconditioners
- Momentum

**Figure:** a panel titled "First-order optimizers" with $f(x, y) = \tfrac{1}{2}(x^2 + 20y^2)$. Its legend lists "GD · η = 0.08" (dashed dark), "SGD · batch 1" (orange), "Momentum · β = 0.7" (purple), "Preconditioning · η = 0.25" (teal) and "GradFlow" (black). It shows elliptical contour lines, a "+" marking the minimum and a single dark starting point at upper left; no trajectories are drawn (it is the first frame of an animation, "GD update 00 / 64"). x and y direction arrows are at lower right. Footer: "GradFlow: tiny steps, time ×800 · SGD and momentum: η = 0.08" and "+ minimum".

**Full animation** (from the deck's .pptx; the PDF holds only the first frame), after 64 updates, all from the same start: GD (dashed) zig-zags in y with shrinking amplitude and then runs along the x axis to the minimum. SGD with batch 1 (orange) jumps wildly and is still bouncing around near the minimum. Momentum (purple) swings in wide arcs, overshoots the minimum in x and comes back. Preconditioning (teal) and gradient flow (black) are smooth curves without oscillation.

## Slide 6 — Learning rate and Batching

![Slide 6 — Learning rate and Batching](../images/04-noisy-quadratic-model-momentum-weight-decay/slide-6.jpg)

**First choice:**

Learning rates

- Do we want to be in the ‘smooth’ regime?

Batch size

- What’s the right tradeoff for stochasticity

(And how does it relate with scale?)

**Figure:** a panel titled "Learning rate & minibatching" with $f(x, y) = \tfrac{1}{2}(x^2 + 20y^2)$. Legend: "Full batch · η = 0.006" (grey), "Full batch · η = 0.08" (dashed dark), "Full batch · η = 0.104" (dark red), "Batch 1 · η = 0.08" (orange), "Batch 32 · η = 0.08" (green), "GradFlow" (black). Elliptical contours, a "+" at the minimum and one starting point at upper left; no trajectories are drawn ("GD update 00 / 64"). Footer: "GradFlow: η = 0.0001 · 800 tiny steps per GD update" and "+ minimum".

**Full animation** (from the deck's .pptx; the PDF holds only the first frame), after 64 updates: full batch at η = 0.104 (dark red) zig-zags with growing amplitude and leaves the panel, labelled "diverges". Full batch at η = 0.08 (dashed) zig-zags with shrinking amplitude and settles. Full batch at η = 0.006 (grey) is smooth but has covered only about a third of the distance. Batch 1 at η = 0.08 (orange) jumps widely and keeps bouncing near the minimum; batch 32 at the same rate (green) stays close to the axis with small jitter. Gradient flow (black) is a smooth curve to the minimum.

## Slide 7 — Preconditioning

![Slide 7 — Preconditioning](../images/04-noisy-quadratic-model-momentum-weight-decay/slide-7.jpg)

In a blue box: Preconditioned GD: ‘adjust’ the gradients

$$\theta_t = \theta_{t-1} - \eta\thinspace \mathrm{A_t}\thinspace \nabla \ell_{\mathrm{t}}(\theta_{t-1})$$

($\mathrm{A_t}$ is printed in red.)

The preconditioner is like a ‘change of coordinate’

- Enables faster or slower LR per param
- Allows us to ‘decorrelate’ parameters
- **Can be learned ‘on the go’*** (basis of most modern optimizers)

Huge impact in practice

Footnote: \* Preconditioners must be PSD with bounded min/max eigenvalues

**Figure:** a panel titled "Preconditioning" with $f(x, y) = \tfrac{1}{2}(x^2 + 20y^2)$. Legend: "GD · η = 0.08" (dashed dark), "Preconditioning · η = 0.25" (teal). Elliptical contours, a "+" at the minimum and one teal starting point; no trajectories are drawn ("Update 00 / 64"). Footer: "Rescale each coordinate using past gradients".

**Full animation** (from the deck's .pptx; the PDF holds only the first frame), after 64 updates: GD (dashed) zig-zags across the narrow direction before running along the x axis, while the preconditioned path (teal) curves smoothly to the minimum without oscillating.

## Slide 8 — Momentum

![Slide 8 — Momentum](../images/04-noisy-quadratic-model-momentum-weight-decay/slide-8.jpg)

In a blue box: Momentum GD: accumulate gradients

$$\theta_t = \theta_{t-1} - \eta\thinspace \nabla \ell_{\mathrm{t}}(\theta_{t-1}) + \mu(\theta_{t-1} - \theta_{t-2})$$

(The term $+ \mu(\theta_{t-1} - \theta_{t-2})$ is printed in red.)

Momentum allows models to adapt to aligned gradients

- Same gradients over many steps accelerate steps
- Striking improvements in convergence rates (NAG)*

Also huge impact in practice

Footnote: \*From 1/T to 1/T^2 rate on smooth functions using Nesterov

**Figure:** a panel titled "Momentum" with $f(x, y) = \tfrac{1}{2}(x^2 + 20y^2)$. Legend: "Gradient descent" (dashed dark), "Momentum · β = 0.7" (purple). Elliptical contours, a "+" at the minimum and one purple starting point; no trajectories are drawn ("Update 00 / 64"). Footer: "Full gradient · same learning rate: 0.08".

**Full animation** (from the deck's .pptx; the PDF holds only the first frame), after 64 updates: gradient descent (dashed) zig-zags with shrinking amplitude and then runs straight to the minimum. Momentum (purple) makes wider, slower swings in y, overshoots the minimum in x and then returns to it.

## Slide 9 — A few (important) questions that we study

Progress in optimization is often careful treatment of these ideas.

We will cover a few useful (and tractable) questions in this space

In a blue box:

How does batch interact with preconditioner/momentum? (Today, NQM)

How should we define or think about the LR? (Today, norms).

Per layer learning rates (and inits)? (next week, muP)

What preconditioner? (next week, Muon and friends)

## Slide 10 — From classic first order to deep learning optimizers

In a blue box:

Basic SGD

$$\theta_t = \theta_{t-1} - \eta\thinspace \nabla \ell_{\mathrm{t}}(\theta_{t-1})$$

AdamW

$$m_{t+1} = \beta_1 m_t + (1 - \beta_1) g_t, \quad v_{t+1} = \beta_2 v_t + (1 - \beta_2) g_t^2$$

$$\widehat{m_{t+1}} = \frac{m_{t+1}}{1 - \beta_1^{t+1}}, \qquad \widehat{v_{t+1}} = \frac{v_{t+1}}{1 - \beta_1^{t+1}}$$

$$U_t = \frac{\widehat{m_{t+1}}}{\widehat{v_{t+1}} + \epsilon}$$

$$W_{t+1} = W_t - \eta_t U_t - \eta_t \lambda W_t$$

($\beta_1 m_t$ is printed in red; the denominator $\widehat{v_{t+1}} + \epsilon$ is printed in green. As printed, the denominator of $\widehat{v_{t+1}}$ uses $\beta_1$, and $U_t$ has no square root on $\widehat{v_{t+1}}$.)

SGD with some carefully chosen momentum (red) and preconditioning (green)

The ‘W’ in AdamW refers to the fact that the decay is in the update, not the loss

## Slide 11 — Why are ‘deep learning’ optimizers different?

1. **Loose solutions fast (not great solutions slow)**

   Optimization theory traditionally cared about *first order stationarity* and *small* $\epsilon$

   Deep learning optimizers care about neither..

2. **Doesn’t need to work for everything**

   We *only* care about fast optimization of deep neural networks. We can narrow the scope to very specific subsets of the set of objective functions

## Slide 12 — Does adam converge?

![Slide 12 — Does adam converge?](../images/04-noisy-quadratic-model-momentum-weight-decay/slide-12.jpg)

Well known that original proof was wrong (with explicit, non-convergent examples)

**Paper screenshot:** "Published as a conference paper at ICLR 2018", titled "On the convergence of Adam and Beyond", by Sashank J. Reddi, Satyen Kale & Sanjiv Kumar, Google New York, New York, NY 10011, USA, {sashank,satyenkale,sanjivk}@google.com.

**Figure:** three side-by-side panels labelled "SGD" (dark blue), "Nesterov" (teal) and "Adam" (orange). Each shows the same U-shaped convex curve with a "+" at its bottom and one dot, in the panel's colour, on the right arm of the curve. No trajectories are drawn and there are no axis labels or ticks.

**Full animation** (from the deck's .pptx; the PDF holds only the first frame), midway through: the SGD and Nesterov dots rest at the bottom of the curve, while the Adam dot is still displaced from it, now on one side and now on the other. The animation then starts again.

But we also don’t care! (we never converge our LLMs anyway)

From: https://arxiv.org/pdf/2210.02070 Bock and Weiss

## Slide 13 — Implications for optimizer architecture codesign

![Slide 13 — Implications for optimizer architecture codesign](../images/04-noisy-quadratic-model-momentum-weight-decay/slide-13.jpg)

Top: **Design architecture find easy to optimize losses**

Bottom: **Design optimizer to accelerate training**

The slide is a cycle: a large curved blue arrow on the left runs from the top row down to the bottom row, and one on the right runs from the bottom row back up to the top.

**Top row:**

- Two 3D loss-surface plots, captioned "(a) without skip connections" (very rugged, many sharp peaks and pits) and "(b) with skip connections" (a smooth surface with a single bowl-shaped minimum).
- A paper title block: "Layer Normalization", by Jimmy Lei Ba (University of Toronto, jimmy@psi.toronto.edu), Jamie Ryan Kiros (University of Toronto, rkiros@cs.toronto.edu) and Geoffrey E. Hinton (University of Toronto and Google Inc., hinton@cs.toronto.edu).

**Bottom row:**

- A diagram of a circle centred at "0" labelled $\lVert \mathbf{W} \rVert_F = R$, "Fixed Weight Norm". A blue vector $\mathbf{W}_ t$ and a dark red vector $\mathbf{W}_ {t+1}$ end on the circle. A green arrow labelled $-\eta R \cdot \mathbf{u}_ t / \lVert \mathbf{u}_ t \rVert_F$ leaves the tip of $\mathbf{W}_ t$ to a point outside the circle marked "Before Normalize", from which a dotted line returns to the circle. An orange arc is labelled "Effective Step on Hypersphere".
- A greyscale matrix image captioned "Hessian of neural nets", both axes running 0 to 1000, with a colour bar from 0.0 to 1.0 (times 1e-8). Four bright blocks lie along the diagonal, outlined red, orange, green and blue; off-diagonal areas are nearly black.
- A blue arrow leads to a schematic: a box "Model parameters" split by dashed lines into four groups, each pointing to a column of squares. The row "SGD" is all grey; the row "Adam-mini" has one solid colour per group (red, yellow, green, blue); the row "Adam" has a 3×3 grid of different shades in each group. A colour bar is labelled "Learning rate".

## Slide 14 — Optimizers are complicated..

**Rough mindset guide**

- Optimizers are not about ‘classic convex optimization math’
  - Things that should not work (Adam) do work well!
  - But also intuition from convex optimization can be useful
- Get some ‘top down’ understanding of macro scale behaviors
  - How do optimizers react to LR?
  - How do preconditioners and hessians interact?
- Work backwards to reconcile ‘top down’ and ‘bottom up’ views
  - How can we control one-step feature learning?

## Slide 15 — Lecture today

**Part 1**

Convex intuitions (and their limits)

**Figure:** the "First-order optimizers" panel of slide 5 (contours of $f(x, y) = \tfrac{1}{2}(x^2 + 20y^2)$, starting point only).

**Part 2**

Optimizers and parameter norms

**Figure:** the fixed-weight-norm circle diagram of slide 13: $\mathbf{W}_ t$ and $\mathbf{W}_ {t+1}$ on a circle $\lVert \mathbf{W} \rVert_F = R$ ("Fixed Weight Norm"), a step $-\eta R \cdot \mathbf{u}_ t / \lVert \mathbf{u}_ t \rVert_F$ to a point marked "Before Normalize", and an arc "Effective Step on Hypersphere".

## Slide 16 — Part 1: The noisy quadratic model

**How far can we push the ‘world is a quadratic’ view?**

Advantages of the quadratic view

- Many important quantities (i.e. optimal batch) are exactly solvable
- In convex world, quadratics are very useful to think about (i.e. preconditioning)

**We will go through a fairly influential paper that takes this approach**

**Paper screenshot** (title block): "Which Algorithmic Choices Matter at Which Batch Sizes? Insights From a Noisy Quadratic Model". Authors: Guodong Zhang (affiliations 1,2,3, asterisk), Lala Li (3), Zachary Nado (3), James Martens (4), Sushant Sachdeva (1), George E. Dahl (3), Christopher J. Shallue (3), Roger Grosse (1,2). Affiliations: 1 University of Toronto, 2 Vector Institute, 3 Google Research, Brain Team, 4 DeepMind.

## Slide 17 — Why NQM?

![Slide 17 — Why NQM?](../images/04-noisy-quadratic-model-momentum-weight-decay/slide-17.jpg)

**Surprisingly accurate predictions**

Caption under left chart: Batch vs LR on CIFAR

Caption under right chart: Number of steps needed (i.e. ’critical batch’)

Bottom: (dashed lines indicate theory predictions. theory predicts deviation from the line at large batch)

**Left chart.** x axis "Batch size", log base 2, ticks $2^4$ to $2^{13}$; y axis "Optimal (effective) LR", log base 2, ticks $2^{-6}$ to $2^4$. Two data series plus a black dashed theory line that runs straight from $2^{-5}$ at batch $2^4$ to $2^4$ at batch $2^{13}$. Approximate values (read by eye) of the LR at batch $2^4, 2^5, \ldots, 2^{13}$:

- Light green, "sgd": $2^{-5.0}$, $2^{-3.9}$, $2^{-3.2}$, $2^{-1.75}$, $2^{-2.35}$, $2^{-2.3}$, $2^{-2.1}$, $2^{-1.85}$, $2^{-3.45}$, $2^{-3.25}$. It follows the dashed line up to about $2^7$ and then plateaus and drops.
- Dark green, "heavy ball": $2^{-4.65}$, $2^{-3.75}$, $2^{-2.95}$, $2^{-1.55}$, $2^{-1.5}$, $2^{-0.9}$, $2^{1.0}$, $2^{0.5}$, $2^{2.1}$, $2^{1.8}$. It keeps rising with batch size, mostly below the dashed line at large batch.

**Right chart,** titled "Target Accuracy: 0.990". x axis "Batch size", log base 2, ticks $2^6$ to $2^{13}$; y axis "Steps to target", log base 2, ticks $2^9$ to $2^{16}$. Four data series and a black dotted straight line from $2^{15}$ at batch $2^6$ down to $2^9$ at batch $2^{12}$. This chart has no legend, so the series are identified only by colour. Approximate steps (read by eye):

| Series colour | $2^6$ | $2^7$ | $2^8$ | $2^9$ | $2^{10}$ | $2^{11}$ | $2^{12}$ | $2^{13}$ |
| ------------- | ----- | ----- | ----- | ----- | -------- | -------- | -------- | -------- |
| Blue | $2^{15.15}$ | $2^{14.45}$ | $2^{13.35}$ | $2^{12.35}$ | $2^{11.65}$ | $2^{10.9}$ | $2^{10.8}$ | $2^{10.55}$ |
| Dark green | $2^{15.3}$ | $2^{14.2}$ | $2^{13.2}$ | $2^{12.35}$ | $2^{11.6}$ | $2^{10.95}$ | $2^{10.65}$ | $2^{10.5}$ |
| Light green | $2^{15.2}$ | $2^{14.1}$ | $2^{13.2}$ | $2^{12.55}$ | $2^{12.0}$ | $2^{11.55}$ | (no point) | (no point) |
| Red | $2^{14.4}$ | $2^{13.55}$ | $2^{12.6}$ | $2^{11.7}$ | $2^{10.95}$ | $2^{10.3}$ | $2^{10.05}$ | $2^{9.97}$ |

## Slide 18 — Defining the NQM

**The objective function**

$$L(\theta) = \frac{1}{2} \theta^\top H \theta = \sum_i h_i \theta_i^2$$

(the second eq. is via diagonalization and change of variables. think of $h_i$ as eigvenvalues)

**The gradients**

$$g(\theta) = H\theta + \epsilon$$

$$\epsilon \sim N(0, C)$$

($C$ is assumed to be simultaneously diagonalizable with $H$)

**Batching**

$$\epsilon_B \sim N(0, C/B)$$

(Batching reduces the noise in our gradients via i.i.d averaging)

## Slide 19 — Dynamics under the NQM

![Slide 19 — Dynamics under the NQM](../images/04-noisy-quadratic-model-momentum-weight-decay/slide-19.jpg)

**The NQM assumptions mean coordinates are separable**

The dynamics are ‘simple’ and evolve as

$$\theta_i(t+1) = (1 - \alpha h_i)\theta_i(t) + \alpha \sqrt{c_i / B}\thinspace \epsilon_i$$

Expected risks converge rapidly (red) to a steady state (blue)

$$E\big[\ell\big(\theta_i(t)\big)\big] = (1 - \alpha h_i)^{2t} E\big[\ell\big(\theta_i(0)\big)\big] + (1 - (1 - \alpha h_i)^{2t}) \frac{\alpha c_i}{2B(2 - \alpha h_i)}$$

(The factor $(1 - \alpha h_i)^{2t}$ in the first term is red; the fraction is blue.)

**Figure:** the first frame of an animation. Upper part: three concentric elliptical contours with a "+" at the centre and one blue starting dot at upper left. Lower part: an empty plot with y axis "loss", log scale, ticks $10^{-3}$, $10^{-2}$, $10^{-1}$, $10^{0}$, and x axis "step", ticks 0 to 4000 in steps of 500. It holds only two horizontal dashed blue reference lines, at about $2.5 \times 10^{-2}$ (darker) and $2.5 \times 10^{-3}$ (lighter), read by eye; no data curve is drawn.

**Full animation** (from the deck's .pptx; the PDF holds only the first frame), at the last frame: the blue particles have collected in a cloud just to the left of the minimum, stretched along the steep direction and not at rest. In the loss plot, "steep" (dark blue) falls from about 1 to its steady state of about $2.5 \times 10^{-2}$ by about step 350 and stays there. "flat" (light blue) falls in a nearly straight line on the log scale, crosses the steep curve near step 1850, and is approaching its own lower steady state of about $2.5 \times 10^{-3}$ at step 4000. The dashed lines are the two steady states.

## Slide 20 — Batch size vs learning rate dynamics

![Slide 20 — Batch size vs learning rate dynamics](../images/04-noisy-quadratic-model-momentum-weight-decay/slide-20.jpg)

NQM predicts that up to a certain point, learning rate should go up *linearly* with batch

**Figure** (an animation frame labelled "B = 4"), two panels sharing the y axis "steps to target loss", log scale, ticks $10^4$, $10^5$, $10^6$, $10^7$:

- Left panel: x axis "learning rate α", log scale, ticks $10^{-3}$, $10^{-2}$, $10^{-1}$, $10^{0}$. One blue curve: about $1.4 \times 10^7$ steps at $\alpha = 10^{-3}$, falling to a minimum (marked with a dot) of about $1.5 \times 10^6$ at $\alpha \approx 1.4 \times 10^{-2}$, then shooting up vertically at about $1.7 \times 10^{-2}$. A dashed vertical line there is labelled "noise wall". A solid vertical line at $\alpha = 2$, with a shaded region to its right, is labelled "stability wall".
- Right panel: x axis "batch size B", log base 2, ticks $2^2$, $2^6$, $2^{10}$, $2^{14}$, $2^{18}$. One blue dot at $B = 2^2$, about $1.5 \times 10^6$ steps, with a grey dashed straight reference line descending from it to the bottom of the panel near $B = 2^{11}$.

**Full animation** (from the deck's .pptx; the PDF holds only the first frame), as B grows: the noise wall and the best learning rate move right together. At B = 97 the best learning rate is about 0.3, needing about $6 \times 10^4$ steps. At B = 1,911 the noise wall has reached the stability wall at $\alpha = 2$, and the best is about $9 \times 10^3$ steps. At the last frame, B = 262,144, the optimum sits at the stability wall with about $7 \times 10^3$ steps. In the right panel the curve follows the dashed straight line down until a dotted vertical line at about $B = 2^9$, then bends and goes flat.

But learning rate cannot go up forever! For a quadratic, 2/h is the max stable LR

After this point, batch shows rapidly diminishing returns (the ‘critical batch’)

## Slide 21 — Implications for momentum

**What happens to momentum SGD?**

Now consider the momentum update,

$$m_i(t+1) = \beta m_i(t) + h_i \theta_i(t) + \sqrt{c_i / B}\thinspace \epsilon_i,$$

$$\theta_i(t+1) = \theta_i(t) - \alpha m_i(t+1).$$

**We can derive the expected risk**

A boxed excerpt from the paper:

**Theorem 1.** Given a dimension index $i$, and $0 \le \beta \lt 1$ with $\beta \neq (1 - \sqrt{\alpha h_i} )^2$, the expected risk at time $t$ associated with that dimension satisfies the upper bound

$$\mathbb{E}\left[\ell(\theta_i(t))\right] \le \left( \frac{(r_1^{t+1} - r_2^{t+1}) - \beta(r_1^t - r_2^t))}{r_1 - r_2} \right)^2 \mathbb{E}\left[\ell(\theta_i(0))\right] + \frac{(1+\beta)\alpha c_i}{2B(2\beta + 2 - \alpha h_i)(1-\beta)}, \quad (6)$$

where $r_1$ and $r_2$ (with $r_1 \ge r_2$) are the two roots of the quadratic equation $x^2 - (1 - \alpha h_i + \beta)x + \beta = 0$.

## Slide 22 — Understanding momentum dynamics in NQM

![Slide 22 — Understanding momentum dynamics in NQM](../images/04-noisy-quadratic-model-momentum-weight-decay/slide-22.jpg)

**Overdamped vs Underdamped**

**Figure:** two contour sketches with elliptical contours, a "+" at the minimum and an orange trajectory starting at upper left.

- "overdamped": the path curves down and runs smoothly into the minimum without overshooting.
- "underdamped": the path swoops below the minimum, overshoots to the right and then oscillates in shrinking loops around the "+".

**Rate limiting by high curvature directions**

**Figure:** two charts of $\lvert \theta \rvert$ (log scale) against "step" (linear). Each has two series, a thick blue line and a thin orange line; this slide prints no legend for them (slide 24 uses the same colours and axes with a legend: orange "momentum, β = 0.9", blue "SGD, lr α/(1−β)"). Values read by eye, approximate.

- "steep" panel: x ticks 0, 50, 100, 150; y ticks $10^{-4}$ to $10^{0}$. Blue falls in a straight line from about 1 at step 0 to $10^{-4}$ at about step 95. Orange oscillates: dips to about $10^{-2}$ at step 24, peaks at about $2 \times 10^{-1}$ at step 37, dips near step 61, peaks at about $2 \times 10^{-2}$ at step 73, dips near step 98, peaks at about $3 \times 10^{-3}$ at step 110, dips near step 135, and is about $5 \times 10^{-4}$ at step 150.
- "flat" panel: x ticks 0 to 1200 in steps of 200; y ticks $10^{-1}$, $10^{0}$, $10^{1}$. Both series fall in nearly identical straight lines from about 4 at step 0 to about $4 \times 10^{-2}$ to $5 \times 10^{-2}$ at step 1200.

## Slide 23 — Damping, momentum, and convergence rates

![Slide 23 — Damping, momentum, and convergence rates](../images/04-noisy-quadratic-model-momentum-weight-decay/slide-23.jpg)

How does over vs underdamped affect convergence relative to plain SGD?

**Figure** (animation frame labelled "β = 0.00"), legend: orange "momentum", blue "SGD, lr α/(1−β)".

- Left panel: $\theta$ (ticks −1, 0, 1) against "step" (0 to 150 in steps of 25), linear. The orange and blue curves coincide, decaying from 1 at step 0 to about 0.37 at step 50, 0.13 at step 100 and 0.05 at step 150 (read by eye).
- Right panel: y "convergence rate", log scale, ticks $10^{-2}$, $10^{-1}$, $10^{0}$; x is β, ticks "β = 0", "0.9", "0.99". The region left of about β = 0.75 is labelled "overdamped"; the shaded region to the right is labelled "underdamped". One orange dot sits at β = 0 at about $2 \times 10^{-2}$. Dashed reference lines: one rising from that dot, labelled "αh/(1−β)"; one falling across the shaded region, labelled "1−√β"; and a vertical one at about β = 0.99, labelled at the top "α/(1−β) = 2/h".

**Full animation** (from the deck's .pptx; the PDF holds only the first frame), as β grows. At β = 0.74, the damping transition, momentum's convergence rate peaks at about 0.14, above the SGD curve at about 0.08. At β = 0.94, $\theta$ under momentum oscillates, with a first undershoot to about −0.5, and its rate has fallen to about 0.03 along the 1−√β line, while SGD at the matching learning rate converges within about 10 steps, at a rate of about 0.33. The two rates cross in between, at about β = 0.80, where both are about 0.1. At the last frame, β = 0.995, momentum oscillates with little decay (rate about $2.5 \times 10^{-3}$). The SGD curve rises along αh/(1−β) to a peak of about 1 near β = 0.98, then falls ever more steeply to nothing at β = 0.99, where α/(1−β) = 2/h, and diverges beyond it.

- Momentum has *fastest* convergence at the damping transition point
- In the overdamped case, there exists a LR that matches momentum’s convergence rate
- There is an upper limit to SGD LR due to the sharpness limit

(momentum acceleration allows optimizers to have higher effective LR than this limit)

## Slide 24 — Overdamped dynamics control the convergence

![Slide 24 — Overdamped dynamics control the convergence](../images/04-noisy-quadratic-model-momentum-weight-decay/slide-24.jpg)

The optimal momentum always has one overdamped coordinate

*If SGD w/ effective step is convergent, this matches momentum long-run*

**Figure** (first frame of an animation). Legend: orange "momentum, β = 0.9", blue "SGD, lr α/(1−β)". Upper part: elongated elliptical contours, a "+" at the minimum and one starting dot at upper left. Lower part: two empty charts of $\lvert \theta \rvert$ (log scale) against "step": "steep" (steps 0 to 150, $10^{-4}$ to $10^{0}$) and "flat" (steps 0 to 1200, $10^{-1}$ to $10^{1}$). No curves are drawn yet.

**Full animation** (from the deck's .pptx; the PDF holds only the first frame), at the last frame: both paths drop steeply and then run along the flat axis to the minimum, with momentum overshooting once in the steep direction. In the "steep" chart SGD falls in a straight line to $10^{-4}$ by about step 95, while momentum oscillates and is at about $5 \times 10^{-4}$ at step 150. In the "flat" chart the two lines almost coincide, falling from about 4 to about $4 \times 10^{-2}$ by step 1200. (Slide 22 shows the same two charts.)

## Slide 25 — Implications for momentum and batch

The slide repeats the boxed Theorem 1 of slide 21:

$$\mathbb{E}\left[\ell(\theta_i(t))\right] \le \left( \frac{(r_1^{t+1} - r_2^{t+1}) - \beta(r_1^t - r_2^t))}{r_1 - r_2} \right)^2 \mathbb{E}\left[\ell(\theta_i(0))\right] + \frac{(1+\beta)\alpha c_i}{2B(2\beta + 2 - \alpha h_i)(1-\beta)}, \quad (6)$$

with $0 \le \beta \lt 1$, $\beta \neq (1 - \sqrt{\alpha h_i} )^2$, and $r_1 \ge r_2$ the two roots of $x^2 - (1 - \alpha h_i + \beta)x + \beta = 0$.

1. **In the small batch case:**

   Irreducible error is large, and step size must be small to compensate.

   Larger effective step size for momentum is *counterproductive*

2. **In the large batch case:**

   Low irreducible error, large step size

   Sufficiently large momentum reaches unattainable effective step sizes

## Slide 26 — Empirical support for the large-batch-momentum view

![Slide 26 — Empirical support for the large-batch-momentum view](../images/04-noisy-quadratic-model-momentum-weight-decay/slide-26.jpg)

**At low batch sizes**: no benefit to momentum

**At large batch sizes:** significant gains from momentum (heavy ball) as well as other tricks

Two charts of "Steps to target" against batch size, both axes log base 2, each with a dotted straight reference line falling from the upper left. The legend is printed only in the right chart and its colours also apply to the left chart: "sgd" (light green), "heavy ball" (dark green), "adam w/o momentum" (light blue), "adam" (dark blue), "kfac w/o momentum" (light red), "kfac" (dark red). Values below are $\log_2$ of steps, read by eye and approximate.

**Left chart,** "(f) Transformer on LM1B", titled "Target cross entropy: 3.90". x "Batch Size", ticks $2^6$ to $2^{18}$ every two powers (data starts at $2^4$); y ticks $2^9$ to $2^{21}$ every two powers. Five series are visible (no "kfac w/o momentum" curve can be seen):

- sgd: 21.2 at $2^4$, 20 at $2^5$, 18.5 at $2^7$, 17.6 at $2^9$, 17.3 at $2^{11}$, 17.1 at $2^{13}$.
- heavy ball: 21.2 at $2^4$, 20 at $2^5$, 18.1 at $2^7$, 16.5 at $2^9$, 15.7 at $2^{11}$, 15.0 at $2^{13}$, 15.3 at $2^{15}$.
- adam w/o momentum: 14.8 at $2^{10}$, 13.3 at $2^{12}$, 12.3 at $2^{14}$, 12.15 at $2^{16}$.
- adam: 14.7 at $2^{10}$, 12.85 at $2^{12}$, 11.25 at $2^{14}$, 10.9 at $2^{16}$.
- kfac: 14.9 at $2^{10}$, 12.9 at $2^{12}$, 11.25 at $2^{14}$, 10.1 at $2^{16}$, 9.65 at $2^{18}$.

**Right chart,** "(c) ResNet8 on CIFAR10", titled "Target Accuracy: 0.800". x "Batch size", ticks $2^4$ to $2^{13}$; y ticks $2^8$ to $2^{17}$. Six series:

| Series | $2^4$ | $2^5$ | $2^6$ | $2^7$ | $2^8$ | $2^9$ | $2^{10}$ | $2^{11}$ | $2^{12}$ | $2^{13}$ |
| ------ | ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| sgd | 16.3 | 15.1 | 14.55 | 13.8 | 13.35 | 13.35 | 13.35 | 13.3 | 13.55 | 13.6 |
| heavy ball | 16.3 | 15.0 | 14.3 | 13.4 | 12.4 | 11.95 | 11.3 | 10.95 | 11.15 | 11.15 |
| adam w/o momentum | 15.8 | 15.1 | 14.05 | 13.5 | 13.15 | 12.7 | 12.7 | 12.75 | 12.6 | 12.75 |
| adam | 15.75 | 14.8 | 13.7 | 13.35 | 12.55 | 12.15 | 11.3 | 11.3 | 10.9 | 10.75 |
| kfac w/o momentum | 14.3 | 13.15 | 12.35 | 11.8 | 11.05 | 10.8 | 10.65 | 10.75 | 10.35 | 10.45 |
| kfac | 14.1 | 13.15 | 12.15 | 11.35 | 10.65 | 9.95 | 9.45 | 8.95 | 8.65 | 8.65 |

## Slide 27 — Other papers on momentum and batch size

![Slide 27 — Other papers on momentum and batch size](../images/04-noisy-quadratic-model-momentum-weight-decay/slide-27.jpg)

**Paper screenshot** (title block): "Small Batch Size Training for Language Models: When Vanilla SGD Works, and Why Gradient Accumulation Is Wasteful". Authors: Martin Marek (New York University, martin.m@nyu.edu), Sanae Lotfi (New York University), Aditya Somasundaram (Columbia University), Andrew Gordon Wilson (New York University), Micah Goldblum (Columbia University).

**Lower-left chart,** captioned "(a) Large batches require more sophisticated optimizers". y "FineWeb Edu loss", linear, ticks 3.6 to 5.0 in steps of 0.2; x "Batch size", log scale, ticks 1, 4, 16, 64, 256, 1024, 4096. Four series (values read by eye):

| Series | 1 | 4 | 16 | 64 | 256 | 1024 | 4096 |
| ------ | - | - | -- | -- | --- | ---- | ---- |
| SGD (blue) | 3.80 | 4.14 | 4.60 | 5.06 | off chart | off chart | off chart |
| Adafactor (orange) | 3.69 | 3.70 | 3.74 | 3.79 | 3.94 | 4.56 | off chart |
| Adam (green) | 3.70 | 3.72 | 3.75 | 3.74 | 3.76 | 3.99 | 5.10 |
| Muon (red) | 3.66 | 3.67 | 3.69 | 3.69 | 3.73 | 3.82 | 4.32 |

**Right charts** (two panels of "Validation loss" against "Training tokens"), with a shared legend of five series: "Adam BS=1 $\beta_2 = 0.95$" (purple), "SGD BS=1" (orange), "AdamW BS=512 $\beta_2 = 0.95$" (blue), "Adafactor BS=1 $\beta_2 = 0.9999$" (red), "Adam BS=1 $\beta_2 = 0.9999$" (green). Values read by eye from noisy curves.

- "GPT-3 (1.3B)": x 0 to 10B, y ticks 2.8 to 4.0. Purple: about 3.62 at 5B, 3.47 at 10B. Orange (with tall spikes early on): about 3.17 at 5B, 3.0 at 10B. Blue: about 3.14 at 5B, 2.97 at 10B. Red: about 3.4 at 1B, 2.98 at 5B, 2.81 at 10B. Green: about 3.35 at 1B, 2.93 at 5B, 2.81 at 10B.
- "GPT-2 (124M)": x 0 to 2.5B, y ticks 3.4 to 4.8. At 0.5B, 1B and 2.5B respectively: purple 4.72, 4.59, 4.41; orange 4.0, 3.73, 3.53; blue 3.98, 3.68, 3.41; red 3.84, 3.62, 3.37; green 3.81, 3.61, 3.39.

Figure caption: "Figure 6: **Vanilla SGD performs competitively at larger model scales with minimal tuning.** We train GPT-3 (1.3B) and GPT-2 (124M) on FineWeb and compare validation loss across optimizers. **Left:** For GPT-3 (1.3B), vanilla SGD with batch size 1 and no momentum performs on par with the AdamW configuration from Brown et al. [1], despite having no optimizer state. Our proposed $\beta_2$ scaling rule improves Adam’s performance at small batch sizes and outperforms the baseline. **Right:** After tuning the learning rate of each optimizer on GPT-2 (124M), Adam and Adafactor at batch size 1 match the performance of AdamW at batch size 512, while SGD performs slightly worse."

## Slide 28 — NQM and preconditioning

Recall that preconditioned gradient descent for the NQM follows

$$\boldsymbol{\theta}(t+1) = \boldsymbol{\theta}(t) - \alpha \mathbf{P}^{-1} \left[ \mathbf{H}\boldsymbol{\theta} + \boldsymbol{\epsilon} \right]$$

The NQM authors study a very simple model of weak preconditioning, $P = H^p$

This is nice since it immediately gives a simple form of the risk

$$\mathbb{E}\left[\mathcal{L}(\boldsymbol{\theta}(t))\right] \le \sum_{i=1}^{d} (1 - \alpha h_i^{(1-p)} )^{2t}\thinspace \mathbb{E}\left[\ell(\theta_i(0))\right] + \sum_{i=1}^{d} \frac{\alpha c_i h_i^{-p}}{2B(2 - \alpha h_i^{1-p} )}.$$

Notice how the first term decreases with higher p (up to 1.0), the second term increases.

## Slide 29 — Comparisons on a range of optimizers

The same two charts as slide 26, "(f) Transformer on LM1B" (target cross entropy 3.90) and "(c) ResNet8 on CIFAR10" (target accuracy 0.800); see slide 26 for the series and values.

**At low batch:** no benefits to Adam vs others

**At large batch sizes:** significant gains from Adam (and KFAC)

## Slide 30 — Other NQM stuff.

![Slide 30 — Other NQM stuff.](../images/04-noisy-quadratic-model-momentum-weight-decay/slide-30.jpg)

Recent extensions on using NQM style methods for scaling laws (li et al)

**Figure** with four panels. Shared legend: dots "LLM (Ground Truth)", lines "Model Prediction", blue "Train", red "Holdout". y axis "Loss" is log scale; all values are read by eye.

- "(a) Chinchilla IsoFLOP (Model Size)": x "Model Size (N)", log, ticks $10^5$, $10^7$, $10^9$; y ticks $2 \times 10^0$, $3 \times 10^0$, $4 \times 10^0$. Blue dots and fitted U-shaped curves for four compute levels (labelled "59 PF" at the largest) follow each other closely. Red holdout dots (labelled "60500 PF") fall in three groups, the lowest with its minimum near loss 2.0. The three red predicted curves are much shallower and lie above nearly all the dots, at about 2.3 to 2.5.
- "(b) NQS IsoFLOP (Model Size)": same axes. The blue curves fit reasonably (less tightly at the smallest compute), and the red U-shaped curves pass close to the red holdout dots, reaching about 2.0.
- "(c) Chinchilla IsoFLOP (Batch Size)": x "Batch Size (B)", log, ticks $10^2$, $10^4$, $10^6$; y ticks $3 \times 10^0$ to $6 \times 10^0$. Dots rise with batch size, but every prediction is a horizontal line (blue at about 3.85, 3.3, 3.0 and 2.8, the last labelled "59 PF"; red at about 2.74 and 2.68, labelled "950 PF").
- "(d) NQS IsoFLOP (Batch Size)": same axes. The predicted curves rise with batch size and follow the dots, blue ("59 PF") closely except at the smallest batches of the lowest compute level, where the prediction is too low, and red ("950 PF") somewhat above the holdout dots.

## Slide 31 — Limits of convex, quadratics

![Slide 31 — Limits of convex, quadratics](../images/04-noisy-quadratic-model-momentum-weight-decay/slide-31.jpg)

But… don’t trust quadratics blindly! *Lots* of deep learning is not like quadratics

**Chart** titled "Fully-connected net on CIFAR-10 5k subset". y "train loss", linear, ticks 1 and 2; the x axis has no label or ticks. Four series, all starting at about 2.3 (read by eye; horizontal positions are given as a fraction of the plot width):

- Blue, $\eta = 2/20$: falls fastest, with many large spikes (some back up to about 1.5), ending near 0.1 at about 0.3 of the width.
- Orange, $\eta = 2/50$: smooth at first, then frequent spikes, ending near 0.15 at about 0.5.
- Green, $\eta = 2/80$: smooth to about 1.0, then small spikes, ending near 0.2 at about 0.72.
- Red, $\eta = 2/110$: the smoothest and slowest, with a few small bumps late on, ending near 0.2 at about 0.96.

Why do high learning rate, batch gradient descent trajectories show noise-like patterns?

We will cover many of these subtleties later..

## Slide 32 — Recap: NQM

The noisy quadratic model is very useful for thinking about optimization

Three blue boxes:

- Very convenient model for solving various properties analytically
- Good rough intuition for when momentum or preconditioning helps
- But, we know the world isn’t quadratic. Knowing the ‘right’ model and limits are key

## Slide 33 — Part 2: Norms, weight decay, hyperball

![Slide 33 — Part 2: Norms, weight decay, hyperball](../images/04-noisy-quadratic-model-momentum-weight-decay/slide-33.jpg)

In quiz 1, we’ve already seen some fun norm effects..

**Chart:** y "Global parameter L2", linear, ticks 200 to 1600 in steps of 200; x "Optimizer step", ticks 0 to 8000 in steps of 2000 (data runs to about 9400). Four series, all starting at about 250, with no legend (values read by eye):

- Green (diamonds): about 840 at step 2600, 1270 at 5800, 1640 at the end; still rising.
- Blue (squares): about 770 at 2800, 940 at 6400, levelling at about 960.
- Cyan (triangles): about 640 at 3100, 740 at 6800, 780 at the end.
- Purple (circles): peaks at about 575 near step 4000, then declines to about 525.

**We know that norms (in our transformer model organism) tend to grow over time.**

1. Why?
2. Who cares?

## Slide 34 — Preliminaries: Norm invariance in transformers

![Slide 34 — Preliminaries: Norm invariance in transformers](../images/04-noisy-quadratic-model-momentum-weight-decay/slide-34.jpg)

Transformers have many *norm invariant* parts

Recall the rmsnorm operation

$$Norm(x) = \frac{x}{\sqrt{\lvert\lvert x \rvert\rvert_2^2 + \epsilon}}\thinspace \gamma$$

This operation (nearly) kills the norm of x

If we have

$$Loss(Norm(Ax))$$

The loss is *scale invariant* to the scale of A

**Figure** (captioned "Figure from Xiong 2020"): two Transformer block diagrams, each running upward from $x_l$ to $x_{l+1}$ along a residual stream.

- Left (post-norm): Multi-Head Attention branches off and is merged by "addition", then "Layer Norm" on the main stream; then FFN, "addition", and another "Layer Norm" on the main stream.
- Right (pre-norm): "Layer Norm" then "Multi-Head Attention" on the side branch, merged by "addition"; then "Layer Norm" and "FFN" on a side branch, merged by "addition". No norm sits on the main stream.

## Slide 35 — Norm drift in norm invariant models

![Slide 35 — Norm drift in norm invariant models](../images/04-noisy-quadratic-model-momentum-weight-decay/slide-35.png)

**For norm invariant weights, we might expect the following..**

- Gradients are tangent to the current norm (or approx. for approx. invariant)
- This increases the norm, with higher LR increasing the norm more
- Weight decay pulls it back, with a dynamic equilibrium

**Diagram:** a dashed circle centred at "0", labelled $\lVert \mathbf{W}_ \infty \rVert \propto \sqrt{\frac{\eta}{\lambda}}$, "Equilibrium Weight Norm". A blue vector $\mathbf{W}_ t$ reaches the circle. A short red arrow $-\eta \lambda \mathbf{W}_ t$ pulls its tip inward. From there a green arrow $-\eta \mathbf{u}_ t$ goes nearly tangentially to the point $\mathbf{W}_ {t+1}$ outside the circle. A dark red dashed line is labelled "Combined Update $(-\eta \mathbf{u}_ t - \eta \lambda \mathbf{W}_ t)$". A dashed line from 0 to $\mathbf{W}_ {t+1}$ crosses the circle at $\hat{\mathbf{W}}_ {t+1}$, and a black arc is labelled "Effective Step $\eta_{\mathrm{eff}} \approx \frac{\eta}{\lVert \mathbf{W} \rVert} \propto \sqrt{\eta \lambda}$".

Source printed at bottom right: https://whenwen.github.io/wd_blog/public/weight-decay-part-2.html

## Slide 36 — Norm drift in the toy case

![Slide 36 — Norm drift in the toy case](../images/04-noisy-quadratic-model-momentum-weight-decay/slide-36.jpg)

We can see this in a simple, 2D norm invariant loss

**Figure** (first frame of an animation), two panels:

- Left: a 2D plane with grey rays through a black dot at the origin, a dashed circle around the origin, a dashed vertical ray upward, and three starting points: a dark blue dot far out at upper left, and an orange dot and a light blue dot just below the origin, inside the circle.
- Right: an empty plot of $\lVert w \rVert$ (ticks 0, 1, 2) against "step" (ticks 0, 2000, 4000), with a horizontal dashed reference line at 1 labelled

$$r^\ast = \left( \frac{\eta G^2}{2\lambda} \right)^{1/4}$$

**Full animation** (from the deck's .pptx; the PDF holds only the first frame), at the last frame: the light and dark blue dots have both reached the dashed equilibrium circle and jitter along it near the vertical ray. The orange dot jitters around the same direction at about twice that radius. In the norm plot, the two blue curves are labelled "WD" and the orange one "no WD". Light blue rises from about 0.25 and reaches 1 by about step 800; dark blue falls from 2 and gets there by about step 1300; both stay there. Orange rises from about 0.25, passes 1 near step 250, and is at about 2.0 and still rising at step 4000.

## Slide 37 — Do we care if the norm drifts?

![Slide 37 — Do we care if the norm drifts?](../images/04-noisy-quadratic-model-momentum-weight-decay/slide-37.jpg)

**Who cares if the norm drifts?**

Larger norm leads to smaller gradients

Effective step size $\frac{\eta}{\lvert\lvert \theta \rvert\rvert_2^2}$ decays, and is uncontrolled

**Left chart:** the "Global parameter L2" against "Optimizer step" chart of slide 33 (green rising to about 1640, blue levelling near 960, cyan about 780, purple about 525).

**Right chart:** y "Pre-clip gradient L2", log scale, ticks $10^{-1}$, $10^{0}$, $10^{1}$; x "Optimizer step", ticks 0 to 8000. Four series in the same colours, falling steeply from about 1 to 1.5 at the start and then flattening. Late in training (read by eye) the order is the reverse of the norm chart: purple about 0.13 (highest), cyan about 0.11 (with a spike near step 7300), blue about 0.072, green about 0.057 (lowest).

$$\hat{\boldsymbol{\theta}}_ l^{t+1} \leftarrow \hat{\boldsymbol{\theta}}_ l^{t} - \eta \lVert \boldsymbol{\theta}_ l^{t} \rVert_2^{-2} (\mathbf{I} - \hat{\boldsymbol{\theta}}_ l^{t} \hat{\boldsymbol{\theta}}_ l^{t\thinspace \top}) \nabla_{\boldsymbol{\theta}_ l} \mathcal{L}(\hat{\boldsymbol{\theta}}^{t}) + O(\eta^2). \quad (9)$$

From: Guodong et al https://openreview.net/pdf?id=B1lz-3Rct7

## Slide 38 — Back to our toy case

![Slide 38 — Back to our toy case](../images/04-noisy-quadratic-model-momentum-weight-decay/slide-38.jpg)

How does the ‘effective’ learning rate change in our toy example?

**Figure** (first frame of an animation):

- Left: the ray diagram of slide 36 with a much smaller dashed circle, a dark blue dot at upper left and a light blue dot just outside the circle at lower right.
- Right: three stacked plots against "step" (ticks 0, 2000, 4000). "lr": a grey schedule curve that warms up linearly to a peak at about step 400 and then decays smoothly to zero at 4000. "effective lr": a dashed curve that rises concavely to a peak at about step 400 and decays to zero. $\lVert w \rVert$ (ticks 0, 1): a dashed curve that rises to 1 at about step 400, stays high, and drops to 0 at step 4000; a black dot at step 0 sits at about 0.22. It is labelled

$$r^\ast(t) = \left( \frac{\eta_t G^2}{2\lambda} \right)^{1/4}$$

**Full animation** (from the deck's .pptx; the PDF holds only the first frame), at the last frame: the light and dark blue dots lie next to each other, one on each side of the vertical ray. In the norm plot, dark blue falls from about 1.6 and light blue rises from about 0.3; they meet the dashed equilibrium at about 1 near step 1000, then lag above it as it drops, ending at about 0.8 while the target goes to 0. In the "effective lr" plot, light blue spikes to about twice the dashed target early on and dark blue starts below it; both then run slightly below the dashed target until the end.

## Slide 39 — Revisiting weight decay

![Slide 39 — Revisiting weight decay](../images/04-noisy-quadratic-model-momentum-weight-decay/slide-39.jpg)

**Other views: Defazio 2025**

- Ratio of gradient to weight should equilibrate to $\Theta\left( \sqrt{\dfrac{2\lambda}{\alpha}} \right)$.
- Vary weight decay over time as $\lambda_t = \dfrac{\lambda \alpha_t}{\alpha_{max}}$ to keep the ratio constant

**Left:** the weight-norm equilibrium diagram of slide 35.

**Top-right chart:** y "|gradient|/|weight|", log scale, ticks $10^{-2}$, $10^{-1}$; x "Run progress", 0% to 100%. Many thin purple curves (not individually labelled) start between about $4 \times 10^{-3}$ and $4 \times 10^{-2}$, with one starting near $10^{-1}$, and all converge by about 60% of the run onto a dark red dash-dot reference line, "Theoretical steady state", at about $4.5 \times 10^{-2}$.

**Bottom-right chart:** y "Gradient Norm", linear, 0.00 to 0.25; x "Tokens (B)", 0 to 200. One noisy grey series: about 0.07 at the start, about 0.08 to 0.09 up to 100B, about 0.10 at 125B, 0.12 at 150B and about 0.17 near 185B, ending about 0.16; a few spikes go off the top (near 125B and 184B).

## Slide 40 — Evidence for this view

![Slide 40 — Evidence for this view](../images/04-noisy-quadratic-model-momentum-weight-decay/slide-40.jpg)

**Left:** heading "LR and WD jointly control norm", credit "van Laarhoven 2017". A heatmap captioned "(b) ADAM": x "regularization (λ)", log, $10^{-5}$ to $10^{0}$; y "learning rate (η)", log, $10^{-4}$ to $10^{0}$; colour bar log scale from $10^{-1}$ (black) to $10^{2}$ (white). The plotted quantity is not named on the slide (the heading indicates the norm). Values are high (pale) at small λ with large η, and lowest (near black) at the largest λ with η up to about $10^{-2}$. The top row, the largest η, is pale at every λ.

**Middle:** heading "WD manipulates effective LR", credit "Guodong et al 2019". y "effective lr", log, $10^{-7}$ to $10^{-3}$; x "epoch", 0 to 200. Two series, each with step drops at epochs 60, 120 and 180 (read by eye):

- Red, "w/o weight decay": decays from about $1.5 \times 10^{-3}$ to $1.7 \times 10^{-4}$ before epoch 60; then flat at about $1.7 \times 10^{-5}$, $1.7 \times 10^{-6}$ and $1.7 \times 10^{-7}$.
- Blue, "w weight decay": about $2 \times 10^{-3}$ before epoch 60; after the drop to $2 \times 10^{-4}$ it recovers to about $6 \times 10^{-4}$; then about $6 \times 10^{-5}$ rising to $9 \times 10^{-5}$; then about $9 \times 10^{-6}$. It stays above the red curve after the start.

**Right:** heading "WD improves loss in one pass SGD", credit "D’Angelo et al 2024". y "Training loss", linear, 3.3 to 3.7; x "Iteration", 10000 to 50000. Seven series in the legend: solid $\lambda_{WD} = 0.0$ (red), $0.1$ (green), $0.3$ (blue); dotted " $\lambda_{WD} = 0.0$, ELR of $\lambda_{WD} = 0.1$, bf16" (green) and "… of $\lambda_{WD} = 0.3$, bf16" (blue); dashed "… of $\lambda_{WD} = 0.1$, fp32" (green) and "… of $\lambda_{WD} = 0.3$, fp32" (blue). Read by eye:

- Red solid: about 3.64 at 10000, 3.47 at 20000, 3.39 at 30000, 3.32 at 40000, 3.30 at 50000.
- Green solid and green dashed: close together, about 3.64 at 10000, 3.50 at 20000, 3.40 at 30000, 3.32 at 40000, 3.28 to 3.29 at 50000.
- Blue solid and blue dashed: close together, about 3.69 at 10000, 3.57 at 20000, 3.46 at 30000, 3.35 at 40000, 3.29 at 50000.
- Green dotted and blue dotted (bf16): follow the others and then shoot vertically off the chart, blue near iteration 18000 and green near 31000.

The λ = 0.0 run has the lowest loss until about iteration 36000. From about 40000 the λ = 0.1 run is lowest, and from about 46000 the λ = 0.0 run is the highest of the three, by about 0.01 to 0.02.

N.b. Weight decay has other impacts, like regularizing the jacobian norm

## Slide 41 — Designing a new optimizer

What might we do to deal with this annoying weight decay and LR coupling?

**Screenshot** of a slide from another course (footer "NNTD (UofT)", "CSC2541-Lec5", "38 / 52"), headed "Implicit Learning Rate Decay":

Counteracting the implicit LR effect:

- Exponentially increasing LR schedule (Li and Arora, 2020)
- Use weight decay (up next!)
- Explicitly normalize each $\mathbf{w}_ j$ to unit norm (this item and its two sub-items are highlighted in yellow)
  - Then the effective LR is just $\alpha$
  - This is not common practice, but I expect it could eliminate a lot of experimental confounds

Sounds a bit silly… but is it?

## Slide 42 — Subtleties

![Slide 42 — Subtleties](../images/04-noisy-quadratic-model-momentum-weight-decay/slide-42.jpg)

We don’t literally want a norm-constrained model..

Three annotations with blue arrows point into the first diagram:

- "The output norm = confidence", pointing to the "Linear (Output Embedding)" layer.
- "Norm the norm?", pointing to the final "Norm" layer.
- "Embedding norms useful?", pointing to the "Token Embedding" layer.

**Diagram (centre):** a Transformer language model from bottom to top: "Inputs", "Token Embedding", "Transformer Block" … "Transformer Block" (bracketed "num_layers Transformer Blocks"), "Norm", "Linear (Output Embedding)", "Softmax", "Output Probabilities".

**Diagram (right):** the inside of one block, from "Input tensor with shape (batch_size, seq_len, d_model)" to "Output tensor with shape (batch_size, seq_len, d_model)": "Norm", then "Causal Multi-Head Self-Attention w/ RoPE", then "Add" with the residual; "Norm", then "Position-Wise Feed-Forward", then "Add".

Normalize the ‘internal’ weights (MLP and attention weights)

## Slide 43 — Hyperball

**Paper title block** (top right): "Fantastic Pretraining Optimizers and Where to Find Them II: Hyperball Optimization", by Kaiyue Wen, Xingyu Dang, Kaifeng Lyu, Tengyu Ma and Percy Liang (kaiyuew@stanford.edu, xingyu.dang@princeton.edu, klyu@mail.tsinghua.edu.cn, tengyuma@stanford.edu, pliang@cs.stanford.edu).

**Algorithm box:** "**Algorithm 1** Hyperball wrapper for a parameter matrix $W$"

1. **Input:** parameter matrix $W_t$, base optimizer $\mathcal{O}$, optimizer state $\mathcal{S}_ t$, radius $R$, schedule $\lbrace \eta_t \rbrace$
2. Compute base optimizer update $u_t, S_{t+1} \leftarrow \mathcal{O}(\nabla_{W_t} L(W_t), \mathcal{S}_ t)$
3. Set normalized update direction $\widehat{u}_ t \leftarrow \mathrm{Normalize}(u_t)$
4. Take unprojected step $\widetilde{W}_ {t+1} \leftarrow W_t - \eta_t\thinspace R\thinspace \widehat{u}_ t$
5. Project to radius $R$: $W_{t+1} \leftarrow R \cdot \mathrm{Normalize}\left( \widetilde{W}_ {t+1} \right)$

**We can ‘wrap’ any optimizer with a norm-invariance aware wrapper**

- Project our updates to be unit norm (line 3)
- Update, scaling up to norm R and using step size eta
- Project the resulting parameter back to norm R

As a reasonable default, set $R = \lvert\lvert W_0 \rvert\rvert_F$

## Slide 44 — Many successful related ideas,

Four headings, each over a paper title block:

- **Reparametrization**: "Weight Normalization: A Simple Reparameterization to Accelerate Training of Deep Neural Networks", Tim Salimans and Diederik P. Kingma (OpenAI; tim@openai.com, dpkingma@openai.com).
- **Columnwise weight norm / Activation norm**: "nGPT: Normalized Transformer with Representation Learning on the Hypersphere", Ilya Loshchilov, Cheng-Ping Hsieh, Simeng Sun & Boris Ginsburg (NVIDIA; {iloshchilov,chsieh,simengs,bginsburg}@nvidia.com).
- **Gradient descent on a Stiefel manifold (vs spherical)**: "Modular Manifolds", Jeremy Bernstein, Sep 26, 2025, with a graphic of three cubes, seen corner-on and drawn in small digits (green, dark blue, light blue).
- **Ball projection (like hyperball)**: "Controlled LLM Training on Spectral Sphere", Tian Xie, Haoming Luo, Haoyu Tang, Yiwen Hu, Jason Klein Liu, Qingnan Ren, Yang Wang, Wayne Xin Zhao, Rui Yan, Bing Su, Chong Luo, Baining Guo (Microsoft Research Asia, Renmin University, Wuhan University, IQuest Research). "Project Page: Spectral-Sphere-Optimizer".

## Slide 45 — How does it work?

![Slide 45 — How does it work?](../images/04-noisy-quadratic-model-momentum-weight-decay/slide-45.jpg)

Three charts (values read by eye).

**"Speedrun final loss":** y "Final C4/en loss", linear, 3.0 to 3.8; x "Model size": 130M, 300M, 520M, 1.2B. Four series:

| Series | 130M | 300M | 520M | 1.2B |
| ------ | ---- | ---- | ---- | ---- |
| MuonH (dark blue) | 3.78 | 3.43 | 3.21 | 3.015 |
| MuonW (light blue) | 3.79 | 3.44 | 3.215 | 3.04 |
| AdamH (red) | 3.83 | 3.46 | 3.235 | 3.03 |
| AdamW (pink) | 3.855 | 3.475 | 3.245 | 3.055 |

**"Value Projection Norm (8B model)":** y "Norm", linear, ticks 50 to 200; x "Training step (k)", 0 to about 38. Two series, coloured as in the next chart's legend. Blue (MuonH) stays flat at about 32. Orange (AdamW) starts at about 32, rises to about 190 at 10k and 227 at 20k, peaks at about 240 near 31k, and falls to about 216.

**"Evaluation Loss (8B model)":** y "Loss", linear, 2.5 to 3.0; x "Training step (k)", 0 to about 38. Two series:

- Blue, "MuonH": about 2.97 at 10k, 2.79 at 20k, 2.57 at 30k, 2.49 at the end.
- Orange, "AdamW": about 2.74 at 10k, 2.66 at 20k, 2.64 at 30k, 2.53 at the end. It is below MuonH until the curves cross near 26k.

**Pretty good! Lower loss and norm control by construction [From Wen et al ‘26]**

## Slide 46 — Hyperparameter transfer

![Slide 46 — Hyperparameter transfer](../images/04-noisy-quadratic-model-momentum-weight-decay/slide-46.jpg)

**Figure from a paper:** four panels, "AdamW", "AdamH", "MuonW", "MuonH". Each plots "Validation loss" (ticks 3.75 to 4.50) against "Learning rate" (log scale, ticks 2.5e-3, 5e-3, 1e-2, 2e-2). Eight series, coloured from dark purple to yellow: 4, 8, 16, 32, 64, 128, 256 and 512 layers. The curves are nearly flat and stacked by depth, at about 4.55, 4.40, 4.27, 4.16, 4.04, 3.93, 3.84 and 3.76 respectively. Stars mark each curve's "best loss" and a dashed line, "best per scale", joins them. Best learning rates, read by eye:

| Optimizer | 4 | 8 | 16 | 32 | 64 | 128 | 256 | 512 layers |
| --------- | - | - | -- | -- | -- | --- | --- | ---------- |
| AdamW | 1e-2 | 1.4e-2 | 7e-3 | 1e-2 | 7e-3 | 1e-2 | 5e-3 | 5e-3 |
| AdamH | 1e-2 | 1.4e-2 | 1e-2 | 1e-2 | 1e-2 | 1e-2 | 1e-2 | 1e-2 |
| MuonW | 2e-2 | 2e-2 | 5e-3 | 5e-3 | 5e-3 | 5e-3 | 5e-3 | 5e-3 |
| MuonH | 1e-2 | 1e-2 | 1e-2 | 1e-2 | 1e-2 | 1e-2 | 7e-3 | 7e-3 |

Caption: "Figure 5: Depth scaling at fixed $d = 128$, 10B tokens per run. Each curve shows final validation loss versus learning rate for a given depth. Stars mark the best learning rate. Hyperball variants reduce the optimal learning rate drift across $L \in [4, 512]$ to $\approx 1.4\times$, versus 2–4× for AdamW and MuonW."

**Hyperball might also improve hyperparameter transfer**

(You will try this in your assignment)

## Slide 47 — Some corroborating evidence

![Slide 47 — Some corroborating evidence](../images/04-noisy-quadratic-model-momentum-weight-decay/slide-47.jpg)

**Paper title block** (top right): "Improving Neural Network Training by Decoupling the Magnitude and Direction of Weight Vectors", by Alexander Hägele, Alejandro Hernández-Cano, Atli Kosson and Martin Jaggi (Machine Learning and Optimization Lab, EPFL).

Three charts (values read by eye).

**"LR Sweep (181M, 25BT w/ 50k iters)":** y "Loss", 2.87 to 2.93; x "Matrix LR (centered per series)", log base 2, ticks $2^{-1}$, $2^{0}$, $2^{1}$. Six series, with a triangle marking the value at $2^{0}$. Points below are at $2^{-1.5}$, $2^{-1}$, $2^{-0.5}$, $2^{0}$, $2^{0.5}$, $2^{1}$; "–" means no point.

| Series | $2^{-1.5}$ | $2^{-1}$ | $2^{-0.5}$ | $2^{0}$ | $2^{0.5}$ | $2^{1}$ |
| ------ | ---- | ---- | ---- | ---- | ---- | ---- |
| AdamW (light blue, dashed) | 2.918 | 2.913 | 2.906 | 2.906 | – | 2.915 |
| Adam on Sphere, no gains (blue) | 2.932 | 2.909 | 2.900 | 2.889 | 2.893 | – |
| AdamMD (ours) (dark blue) | 2.928 | 2.905 | 2.892 | 2.887 | 2.891 | – |
| Muon (light orange, dashed) | 2.897 | 2.890 | 2.887 | 2.887 | 2.892 | 2.893 |
| Muon on Sphere, no gains (orange) | 2.923 | 2.905 | 2.893 | 2.885 | 2.886 | 2.888 |
| MuonMD (ours) (red) | 2.903 | 2.886 | 2.875 | 2.871 | 2.884 | – |

**"Scaling Laws w/ MoEs":** y "Loss", 2.4 to 3.0; x "Compute (FLOPs, 6ND, non-embed N)", log, ticks $5 \cdot 10^{18}$, $10^{19}$, $5 \cdot 10^{19}$, $10^{20}$. Marker size denotes model: 1.2B-270M-A, 2.5B-420M-A, 4.1B-580M-A, 6.7B-810M-A. Three fitted straight lines from compute about $3 \times 10^{18}$ to $1.1 \times 10^{20}$: AdamW (blue) from about 2.98 to 2.49; Muon (orange) from 2.91 to 2.45; MuonMD (ours) (red) from 2.87 to 2.42. A dotted horizontal line, "@ L=2.64 vs AdamW", is annotated "2.01×" at the MuonMD line and "1.55×" at the Muon line.

**"Width Transfer (MuonMD)":** y "Loss", 2.5 to 2.9; x "Matrix LR (absolute) (×10^-3)", ticks $2^{1.5}$ to $2^{4}$ in half powers. Five series, triangle at each best LR: d=512 (181M), about 2.92 falling to 2.87, best at $2^{3.5}$; d=768 (308M), about 2.72 at best; d=1024 (457M), about 2.63; d=1536 (827M), about 2.51; d=2048 (1.29B), about 2.43. The last four are best at $2^{3}$.

Experiments roughly line up with hyperball (plus some new stuff)

Also interesting evidence that frobenius norm (sphere projection) is the best norm

## Slide 48 — Optimizer architecture codesign

![Slide 48 — Optimizer architecture codesign](../images/04-noisy-quadratic-model-momentum-weight-decay/slide-48.jpg)

A two-way cycle drawn with two curved blue arrows:

- The top arrow, "Momentum and preconditioner design", runs from "Architecture and model constraints" (right) to "Optimization dynamics" (left).
- The bottom arrow, "Unit norm to control ‘effective LR’", runs from "Optimization dynamics" back to "Architecture and model constraints".

Under "Optimization dynamics" is the effective-lr-against-epoch chart of slide 40 ("w/o weight decay" in red, "w weight decay" in blue). Under "Architecture and model constraints" is the weight-norm equilibrium diagram of slide 35.

## Slide 49 — Recap: Norms

The quiz question we gave you has suprising implications!

Three blue boxes:

- In one-pass regimes, weight decay controls ‘effective LR’
- Having the effective LR drift uncontrollably is often not ideal
- Precise control over the norms (and therefore LR) can be very useful

## Slide 50 — Conclusion

Optimization (and deep learning) is complicated!

Two blue boxes:

- Theory intuitions can be useful! NQM is a workhorse for training dynamics
- Mental models (i.e. quadratics) have limited scope. Knowing when they apply is subtle

**From Roger Grosse’s Toronto lectures on deep learning training dynamics..**

Quoted excerpt:

- Much of what makes science challenging is determining what observations deserve to be studied as a single phenomenon.
  - The pipeline of “practitioners notice things, then theorists explain them” doesn’t really work. You need a good mental model of what’s going on even to know what experiments to run.
