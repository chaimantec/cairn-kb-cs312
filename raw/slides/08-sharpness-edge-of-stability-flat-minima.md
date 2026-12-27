---
title: "Lecture 6 — Sharpness, Edge of Stability & Flat Minima (slide deck)"
lecture: 6
slides: 70
source_pdf: https://deep-learning-alchemy.github.io/assets/slides/lecture_06.pdf
numbering: "the deck prints no slide numbers; slide N = PDF page N (1-70)"
animations: "Slides 4, 5, 7-11, 16, 18, 23-26, 28, 36-40, 42, 45 and 48-50 hold animations. The course's PDF shows only their first frame; the figure descriptions below use the finished animation from the course's .pptx."
figure_audit: "Transcribed by Claude Sonnet 5.6. Claude Opus 5.6 compared all 70 slides with page renders on 2026-12-27, the image equations and the charts and tables of slides 31-33, 52, 54, 59, 60, 62, 64 and 66-68 at higher zoom, and the 26 animations with their first, middle and last frames; a script found no printed word missing. One chart value was corrected (slide 52). Values not printed on a chart are read by eye and approximate."
images: "37 slides are rendered and shown under their headings (4-12, 16, 18, 19, 23-28, 33, 36-40, 42, 45, 48-50, 54, 59, 60, 62-64, 67 and 68). The animated ones show the finished frame. Not rendered: title and text-only slides (1-3, 13, 29, 30, 34, 35, 43, 46, 47, 55-58, 65, 69, 70); slides 14, 15, 17, 20-22, 41, 44 and 51, whose equations are transcribed exactly below; slides 61 and 66, whose tables are; slides 31 and 32, whose charts repeat Lecture 5, slide 43; and slide 53, whose charts are part of slide 54's."
---

# Lecture 6 — Sharpness, Edge of Stability & Flat Minima: slide-by-slide

Text and figures of the Stanford CS312 "Deep Learning Alchemy" (Fall 2026) Lecture 6 deck, "Loss Landscapes Part 2: Edge of Stability", by Suhas Kotha, transcribed from page images of the deck. Cite these as "slide N", which is PDF page N. Diagrams, photographs, screenshots and plots are described in prose since the KB is read as text. Printed typos are kept as printed. Values read by eye from charts are approximate.

Companion pages: [wiki page for this lecture](../../wiki/08-sharpness-edge-of-stability-flat-minima.md) · [transcript](../transcripts/08-sharpness-edge-of-stability-flat-minima.md)

## Contents

| Slides | Section |
| ------ | ------- |
| 1–3 | Title, how to carry out assignments, overview |
| 4–5 | Traditional quadratic intuition |
| 6–13 | Sharpness in deep networks: the Edge of Stability, and GD vs SGD |
| 14–16 | Self-stabilization and multiple eigenvalues |
| 17–28 | Gradient flow, central flow, river valley predictions, summary |
| 29–33 | Extending EoS: momentum and batch size |
| 34–46 | Scalar RMSProp |
| 47–55 | RMSProp and its stationary preconditioner, summary |
| 56–58 | Failures of EoS, the assignment, why care about sharpness |
| 59–63 | Generalization and flat minima |
| 64–67 | Sharpness Aware Minimization |
| 68–70 | Sharpness aware pretraining, testimonials, summary |

---

## Slide 1 — Loss Landscapes Part 2

Title page:

Loss Landscapes Part 2
Edge of Stability

10/15

Make sure to go to your tutorial!

## Slide 2 — How to carry out assignments

**How to carry out assignments**

- It is extremely tempting to go “Chat, do this report for me”. Unfortunately, you will likely get suboptimal experiments and retain less content. Instead, plan out the experiments of interest in natural language, specifying hyperparameters as well as what relationships you’d like to see plotted. Then, you can leave implementation and job monitoring to models
- Always pre-register an experiment outcome. Hypothesis generation is one of the most important parts of the scientific process, and you won’t learn anything from your experiment if you don’t have a perspective coming. Plus, every experiment you run is now free practice!

## Slide 3 — Overview

**Overview**

Today, we will study sharpness

1. Edge of Stability: How does the sharpness evolve over training?
   - a) Full batch plain GD followed by modern optimizer components
   - b) We will be closely following the tutorial at [https://centralflows.github.io](https://centralflows.github.io/) by Jeremy Cohen and Alex Damian
2. How does sharpness influence model performance when limited by data?
   - a) Note that this will touch on concepts from the Generalization unit
3. Optimizing Sharpness

## Slide 4 — Traditional quadratic intuition (one dimension)

![Slide 4 — Traditional quadratic intuition (one dimension)](../images/08-sharpness-edge-of-stability-flat-minima/slide-4.jpg)

**Traditional quadratic intuition**

Suppose we were performing SGD on a quadratic $(1/2)Sx^2$. In this case, we must set the learning rate so that $S \lt 2/\eta$. Otherwise, training will diverge

**Figure:** two black parabolas side by side on a white panel, with no axes or numbers, each with red dots joined by red lines that jump from one wall to the other. Left, labelled $S \lt 2/\eta$: the dots start fairly low on the right wall and each jump lands lower, closing in on the bottom. Right, labelled $S \gt 2/\eta$: the dots start low and each jump lands higher, the last line running off the top of the plot. (Animation: the course's PDF shows only its first frame.)

Footer: Gradient Descent on Neural Networks Typically Occurs at the Edge of Stability

## Slide 5 — Traditional quadratic intuition (multiple dimensions)

![Slide 5 — Traditional quadratic intuition (multiple dimensions)](../images/08-sharpness-edge-of-stability-flat-minima/slide-5.jpg)

**Traditional quadratic intuition**

In multiple dimensions, this condition is equivalent to all the eigenvalues of the Hessian staying under $2/\eta$. If not, one of the directions will oscillate. Recall that we had the same conditions for learning rate in the NQM with $h_i$.

**Figure:** a filled contour plot of a two-dimensional quadratic, dark purple at the low centre and yellow at the upper-right and lower-left corners, with elongated elliptical contours running from upper left to lower right. Two white arrows from the centre are labelled $\mathbf{q}_ 1$ (up and right, across the narrow direction) and $\mathbf{q}_ 2$ (down and right, along the valley). Large red dots joined by red lines start near the upper left of the valley and jump back and forth along the $\mathbf{q}_ 1$ direction with growing amplitude, until the jumps span the whole plot from the upper-right corner to past the lower-left. (Animation: the course's PDF shows only its first frame.)

Footer: Gradient Descent on Neural Networks Typically Occurs at the Edge of Stability

## Slide 6 — Sharpness in deep networks (the stable region)

![Slide 6 — Sharpness in deep networks (the stable region)](../images/08-sharpness-edge-of-stability-flat-minima/slide-6.jpg)

**Sharpness in deep networks**

Under this perspective, perhaps gradient descent for deep learning also requires this stability and always maintains sharpness under $2/\eta$

**Figure:** a grey blob-shaped region labelled $\lbrace w : S(w) \leq 2/\eta \rbrace$. A dotted S-shaped path inside it runs from a black dot $w_0$ on the left to a black dot $w_\infty$ on the right, never leaving the region.

Footer: Gradient Descent on Neural Networks Typically Occurs at the Edge of Stability

## Slide 7 — Sharpness in deep networks (leaving the stable region)

![Slide 7 — Sharpness in deep networks (leaving the stable region)](../images/08-sharpness-edge-of-stability-flat-minima/slide-7.jpg)

**Sharpness in deep networks**

This mental model would predict that if the sharpness ever exceeds $2/\eta$, training would diverge

**Figure:** two line charts on a white panel, both with x "step", linear, 0 to 4000 in ticks of 500, and one blue solid series each.

- Left, "train loss", y linear 0.15 to 0.35. One series: about 0.34 at step 0 with a quick drop to 0.33, then about 0.31 at 500, 0.28 at 1000, 0.26 at 1500, stopping at about 0.249 at step 1700.
- Right, "top Hessian eigenvalue (sharpness)", y linear, ticks 50 to 110. One series: flat at about 46 to step 260, then about 53 at 500, 70 at 1000, 93 at 1500, crossing 100 at about step 1600 and stopping at about 108 at step 1700.

On the right chart a black dotted horizontal line at 100 is labelled $2/\eta$, and a red arrow points at the end of the curve with the red label "Gradient descent leaves the stable region". (Animation: the course's PDF shows only its first frame.)

Footer: Gradient Descent on Neural Networks Typically Occurs at the Edge of Stability

## Slide 8 — Sharpness in deep networks (oscillation and loss blow-up)

![Slide 8 — Sharpness in deep networks (oscillation and loss blow-up)](../images/08-sharpness-edge-of-stability-flat-minima/slide-8.jpg)

**Sharpness in deep networks**

Similar to quadratics, the the loss starts to blow up and the model starts to oscillate around the top eigenvalue of the Hessian

**Figure:** three line charts, all with x "step", linear, ticks 1700, 1720, 1740, 1760 (the axis runs to about 1775), and one blue solid series each, all stopping at about step 1731.

- "train loss", y linear 0.248 to 0.252. One series: about 0.2489 at 1700, a minimum of about 0.2480 at 1722, then shooting up: about 0.2487 at 1727, 0.2504 at 1730, 0.2517 at 1731.
- "top Hessian eigenvalue (sharpness)", y linear, ticks 90 to 110. One series: rises steadily from about 108 at 1700 to about 111 at 1731. A black dotted line sits at 100.
- "displacement along top Hessian eigenvector", y linear -0.050 to 0.050. One series: alternates sign step by step with growing amplitude: near 0 (within about 0.002) up to 1710, about ±0.008 at 1720, ±0.02 at 1725, 0.035 at 1728, about 0.051 at 1730 and -0.063 at 1731. A red arrow and the red label "This quantity is predicted to oscillate" point at the small early oscillations.

A small inset at the right of the third chart shows a parabola with red lines bouncing outward up its walls. (Animation: the course's PDF shows only its first frame.)

Footer: Gradient Descent on Neural Networks Typically Occurs at the Edge of Stability

## Slide 9 — Sharpness in deep networks (the sharpness drops back)

![Slide 9 — Sharpness in deep networks (the sharpness drops back)](../images/08-sharpness-edge-of-stability-flat-minima/slide-9.jpg)

**Sharpness in deep networks**

Interestingly, with enough oscillation the sharpness drops back down! This deviates from quadratics

**Figure:** the same three charts as slide 8 continued to about step 1774, one blue solid series each, x "step" linear, ticks 1700, 1720, 1740, 1760.

- "train loss", y linear 0.248 to 0.252. One series: about 0.2489 at 1700, minimum 0.2480 at 1722, rises off the top of the chart at about 1731, comes back into view at about 1756, then about 0.249 at 1760, 0.2480 at 1765 and 0.2475 at 1772.
- "top Hessian eigenvalue (sharpness)", y linear 90 to 110, black dotted line at 100. One series: about 108 at 1700, a peak of about 111 at 1732, then a steep fall that crosses 100 at about 1744, a minimum of about 90 at 1753, and a slow rise to about 92.5 at 1774.
- "displacement along top Hessian eigenvector", y linear -0.4 to 0.4. One series: a step-by-step oscillation whose envelope is near 0 until about 1718, about ±0.05 at 1730, ±0.3 at 1740, a largest swing of about +0.45 and -0.44 at about 1743 to 1745, then shrinking to about ±0.2 at 1750, ±0.03 at 1760 and near 0 by 1774.

(Animation: the course's PDF shows only its first frame.)

Footer: Gradient Descent on Neural Networks Typically Occurs at the Edge of Stability

## Slide 10 — Sharpness in deep networks (the full run)

![Slide 10 — Sharpness in deep networks (the full run)](../images/08-sharpness-edge-of-stability-flat-minima/slide-10.jpg)

**Sharpness in deep networks**

We can now look at the full run to see how loss (inconsistently) goes down while the sharpness equilibrates around $2/\eta$

**Figure:** two line charts, x "step", linear, 0 to 8000 in ticks of 1000, one blue solid series each.

- "train loss", y linear, ticks 0.1 to 0.4. One series: about 0.34 at 0, 0.28 at 1000, 0.25 at 1700, then a smooth downward baseline broken by narrow upward spikes. The first spike is at about 1750 and reaches 0.46, the next at about 1950 (0.41), 2130 (0.37), 2280 (0.34). The spikes become more frequent; the baseline is about 0.21 at 2600, 0.15 at 4000, 0.10 at 6000 and 0.055 at 8000.
- "top Hessian eigenvalue (sharpness)", y linear, ticks 60, 80, 100. One series: about 46 at 0 to step 260, 70 at 1000, a first peak of about 111 at 1700, a drop to about 90, then a sawtooth around the line with swings that narrow: peaks of about 108 to 110 and troughs of about 91 to 95 up to step 2700, then mostly between about 99 and 108 to step 8000.

A black dotted horizontal line marks 100 on the sharpness chart. (Animation: the course's PDF shows only its first frame.)

Footer: Gradient Descent on Neural Networks Typically Occurs at the Edge of Stability

## Slide 11 — Sharpness in deep networks (two learning rates)

![Slide 11 — Sharpness in deep networks (two learning rates)](../images/08-sharpness-edge-of-stability-flat-minima/slide-11.jpg)

**Sharpness in deep networks**

The same phenomenon occurs at a different learning rate with the sharpness equilibrating at a correspondingly different threshold

**Figure:** two line charts, x "step", linear, 0 to 8000 in ticks of 1000, with two solid series each. Legend (left chart): $\eta = 0.02$ (blue), $\eta = 0.01$ (orange).

"train loss", y linear, ticks 0.1 to 0.4:

- $\eta = 0.02$ (blue): about 0.35 at 0, 0.30 at 1000, 0.26 at 1700; spikes start at about 1750 (0.40); the baseline is then about 0.23 at 2700, 0.18 at 4000, 0.13 at 5000, 0.09 at 6500 and 0.03 at 8000.
- $\eta = 0.01$ (orange): about 0.35 at 0, 0.32 at 1000, 0.30 at 2000, 0.27 at 3000, 0.25 at 4000; spikes start at about 4600 (0.39); the baseline is about 0.22 at 5000, 0.20 at 6000 and 0.15 at 8000.

"top Hessian eigenvalue (sharpness)", y linear, ticks 50, 100, 150, 200, with a blue dotted line at 100 and an orange dotted line at 200:

- $\eta = 0.02$ (blue): about 38 at 0, 65 at 1000, crosses 100 at about 1600, first peak about 110 at 1750, then jitters around 105 (about 97 to 115) to 8000.
- $\eta = 0.01$ (orange): about 38 at 0, 48 at 1000, 66 at 2000, 92 at 3000 (crossing the blue curve at about 3300), 145 at 4000, a peak of about 220 at 4600, then a sawtooth that narrows from about 183 to 216 to jitter around 203 from about 6000 to 8000.

(Animation: the course's PDF shows only its first frame.)

Footer: Gradient Descent on Neural Networks Typically Occurs at the Edge of Stability

## Slide 12 — Sharpness in deep networks (the Edge of Stability)

![Slide 12 — Sharpness in deep networks (the Edge of Stability)](../images/08-sharpness-edge-of-stability-flat-minima/slide-12.jpg)

**Sharpness in deep networks**

Therefore, the traditional picture is somewhat flawed and gradient descent hovers around the “Edge of Stability”

**Figure:** the grey region $\lbrace w : S(w) \leq 2/\eta \rbrace$ of slide 6. Now a blue path starts at $w_0$, rises to the upper boundary of the region, overshoots outside it, and then zigzags back and forth across the boundary with shrinking amplitude as it follows the edge up to $w_\infty$, which sits on the boundary.

Footer: Gradient Descent on Neural Networks Typically Occurs at the Edge of Stability

## Slide 13 — GD vs SGD

**GD vs SGD**

The loss curves in the preceding plot have unusually exaggerated loss spikes due to the use of full-batch GD. Nonetheless, similar behavior also exists for SGD with a different threshold [[Jastrzebski et al, 2018](https://arxiv.org/abs/1807.05031)]

In your assignment, you will spend the majority of Problem 3 exploring the Edge of Stability in the typical minibatch regime

Footer: On the Relation Between the Sharpest Directions of DNN Loss and the SGD Step Length

## Slide 14 — Self-stabilization (informal) (quadratic approximation)

**Self-stabilization (informal)**

Oscillation around the top eigenvector can be written as $w = \overline{w} + xu$

Take a Taylor expansion of the loss around this weight. Keeping the first and second term yields a quadratic approximation

$$\nabla L(\overline{w} + xu) = \overbrace{\nabla L(\overline{w})}^{\text{first term}} + \overbrace{\underbrace{xH(\overline{w})u}_ {=\thinspace xS(\overline{w})u}}^{\text{second term}} + \mathcal{O}(x^2)$$

This approximation behaves like a quadratic model where we will move in the opposite direction of u, causing oscillation for large sharpness

Footer: Self-Stabilization: The Implicit Bias of Gradient Descent at the Edge of Stability

## Slide 15 — Self-stabilization (informal) (third-order term)

**Self-stabilization (informal)**

The magic comes from a third-order Taylor expansion

$$\nabla L(\overline{w} + xu) = \overbrace{\nabla L(\overline{w})}^{\text{first term}} + \overbrace{xS(\overline{w})u}^{\text{second term}} + \overbrace{\underbrace{\frac{1}{2}x^2 \nabla_{\overline{w}} \left[u^T H(\overline{w}) u\right]}_ {=\thinspace \frac{1}{2}x^2 \nabla S(\overline{w})}}^{\text{third term}} + \mathcal{O}(x^3)$$

The inner quantity is the curvature in the u direction, equivalent to the eigenvalue in the u direction. Therefore, this expression takes the gradient of the sharpness and minimizes it with effective step size $(1/2)\eta x^2$

**Figure:** none. In the equation image the first two terms are greyed out and the third is highlighted.

Footer: Self-Stabilization: The Implicit Bias of Gradient Descent at the Edge of Stability

## Slide 16 — Multiple eigenvalues

![Slide 16 — Multiple eigenvalues](../images/08-sharpness-edge-of-stability-flat-minima/slide-16.jpg)

**Multiple eigenvalues**

We’ve analyzed only the top eigenvalue. When there are multiple eigenvalues, it can be observed that multiple of them eventually reach the edge of stability and oscillate at this threshold

**Figure:** two line charts, x "step", linear, 0 to 4000 in ticks of 1000.

- "train loss", y linear, ticks 0.20 to 0.40. One blue solid series: 0.35 at 0, 0.33 at 100, 0.30 at 1000, 0.27 at 1500, 0.26 at 1750; spikes from about 1770 (0.40), then 1930 (0.37), 2050 (0.34), 2160 (0.32), becoming denser; the baseline is about 0.23 at 2700, 0.20 at 3300 and 0.175 at 4000.

"top 4 Hessian eigenvalues", y linear, ticks 40, 60, 80, 100, with a black dotted line at 100. Four solid series (no legend):

- Blue (largest): about 38 at 0, 50 at 500, 66 at 1000, 100 at about 1650, a first peak of about 110 at 1760, then a sawtooth between about 91 and 110 that settles to about 99 to 108 up to 4000.
- Orange: about 38 at 0, 40 at 700, 50 at 1000, 73 at 1300, 91 at 1750, reaches 100 at about 2300 and then oscillates between about 93 and 106.
- Green: about 38 at 0, 41 at 1000, 45 at 1500, 55 at 2000, 72 at 2400, reaches about 97 at 2750 and then oscillates between about 91 and 103.
- Brown (smallest): about 37 from 0 to 1750, dips to about 33 at 2400, then rises jaggedly to about 44 at 4000; it does not reach 100.

(Animation: the course's PDF shows only its first frame.)

Footer: Gradient Descent on Neural Networks Typically Occurs at the Edge of Stability

## Slide 17 — Gradient Flow (definition)

**Gradient Flow**

Though the exact dynamics are difficult to analyze, is there a theoretical construct that can capture the macroscopic properties of training?

The typical approach is to consider the continuous-time approximation to gradient descent, a differential equation called *gradient flow*

$$\frac{dw}{dt} = -\eta \thinspace \nabla L(w),$$

Footer: Understanding Optimization in Deep Learning with Central Flows

## Slide 18 — Gradient Flow (against gradient descent)

![Slide 18 — Gradient Flow (against gradient descent)](../images/08-sharpness-edge-of-stability-flat-minima/slide-18.jpg)

**Gradient Flow**

Gradient flow is actually pretty good at capturing training before sharpness exceeds the edge of stability. However, past this regime, gradient flow continues to increase sharpness, diverging from empirics

**Figure:** four line charts, x "step / time", linear, 0 to 4000 in ticks of 1000. Legend (first chart): "gradient descent" (blue solid), "gradient flow" (red dashed). The first three have two series each; the fourth has one.

"train loss", y linear, ticks 0.1 to 0.4:

- Gradient descent (blue): 0.35 at 0, 0.30 at 1000, 0.26 at 1750, then spikes (the first to 0.40) over a baseline falling to about 0.18 at 4000.
- Gradient flow (red dashed): the same as blue to about 1750, then smooth: about 0.25 at 2000, 0.22 at 2500, 0.18 at 3000, 0.13 at 3500, 0.08 at 4000.

"top Hessian eigenvalue (sharpness)", y linear, 0 to 200 in ticks of 50, black dotted line at 100:

- Gradient descent (blue): 38 at 0, 66 at 1000, 100 at about 1650, then oscillates around 103 to 4000.
- Gradient flow (red dashed): the same as blue to about 1750 (110), then 150 at about 2000 and off the top of the chart (200) at about 2200.

"network output on arbitrary test example", y linear, ticks -0.2 to 0.6:

- Gradient descent (blue): 0.33 at 0, 0.13 at 1000, -0.04 at 1500, -0.05 at 1750, then large rapid oscillations (about -0.25 to 0.15 at first) whose centre rises to about 0.2 by 4000.
- Gradient flow (red dashed): the same as blue to 1750, about -0.06 at 2100, 0.0 at 2500, 0.2 at 3000, 0.36 at 3400, 0.6 at 4000.

"distance to gradient descent trajectory", y linear, 0.0 to 1.5:

- Red dashed (gradient flow's distance): 0 to about 1750, then a stepped rise: about 0.15 at 2000, 0.35 at 2500, 0.7 at 3000, 1.1 at 3500, 1.5 at 4000.

(Animation: the course's PDF shows only its first frame.)

Footer: Understanding Optimization in Deep Learning with Central Flows

## Slide 19 — Central Flow (the time-averaged trajectory)

![Slide 19 — Central Flow (the time-averaged trajectory)](../images/08-sharpness-edge-of-stability-flat-minima/slide-19.jpg)

**Central Flow**

The central flow models gradient descent via its time-averaged trajectory

Informal proof sketch: assume time-averaged trajectory follows a differential equation, show that only one makes sense, and show that it agrees with empirics

**Figure:** a schematic with no axes, with legend "Gradient Descent" (blue solid), "Gradient Flow" (red dashed), "Central Flow" (black dashed). The three coincide on the left. At one point gradient descent starts to zigzag and climbs; the central flow runs smoothly through the middle of the zigzag, rising and levelling off; gradient flow continues nearly flat below and slowly declines. A dotted box around part of the zigzag is linked by a double arrow to a 3D inset of a narrow valley surface (orange to yellow) with blue iterates bouncing between its walls and a black dashed line along its floor.

Footer: Understanding Optimization in Deep Learning with Central Flows

## Slide 20 — Central Flow (decomposing the iterate)

**Central Flow**

When only one eigenvalue is at edge of stability, we can write each iterate as

$$\underbrace{w_t}_ {\text{iterate}} = \underbrace{w(t)}_ {\text{time-averaged iterate}} + \underbrace{x_t \thinspace u(t)}_ {\text{perturbation along top eigenvector}} .$$

with Taylor expansion

$$\underbrace{\nabla L(w_t)}_ {\text{gradient at iterate}} \approx \underbrace{\nabla L(w(t))}_ {\text{gradient at time-averaged iterate}} + \underbrace{x_t S(w(t)) u(t)}_ {\text{oscillation}} + \underbrace{\tfrac{1}{2} x_t^2 \nabla S(w(t))}_ {\text{sharpness reduction}} .$$

By abusing notation, we can cancel out the oscillation

$$\underbrace{\mathbb{E}[\nabla L(w_t)]}_ {\text{time-averaged gradient}} \approx \underbrace{\nabla L(w(t))}_ {\text{gradient at time-averaged iterate}} + \underbrace{\mathbb{E}[x_t] \thinspace S(w(t)) u(t)}_ {0 \text{ because } \mathbb{E}[x_t]=0} + \underbrace{\frac{1}{2} \mathbb{E}[x_t^2] \thinspace \nabla S(w(t))}_ {\text{implicit sharpness penalty}} .$$

**Figure:** none beyond the three equations; their labels are printed in red, and a red line strikes through (cancels) the middle term of the last one.

Footer: Understanding Optimization in Deep Learning with Central Flows

## Slide 21 — Central Flow (the sharpness penalty)

**Central Flow**

This corresponds to a differential equation with unknown sharpness penalty that depends on the oscillations

$$\frac{dw}{dt} = -\eta \left[\nabla L(w) + \underbrace{\frac{1}{2} \sigma^2(t) \nabla S(w)}_ {\text{sharpness penalty}}\right],$$

We know that when we enter the edge of stability, the time-averaged sharpness stops changing. Therefore, we will enforce that the time derivative of the sharpness along the central flow is zero

Footer: Understanding Optimization in Deep Learning with Central Flows

## Slide 22 — Central Flow (the unique solution)

**Central Flow**

Interestingly, there is only one such choice that meets this property

$$\frac{dS}{dt} = \left\langle \nabla S(w), \frac{dw}{dt} \right\rangle \qquad \text{(chain rule)}$$

$$= \left\langle \nabla S(w), -\eta \left[\nabla L(w) + \frac{1}{2}\sigma^2(t) \nabla S(w)\right] \right\rangle \qquad \text{(ansatz for } \tfrac{dw}{dt} \text{)}$$

$$= \underbrace{\langle \nabla S(w), -\eta \nabla L(w) \rangle}_ {\text{time derivative of sharpness under gradient flow}} - \underbrace{\tfrac{1}{2} \eta \thinspace \sigma^2(t) \Vert \nabla S(w) \Vert^2}_ {\text{sharpness reduction from oscillations}} . \qquad \text{(simplify)}$$

This gives us the unique solution

$$\sigma^2(t) = \frac{2 \langle -\nabla L(w), \nabla S(w) \rangle}{\Vert \nabla S(w) \Vert^2}.$$

Footer: Understanding Optimization in Deep Learning with Central Flows

## Slide 23 — Central Flow (empirical predictions)

![Slide 23 — Central Flow (empirical predictions)](../images/08-sharpness-edge-of-stability-flat-minima/slide-23.jpg)

**Central Flow**

Now we can assess its empirical predictions. We find that it tracks the empirical predictions quite well

**Figure:** the four charts of slide 18 (x "step / time", linear, 0 to 4000) with the central flow added. Legend: "gradient descent" (blue solid), "gradient flow" (red dashed), "central flow" (black dashed). The first three charts have three series each; the fourth has two.

"train loss", y linear, ticks 0.1 to 0.4:

- Gradient descent (blue): 0.35 at 0, spikes from about 1750, baseline about 0.18 at 4000.
- Gradient flow (red dashed): leaves at about 1750 and falls to 0.08 at 4000.
- Central flow (black dashed): runs through the middle of the gradient descent spikes: about 0.268 at 1750, 0.26 at 2000, 0.24 at 2500, 0.22 at 3000, 0.18 at 4000.

"top Hessian eigenvalue (sharpness)", y linear, 0 to 200, black dotted line at 100:

- Gradient descent (blue): 38 at 0, then oscillates around 103 after about 1700.
- Gradient flow (red dashed): off the top of the chart (200) at about 2200.
- Central flow (black dashed): follows the others up to 100 at about 1650, then stays flat at 100 to 4000.

"network output on arbitrary test example", y linear, ticks -0.2 to 0.6:

- Gradient descent (blue): 0.33 at 0, then large oscillations after about 1750.
- Gradient flow (red dashed): ends at 0.6 at 4000.
- Central flow (black dashed): through the middle of the oscillations: about -0.05 at 2000, 0.0 at 2700, 0.04 at 3000, 0.13 at 3500, 0.21 at 4000.

"distance to gradient descent trajectory", y linear, 0.0 to 1.5:

- Gradient flow (red dashed): rises from 0 at about 1750 to 1.5 at 4000.
- Central flow (drawn here as a black line with small bumps): stays near 0, at most about 0.05, through 4000.

(Animation: the course's PDF shows only its first frame.)

Footer: Understanding Optimization in Deep Learning with Central Flows

## Slide 24 — Central Flow (multiple eigenvectors)

![Slide 24 — Central Flow (multiple eigenvectors)](../images/08-sharpness-edge-of-stability-flat-minima/slide-24.jpg)

**Central Flow**

You can also generalize it to multiple eigenvectors and track each separately

**Figure:** three charts, x "step / time", linear, 0 to 8000 in ticks of 2000.

"top 4 Hessian eigenvalues", y linear, 40 to 120, black dotted line at 100. Four coloured solid series (gradient descent's eigenvalues, no legend), each with a black dashed line running through it:

- Blue: about 38 at 0, reaches 100 at about 1650, then oscillates above the line, about 100 to 115; its dashed line stays at 100.
- Orange: about 38 at 0, about 88 at 1700, reaches 100 at about 2300, then oscillates around 104; its dashed line stays at 100.
- Green: about 38 at 0, about 52 at 2000, reaches 100 at about 2850, then oscillates about 87 to 101; its dashed line stays at 100.
- Brown: about 37 at 0, 34 at 2300, about 44 at 4000, 46 at 6000, 45 at 7200 and 48 at 8000; its dashed line follows it closely.

"rank(Σ(t))", y linear, 0.0 to 3.0. One black dashed step series: 0 up to about 1600, 1 from 1600 to about 2300, 2 from 2300 to about 2850, then 3 to 8000.

"distance to gradient descent", y linear, 0.0 to 3.0. Legend: "central flow" (black dashed), "gradient flow" (red dashed). Two series:

- Central flow (black): stays near 0 all the way to 8000 (at most about 0.05).
- Gradient flow (red): 0 to about 1700, then about 0.15 at 2000, 0.6 at 2800, 1.6 at about 4100, where it stops.

(Animation: the course's PDF shows only its first frame.)

Footer: Understanding Optimization in Deep Learning with Central Flows

## Slide 25 — Central Flow (individual predictions)

![Slide 25 — Central Flow (individual predictions)](../images/08-sharpness-edge-of-stability-flat-minima/slide-25.jpg)

**Central Flow**

The central flow can further be used to track the variations in individual predictions

**Figure:** three charts titled "example 1", "example 2" and "example 3", each with x "step / time", linear, 5500 to 5600, and a linear y axis. Each has four coloured series (blue, orange, green, purple; no legend) that oscillate rapidly, step to step, with envelopes that swell and shrink, and a nearly flat black dashed line through the centre of each.

- Example 1 (y -0.2 to 0.8), centre lines: green about 0.50 to 0.51, blue 0.36, purple 0.31 falling to 0.30, orange -0.15 to -0.16. Orange swings widest (about -0.33 to 0.02) near 5560; green near 5505 (up to 0.78) and 5590 (up to 0.82).
- Example 2 (y -0.2 to 0.8), centre lines: green 0.58, purple 0.48 to 0.47, blue 0.05, orange -0.10. Green peaks at about 0.81 to 0.83 near 5505 and 5590; orange swings about -0.23 to 0.03 near 5560.
- Example 3 (y -0.50 to 0.75), centre lines: orange 0.63, blue 0.55, purple 0.11, green -0.30. Blue swings about 0.29 to 0.79 near 5555; orange up to about 0.83 near 5562; green about -0.64 to -0.06 near 5590.

(Animation: the course's PDF shows only its first frame.)

Footer: Understanding Optimization in Deep Learning with Central Flows

## Slide 26 — River valley predictions (hidden progress)

![Slide 26 — River valley predictions (hidden progress)](../images/08-sharpness-edge-of-stability-flat-minima/slide-26.jpg)

**River valley predictions**

Since the central flow captures the time-averaged dynamics, it intuitively corresponds to the river direction in the river valley mental model, revealing hidden progress made without annealing (and even the loss without annealing)

**Figure 1:** a 3D schematic of a narrow valley surface (orange walls, yellow floor). Blue dots joined by blue lines, labelled "Gradient descent", zigzag from wall to wall above the floor. A black dashed line along the floor is labelled "Central flow", and an arrow beside it is labelled "progress direction".

**Figure 2:** "train loss" against "step / time" (3000 to 4000, linear), y linear 0.16 to 0.26. Four series, legend: "gradient descent $L(w_t)$" (light blue), "central flow $L(w(t))$" (black solid), $L(w(t)) + \frac{1}{\eta} \text{tr} \thinspace \Sigma(t)$ (black dashed), "empirical time average" (thick blue).

- Gradient descent (light blue): spikes between about 0.17 and 0.25, with the highest about 0.256 near 3670.
- Central flow (black solid): a nearly straight fall from about 0.206 at 3000 to 0.160 at 4000.
- Central flow plus trace term (black dashed): about 0.222 at 3000, 0.206 at 3400, 0.197 at 3600, 0.180 at 4000.
- Empirical time average (thick blue): lies exactly under the black dashed line, above the central flow loss.

**Figure 3:** "gradient norm²" against "step / time" (3000 to 4000), y linear 0 to 10. Four series, legend: "gradient descent" (light blue), "central flow" (black solid), "central flow time-average prediction" (black dashed), "empirical time-average" (thick slate blue).

- Gradient descent (light blue): spikes from about 0.4 up to 8 to 10, several going off the top (near 3500, 3670, 3750 and 4000).
- Central flow (black solid): flat at about 0.
- Central flow time-average prediction (black dashed): about 3.2 at 3000, 3.5 at 3500, 3.85 at 4000.
- Empirical time-average (thick slate blue): lies under the dashed line, about 3.1 at 3000 to 3.8 at 4000.

(Animation: the course's PDF shows only its first frame.)

Footer: Understanding Optimization in Deep Learning with Central Flows

## Slide 27 — River valley predictions (two layers of movement)

![Slide 27 — River valley predictions (two layers of movement)](../images/08-sharpness-edge-of-stability-flat-minima/slide-27.jpg)

**River valley predictions**

There are two layers of movement at once

1. Oscillations from wall to wall
2. Moving vertically from varying sharpness

The first source of movement comes from high sharpness, the second source comes from oscillating sharpness

**Figure:** the valley schematic of slide 26, larger: "Gradient descent" zigzagging between the walls, "Central flow" as a black dashed line along the floor, and the "progress direction" arrow.

Footer: Understanding Optimization in Deep Learning with Central Flows

## Slide 28 — Summary (Edge of Stability)

![Slide 28 — Summary (Edge of Stability)](../images/08-sharpness-edge-of-stability-flat-minima/slide-28.jpg)

**Summary**

Quadratics predict that optimization diverges when sharpness exceeds a critical threshold

Modern NNs empirically reduce the sharpness. GD implicitly regularizes sharpness to prevent this from happening

By tracking time-averaged parameters, we can build the Central Flow which makes the correct empirical predictions

**Figure:** a 2 by 3 grid of loss charts titled "CNN", "ResNet", "ViT", "LSTM", "Transformer", "Mamba", all with linear axes and no axis labels or legend. x is 0 to 4000 for CNN and ResNet, 0 to about 6500 for ViT, and 0 to 6000 for the bottom row. Each panel has three coloured series (blue, orange, green), noisy with upward spikes, and each has a smooth black dashed line running through its middle. In every panel blue is highest and green lowest. Approximate start and end values (blue, orange, green):

- CNN: from about 0.47, ending 0.07, 0.04, 0.01.
- ResNet: from about 0.35, ending 0.128, 0.107, 0.075.
- ViT: from about 0.345, ending 0.21, 0.19, 0.15.
- LSTM: from about 0.40, ending 0.10, 0.055, 0.03.
- Transformer: from about 0.45, ending 0.07, 0.035, 0.01.
- Mamba: from about 0.31, ending 0.18, 0.145, 0.11.

(Animation: the course's PDF shows only its first frame.)

## Slide 29 — Extending EoS to cover modern optimizer modifications

**Extending EoS to cover modern optimizer modifications**

There are three main missing components from EoS

- Momentum
- Minibatch SGD
- Adaptive optimizers

## Slide 30 — Interaction with momentum (the update rule)

**Interaction with momentum**

For momentum, we accumulate the gradient over iterations

$$v_{t+1} = \beta v_t + g_t \qquad\qquad w_t = w_t - \eta v_{t+1}$$

To reason about the sharpness, we need to reason about the maximum stable LR

Printed slip: the second equation has $w_t$ on the left-hand side.

Footer: A Walk with SGD; Gradient Descent on Neural Networks Typically Occurs at the Edge of Stability

## Slide 31 — Interaction with momentum (full batch)

**Interaction with momentum**

For quadratics, if we have full batch, the gradients take us from wall to wall. In this regime gradients accumulate like

$$g_t + \beta g_{t-1} + \beta^2 g_{t-2} + \beta^3 g_{t-3} + \ldots \approx g - \beta g + \beta^2 g - \beta^3 g + \ldots = g / (1 + \beta)$$

Therefore, for the same learning rate, sharpness increases by a factor of $1 + \beta$

**Figure:** line chart of $\cos(g_{t-1}, g_t)$, y linear -1 to 1, against an unlabelled x axis 0 to 40, linear. One blue solid series: 1 at 0, about 0.9 to 0.95 from 1 to 6, 0.75 at 10, 0.57 at 13, crosses 0 at about 15, -0.45 at 17, -0.72 at 20, about -0.9 from 24 to 40.

Footer: A Walk with SGD; Gradient Descent on Neural Networks Typically Occurs at the Edge of Stability

## Slide 32 — Interaction with batch size

**Interaction with batch size**

For minibatch, recall from River Valley that the minibatch regime is noise dominated, with gradient directions being close to independent. This results in the gradients accumulating differently

$$\text{Var}(g) = \text{Var}(g_t + \beta g_{t-1} + \beta^2 g_{t-2} + \beta^3 g_{t-3} + \ldots)$$

$$\approx \text{Var}(g_t) + \text{Var}(\beta g_{t-1}) + \text{Var}(\beta^2 g_{t-2}) + \text{Var}(\beta^3 g_{t-3}) + \ldots$$

$$= \text{Var}(g) / (1 - \beta)$$

Printed slip: the line above it sums $\text{Var}(\beta^k g_{t-k})$, whose factors are $\beta^{2k}$, so with equal variances it totals $\text{Var}(g) / (1 - \beta^2)$, not the printed $\text{Var}(g) / (1 - \beta)$.

**Figure:** line chart of $\cos(g_{t-1}, g_t)$, y linear with ticks 0.0, 0.5, 1.0 (reaching about -0.35), against an unlabelled x axis 0 to 40, linear. One blue solid series: 1.0 at 0, about 0.07 at 1, then jittering about 0: -0.1 at 3, 0.08 at 15, about -0.25 around 21 to 28, ending near -0.3 at 40.

Footer: Momentum Further Constrains Sharpness at the Edge of Stochastic Stability

## Slide 33 — Interaction with momentum (two regimes)

![Slide 33 — Interaction with momentum (two regimes)](../images/08-sharpness-edge-of-stability-flat-minima/slide-33.jpg)

**Interaction with momentum**

Therefore, we have two regimes: large batch where momentum increases sharpness and small batch where momentum decreases sharpness

**Figure:** two scatter charts pasted from a paper, both with x $\beta$, linear, and y "Stabilization Level", linear; one series of blue dots each.

- "Stabilization Level vs Momentum (Full Batch)" (legend "full batch"), y ticks 500 to 900: at $\beta$ = 0.0, 0.25, 0.5, 0.75, 0.9, 0.95 the values are about 500, 625, 749, 873, 943, 976.
- "Stabilization Level vs Momentum (Batch Size = 8)" (legend "batch size = 8"), y ticks 100 to 500: at $\beta$ = 0.0, 0.25, 0.5, 0.75, 0.9 the values are about 533, 403, 272, 139, 46.

Caption printed with the figure: "Figure 1. $\lambda_{\max}$ **under full-batch GD with momentum (left) and mini-batch SGD with momentum (right).** MLP on an 8k subset of CIFAR-10 for fixed step size $\eta = .004$ and varying $\beta$. The stabilization level of Batch Sharpness (Definition 3.1) inverts its monotonicity in $\beta$."

Refer to [Andreyev et al, 2026](https://arxiv.org/abs/2604.14108) for an analysis of momentum and [Song et al, 2026](https://arxiv.org/abs/2604.14669) for an analysis of EoS with noise from zeroth order optimization

Footer: Momentum Further Constrains Sharpness at the Edge of Stochastic Stability

## Slide 34 — Scalar RMSProp (definition)

**Scalar RMSProp**

Finally, we would like our analysis to extend past SGD

We’ll start by studying a simple adaptive optimizer Scalar RMSProp

$$\underbrace{\nu_t = \beta_2 \thinspace \nu_{t-1} + (1 - \beta_2) \Vert \nabla L(w_t) \Vert^2,}_ {\text{maintain EMA of squared gradient norm}} \qquad \underbrace{w_{t+1} = w_t - \frac{\eta}{\sqrt{\nu_t}} \nabla L(w_t).}_ {\text{take gradient step of size } \eta / \sqrt{\nu}}$$

This is Adam without momentum and without per-parameter adaptivity. We will see how this update adapts to the loss curvature

Footer: Understanding Optimization in Deep Learning with Central Flows

## Slide 35 — Scalar RMSProp (effective sharpness)

**Scalar RMSProp**

$$\underbrace{\nu_t = \beta_2 \thinspace \nu_{t-1} + (1 - \beta_2) \Vert \nabla L(w_t) \Vert^2,}_ {\text{maintain EMA of squared gradient norm}} \qquad \underbrace{w_{t+1} = w_t - \frac{\eta}{\sqrt{\nu_t}} \nabla L(w_t).}_ {\text{take gradient step of size } \eta / \sqrt{\nu}}$$

Under Scalar RMSProp, the step size should instead be thought of as $\eta / \sqrt{\nu_t}$

Therefore, we expect oscillation whenever sharpness S exceeds $2\sqrt{\nu_t} / \eta$

This motivates an effective sharpness, $\eta S / \sqrt{\nu_t}$, which should stabilize around 2

Footer: Understanding Optimization in Deep Learning with Central Flows

## Slide 36 — Scalar RMSProp (effective sharpness in practice)

![Slide 36 — Scalar RMSProp (effective sharpness in practice)](../images/08-sharpness-edge-of-stability-flat-minima/slide-36.jpg)

**Scalar RMSProp**

Indeed, the effective sharpness does display the Edge of Stability empirically

**Figure:** a 2 by 2 grid of line charts, x "step", linear, 0 to about 327 (ticks every 50), all axes linear.

- "train loss" (y 0.25 to 0.35), one blue series: 0.385 at 0, 0.31 at 50, 0.28 at 85, then small spikes at about 88 (0.303), 144 (0.27), 196 (0.25), 244 (0.236), 287 (0.225) and 325 (0.217) on a falling baseline that ends near 0.212.
- "gradient norm² and ν" (y 0.0 to 1.0), two series. "gradient norm²" (pale blue): 0.06 at 0, near 0.01 between tall spikes that go off the top at about 88, 144, 196, 245, 287 and 325. "ν" (darker blue): about 0.01 to step 85, then a step up at each spike followed by slow decay: 0.05 after 90 (0.035 at 140), 0.09 at 147, 0.13 at 200, 0.17 at 248, 0.21 at 292, 0.245 at 327.
- "sharpness $S(w_t)$" (y 0 to 80), one series: 3 at 0, 15 at 50, 38 at 86, dip to 31, 54 at 140, dip to 47, 66 at 194, dip to 60, 76 at 240, dip to 71, 85 at 283, dip to 81, 95 at 322, ending 93.
- "effective sharpness $\eta S(w_t)/\sqrt{\nu_t}$" (y ticks 1, 2, 3), one series with a black dotted line at 2: 0.3 at 0, 2 at 60, a peak of 3.5 at 85, drop to 1.4, peak 2.87 at 140, drop to 1.55, peak 2.6 at 192, drop to 1.65, peak 2.43 at 239, drop to 1.72, peak 2.33 at 282, drop to 1.77, peak 2.27 at 320, ending about 1.87.

(Animation: the course's PDF shows only its first frame.)

Footer: Understanding Optimization in Deep Learning with Central Flows

## Slide 37 — Scalar RMSProp (two reasons for self-stabilization)

![Slide 37 — Scalar RMSProp (two reasons for self-stabilization)](../images/08-sharpness-edge-of-stability-flat-minima/slide-37.jpg)

**Scalar RMSProp**

Self-stabilization of effective sharpness in RMSProp happens for two reasons

1. Similar to gradient descent, oscillations automatically reduce sharpness
2. In addition, oscillations increase the gradient norm, causing $\nu_t$ to grow, reducing the effective sharpness $\eta / \sqrt{\nu_t}$ via the denominator (not the numerator)

Printed slip: point 2 writes the effective sharpness as $\eta / \sqrt{\nu_t}$, without the $S$ of slide 35's $\eta S / \sqrt{\nu_t}$.

**Figure:** a 2 by 3 grid of line charts around one spike, x "step", linear, 170 to 230 (data 172 to 228), all axes linear, one blue series each.

- "train loss": 0.259 at 172, 0.2495 at 199, a spike to 0.2587 at 204, 0.247 at 209, 0.242 at 228.
- "effective sharpness $\eta S(w)/\sqrt{\nu}$" (black dotted line at 2.0): 2.0 at 172, peak 2.66 at 200, falls to 1.63 at 207, back to 2.0 at 228.
- "oscillation magnitude $x$": flat at 0 to about 190, alternating swings that peak at +0.105 near 204 and -0.09 near 203 and 205, gone by about 218.
- "gradient norm²": about 0.01, one spike to 1.38 at 204, back near 0 by 211.
- "sharpness $S(w)$": 52.7 at 172, 64.7 at 202, dips to 61.4 at 207, 69 at 228.
- "ν": 0.040 at 172, 0.033 at 199, jumps to 0.079 at 208, decays to 0.067 at 228.

(Animation: the course's PDF shows only its first frame.)

Footer: Understanding Optimization in Deep Learning with Central Flows

## Slide 38 — Scalar RMSProp (effect of β₂, one cycle)

![Slide 38 — Scalar RMSProp (effect of β₂, one cycle)](../images/08-sharpness-edge-of-stability-flat-minima/slide-38.jpg)

**Scalar RMSProp**

High $\beta_2$ implies that $\nu_t$ will update slower, self-stabilization will happen slower, and the effective sharpness will come more from sharpness reduction, not $\nu_t$ growth

**Figure:** the six charts of slide 37 for two values of $\beta_2$, x "step", linear, 0 to about 71, all y axes linear. Legend: $\beta_2 = 0.99$ (blue), $\beta_2 = 0.999$ (orange). Two series per chart.

- "train loss": both start at 0.259. Blue spikes to 0.259 at step 32; orange spikes to 0.283 at step 40; both end about 0.238.
- "effective sharpness $\eta S(w)/\sqrt{\nu}$" (dotted line at 2.0): both start at 2.0. Blue peaks 2.66 at 27, bottoms 1.63 at 35, reaches 2.3 at 71. Orange peaks 2.54 at 36, bottoms 1.55 at 44, returns to 2.0 at 70.
- "oscillation magnitude $x$": blue swings up to about +0.10 and -0.09 around step 32; orange up to about ±0.19 around step 40 to 42.
- "gradient norm²": blue spikes to 1.4 at 32; orange to 4.4 at 40.
- "sharpness $S(w)$": both start at 53. Blue 64.7 at 29, dips to 61.4 at 35, ends 74.5. Orange peaks 67 at 36, drops to 48.6 at 44, ends 62.
- "ν": both start at 0.040. Blue falls to 0.033 at 26, jumps to 0.079 at 36, decays to 0.059 at 71. Orange stays about 0.039 to step 36, rises to 0.0555 at 44, ends 0.054.

(Animation: the course's PDF shows only its first frame.)

Footer: Understanding Optimization in Deep Learning with Central Flows

## Slide 39 — Scalar RMSProp (effect of β₂, long run)

![Slide 39 — Scalar RMSProp (effect of β₂, long run)](../images/08-sharpness-edge-of-stability-flat-minima/slide-39.jpg)

**Scalar RMSProp**

In the long run, high $\beta_2$ in the long term will result in lower sharpness and lower $\nu_t$ for the same effective sharpness

**Figure:** four line charts, x "step", linear, ticks 200 to 500 (data about 172 to 520), all y axes linear. Legend: $\beta_2 = 0.99$ (blue), $\beta_2 = 0.999$ (orange). Two series each.

- "train loss" (0.18 to 0.28): both start at 0.259. Blue has small spikes and ends 0.193. Orange has tall spikes (0.283 at 212, 0.266 at 280, 0.254 at 344, 0.234 at 401, 0.222 at 462) over a lower baseline, ending about 0.19 after a low of 0.184.
- "effective sharpness $S(w_t)/\sqrt{\nu_t}$" (1.6 to 2.6): both sawtooth about 2.0. Blue's peaks shrink from 2.65 (at 200) to 2.45, 2.33, 2.25, 2.2, 2.16, 2.12, 2.1. Orange's cycles are longer, with peaks 2.54, 2.47, 2.42, 2.35, 2.29, 2.26.
- "sharpness $S(w_t)$" (60 to 140): both start at 53. Blue climbs with small dips to 147 at 520. Orange climbs with larger dips to 117.
- $\nu_t$ (0.05 to 0.30): both start at 0.04. Blue rises in waves to a peak of 0.31 near 507, ending 0.29. Orange rises in steps (0.055, 0.074, 0.098, 0.125, 0.155), ending 0.154.

The printed effective-sharpness title omits the $\eta$ of slide 35. (Animation: the course's PDF shows only its first frame.)

Footer: Understanding Optimization in Deep Learning with Central Flows

## Slide 40 — Scalar RMSProp (the stable flow)

![Slide 40 — Scalar RMSProp (the stable flow)](../images/08-sharpness-edge-of-stability-flat-minima/slide-40.jpg)

**Scalar RMSProp**

Similar to gradient flow, we can write down the stable flow for Scalar RMSProp

$$\frac{dw}{dt} = -\frac{\eta}{\sqrt{\nu}} \nabla L(w), \qquad \frac{d\nu}{dt} = \frac{1 - \beta_2}{\beta_2} \left(\Vert \nabla L(w) \Vert^2 - \nu\right).$$

**Figure:** three line charts, x "step / time", linear, 0 to 300, y axes linear. Legend: "Scalar RMSProp" (blue solid), "stable flow" (red dashed). Two series in the first two charts, one in the third.

"train loss" (0.20 to 0.40):

- Scalar RMSProp (blue): 0.40 at 0, 0.33 at 50, 0.295 at 100, spikes at about 146 (0.283), 204 (0.259) and 256 (0.243), ends 0.227 at 295.
- Stable flow (red dashed): the same as blue to about 145, then falls steadily to about 0.17 at 295.

"effective sharpness $S(w)/\sqrt{\nu}$" (0 to 5, black dotted line at 2):

- Scalar RMSProp (blue): 0.17 at 0, 2 at about 112, peak 3.2 at 143, drop to 1.5, then peaks of 2.65 (at 200) and 2.45 (at 252), ending 2.3.
- Stable flow (red dashed): the same to about 143, then rises off the top (5) at about 177.

"distance between Scalar RMSProp and stable flow" (0.00 to 0.25):

- Red dashed: about 0.005 to 0.01 up to step 143, then about 0.025 at 150, 0.10 at 180, 0.165 at 200, off the top (0.25) at about 222.

(Animation: the course's PDF shows only its first frame.)

Footer: Understanding Optimization in Deep Learning with Central Flows

## Slide 41 — Scalar RMSProp (central flow derivation)

**Scalar RMSProp**

To derive a central flow for Scalar RMSProp, we can repeat the GD derivation

Time-averaged gradient

$$\underbrace{\mathbb{E}[\nabla L(w_t)]}_ {\text{time-averaged gradient}} \approx \underbrace{\nabla L(w(t))}_ {\text{gradient at time-averaged iterate}} + \underbrace{\tfrac{1}{2} \mathbb{E}[x_t^2] \nabla S(w(t))}_ {\text{implicit sharpness reduction}} .$$

Approximate gradient norm

$$\underbrace{\mathbb{E}[\Vert \nabla L(w_t) \Vert^2]}_ {\text{time-averaged gradient norm}^2} \approx \underbrace{\Vert \nabla L(w(t)) \Vert^2}_ {\text{gradient norm}^2 \text{ at time-averaged iterate}} + \underbrace{\mathbb{E}[x_t^2] \thinspace S(w(t))^2}_ {\text{contribution from oscillations}} .$$

Final prediction for central flow

$$\frac{dw}{dt} = -\frac{\eta}{\sqrt{\nu}} \underbrace{\left[\nabla L(w) + \frac{1}{2} \sigma^2(t) \nabla S(w)\right]}_ {\text{time-averaged gradient}},$$

$$\frac{d\nu}{dt} = \frac{1 - \beta_2}{\beta_2} \left[\underbrace{\Vert \nabla L(w) \Vert^2 + \sigma^2(t) S(w)^2}_ {\text{time-averaged gradient norm}^2} - \nu\right],$$

Footer: Understanding Optimization in Deep Learning with Central Flows

## Slide 42 — Scalar RMSProp (central flow predictions)

![Slide 42 — Scalar RMSProp (central flow predictions)](../images/08-sharpness-edge-of-stability-flat-minima/slide-42.jpg)

**Scalar RMSProp**

Similar to GD, there is a unique choice of variance schedule that works. It makes excellent empirical predictions!

**Figure:** the four charts of slide 39 with central flows added as black dashed lines (x "step" on the first and "step / time" on the others). Legend: $\beta_2 = 0.99$ (blue), $\beta_2 = 0.999$ (orange), "central flows" (black dashed). The first, third and fourth charts have two coloured series and two dashed ones; the second has two coloured series and one dashed line at 2.0.

- "train loss": each dashed curve runs along the baseline of its coloured curve, from 0.259 to about 0.193 (blue) and 0.183 (orange).
- "effective sharpness $S(w_t)/\sqrt{\nu_t}$": the dashed line is flat at 2.0, through the middle of both sawtooths.
- "sharpness $S(w_t)$": the dashed curves rise smoothly from 53 to about 144 (next to blue, which ends 147) and about 108 (under orange, which ends 117).
- $\nu_t$: the dashed curves rise smoothly from 0.04 to about 0.29 (through blue's waves) and 0.163 (through orange's steps).

(Animation: the course's PDF shows only its first frame.)

Footer: Understanding Optimization in Deep Learning with Central Flows

## Slide 43 — Scalar RMSProp (adapting to the landscape)

**Scalar RMSProp**

Over the course of training for Scalar RMSProp, the effective sharpness stays stable at 2, the sharpness grows, and the effective step size decreases

Therefore, scalar RMSProp manages to keep the effective step size automatically balanced at 2 / S without explicitly computing the sharpness

This is one precise sense in which RMSProp *adapts* to the loss landscape

Footer: Understanding Optimization in Deep Learning with Central Flows

## Slide 44 — Scalar RMSProp (implicit sharpness reduction)

**Scalar RMSProp**

Is this the only benefit of an adaptive optimizer? No, there is an additional effect from sharpness reduction that happens every oscillation

At EoS, $\nu_t$ stabilizes so we can analyze only how the parameter evolves

$$\frac{dw}{dt} = - \underbrace{\frac{2}{S(w)}}_ {\text{adapt step size}} \left[\nabla L(w) + \underbrace{\frac{1}{2} \sigma^2(w; \eta, \beta_2) \nabla S(w)}_ {\text{implicitly reduce sharpness}}\right]$$

In addition to adapting the step size, we also reduce sharpness. With larger learning rates, we face more oscillation, and result in reduced sharpness

Footer: Understanding Optimization in Deep Learning with Central Flows

## Slide 45 — Scalar RMSProp (ablating sharpness regularization)

![Slide 45 — Scalar RMSProp (ablating sharpness regularization)](../images/08-sharpness-edge-of-stability-flat-minima/slide-45.jpg)

**Scalar RMSProp**

We can ablate the effects of the sharpness regularization by simulating a flow that’s missing the sharpness regularization term. Note how Scalar RMSProp reduces the sharpness, increases effective step size, and accelerates convergence

$$\frac{dw}{dt} = - \underbrace{\frac{2}{S(w)}}_ {\text{adapt step size}} [\nabla L(w)],$$

$$\frac{dw}{dt} = - \underbrace{\frac{2}{S(w)}}_ {\text{adapt step size}} \left[\nabla L(w) + \underbrace{\frac{1}{2} \sigma^2(w; \eta, \beta_2) \nabla S(w)}_ {\text{implicitly reduce sharpness}}\right]$$

**Figure:** three line charts, x "step", linear, 0 to 1000, y axes linear. Legend: "Scalar RMSProp" (blue solid), "central flow" (black dashed), "w/o sharpness reg" (red dashed). Three series per chart.

"train loss" (0.10 to 0.25):

- Scalar RMSProp (blue): 0.277 at 0, 0.21 at 200, 0.17 at 400, 0.142 at 600, 0.122 at 800, 0.104 at 1000.
- Central flow (black dashed): coincides with blue.
- Without sharpness regularization (red dashed): 0.277 at 0, 0.224 at 200, 0.198 at 400, 0.181 at 600, 0.168 at 800, 0.157 at 1000.

"sharpness $S(w)$" (50 to 300):

- Scalar RMSProp (blue): 40 at 0, a small sawtooth climbing to about 65 at 200, 90 at 400, 118 at 600, 165 at 1000.
- Central flow (black dashed): through the middle of blue, about 160 at 1000.
- Without sharpness regularization (red dashed): 40 at 0, 110 at 200, 175 at 400, 232 at 600, 285 at 800, 332 at 1000.

"effective step size $\eta/\sqrt{\nu} = 2/S(w)$" (0.01 to 0.05):

- Scalar RMSProp (blue): 0.051 at 0, up to 0.057 at about 25, then a sawtooth declining to about 0.035 at 200, 0.022 at 400, 0.017 at 600, 0.0125 at 1000.
- Central flow (black dashed): through the middle of blue, from 0.051 to 0.0125.
- Without sharpness regularization (red dashed): 0.051 at 0, 0.018 at 200, 0.0115 at 400, 0.0086 at 600, 0.006 at 1000.

(Animation: the course's PDF shows only its first frame.)

Footer: Understanding Optimization in Deep Learning with Central Flows

## Slide 46 — Scalar RMSProp (why the learning rate still matters)

**Scalar RMSProp**

One common confusion is why the learning rate in an adaptive optimizer is meaningful since it gets rescaled (for example, at EoS, the effective step size is fixed at 2 / S)

We now see that larger learning rate results in higher sharpness regularization, increasing effective step size. Therefore, increasing learning rate does increase step size, but quite indirectly

Footer: Understanding Optimization in Deep Learning with Central Flows

## Slide 47 — RMSProp (definition)

**RMSProp**

Now that we understand Scalar RMSProp, we can extend our analysis to RMSProp which maintains a coordinate-wise squared gradient EMA. This is equivalent to Adam without the momentum

$$\underbrace{\nu_t = \beta_2 \thinspace \nu_{t-1} + (1 - \beta_2) \nabla L(w_t)^{\odot 2},}_ {\text{update EMA of squared gradient}} \qquad \underbrace{w_{t+1} = w_t - \frac{\eta}{\sqrt{\nu_t}} \odot \nabla L(w_t).}_ {\text{take preconditioned gradient step}}$$

This is equivalent to diagonal preconditioning of $\text{diag}(\sqrt{\nu_t} / \eta)$

Though people have an intuition that Adam/RMSProp helps similar to Newton’s method, it’s worth noting that they are purely first-order methods

Footer: Understanding Optimization in Deep Learning with Central Flows

## Slide 48 — RMSProp (coordinates oscillate)

![Slide 48 — RMSProp (coordinates oscillate)](../images/08-sharpness-edge-of-stability-flat-minima/slide-48.jpg)

**RMSProp**

RMSProp has a smooth loss curve. However, its coordinates oscillate quite a bit

**Figure 1:** "train loss" against "step" (0 to 3000, linear), y linear 0.1 to 0.5. One blue series: 0.48 at 0, 0.37 at 100, 0.33 at 300, 0.29 at 500, 0.217 at 1000, 0.166 at 1500, 0.128 at 2000, 0.098 at 2500, 0.074 at 3000.

**Figure 2:** three charts titled "coordinate #1", "coordinate #2" and "coordinate #3", x "step", linear, 2000 to 2500, y linear. Legend (first chart): "gradient²" (pale line), "EMA ν" (dark line). Two series each, in blue, orange and green respectively.

- Coordinate #1 (y 0.0000 to 0.0015): gradient² swings in repeated bursts from near 0 to peaks of about 0.0006 to 0.0008 before step 2220, then 0.0012 to 0.0019 (0.0018 at 2265, 0.0019 at 2475). EMA ν rises from about 0.00014 to about 0.0005.
- Coordinate #2 (y 0 to 4, times $10^{-7}$): gradient² peaks of about 1.6 to 2.1 early and up to 3.4 at 2210, 3.8 at 2370 and 4.0 at 2425. EMA ν rises from about 0.3 to 0.85.
- Coordinate #3 (y 0 to 5, times $10^{-8}$): gradient² peaks of about 2.6 at 2035, 5.6 at 2235, 5.2 at 2320 and 4.0 at 2480. EMA ν rises from about 0.5 to 1.5.

(Animation: the course's PDF shows only its first frame.)

Footer: Understanding Optimization in Deep Learning with Central Flows

## Slide 49 — RMSProp (the effective Hessian)

![Slide 49 — RMSProp (the effective Hessian)](../images/08-sharpness-edge-of-stability-flat-minima/slide-49.jpg)

**RMSProp**

Since we are reasoning about preconditioned gradient descent, it’s most helpful to think about the effective Hessian $P^{-1}H = \text{diag}(\eta / \sqrt{\nu_t})H$ and whether its eigenvalues exceed 2. We see the familiar EoS

**Figure:** two line charts, x "step", linear, 0 to 3000.

- "train loss" (y linear 0.1 to 0.5), one blue series: the same curve as slide 48, from 0.48 to 0.074.

"top 4 eigenvalues of effective Hessian" (y linear 0.0 to 2.5, black dotted line at 2.0), four solid series, no legend; the lower three begin partway along:

- Blue: 0.46 at 0, drops to 0.05 at about 80, 0.3 at 370, 1.1 at 550, a peak of 2.44 at 720, drop to 1.84, then jitters about 1.95 to 2.25 to 3000.
- Orange (from about step 600): 0.7 at 600, reaches 2.0 at about 830, then stays about 2.0.
- Green (from about step 720): 1.0 at 720, 1.4 at 1000, reaches 2.0 at about 1350, then jitters about 1.8 to 2.05.
- Purple (from about step 1060): 1.27 at 1060, about 1.52 at 1400, then jitters about 1.4 to 1.6 to 3000, not reaching 2.

(Animation: the course's PDF shows only its first frame.)

Footer: Understanding Optimization in Deep Learning with Central Flows

## Slide 50 — RMSProp (central flow)

![Slide 50 — RMSProp (central flow)](../images/08-sharpness-edge-of-stability-flat-minima/slide-50.jpg)

**RMSProp**

For RMSProp, you can also derive a similar-looking central flow for all the eigenvalues. It unfortunately does not have a simple closed form, we’ll skip the math. As expected, it makes the right predictions and such

**Figure:** three charts, x "step / time", linear, 0 to 3000, y axes linear.

"train loss" (0.1 to 0.5), legend "RMSProp" (blue), "central flow" (black dashed), two series:

- RMSProp: 0.48 at 0, 0.29 at 500, 0.217 at 1000, 0.128 at 2000, 0.074 at 3000.
- Central flow: coincides with RMSProp throughout.

"top 4 eigenvalues of effective Hessian" (0.0 to 2.5, black dotted line at 2.0): the four coloured series of slide 49 (blue, orange, green, purple), each with a black dashed central-flow line through it. The blue dashed line rises to 2.0 at about step 660 and stays there; the orange reaches 2.0 at about 830 and the green at about 1350, then both stay at 2.0; the purple rises from 1.27 at 1060 to 1.52 at 1400, stays about 1.5, and eases to about 1.43 at 3000.

"distance to RMSProp" (0 to 4), legend "stable flow" (red dashed), "central flow" (black dashed), two series:

- Stable flow (red): with the black line up to about step 800 (0.2), then 0.65 at 1000, 2.0 at 1300, 2.8 at 1500, off the top (4) at about 1750.
- Central flow (black): about 0 at 0, 0.1 at 500, 0.27 at 1000, 0.43 at 1500, 0.56 at 2000, 0.8 at 3000.

(Animation: the course's PDF shows only its first frame.)

Footer: Understanding Optimization in Deep Learning with Central Flows

## Slide 51 — RMSProp (the stationary preconditioner as a convex program)

**RMSProp**

So, what is RMSProp’s preconditioner actually computing? We can reason about the stationary preconditioner, equivalent to $\overline{P}(w) := \frac{\sqrt{\overline{\nu}(w)}}{\eta}$

This is equivalent to solving the following convex program

$$\overline{P}(w) = \underset{P \text{ diagonal}, \thinspace P \succeq 0}{\text{argmin}} \thinspace \text{trace}(P) + \tfrac{1}{\eta^2} \underbrace{\Vert \nabla L(w) \Vert^2_{P^{-1}}}_ {\text{optimization speed}} \quad \text{such that} \quad \underbrace{H(w) \preceq 2P}_ {\text{local stability}} .$$

Footer: Understanding Optimization in Deep Learning with Central Flows

## Slide 52 — RMSProp (the constraint and the trace term)

**RMSProp**

$$\overline{P}(w) = \underset{P \text{ diagonal}, \thinspace P \succeq 0}{\text{argmin}} \thinspace \text{trace}(P) + \tfrac{1}{\eta^2} \underbrace{\Vert \nabla L(w) \Vert^2_{P^{-1}}}_ {\text{optimization speed}} \quad \text{such that} \quad \underbrace{H(w) \preceq 2P}_ {\text{local stability}} .$$

The constraint enforces the stable effective step size. trace(P) corresponds to minimizing the sum of the inverse effective learning rates (i.e. increasing step size subject to stability). Speeds up training

**Figure:** three charts titled $\eta$ = 2e-05, $\eta$ = 4e-05 and $\eta$ = 0.0001, x "steps", linear, to 3000; y "optimization speed $\Vert \nabla L(w) \Vert^2_{P^{-1}}$", logarithmic ($10^{-5}$, $10^{-4}$, $10^{-3}$). Lines with dot markers; legend "first term only" (orange), "GD" (green). Two series each.

- $\eta$ = 2e-05: orange 1.9e-3 at step 800, 1.1e-3 at 1000, 5.5e-4 at 2000, 4.3e-4 at 2800. Green 6e-4 at 700, 2.2e-4 at 1000, 3.7e-5 at 2000, 1.2e-5 at 2900.
- $\eta$ = 4e-05: orange 2.9e-3 at 400, 7.6e-4 at 1000, 3e-4 at 2000, 1.1e-4 at 2800. Green 1e-3 at 300, 7.3e-5 at 1000, 1.4e-5 at 2000, 8e-6 at 2900.
- $\eta$ = 0.0001: orange 3.1e-3 at 200, 4.7e-4 at 1000, 8.4e-5 at 2000, 2.9e-5 at 2800. Green 1.7e-3 at 100, 4.6e-5 at 1000, 1.9e-5 at 2000, 8e-6 at 2900.

Footer: Understanding Optimization in Deep Learning with Central Flows

## Slide 53 — RMSProp (the first term alone)

**RMSProp**

$$\overline{P}(w) = \underset{P \text{ diagonal}, \thinspace P \succeq 0}{\text{argmin}} \thinspace \text{trace}(P) + \tfrac{1}{\eta^2} \underbrace{\Vert \nabla L(w) \Vert^2_{P^{-1}}}_ {\text{optimization speed}} \quad \text{such that} \quad \underbrace{H(w) \preceq 2P}_ {\text{local stability}} .$$

Interestingly, only optimizing the first term without the diagonal constraint is equivalent to preconditioning via the Hessian

$$\hat{P}(w) = \tfrac{1}{2} H(w).$$

**Figure:** the same three charts as slide 52, with the same two series ("first term only" orange, "GD" green).

Footer: Understanding Optimization in Deep Learning with Central Flows

## Slide 54 — RMSProp (the second term)

![Slide 54 — RMSProp (the second term)](../images/08-sharpness-edge-of-stability-flat-minima/slide-54.jpg)

**RMSProp**

$$\overline{P}(w) = \underset{P \text{ diagonal}, \thinspace P \succeq 0}{\text{argmin}} \thinspace \text{trace}(P) + \tfrac{1}{\eta^2} \underbrace{\Vert \nabla L(w) \Vert^2_{P^{-1}}}_ {\text{optimization speed}} \quad \text{such that} \quad \underbrace{H(w) \preceq 2P}_ {\text{local stability}} .$$

On the other hand, the second term exists to directly slow down training. When introducing this second term into the central flow, training proceeds more slowly

This might be a suboptimal aspect of RMSProp, even though it is what it does

**Figure:** the three charts of slide 52 with a third series, "stationary preconditioner" (blue). Legend: "stationary preconditioner" (blue), "first term only" (orange), "GD" (green). The y axis is logarithmic.

- $\eta$ = 2e-05, blue: 1.6e-4 at step 800, 1.05e-4 at 1200, 6.7e-5 at 2000, 4.8e-5 at 2800. It crosses below green at first and above it from about step 1500; orange stays highest.
- $\eta$ = 4e-05, blue: 3e-4 at 400, 1.2e-4 at 1000, 6e-5 at 2000, 3.4e-5 at 2800. Green drops below it at about step 700; orange stays highest.
- $\eta$ = 0.0001, blue: 5e-4 at 200, 2.6e-4 at 400, 1.5e-4 at 1000, 6.5e-5 at 2000, 2.8e-5 at 2800. It lies between orange and green and meets orange at about 2800.

Footer: Understanding Optimization in Deep Learning with Central Flows

## Slide 55 — Summary (RMSProp)

**Summary**

When normalizing the gradient (i.e. via RMSProp), we change the effective step size and the effective sharpness

Training via (Scalar) RMSProp both adapts to the curvature of the loss landscape while also reducing the sharpness. (Scalar) RMSProp accelerates training because of the adaptive component and its effective sharpness reduction

The stationary preconditioner of RMSProp reveals the similarities and differences between second-order methods

## Slide 56 — Failures of Edge of Stability / Central Flows

**Failures of Edge of Stability / Central Flows**

Generally less reliable phenomenology for

- Cross-entropy loss
- Stochastic setting
- Modern optimizers such as AdamW
- Extremely high learning rates

Furthermore, it is mostly unknown why progressive sharpening happens

## Slide 57 — Your assignment

**Your assignment**

In your assignment, you will be analyzing where sharpness and effective sharpness stabilize as a function of different hyperparameters (learning rate, batch size, momentum, etc.).

It will be most helpful to first process EoS/Central Flows and what predictions they make. Then, you can run your experiments and see where the models made correct and incorrect predictions.

Footer: Understanding Optimization in Deep Learning with Central Flows

## Slide 58 — Why do we care about sharpness?

**Why do we care about sharpness?**

We’ve now reasoned about how decreasing sharpness can accelerate training from the perspective of increasing step size

Is there any other reason we should care about sharpness?

## Slide 59 — Generalization (train and validation loss)

![Slide 59 — Generalization (train and validation loss)](../images/08-sharpness-edge-of-stability-flat-minima/slide-59.jpg)

**Generalization**

So far in this class, we’ve considered model performance in the context of unlimited data for a fixed number of steps. However, we may be constrained by the number of samples rather than the number of steps

In this setting, train loss and validation loss are not correlated. Even though we can minimize train loss quite aggressively by memorizing samples, what we care about is loss on the validation set.

**Figure:** a small line chart titled "(c) $B = 512$", x "Epoch" (ticks 1, 4, 8, 12, linear), y with gridlines but no printed values or label. Legend: "Training CE" (blue dashed, square markers), "Validation CE" (brown-orange solid, square markers). Two series, each with points at epochs 1, 2, 4, 8 and 12. Both fall together from the top at epoch 1 to about the same point at epoch 2. Training CE then keeps falling at 4, 8 and 12, to the lowest point on the chart. Validation CE is slightly higher than training at 4, has its minimum at 8 and rises a little at 12.

Footer: Scaling Repeated-Data Pretraining: Batch Size, Regularization, and GPU-Time Tradeoffs

## Slide 60 — Generalization (flat and sharp minima)

![Slide 60 — Generalization (flat and sharp minima)](../images/08-sharpness-edge-of-stability-flat-minima/slide-60.jpg)

**Generalization**

There is a folklore intuition that flatter minima will display better generalization [[Hochreiter and Schmidhuber, 1997](https://www.bioinf.jku.at/publications/older/3304.pdf), [Dziugaite and Roy, 2017](https://arxiv.org/abs/1703.11008)]

**Figure:** a schematic of $f(x)$ with no numbers. A black solid curve, "Training Function", has a wide bowl whose bottom is the "Flat Minimum" and a narrow spike-shaped well whose bottom is the "Sharp Minimum". A red dashed curve, "Testing Function", is the same shape shifted slightly to the right. At the flat minimum's position the two curves are nearly at the same height; at the sharp minimum's position the testing curve is far above the training curve.

Caption printed with the figure: "Figure 1: A Conceptual Sketch of Flat and Sharp Minima. The Y-axis indicates value of the loss function and the X-axis the variables (parameters)"

Footer: On Large-Batch Training for Deep Learning: Generalization Gap and Sharp Minima

## Slide 61 — Fantastic Generalization

**Fantastic Generalization**

[Jiang et al, 2019](https://arxiv.org/abs/1912.02178) studies how well various generalization measures correlate with model performance over a sweep of 2187 models. Overall, they find that most measures correlate poorly, with sharpness being a promising contender

The table has no header row.

| | |
| --- | --- |
| $1/\alpha'$ sharpness mag | 0.516 |
| sum-of-fro/margin | 0.381 |
| pacbayes-orig | 0.360 |
| path-norm/margin | 0.305 |
| grad-noise-final | 0.292 |
| fro/spec | 0.243 |
| cross-entropy | 0.147 |
| # params | −0.15 |

Footer: Fantastic Generalization Measures and Where to Find Them

## Slide 62 — Fantastic Generalization? (weak and negative correlation)

![Slide 62 — Fantastic Generalization? (weak and negative correlation)](../images/08-sharpness-edge-of-stability-flat-minima/slide-62.jpg)

**Fantastic Generalization?**

However, later studies find that this correlation is actually quite weak and often negative as well [[Andriushchenko et al, 2023](https://arxiv.org/abs/2302.07011)], Furthermore, you can construct examples where the global minima are extremely sharp [[Dinh et al, 2017](https://arxiv.org/abs/1703.04933)]

**Figure:** four scatter charts, x "Adaptive $\ell_\infty$ worst-case sharpness (normalized)", logarithmic; y test error, linear. Marker colour is $\log_2$ LR (darker blue is a larger learning rate), marker size is "Augment." (large for True) and marker shape is "Mixup" (circle False, cross True). Values below are approximate ranges of the point clusters.

"**ResNets-18 with logit normalization**", x about 0.008 to 0.25:

- $\rho = 0.001$, $\tau = 0.30$, y "Test error" (0.04 to 0.16): three rising clusters. Small circles: error 0.11 to 0.17 at sharpness 0.01 to 0.05. Small crosses: 0.095 to 0.145 at 0.04 to 0.2. Large markers (augmented): 0.04 to 0.055 at 0.009 to 0.05.
- $\rho = 0.001$, $\tau = 0.18$, y "Test error (corruptions)" (0.275 to 0.450): small circles fall from about 0.45 to 0.38 as sharpness goes from 0.01 to 0.025 (0.39 to 0.425 out to 0.05); the other clusters rise from about 0.27 at 0.009 to 0.36 at 0.2.

"**ViTs with logit normalization**", x about 0.004 to 0.025:

- $\rho = 0.0005$, $\tau = -0.20$, y "Test error" (0.100 to 0.275): small circles 0.255 to 0.285 across 0.0055 to 0.015; small crosses fall from 0.27 at 0.004 to about 0.21 to 0.22 at 0.008 to 0.02; large circles about 0.085 to 0.11 across 0.009 to 0.025.
- $\rho = 0.0005$, $\tau = -0.23$, y "Test error (corruptions)" (0.36 to 0.46): small circles 0.435 to 0.465 over 0.0055 to 0.02; small crosses fall from 0.46 at 0.004 to about 0.42 at 0.01; large circles fall from 0.41 at 0.01 to about 0.37 to 0.39 beyond 0.014, with three near 0.365 at about 0.0095.

Footer: A Modern Look at the Relationship between Sharpness and Generalization

## Slide 63 — Fantastic Generalization? (reparametrization)

![Slide 63 — Fantastic Generalization? (reparametrization)](../images/08-sharpness-edge-of-stability-flat-minima/slide-63.jpg)

**Fantastic Generalization?**

You can construct examples where the global minima are extremely sharp [[Dinh et al, 2017](https://arxiv.org/abs/1703.04933)]. One general failure of sharpness is that is not invariant to your parameterization.

**Figure:** three wavy one-dimensional curves with no numbers, each with a row of dots on the horizontal midline and a red vertical line marking one minimum. "(a) Loss function with default parametrization": the marked minimum is a moderately curved trough. "(b) Loss function with reparametrization": the dots are spread apart around the marked minimum, which becomes a broad flat basin. "(c) Loss function with another reparametrization": the dots are crowded together there, and the marked minimum becomes a very narrow, sharp spike.

Footer: Sharp Minima Can Generalize For Deep Nets

## Slide 64 — Sharpness Aware Minimization (the proposal)

![Slide 64 — Sharpness Aware Minimization (the proposal)](../images/08-sharpness-edge-of-stability-flat-minima/slide-64.jpg)

**Sharpness Aware Minimization**

Suppose believed sharpness was good for training speed and generalization. Can we optimize for it?

We know of a few indirect knobs: high learning rate, low batch size

[Foret et al, 2020](https://arxiv.org/abs/2010.01412) proposed Sharpness-Aware Minimization (SAM) to directly optimize sharpness

**Figure:** a figure pasted from the paper, in three parts. Left, a dot plot with x "Error reduction (%)", linear, ticks 0, 20, 40, and one row of dots per group (approximate values):

- Cifar10 (purple): many points from 12 to 37.
- Cifar100 (green): 3 to 26.
- Imagenet (teal): 2 to 12.
- Finetuning (red): 2 to 17, and one at about 46.
- SVHN / F-MNIST (orange): one at about −4, the rest 4 to 13.
- Noisy Cifar (blue): about 26, 30, 34 and 41.

Middle and right, two 3D loss surfaces with no axes: a jagged red surface with a very narrow, deep spike, and a smooth bowl with a wide bottom.

Caption printed with the figure: "Figure 1: (left) Error rate reduction obtained by switching to SAM. Each point is a different dataset / model / data augmentation. (middle) A sharp minimum to which a ResNet trained with SGD converged. (right) A wide minimum to which the same ResNet trained with SAM converged."

Footer: Sharpness-Aware Minimization for Efficiently Improving Generalization

## Slide 65 — Sharpness Aware Minimization (objective)

**Sharpness Aware Minimization**

Core intuition: instead of seeking weights that have low loss, seek out minima where the entire region surrounding the weights also have low loss

Operationalized as minimize the loss under a bounded adversarial update around the weights

$$\min_{\boldsymbol{w}} L^{SAM}_ {\mathcal{S}}(\boldsymbol{w}) + \lambda \Vert \boldsymbol{w} \Vert_2^2 \quad \text{where} \quad L^{SAM}_ {\mathcal{S}}(\boldsymbol{w}) \triangleq \max_{\Vert \boldsymbol{\epsilon} \Vert_p \leq \rho} L_S(\boldsymbol{w} + \boldsymbol{\epsilon}),$$

In practice, the adversary is estimated via a gradient

Footer: Sharpness-Aware Minimization for Efficiently Improving Generalization

## Slide 66 — Sharpness Aware Minimization (reported results)

**Sharpness Aware Minimization**

Original paper reports improvements in generalization over standard SGD (at the cost of some extra compute)

Empirically, it is known to work best under label noise (analyzed in [Baek et al, 2024](https://arxiv.org/abs/2405.03676))

First table, pasted from the paper (no caption or metric is printed with it; bold as printed):

| Model | Augmentation | CIFAR-10 SAM | CIFAR-10 SGD | CIFAR-100 SAM | CIFAR-100 SGD |
| --- | --- | --- | --- | --- | --- |
| WRN-28-10 (200 epochs) | Basic | **2.7** ±0.1 | 3.5 ±0.1 | **16.5** ±0.2 | 18.8 ±0.2 |
| WRN-28-10 (200 epochs) | Cutout | **2.3** ±0.1 | 2.6 ±0.1 | **14.9** ±0.2 | 16.9 ±0.1 |
| WRN-28-10 (200 epochs) | AA | **2.1** ±\<0.1 | 2.3 ±0.1 | **13.6** ±0.2 | 15.8 ±0.2 |

Second table, with its printed caption "Table 4: Test accuracy on the clean test set for models trained on CIFAR-10 with noisy labels. Lower block is our implementation, upper block gives scores from the literature, per Jiang et al. (2019)." The columns are noise rates (%):

| Method | 20 | 40 | 60 | 80 |
| --- | --- | --- | --- | --- |
| Sanchez et al. (2019) | 94.0 | 92.8 | 90.3 | 74.1 |
| Zhang & Sabuncu (2018) | 89.7 | 87.6 | 82.7 | 67.9 |
| Lee et al. (2019) | 87.1 | 81.8 | 75.4 | - |
| Chen et al. (2019) | 89.7 | - | - | 52.3 |
| Huang et al. (2019) | 92.6 | 90.3 | 43.4 | - |
| MentorNet (2017) | 92.0 | 91.2 | 74.2 | 60.0 |
| Mixup (2017) | 94.0 | 91.5 | 86.8 | 76.9 |
| MentorMix (2019) | **95.6** | **94.2** | 91.3 | **81.0** |
| SGD (lower block starts) | 84.8 | 68.8 | 48.2 | 26.2 |
| Mixup | 93.0 | 90.0 | 83.8 | 70.2 |
| Bootstrap + Mixup | 93.3 | 92.0 | 87.6 | 72.0 |
| SAM | 95.1 | 93.4 | 90.5 | 77.9 |
| Bootstrap + SAM | 95.4 | **94.2** | **91.8** | 79.9 |

Footer: Sharpness-Aware Minimization for Efficiently Improving Generalization

## Slide 67 — Sharpness Aware Minimization (dependence on batch size)

![Slide 67 — Sharpness Aware Minimization (dependence on batch size)](../images/08-sharpness-edge-of-stability-flat-minima/slide-67.jpg)

**Sharpness Aware Minimization**

Original SAM paper found that SAM works better with a smaller batch size (denoted by m on the right)

Later it is theoretically proved that the sharpness SAM optimize for depends on batch size. At batch size 1, SAM actually minimizes a different version of sharpness, called the average case sharpness.

$$\min_{w} \thinspace L^{\text{avg}}_ S(w) + \lambda \Vert w \Vert_2^2, \qquad L^{\text{avg}}_ S(w) \triangleq \mathbb{E}_ {\epsilon \sim \text{Unif}(B_p(\rho))} [L_S(w + \epsilon)]$$

**Figure:** line chart with error bars, x $\rho$, linear, 0.00 to 0.15; y "Error rate (%)", linear, 0.04 to 0.08 (as printed). Legend "m": 1 (blue), 4 (orange), 16 (red), 64 (green), 256 (purple). Five series, all starting at about 0.053 at $\rho$ = 0.

- m = 1: 0.0447 at 0.02, minimum 0.043 at 0.03, 0.045 at 0.05, 0.056 at 0.075, 0.077 at 0.10, then off the top.
- m = 4: minimum 0.0426 at 0.04, 0.0437 at 0.05, 0.050 at 0.075, 0.060 at 0.10, off the top at about 0.13.
- m = 16: 0.044 at 0.03, minimum 0.0437 at 0.05, 0.045 at 0.075, 0.049 at 0.10, 0.0565 at 0.15.
- m = 64: 0.047 at 0.02, about 0.0455 from 0.04 to 0.10, 0.048 at 0.15.
- m = 256: 0.049 at 0.02, 0.048 at 0.04, minimum 0.047 at 0.075 to 0.10, 0.048 at 0.15.

Footer: Sharpness-Aware Minimization for Efficiently Improving Generalization

## Slide 68 — Application: Sharpness Aware Pretraining

![Slide 68 — Application: Sharpness Aware Pretraining](../images/08-sharpness-edge-of-stability-flat-minima/slide-68.jpg)

**Application: Sharpness Aware Pretraining**

One intuition is that flatter minima provide better initializations for fine-tuning. Therefore, seeking flatter minima (either via SAM or higher learning rates) can lead to pre-trained initializations that are more amenable to fine-tuning

**Figure 1:** bar chart, y "Pretraining benchmark accuracy", linear, ticks 39 to 43; x "Post-training dataset": Meta Math, StackMath QA, Tülu-3, MusicPile, and in a separate panel PTQ (4-bit). Legend: "Base model" (dashed lines: "OLMo baseline" navy, about 43.2; "SAM" pink, about 42.9) and "Post-trained" (bars: "OLMo baseline" grey-blue, "SAM" magenta). Each bar hangs down from its base model's line; the value below is its lower end.

| Post-training dataset | OLMo baseline | SAM | Printed label |
| --- | --- | --- | --- |
| Meta Math | about 41.8 | about 42.25 | −31% forgetting |
| StackMath QA | about 39.9 | about 40.6 | −22% |
| Tülu-3 | about 41.1 | about 41.85 | −35% |
| MusicPile | about 39.05 | about 39.0 | 0% |
| PTQ (4-bit) | about 38.9 | about 40.6 | −40% |

**Figure 2 (a)**, "base model": y "Pretraining loss", linear, 3.42 to 3.46, with a downward arrow; x "Pretraining LR", logarithmic. One black line through five coloured dots: 1e-4 (dark purple) 3.437, 3e-4 (purple) 3.410, 6e-4 (magenta) 3.412, 1e-3 (red) 3.425, 3e-3 (light orange) 3.469.

**Figure 2 (b)**, "base model + fine-tuning": y "Fine-tuning loss", linear, 2.5 to 2.8, downward arrow; x "Pretraining loss", linear, about 3.5 to 5, with an arrow pointing left. No legend; the five series have the colours of the dots in (a), so they correspond to the five learning rates.

- Dark purple circles (1e-4): 2.74 at 3.7, then about 2.68 to 2.69 from 4.2 to 4.9.
- Purple triangles (3e-4): 2.81 at 3.55, 2.66 at 3.7, 2.60 at 4.0, 2.59 at 4.3, 2.645 at 4.95.
- Magenta squares (6e-4): 2.72 at 3.55, 2.56 at 3.85, 2.555 at 4.15, 2.575 at 4.9.
- Red pentagons (1e-3): 2.55 at 3.8, 2.535 at 3.9 and 4.35.
- Light orange diamonds (3e-3): 2.60 at 3.6, 2.51 at 3.85, 2.50 at 4.05 and 4.25, 2.535 at 4.85.

Footer: Sharpness-Aware Pretraining Mitigates Catastrophic Forgetting

## Slide 69 — Sharpness Testimonials

**Sharpness Testimonials**

“I feel like I should’ve been nerd sniped by this for at most 6 months of first year of grad school 😂 not 2 years”

“I feel like I should have been nerd sniped for my whole PhD. Sharpness is the only interesting problem in ML”

“I realize sharpness is not the solution to generalization before I enter my PhD and stop working on it, I am still glad that I make this choice”

“Sharpness is super interesting. It’s just that at some point, I realized it’s not useful.“

## Slide 70 — Summary (generalization and optimizing sharpness)

**Summary**

Sharpness, in addition to accelerating convergence, may or may not improve generalization when limited by samples

We can try to directly optimize for sharpness, though it’s unclear what we are actually optimizing

Sharpness can serve as a helpful mental model for algorithm design in components such as fine-tuning
