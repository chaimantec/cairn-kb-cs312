# Lecture 6 — Sharpness, Edge of Stability & Flat Minima

Suhas Kotha, Stanford CS312, Fall 2026 (Thursday, October 15) ·
[video](https://www.youtube.com/watch?v=Om_E0KNlXrE) (71 min) ·
[slides (PDF)](https://deep-learning-alchemy.github.io/assets/slides/lecture_06.pdf) ·
[slide-by-slide text](../raw/slides/08-sharpness-edge-of-stability-flat-minima.md) ·
[transcript](../raw/transcripts/08-sharpness-edge-of-stability-flat-minima.md)

**What this lecture establishes.** *Sharpness* is the largest eigenvalue of the [Hessian](hessian-and-curvature.md), the curvature in the steepest direction. On a quadratic, gradient descent with learning rate
$\eta$ diverges once the sharpness passes $2/\eta$. Neural networks do something else: sharpness climbs to $2/\eta$, training oscillates, the oscillation itself pushes the sharpness back down, and the run hovers at this
**edge of stability**. Averaging out the oscillation gives a differential equation, the **central flow**, that predicts the smoothed course of training. The same analysis explains what momentum, small batches and
adaptive optimizers do. The last part asks whether low sharpness also means better *generalization*. The evidence is mixed, but the idea has produced a useful algorithm, sharpness-aware minimization.

This is the course's Lecture 6 and the eighth recording in the catalog. It completes the pair that began with [Lecture 5](07-loss-landscapes-basins-river-valleys-saddle-points.md). The deck prints no slide
numbers, so "slide N" means PDF page N. Timestamps (≈M:SS) point into the video and the [transcript](../raw/transcripts/08-sharpness-edge-of-stability-flat-minima.md). On 24 slides the figure is an animation, and the
images here show its finished frame, which the course's PDF does not. The first two thirds closely follow the tutorial at <https://centralflows.github.io> by Jeremy Cohen and Alex Damian (slide 3, ≈0:51–1:37), and none of the
results are from the course's own model.

## Contents

1. [What a quadratic predicts](#what-a-quadratic-predicts)
2. [What networks do instead](#what-networks-do-instead)
3. [Self-stabilization: the third term](#self-stabilization-the-third-term)
4. [Gradient flow, and where it fails](#gradient-flow-and-where-it-fails)
5. [The central flow](#the-central-flow)
6. [What it says about the river valley](#what-it-says-about-the-river-valley)
7. [Momentum and batch size](#momentum-and-batch-size)
8. [Scalar RMSProp: an adaptive step size](#scalar-rmsprop-an-adaptive-step-size)
9. [What the learning rate of an adaptive optimizer does](#what-the-learning-rate-of-an-adaptive-optimizer-does)
10. [RMSProp: one step size per parameter](#rmsprop-one-step-size-per-parameter)
11. [Where the theory is weak](#where-the-theory-is-weak)
12. [Does flat mean better generalization?](#does-flat-mean-better-generalization)
13. [Sharpness-aware minimization](#sharpness-aware-minimization)
14. [Sharpness and fine-tuning](#sharpness-and-fine-tuning)
15. [Summary](#summary)
16. [Questions from the class](#questions-from-the-class)

## What a quadratic predicts

Take the loss $\frac{1}{2} S x^2$, whose sharpness is $S$. Gradient descent multiplies $x$ by $1 - \eta S$ at each step. If $S \lt 2/\eta$ the iterates close in on the minimum. If $S \gt 2/\eta$ every step lands further out on the
opposite side (slide 4, ≈2:23).

![Slide 4 — Traditional quadratic intuition](../raw/images/08-sharpness-edge-of-stability-flat-minima/slide-4.jpg)

*Slide 4 — below the threshold the iterates close in on the minimum, above it they climb out of the bowl. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_06.pdf)*

With many dimensions the rule applies to every eigenvalue of the Hessian. One direction above $2/\eta$ is enough for the run to oscillate along it and diverge (slide 5, ≈3:08). That is why only the *largest* eigenvalue matters. It is the
stability condition of the [noisy quadratic model](noisy-quadratic-model.md), with $S$ in place of $h_i$.

![Slide 5 — Traditional quadratic intuition](../raw/images/08-sharpness-edge-of-stability-flat-minima/slide-5.jpg)

*Slide 5 — two directions: the steep one, q₁, is past the threshold, so the path swings ever wider along it. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_06.pdf)*

## What networks do instead

The natural guess is that a network which trains without blowing up stays in the stable region $S(w) \le 2/\eta$ from start to finish (slide 6, ≈3:08–3:54).

![Slide 6 — Sharpness in deep networks](../raw/images/08-sharpness-edge-of-stability-flat-minima/slide-6.jpg)

*Slide 6 — the guess: from the initial weights to the final ones, training never leaves the stable region (grey). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_06.pdf)*

The experiments use full-batch gradient descent on a real network, probably on CIFAR images (≈5:30–6:16). What happens, in order (≈3:54–5:30):

1. **Sharpness climbs.** As the loss falls, sharpness rises from about 45 to past 100, which is $2/\eta$ here (slide 7). This steady rise is called *progressive sharpening*.
2. **Oscillation begins.** The weights swing back and forth along the top eigenvector, wider each time, and the loss shoots up (slide 8). So far this is what the quadratic predicts.
3. **Sharpness drops by itself.** Within about 20 steps it falls from about 111 to about 90, the swings die out and the loss comes back down (slide 9). A quadratic cannot do this: its curvature is constant.
4. **The cycle repeats.** Over 8,000 steps the loss falls unevenly, with spikes, while the sharpness hovers around $2/\eta$ (slide 10).

![Slide 7 — Sharpness in deep networks](../raw/images/08-sharpness-edge-of-stability-flat-minima/slide-7.jpg)

*Slide 7 — sharpness (right) rises throughout early training and crosses the dotted line at 2/η = 100. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_06.pdf)*

![Slide 8 — Sharpness in deep networks](../raw/images/08-sharpness-edge-of-stability-flat-minima/slide-8.jpg)

*Slide 8 — a zoom on the crossing: the displacement along the top eigenvector (right) grows with every step and the loss turns up. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_06.pdf)*

![Slide 9 — Sharpness in deep networks](../raw/images/08-sharpness-edge-of-stability-flat-minima/slide-9.jpg)

*Slide 9 — then sharpness falls back below the line, and the oscillation dies away. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_06.pdf)*

![Slide 10 — Sharpness in deep networks](../raw/images/08-sharpness-edge-of-stability-flat-minima/slide-10.jpg)

*Slide 10 — the full run: the loss falls with spikes while sharpness hovers at 2/η. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_06.pdf)*

**The learning rate sets the level.** Halving $\eta$ from 0.02 to 0.01 doubles the threshold from 100 to 200, and sharpness settles there instead (slide 11, ≈6:16–7:03).

![Slide 11 — Sharpness in deep networks](../raw/images/08-sharpness-edge-of-stability-flat-minima/slide-11.jpg)

*Slide 11 — two learning rates, two levels: 0.02 (blue) settles at about 100 and 0.01 (orange) at about 200. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_06.pdf)*

So the corrected picture is a run that drifts to the border of the stable region and bounces along it (slide 12, ≈7:03): the **edge of stability**.

![Slide 12 — Sharpness in deep networks](../raw/images/08-sharpness-edge-of-stability-flat-minima/slide-12.jpg)

*Slide 12 — the corrected picture: the path reaches the border of the stable region and bounces along it to the end. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_06.pdf)*

The loss spikes are unusually strong here because the whole training set is used for each step. SGD shows similar behaviour with a different threshold (slide 13, ≈7:50). Nor is it only the top eigenvalue: several of them climb to $2/\eta$ one after another and stay
there (slide 16, ≈10:56).

![Slide 16 — Multiple eigenvalues](../raw/images/08-sharpness-edge-of-stability-flat-minima/slide-16.jpg)

*Slide 16 — three of the top four eigenvalues have reached the threshold by about step 3,000. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_06.pdf)*

## Self-stabilization: the third term

Why does the sharpness fall? Write the weights as $w = \overline{w} + xu$, where $u$ is the top eigenvector and $x$ is how far the weights are displaced along it. Expand the gradient in $x$ (slides 14 and 15, ≈8:37–10:10):

$$\nabla L(\overline{w} + xu) = \nabla L(\overline{w}) + x \thinspace S(\overline{w}) \thinspace u + \frac{1}{2} x^2 \thinspace \nabla S(\overline{w}) + \mathcal{O}(x^3)$$

- **The first term** is the ordinary gradient.
- **The second term** pulls back toward the centre, in proportion to the displacement. It is the quadratic picture, and it causes the oscillation.
- **The third term** is new. The curvature along $u$ is $u^\top H(\overline{w}) u$, which is the top eigenvalue, that is, the sharpness. So this term is the *gradient of the sharpness*, and a descent step moves against it.

Gradient descent therefore takes a step that **reduces the sharpness**, of size $\frac{1}{2}\eta x^2$. The further the weights swing, the stronger the push. That is a feedback loop: high sharpness makes the swings grow, and big swings bring the sharpness down.
The analysis is informal. Nothing rules out a role for fourth or fifth terms, so the test is whether it predicts experiments (≈10:10–10:56).

## Gradient flow, and where it fails

Exact dynamics are hard, so theory usually replaces discrete steps with a differential equation, the *gradient flow* (slide 17, ≈10:56–11:43):

$$\frac{dw}{dt} = -\eta \thinspace \nabla L(w)$$

It tracks real training closely, up to the edge of stability. After that it goes on sharpening without limit, and its loss, sharpness and predictions all part from the real run (slide 18, ≈11:43–12:28). It has only the first-order term, so it knows nothing of the oscillation or of what the oscillation does.

![Slide 18 — Gradient Flow](../raw/images/08-sharpness-edge-of-stability-flat-minima/slide-18.jpg)

*Slide 18 — gradient flow (red dashed) matches gradient descent (blue) until sharpness reaches the threshold, then leaves it. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_06.pdf)*

## The central flow

The remedy is to model where the run is *on average* and leave out the bouncing, while keeping the effect the bouncing has (slide 19, ≈12:28–13:13).

![Slide 19 — Central Flow](../raw/images/08-sharpness-edge-of-stability-flat-minima/slide-19.jpg)

*Slide 19 — gradient descent (blue) zig-zags, gradient flow (red) takes another path altogether, and the central flow (black) runs through the middle of the zig-zag. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_06.pdf)*

**Derivation** for one eigenvalue at the edge (slides 20–22, ≈13:13–17:56). Write each iterate as a time-averaged position plus a displacement, $w_t = w(t) + x_t u(t)$, expand the gradient as above and average over time. The displacement averages to zero, so the oscillation term
cancels. Its square does not, so the sharpness term stays:

$$\mathbb{E}[\nabla L(w_t)] \approx \nabla L(w(t)) + \frac{1}{2} \mathbb{E}[x_t^2] \thinspace \nabla S(w(t))$$

That suggests a flow with an unknown amount of oscillation, $\sigma^2(t)$:

$$\frac{dw}{dt} = -\eta \left[ \nabla L(w) + \frac{1}{2} \sigma^2(t) \nabla S(w) \right]$$

To find $\sigma^2(t)$, use the one thing experiments show: at the edge of stability, the averaged sharpness stops changing. Setting $dS/dt = 0$ and applying the chain rule leaves exactly one solution:

$$\sigma^2(t) = \frac{2 \langle -\nabla L(w), \nabla S(w) \rangle}{\Vert \nabla S(w) \Vert^2}$$

In words, the oscillation is just strong enough to cancel the sharpening that plain descent would cause.

**It works.** The central flow follows the average of the loss, the sharpness and the network's output on one test example, and it stays close to the real weights where gradient flow drifts away (slide 23, ≈17:56–18:41).

![Slide 23 — Central Flow](../raw/images/08-sharpness-edge-of-stability-flat-minima/slide-23.jpg)

*Slide 23 — the central flow (black dashed) runs through the middle of the noisy gradient-descent curves; its distance to the real weights (far right) stays near zero. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_06.pdf)*

The flat sharpness was *assumed*, so it is no surprise. Kotha counts the loss and the network's outputs as the surprising predictions (≈20:13). The idea extends to several eigenvalues at once, including ones not yet at the edge (slide 24), and to the
individual outputs for single examples, which swing widely around the predicted average (slide 25, ≈22:31–23:17).

![Slide 24 — Central Flow](../raw/images/08-sharpness-edge-of-stability-flat-minima/slide-24.jpg)

*Slide 24 — the version for several eigenvalues; the middle panel counts how many are oscillating, stepping from 0 to 3. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_06.pdf)*

![Slide 25 — Central Flow](../raw/images/08-sharpness-edge-of-stability-flat-minima/slide-25.jpg)

*Slide 25 — outputs for three examples over 100 steps: each oscillates around the central flow's prediction (dashed). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_06.pdf)*

## What it says about the river valley

Lecture 5's [river valley](river-valley.md) has training bounce between two walls while it drifts downstream. The central flow is the path along the river (slide 26, ≈23:17–24:49). Two consequences:

- **The loss you measure is higher than the loss at the centre.** The flow knows how strong the oscillation is, so it can add it back: $L(w(t)) + \frac{1}{\eta} \mathrm{tr} \thinspace \Sigma(t)$, where $\Sigma(t)$ describes the oscillations in all directions. This matches the time average of the real loss.
- **The same holds for gradient norms.** Most of the gradient belongs to the bouncing. The squared norm averages between 3 and 4 while the flow's own is near zero.

![Slide 26 — River valley predictions](../raw/images/08-sharpness-edge-of-stability-flat-minima/slide-26.jpg)

*Slide 26 — left, the picture; middle, the loss at the river (solid black) lies below the measured loss (blue), and adding the oscillation back (dashed) recovers its average; right, the same for the squared gradient norm. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_06.pdf)*

Two movements happen at once, and they are easy to confuse (slide 27, ≈25:34): bouncing from wall to wall, caused by high sharpness, and moving up and down the walls, because the sharpness itself keeps rising above the threshold and falling below it.

![Slide 27 — River valley predictions](../raw/images/08-sharpness-edge-of-stability-flat-minima/slide-27.jpg)

*Slide 27 — gradient descent bounces between the walls while the central flow follows the valley floor. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_06.pdf)*

**So far** (slide 28, ≈26:25). Quadratics predict divergence above a threshold. Networks bring the sharpness down instead, and gradient descent does this *implicitly*, without being told to. Tracking averaged weights gives a flow with correct predictions, on CNNs, ResNets, vision
transformers, LSTMs, transformers and Mamba (≈29:33).

![Slide 28 — Summary](../raw/images/08-sharpness-edge-of-stability-flat-minima/slide-28.jpg)

*Slide 28 — central-flow predictions (dashed) against real loss curves on six architectures. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_06.pdf)*

## Momentum and batch size

Three things separate this setting from Adam: momentum, minibatches and adaptive step sizes (slide 29, ≈30:21). The question for each is what the *effective* learning rate is, since that sets where sharpness settles.

**Momentum, full batch: the threshold goes up.** Momentum with decay $\beta$ applies a running sum of past gradients, $g_t + \beta g_{t-1} + \beta^2 g_{t-2} + \dots$ In full-batch training successive gradients point in nearly opposite directions: their cosine similarity falls to about −0.9
([Lecture 5](07-loss-landscapes-basins-river-valleys-saddle-points.md#the-river-valley), slide 43, repeated here on slide 31). So the terms alternate in sign and partly cancel (slide 31, ≈31:07–32:39):

$$g - \beta g + \beta^2 g - \beta^3 g + \dots = \frac{g}{1 + \beta}$$

The effective learning rate is $\eta/(1+\beta)$ and the threshold becomes $2(1+\beta)/\eta$. This is the regime where [momentum](momentum-and-preconditioning.md) lets you raise the learning rate.

**Momentum, small batch: the threshold goes down.** With minibatches, noise dominates and successive gradients are nearly uncorrelated. They no longer cancel, so momentum amplifies them. The slide's estimate is a factor of $1/(1-\beta)$, which puts the threshold at
$2(1-\beta)/\eta$ (slide 32, ≈33:26–35:02).

*Our note, not the lecture's:* the slide reaches this factor by adding variances and writes the variance of $\beta g$ as if it were $\beta$ times that of $g$. For independent gradients it is $\beta^2$ times, and the sum would be $\mathrm{Var}(g)/(1-\beta^2)$. The measurements below do follow $1-\beta$.

**The measurements agree** (slide 33, ≈35:47). On a small network at $\eta = 0.004$, so $2/\eta = 500$, the level where sharpness settles goes from 500 with no momentum to about 976 at $\beta = 0.95$ in full-batch training. At batch size 8 it goes from about 533 down to about 46 at $\beta = 0.9$.

![Slide 33 — Interaction with momentum](../raw/images/08-sharpness-edge-of-stability-flat-minima/slide-33.jpg)

*Slide 33 — the same knob with opposite effects: more momentum raises the stable sharpness with full batches (left) and lowers it at batch size 8 (right). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_06.pdf)*

The minibatch case is not fully solved. The slide points to Andreyev et al. (2026) and Song et al. (2026) for current analyses.

## Scalar RMSProp: an adaptive step size

Start with the simplest adaptive optimizer, Adam without momentum and with a single number $\nu$ for the whole network (slide 34, ≈36:35):

$$\nu_t = \beta_2 \nu_{t-1} + (1 - \beta_2) \Vert \nabla L(w_t) \Vert^2, \qquad w_{t+1} = w_t - \frac{\eta}{\sqrt{\nu_t}} \nabla L(w_t)$$

$\nu$ is a running average of the squared gradient norm. The step size is now $\eta/\sqrt{\nu_t}$, the *effective step size*, so oscillation should start when the **effective sharpness** $\eta S/\sqrt{\nu_t}$ passes 2 (slide 35, ≈37:21–38:09).

**It does.** Effective sharpness overshoots to about 3.5 and then settles around 2, while the plain sharpness keeps growing, from near 0 to about 95 in 330 steps (slide 36, ≈38:09–38:56).

![Slide 36 — Scalar RMSProp](../raw/images/08-sharpness-edge-of-stability-flat-minima/slide-36.jpg)

*Slide 36 — the plain sharpness (bottom left) keeps rising while the effective sharpness (bottom right) settles around 2. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_06.pdf)*

**Two forces stabilize it** (slide 37, ≈38:56–39:43):

1. As before, oscillation reduces the sharpness $S$ itself.
2. New: oscillation makes gradients larger, so $\nu$ grows and the step size shrinks. Effective sharpness falls without any change in the landscape.

![Slide 37 — Scalar RMSProp](../raw/images/08-sharpness-edge-of-stability-flat-minima/slide-37.jpg)

*Slide 37 — one cycle: as the oscillation peaks, sharpness dips slightly (bottom middle) and ν more than doubles (bottom right). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_06.pdf)*

**$\beta_2$ sets the balance.** A higher $\beta_2$ makes $\nu$ slower to react, so more of the work falls to the first force (slide 38, ≈40:35–41:23). In the cycle shown, at $\beta_2 = 0.99$ sharpness dips from about 65 to 61 while $\nu$ goes from 0.033 to 0.08. At 0.999 sharpness
drops from about 67 to 49 while $\nu$ rises only to about 0.055. In the long run the higher $\beta_2$ ends with **lower sharpness and lower $\nu$**, at the same effective sharpness (slide 39, ≈42:10).

![Slide 38 — Scalar RMSProp](../raw/images/08-sharpness-edge-of-stability-flat-minima/slide-38.jpg)

*Slide 38 — one cycle at two settings: with β₂ = 0.999 (orange) sharpness itself falls much further and ν rises much less. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_06.pdf)*

![Slide 39 — Scalar RMSProp](../raw/images/08-sharpness-edge-of-stability-flat-minima/slide-39.jpg)

*Slide 39 — the long run: the same effective sharpness of about 2, but lower sharpness and lower ν with β₂ = 0.999 (orange). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_06.pdf)*

**Its flows.** Dropping the oscillation gives the *stable flow*, the counterpart of gradient flow, and it fails in the same way at the edge (slide 40, ≈42:10–42:57).

![Slide 40 — Scalar RMSProp](../raw/images/08-sharpness-edge-of-stability-flat-minima/slide-40.jpg)

*Slide 40 — the stable flow (red dashed) leaves the real run once effective sharpness passes 2. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_06.pdf)*

The central flow has to track two averages, because oscillation also inflates the gradient norm (slide 41, ≈42:57–43:43):

$$\frac{dw}{dt} = -\frac{\eta}{\sqrt{\nu}} \left[ \nabla L(w) + \frac{1}{2} \sigma^2(t) \nabla S(w) \right], \qquad
\frac{d\nu}{dt} = \frac{1-\beta_2}{\beta_2} \left[ \Vert \nabla L(w) \Vert^2 + \sigma^2(t) S(w)^2 - \nu \right]$$

Again only one $\sigma^2(t)$ keeps the effective sharpness at 2, and the result predicts the loss, the sharpness and $\nu$ (slide 42, ≈43:43–44:29).

![Slide 42 — Scalar RMSProp](../raw/images/08-sharpness-edge-of-stability-flat-minima/slide-42.jpg)

*Slide 42 — central flows (black dashed) through the middle of the loss, sharpness and ν curves at both settings. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_06.pdf)*

## What the learning rate of an adaptive optimizer does

**It adapts to the landscape.** With the effective sharpness fixed at 2, the effective step size must be $2/S(w)$, the largest stable step at that point. The optimizer finds it without ever computing the sharpness. The slide calls this one precise sense in which RMSProp *adapts* to the loss landscape
(slide 43, ≈44:29–45:15).

**It also flattens it.** Putting $2/S$ into the flow shows a second effect (slide 44, ≈46:03):

$$\frac{dw}{dt} = -\frac{2}{S(w)} \left[ \nabla L(w) + \frac{1}{2} \sigma^2(w; \eta, \beta_2) \nabla S(w) \right]$$

The factor in front adapts the step; the term inside the brackets lowers the sharpness. Because this is an equation, you can delete the second term and see what it was worth (slide 45, ≈46:50–47:35). Without it, after 1,000 steps the sharpness is about 330 instead of about 160, the step size is roughly
half, and the loss is about 0.157 instead of 0.104. **Flatter regions allow larger steps, and larger steps train faster.**

![Slide 45 — Scalar RMSProp](../raw/images/08-sharpness-edge-of-stability-flat-minima/slide-45.jpg)

*Slide 45 — the central flow with its sharpness term removed (red dashed): sharpness grows faster, steps shrink and the loss falls more slowly. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_06.pdf)*

**So why does the learning rate matter?** At the edge of stability the effective step size is $2/S$, whatever $\eta$ is. A larger $\eta$ still helps, but indirectly: it strengthens the sharpness regularization, which lowers $S$, which raises $2/S$ (slide 46, ≈48:21–49:07). It is not simply
that the steps get bigger.

## RMSProp: one step size per parameter

Full RMSProp keeps a separate $\nu$ for each parameter. It is Adam without momentum, and it amounts to *diagonal preconditioning* with $P = \mathrm{diag}(\sqrt{\nu_t}/\eta)$ (slide 47, ≈49:07–49:53). People often say this resembles Newton's method, but it uses only first-order information, so the question is what this
preconditioner really is.

The loss curve is smooth. Individual coordinates still oscillate, and the edge of stability shows up in the *effective Hessian* $P^{-1}H$, whose top eigenvalues settle at 2 (slides 48 and 49, ≈50:39). A central flow exists here too. It has no simple closed form, and the lecture skips the
derivation (slide 50, ≈51:30).

![Slide 48 — RMSProp](../raw/images/08-sharpness-edge-of-stability-flat-minima/slide-48.jpg)

*Slide 48 — a smooth loss (far left) hides strong oscillation in single coordinates. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_06.pdf)*

![Slide 49 — RMSProp](../raw/images/08-sharpness-edge-of-stability-flat-minima/slide-49.jpg)

*Slide 49 — the leading eigenvalues of the effective Hessian settle at 2. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_06.pdf)*

![Slide 50 — RMSProp](../raw/images/08-sharpness-edge-of-stability-flat-minima/slide-50.jpg)

*Slide 50 — the central flow for RMSProp follows the loss and all four eigenvalues; the stable flow drifts away (right). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_06.pdf)*

**What the preconditioner solves.** Where $\nu$ has settled, the preconditioner is the solution of an optimization problem (slide 51, ≈51:30–52:17):

$$\overline{P}(w) = \underset{P \text{ diagonal}, \thinspace P \succeq 0}{\mathrm{argmin}} \enspace \mathrm{trace}(P) + \frac{1}{\eta^2} \Vert \nabla L(w) \Vert^2_{P^{-1}} \quad \text{such that} \quad H(w) \preceq 2P$$

- **The constraint** keeps every direction stable (≈52:17).
- **The first term** is the sum of the inverse effective learning rates. Making it small makes the steps as large as stability allows. This is the useful part: optimizing it alone is much faster than gradient descent (slide 52, ≈53:04). Without the restriction to diagonal
  matrices its solution would be $\frac{1}{2}H(w)$, that is, preconditioning with the Hessian (slide 53, ≈53:54). In this sense RMSProp comes as close to a second-order method as a diagonal matrix can.
- **The second term** is the optimization speed itself, and RMSProp *minimizes* it. So this term slows training down (slide 54, ≈53:54–54:40). In the charts the full RMSProp preconditioner is slower than the first term alone, and early on even slower than gradient descent at the two smaller learning rates.

![Slide 54 — RMSProp](../raw/images/08-sharpness-edge-of-stability-flat-minima/slide-54.jpg)

*Slide 54 — speed of loss decrease (log scale): using only the first term (orange) beats RMSProp's own preconditioner (blue) almost throughout. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_06.pdf)*

Kotha suggests this may point to a better algorithm: keep the first term and drop the second (≈54:40).

**In short** (slide 55, ≈54:40–55:28): RMSProp adapts to curvature and also lowers sharpness, and both speed up training. Knowing what its preconditioner optimizes shows where it resembles a second-order method and where it does not.

## Where the theory is weak

The picture is less reliable for cross-entropy loss (the clean results use mean squared error), for minibatch training, for full modern optimizers such as AdamW, and at very high learning rates (slide 56, ≈55:28–56:13).

And **nobody knows why progressive sharpening happens.** Everything above explains what stops the sharpness from rising, not why it rises. Kotha jokes about extra credit for a student who finds out (≈56:13–56:58).

[Assignment 3](../sources.md#assignments) measures where sharpness and effective sharpness settle on the course's own model as learning rate, batch size and momentum change. Kotha's advice is to write down what the theory predicts first and then see where it fails (slide 57, ≈56:13).

## Does flat mean better generalization?

So far low sharpness is good because it allows larger steps. The older reason to care is generalization (slide 58, ≈56:58–57:45).

The course's runs never repeat data, so training and validation loss agree. With a **limited dataset** you train on the same samples again and again: the training loss keeps falling while the validation loss levels off or rises (slide 59, ≈57:45–58:31).

![Slide 59 — Generalization](../raw/images/08-sharpness-edge-of-stability-flat-minima/slide-59.jpg)

*Slide 59 — repeated data: training loss (blue dashed) keeps falling over 12 epochs while validation loss (orange) turns up after 8. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_06.pdf)*

**The intuition** goes back to Hochreiter and Schmidhuber (1997). Training and test losses are slightly shifted copies of each other. In a wide minimum a small shift costs little, in a narrow one a lot (slide 60, ≈58:31–59:17).

![Slide 60 — Generalization](../raw/images/08-sharpness-edge-of-stability-flat-minima/slide-60.jpg)

*Slide 60 — the same sideways shift between training and test loss costs little at the flat minimum and much at the sharp one. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_06.pdf)*

**The evidence is mixed.**

- **For.** Jiang et al. (2019) trained 2,187 models and correlated many proposed measures with generalization. Most did poorly. A sharpness measure scored highest of those on the slide, at 0.516, and the parameter count scored −0.15 (slide 61, ≈59:17–1:00:03). Kotha adds that the author objects when people conclude
  that sharpness works.
- **Against.** Andriushchenko et al. (2023) find weak and sometimes *negative* correlations. For ResNets the rank correlation $\tau$ is 0.30 and 0.18; for vision transformers it is −0.20 and −0.23, so sharper models did slightly better (slide 62, ≈1:00:03–1:00:48).

![Slide 62 — Fantastic Generalization?](../raw/images/08-sharpness-edge-of-stability-flat-minima/slide-62.jpg)

*Slide 62 — test error against sharpness: loosely increasing for ResNets (left pair), decreasing for vision transformers (right pair). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_06.pdf)*

- **A flaw in the measure.** Sharpness depends on how the weights are parametrized. Rewriting a network so that it computes *the same function* changes its Hessian, so a global minimum can be made as sharp as you like (Dinh et al. 2017; slide 63, ≈1:00:48–1:01:36).

![Slide 63 — Fantastic Generalization?](../raw/images/08-sharpness-edge-of-stability-flat-minima/slide-63.jpg)

*Slide 63 — one function in three parametrizations: the same minimum looks wide or narrow. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_06.pdf)*

## Sharpness-aware minimization

If you believe in low sharpness, you can get it indirectly, with a high learning rate or a small batch (≈1:01:36–1:02:23). **Sharpness-aware minimization** (SAM, Foret et al. 2020) aims at it directly (slide 64).

![Slide 64 — Sharpness Aware Minimization](../raw/images/08-sharpness-edge-of-stability-flat-minima/slide-64.jpg)

*Slide 64 — left, error reductions from switching to SAM; right, the minimum SGD found and the wide one SAM found. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_06.pdf)*

Instead of weights with a low loss, look for weights whose whole neighbourhood has a low loss (slide 65, ≈1:02:23–1:03:08):

$$\min_{w} \enspace L_S^{SAM}(w) + \lambda \Vert w \Vert_2^2 \qquad \text{where} \qquad L_S^{SAM}(w) = \max_{\Vert \epsilon \Vert_p \le \rho} L_S(w + \epsilon)$$

Here $\rho$ is the size of the neighbourhood, $\epsilon$ a perturbation inside it, and $S$ in this formula is the training set, not the sharpness. In practice you find a nearby bad point with one gradient step and take the gradient there, which costs extra compute.

**Results.** A wide ResNet's error falls from 3.5% to 2.7% on CIFAR-10 and from 18.8% to 16.5% on CIFAR-100 with basic augmentation. The gain is largest with wrong labels: with 80% label noise, SGD reaches 26.2% test accuracy and SAM 77.9% (slide 66, ≈1:03:08–1:03:56).

**But does it work for the stated reason?** SAM does better with a *smaller* batch $m$ for the perturbation (slide 67, ≈1:03:56–1:04:42). Kotha says batch size 1 is best; on the chart, 1 and 4 are nearly tied and 4 is slightly lower. It was later proved that at batch size 1 SAM minimizes a different quantity, the
*average* loss over random perturbations instead of the worst case. So its success may have little to do with the top eigenvalue.

![Slide 67 — Sharpness Aware Minimization](../raw/images/08-sharpness-edge-of-stability-flat-minima/slide-67.jpg)

*Slide 67 — error against neighbourhood size ρ: the smallest perturbation batches, 1 and 4, reach the lowest error but are the most sensitive to ρ. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_06.pdf)*

Kotha calls this a common pattern in deep learning research: a toy picture suggests an algorithm, the algorithm works, and then it turns out to work for another reason (≈1:04:42–1:05:28).

## Sharpness and fine-tuning

A mental model that is often wrong can still suggest something useful (≈1:05:28–1:06:15). If a pre-trained model sits in a flat region, fine-tuning steps should damage it less. "Sharpness-Aware Pretraining" tests this in two ways (slide 68, ≈1:06:15–1:07:47):

- **Pre-train with SAM.** The base model is slightly worse, with a benchmark accuracy of about 42.9 against 43.2. After fine-tuning it has forgotten less: 31% less on MetaMath, 22% on StackMathQA, 35% on Tülu-3, but no less on MusicPile. Quantizing to 4 bits costs it 40% less.
- **Pre-train with a higher learning rate.** By the $2/\eta$ rule that lowers sharpness. A rate of 3e-3 gives the worst base model of the five shown, with a loss of about 3.47 against 3.41. After fine-tuning it offers most of the best trade-offs between the old loss and the new one.

![Slide 68 — Application: Sharpness Aware Pretraining](../raw/images/08-sharpness-edge-of-stability-flat-minima/slide-68.jpg)

*Slide 68 — left, SAM (pink) loses less of its pre-training accuracy than the baseline (blue) in four of five cases; right, the highest pre-training rate (light orange) gives a worse base model but the lowest fine-tuning loss. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_06.pdf)*

So this is one of the few cases where **pre-training loss is a poor guide to how good a model is**. If you plan to fine-tune, sharpness matters too (≈1:07:47–1:08:32).

## Summary

Kotha calls sharpness probably one of the softest mental models in the course: hard to reason about, sometimes useful, often frustrating. Kotha collected testimonials from friends who worked on it (slide 69, ≈1:08:32–1:10:05). One calls it "the only interesting problem in ML". Another: "I
realize sharpness is not the solution to generalization before I enter my PhD and stop working on it, I am still glad that I make this choice."

From slide 70 (≈1:10:05–1:10:52):

- Lower sharpness speeds up convergence. It may or may not improve generalization when data is limited.
- You can try to optimize for it directly, though it is unclear what is really being optimized.
- It can still help in designing algorithms, for instance for fine-tuning.

## Questions from the class

**Is this gradient descent on a quadratic?** (≈5:30) No, a deep network on real data. On a quadratic the sharpness could not come back down and the run would diverge.

**Is the central flow just the removal of the second term?** (≈19:28) Yes, together with adding the third. You average out the oscillation, which is chaotic and hard to model, and keep its effect.

**Which predictions are interesting, if you set the sharpness to be constant?** (≈19:28–20:13) The loss and the outputs on single examples. The assumption concerns sharpness only, and yet it gives the right averaged weights.

**Can this explain double descent?** (≈20:58–21:45) Probably not. Double descent is usually about how much a learner gets from a given number of samples, not about one training run. If the loss of a single run rose and fell again, the central flow should ideally predict it.

**Are the loss spikes exactly where sharpness exceeds $2/\eta$?** (≈21:45–22:31) The central flow cannot say, since it tracks averages only. In the experiments, the spikes come at the same time as the oscillation along the top eigenvector.

**What does this say about annealing the learning rate?** (≈27:13–28:01) Another member of the course staff answers. Two things happen at once: the oscillation shrinks, so you move nearer the river, and the landscape gets sharper, because the threshold $2/\eta$ rises.

**Why does it get sharper?** (≈28:01–29:33) There seems to be a constant push toward higher sharpness, progressive sharpening, and the edge of stability only holds it back. When the threshold rises, the push continues to the new one. Why the push exists is not known; it is
described as "an invisible force".

## Related pages

[Edge of stability](edge-of-stability.md) · [Adaptive step sizes and RMSProp](adaptive-step-sizes.md) · [Flat minima and SAM](flat-minima-and-sam.md) · [The Hessian and curvature](hessian-and-curvature.md) ·
[The river valley](river-valley.md) · [Momentum and preconditioning](momentum-and-preconditioning.md) · [Optimizers](optimizers.md) · [Noisy quadratic model](noisy-quadratic-model.md)
