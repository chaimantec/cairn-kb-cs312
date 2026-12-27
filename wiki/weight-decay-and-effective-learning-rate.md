# Weight decay and the effective learning rate

Weight decay is usually taught as a way to keep models simple. In a transformer trained once through its data, its main job is different: it keeps the size of the
weights, and through that the *real* learning rate, under control. Source: [Lecture 3](04-noisy-quadratic-model-momentum-weight-decay.md),
≈55:04–1:09:49 and ≈1:16:43; slide numbers are PDF pages. Later sections add the Quiz 1, 2 and 3 reviews, labelled as such.

## Step 1: layer norm makes the loss ignore weight size

RMS norm divides a vector by its length and multiplies by a learned gain $\gamma$ (Lecture 3, slide 34, ≈56:37):

$$\text{Norm}(x) = \frac{x}{\sqrt{\Vert x \Vert_2^2 + \epsilon}} \thinspace \gamma$$

Double the matrix $A$ in $\text{Norm}(Ax)$ and nothing changes. The loss is **scale-invariant** in $A$. With pre-norm and QK norm, most of a transformer's weights are nearly
in this position. The clearest exception is the output head, which feeds the softmax directly, so its size sets the model's confidence (≈1:02:50–1:03:35).

*(As printed, the slide divides by the full length and not by the root mean square. That only changes a constant.)*

## Step 2: so the weights drift outwards

If changing the length of the weights does not affect the loss, the gradient cannot point along them. It is tangent to the sphere they lie on, and a step along a tangent lands
outside the sphere. Every update therefore lengthens the weights a little, more so at a higher learning rate (Lecture 3, slide 35, ≈57:23).

![Lecture 3, slide 35 — Norm drift in norm invariant models](../raw/images/04-noisy-quadratic-model-momentum-weight-decay/slide-35.png)

*Lecture 3, slide 35 — the update is tangent to the sphere and pushes the weights out, weight decay pulls them in, and the norm settles where the two balance. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pdf)*

Weight decay pulls inwards. The two forces balance at an equilibrium norm, which the weights approach from either side. In the lecture's toy
problem, with learning rate $\eta$, weight decay $\lambda$ and gradient size $G$, which the slide does not define further (Lecture 3, slide 36, ≈58:10–58:56), it is

$$r^\ast = \left( \frac{\eta G^2}{2\lambda} \right)^{1/4}$$

![Lecture 3, slide 36 — Norm drift in the toy case](../raw/images/04-noisy-quadratic-model-momentum-weight-decay/slide-36.jpg)

*Lecture 3, slide 36 — two runs with weight decay meet at the same norm from above and below; without it (orange) the norm keeps growing. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pdf)*

Without decay there is no equilibrium, and the norm just grows. That is the answer to the quiz question about the course model's total parameter
norm (Lecture 3, slide 33, ≈55:04, ≈58:56). The [Quiz 1 review](03-basic-hyperparameter-tuning-scaling-quiz.md) gives the measured answer. Only linear decay with weight decay 0.1
ends below its peak norm, 3-15% below; linear decay without weight decay, and a constant rate with or without it, are still at their highest
when training ends. No run's gradient norm doubled, unlike the rise reported by AdamC (Quiz 1 review, slides 32 and 35, ≈20:05–21:40). A lower
learning rate and weight decay each slow the growth, and only the two together turn it down (slide 33).

![Lecture 3, slide 33 — Part 2: Norms, weight decay, hyperball](../raw/images/04-noisy-quadratic-model-momentum-weight-decay/slide-33.jpg)

*Lecture 3, slide 33 — the total parameter norm in four of the course's runs: green grows throughout, blue levels off, and purple turns down. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pdf)*

## Step 3: and the learning rate quietly shrinks

For scale-invariant weights only the *direction* matters, so the meaningful step size is an angle. The same step turns a long vector less than a short one. For
gradient descent on weights $\theta$ the **effective learning rate** is (Lecture 3, slide 37, ≈59:43)

$$\eta_{\text{eff}} = \frac{\eta}{\Vert \theta \Vert_2^2}$$

One factor of the norm comes from turning a step into an angle. The other comes from the gradient, which is itself smaller at larger weights.

![Lecture 3, slide 37 — Do we care if the norm drifts?](../raw/images/04-noisy-quadratic-model-momentum-weight-decay/slide-37.jpg)

*Lecture 3, slide 37 — larger norm, smaller gradient: the order of the four runs on the left is reversed on the right. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pdf)*

So the loss does not care about the norm, but training does. Growing weights lower a learning rate that you tuned with care, on a schedule you did not choose
(≈1:00:32).

> **Two formulas, both in the deck.** Slide 35, taken from a blog post on weight decay, gives $\eta_{\text{eff}} \approx \eta / \Vert W \Vert \propto \sqrt{\eta\lambda}$ and an equilibrium
> norm proportional to $\sqrt{\eta/\lambda}$. Slides 36 and 37 have the norm squared and a fourth root. The lecture does not compare them. An explanation that is ours and not the lecture's: the difference
> fits the type of update. Slide 35's step has a size that does not depend on the weights (as when updates are normalized), while a raw gradient shrinks as the weights grow.

## Step 4: schedules make it worse

Change the learning rate and the equilibrium moves, but the norm takes time to follow. In the toy run with warm-up and decay, a run that starts with small weights first overshoots the intended rate, and
later both runs lag. The norm is still large from earlier, so the effective rate falls below target for the rest of training
(Lecture 3, slide 38, ≈1:01:17–1:02:04).

![Lecture 3, slide 38 — Back to our toy case](../raw/images/04-noisy-quadratic-model-momentum-weight-decay/slide-38.jpg)

*Lecture 3, slide 38 — with a schedule the norm lags behind its target, so the effective learning rate misses the intended one (dashed). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pdf)*

## Using weight decay as the control

**Tie it to the learning rate.** Defazio (2025) lets weight decay follow the schedule, with $\alpha_t$ the learning rate at step $t$ and $\alpha_{\max}$ its peak, so that the ratio of gradient to
weight settles at a constant (Lecture 3, slide 39, ≈1:05:11–1:05:58):

$$\lambda_t = \lambda \frac{\alpha_t}{\alpha_{\max}}$$

**Or remove the need for it**, by fixing the norm outright: [Hyperball](hyperball.md).

## Evidence

![Lecture 3, slide 40 — Evidence for this view](../raw/images/04-noisy-quadratic-model-momentum-weight-decay/slide-40.jpg)

*Lecture 3, slide 40 — three pieces of evidence; on the right, runs without decay that copy the effective learning rate also copy the loss. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pdf)*

- **2017, van Laarhoven:** the norm is set jointly by learning rate and regularization (Lecture 3, slide 40, ≈1:06:44).
- **2019, Zhang et al.:** with weight decay the effective learning rate climbs back part of the way after the first two scheduled drops; without it, it stays flat and lower. They identify three effects of
  weight decay, of which norm control is one.
- **2024, D'Angelo et al.:** in one-pass language-model training, a run with **no** weight decay that copies the effective learning rate of a decayed run also copies its
  loss curve (≈1:07:30–1:08:17). The full-precision copies stay within about 0.03 of the originals. The half-precision (bf16) copies follow along and then blow up partway through.

The heading over that last chart says weight decay "improves loss in one pass SGD". In the chart, the run without decay is lowest until about iteration 36,000. After about 46,000 it is the highest,
but only just: the three settings end between about 3.28 and 3.30. Use it as evidence about the *mechanism*, not about how much decay gains.

## The product of learning rate and weight decay, on the course's model

The [Quiz 2 review](06-optimization-hyperparameter-invariants-quiz.md) turns this into two working rules for the course's d8 model.

**Keep the product.** In Assignment 2's joint sweeps the loss contours over learning rate $\eta$ and weight decay $\lambda$ are ellipses
tilted along lines of constant $\eta\lambda$, so moving along such a line costs little and moving across it costs a lot (Quiz 2 review,
slide 12, ≈4:44–5:31). The extra loss grows roughly as the square of how many doublings the product is off:

$$\text{excess loss} \approx k \left( \log_2 \frac{\eta\lambda}{(\eta\lambda)^\ast} \right)^2$$

with $(\eta\lambda)^\ast$ the best product and $k$ about 0.007 to 0.009 at budgets from 0.3B to 1.2B tokens, and 0.024 at 0.15B
(Quiz 2 review, slide 15). On a cosine-decay grid at 1.2288B tokens it predicted a cell four times off the best product to within about
0.002 (Quiz 2 review, slide 16). It is rough: the cell a quarter of the best product came out well below the rule, and points with the right product but
an unusual split between $\eta$ and $\lambda$ sit above it (Quiz 2 review, slides 15 and 16). The best product itself falls as the token budget
grows (Quiz 2 review, slide 15).

**At large batch, raise the weight decay.** Fitted against batch size, the best weight decay follows one power law from batch 8 to 256,
while the best learning rate stops following its power law above batch 64 (Quiz 2 review, slide 34). At batch 512, multiplying the weight
decay by 8 beat multiplying the learning rate by 8, or both by $\sqrt{8}$, at every seed, though all three have the same product (Quiz 2
review, slides 35 and 36, ≈17:14–18:46). Keeping the batch-64 pair, a product eight times too small, cost 0.07 to 0.11.

## The weight-decay timescale, on the course's model

The [Quiz 3 review](09-optimization-loss-landscapes-quiz.md) uses the same mechanism in time. A change of learning rate leaves a transient that fades over about $1/(\eta\lambda)$ updates, 3,333 at the defaults
$\eta$ = .003 and $\lambda$ = .1 (Quiz 3 review, slide 9). A run launched at four times the right learning rate had weights twice as large, by root mean square, when the rate was corrected, and still 1.22 times as large when the
cooldown began, so for a while the correct rate acted like a lower effective one (Quiz 3 review, slide 11). The product $\eta\lambda$ sets this timescale, but it does not set the sharpness: at the same product, higher weight decay
gave a much sharper model, 11.5 against 6.0 and 3.0 (Quiz 3 review, slide 36); see [flat minima and SAM](flat-minima-and-sam.md#the-evidence).

## In practice

- Tuning weight decay is partly tuning the learning rate, so the two can be traded against each other (≈1:16:43).
- A rising parameter norm is not a bug in the forward pass. It is a reason to check the effective learning rate; see [debugging training](debugging-training.md#which-anomalies-matter).
- This account is about one-pass training. When data is repeated, large weight decay changes results in its own right, as the repeated-data case shows (Lecture 2, slide 11); see
  [hyperparameter tuning](hyperparameter-tuning.md). [Lecture 10](15-regularization-fine-tuning-limited-data.md) gives the details: on 200M
  tokens the best weight decay is 0.8 to 3.2, "over 30 times higher than standard practice of 0.1", and only with it does loss keep falling
  as models grow (Lecture 10, slides 37–39). Whether that is regularization or the effective-learning-rate effect above, Kotha does not
  know; the generalization assignment asks it (Lecture 10, slide 45, ≈28:37–30:09). See
  [pre-training with limited data](data-constrained-pretraining.md).
- Weight decay also has a compression reading: the squared norm is the cost of encoding the weights with a Gaussian of fixed width, so loss plus weight decay is a crude [description length](minimum-description-length.md) (Van Camp and Hinton 1993; Lecture 11, slide 48, ≈31:16–32:03).

## Related pages

[Lecture 11](16-compression-description-length-generalization.md) · [Quiz 1 review](03-basic-hyperparameter-tuning-scaling-quiz.md) · [Quiz 2 review](06-optimization-hyperparameter-invariants-quiz.md) · [Quiz 3 review](09-optimization-loss-landscapes-quiz.md) · [Hyperball](hyperball.md) · [Optimizers](optimizers.md) · [Learning-rate sweeps](learning-rate-sweeps.md) · [Debugging training](debugging-training.md) ·
[Muon](muon.md#what-large-runs-add), which also needs weight decay at scale
