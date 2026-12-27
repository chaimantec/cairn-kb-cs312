# Signal propagation

A deep network trains only if signals survive the trip: activations going up and gradients coming back down. If either shrinks or grows by a steady factor at each layer, it has vanished or exploded after enough layers.
*Signal propagation* theory studies this at initialization and asks which networks keep signals intact at any depth. Source: [Lecture 7](10-signal-propagation-residual-connections.md) unless another lecture is named.

## What has to survive

| | Forward | Backward |
| --- | --- | --- |
| **Magnitude** | $q^l$: variance of the activations at layer $l$ | $\tilde{q}^l$: variance of the gradients |
| **Geometry** | $c^l$: correlation between two inputs | the spectrum of the Jacobian $J$ |

(Slide 21, ≈29:30–31:46.) Magnitude is what [µP](mup-and-width-scaling.md) and Xavier initialization also track; Lecture 2 shows the idea as a debugging tool ([Lecture 2](02-hyperparameter-tuning-scaling-laws-debugging.md#looking-inside-the-model), slide 50).
Geometry is new here. If two different inputs end up pointing the same way, the network can no longer tell them apart. If they end up unrelated, whatever they had in common has been scrambled. µP asks how to choose learning rates as *width* grows, and this theory asks which initializations can be trained as *depth* grows, but the calculations
are nearly the same (≈37:57).

## Order, chaos and the line between

For a plain MLP with weight variance $\sigma_w^2 / n$ ($n$ is the width) and bias variance $\sigma_b^2$, one number $\chi_1$ gives the factor by which the angle between two inputs changes at each layer (slides 22 and 23, ≈32:32–35:38):

- $\chi_1 \lt 1$, **ordered**: all inputs come to look alike. Large biases lead here.
- $\chi_1 \gt 1$, **chaotic**: similar inputs become unrelated. Large weights lead here.
- $\chi_1 = 1$, **critical**: information passes through any number of layers.

![Slide 23 — The phase diagram](../raw/images/10-signal-propagation-residual-connections/slide-23.jpg)

*Lecture 7, slide 23 — the two phases in the plane of weight and bias variance (a); only on the dashed line do signals survive great depth. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_07.pdf)*

## Trainable depth

A factor per layer gives a length scale in layers, similar to a half-life (slide 24, ≈36:25):

$$\xi_c = \frac{1}{-\log \chi_1}$$

Networks turn out to be trainable up to roughly $6 \xi_c$ layers, on MNIST and CIFAR-10, with SGD and RMSProp, and with dropout, which shortens $\xi_c$. The curve comes from the initialization alone, and it predicts where trained networks reach high accuracy (≈37:12–38:44).

![Slide 24 — Prediction: trainable depth](../raw/images/10-signal-propagation-residual-connections/slide-24.jpg)

*Lecture 7, slide 24 — accuracy (red) by depth and weight variance, with the theory's curves (dashed white). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_07.pdf)*

## Variance tracking

With residual connections you can do a simpler version by hand: write down how the variance of the stream changes at each block. If a block adds $\alpha^2$ times the stream's variance, the variance after $l$ blocks is $(1 + \alpha^2)^l$ (slide 25, ≈41:04–42:35).

| Design | Variance after $l$ of $L$ blocks | Trainable when very deep? |
| --- | --- | --- |
| Residual, no norm | $2^l$ | no |
| Residual, norm on the branch | $1 + l$ | yes |
| Residual, branch times $1/\sqrt{L}$ | $(1 + 1/L)^l$, below $e$ | yes |

The measured results agree (slide 27); see [norm placement](normalization-placement.md). Hashimoto recommends this as the habit to keep: ask whether a vector grows or shrinks, how much of the stream it makes up, and what repetition does to it (≈51:07, ≈55:00–55:46).

## The end-to-end Jacobian

A finer view is the Jacobian of the last layer with respect to the first. Its singular values say how much each direction is stretched on the way through. When all are close to 1, a state called **dynamical isometry**, nothing explodes or vanishes in either direction (slide 37, ≈1:02:01–1:03:34). It usually cannot be derived on paper, but it
can sometimes be computed numerically, and there are ways to control it:

- **Orthogonal weights** act as rotations and keep the singular values of a linear network at 1 (slide 38, ≈1:04:21).
- **A smooth activation** such as tanh or erf, used near 0 where it is almost linear. ReLU spreads the singular values as layers are added, even with orthogonal weights (slide 39, ≈1:05:07).
- **Starting at the identity.** Any design that begins as the identity function has a perfect Jacobian at first, and training can move away from there slowly. This is how SkipInit, ReZero and hyper-connections work (≈47:15).

![Slide 39 — Nonlinearities can be a key bottleneck](../raw/images/10-signal-propagation-residual-connections/slide-39.jpg)

*Lecture 7, slide 39 — singular values s at depths 2 to 128: the tail grows to about 18 with ReLU (B) and stays under 3 with erf (D). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_07.pdf)*

## Training without residual connections

A [residual connection](residual-connections.md) is the easy way to get good propagation. To check that the theory is more than an explanation after the fact, people have used it to train deep networks that have none (≈59:39–1:01:13).

**A plain 10,000-layer convolutional network** trains with tanh, small pre-activations, critical variances and orthogonal initialization (slides 40 and 41, ≈1:05:52–1:07:25). But it does no better than one of about 1,200 layers. It starts out as nearly a linear model, and the depth is not used.

**A skipless transformer** is harder, because attention averages tokens, and repeated averaging makes them identical within a few layers (slide 43, ≈1:08:12). The solution is to fix the token similarities you want at each layer and solve backwards for the attention matrices that produce them (slide 44, ≈1:09:43). A 36-block model then
trains to a loss of 2.79 on WikiText-103, where it was stuck at about 7.5 before, but it needs about five times the steps of a normal transformer to match its loss (slides 46 and 47, ≈1:10:29).

![Slide 46 — Skipless transformers train…](../raw/images/10-signal-propagation-residual-connections/slide-46.jpg)

*Lecture 7, slide 46 — training loss of a normal transformer (blue) and of three skipless ones; e-spa (red) does best among them. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_07.pdf)*

## Along time instead of depth

A recurrent network is a deep network laid along a sequence, so the same product of Jacobians appears, with the same vanishing and exploding. It is worse, because every step uses the same weights and stretches the same directions (Lecture 8, slides 11 and 12, ≈13:53–16:15). The LSTM's answer is again a straight path. But two things differ:
each step has an input that must not be lost, and nothing requires a sequence to be processed step by step. That is why [Lecture 8](11-time-mixing-lstms-attention-ssms.md) ends up with gates and [attention](attention-and-attention-sinks.md), and why careful initialization alone, which works in depth, did not help language models (Lecture 8, slide 16, ≈25:30). See [recurrent networks](recurrent-networks.md).

Lecture 8 also widens the end-to-end Jacobian to one block for each pair of input and output positions, $M_{ts} = \partial y_t / \partial x_s$, which adds two questions to signal propagation: how inputs are mixed, and how many can be remembered (Lecture 8, slide 8, ≈8:32–10:49).

**Measured in the [Quiz 4 review](12-architecture-stability-depth-time-quiz.md#q3-rnns-and-transformers-across-time).** On the assignment's four-block
tanh RNN, the gradient of the last target's loss with respect to the first layer's hidden state falls exponentially with distance: at
the first token it is about $10^{-17}$ of its value at the last. The GRU's falls far less, and the transformer's hardly at all, apart from
a rise over the most recent tokens and a spike at the first position from the [attention sink](attention-and-attention-sinks.md). The
gradient of the loss averaged over the sequence is flat for all three, since every position's own loss is part of it (Quiz 4 review,
slides 18, 20 and 21, ≈12:29–14:00). Across depth, the same review finds that the stream grows about as fast in the RNN as in the
transformer, 2.29 times against 1.95 times over four blocks, while a plain tanh RNN without residuals or MLPs stops growing after layer 2: the
growth comes from the residual structure, not from attention (Quiz 4 review, slides 8 and 9, ≈3:56–4:43).

## How far to trust it

- It is a theory of **initialization**. It says whether training can start, not how good the result is.
- **Good propagation does not mean the depth is used.** The 10,000-layer network shows this, and so do the idle late layers of residual networks ([residual connections](residual-connections.md#many-layers-do-little)).
- **The identity is not always best.** [Hyper-connections and attention residuals](hyper-connections-and-attention-residuals.md) mix streams or layers and do better in practice. Hashimoto calls the principle a very useful rule of thumb and not an ironclad law (≈1:18:22).
- The experiments shown are on small image tasks or in published papers, not on the [d8 model](d8-model-organism.md).

## Related pages

[Realized expressivity](realized-expressivity.md) · [Depth versus width](depth-versus-width.md) · [Residual connections](residual-connections.md) · [Norm placement](normalization-placement.md) · [Hyper-connections and attention residuals](hyper-connections-and-attention-residuals.md) · [µP and width scaling](mup-and-width-scaling.md) ·
[Recurrent networks](recurrent-networks.md) · [Debugging training](debugging-training.md)
