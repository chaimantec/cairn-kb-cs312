# Lecture 7 — Signal Propagation & Residual Connections

Tatsunori Hashimoto, Stanford CS312, Fall 2026 (Thursday, October 22) ·
[video](https://www.youtube.com/watch?v=QLb1KU19C0Y) (79 min) ·
[slides (PDF)](https://deep-learning-alchemy.github.io/assets/slides/lecture_07.pdf) ·
[slide-by-slide text](../raw/slides/10-signal-propagation-residual-connections.md) ·
[transcript](../raw/transcripts/10-signal-propagation-residual-connections.md)

**What this lecture establishes.** Deep networks are hard to train because signals, both activations going forward and gradients going backward, die out or blow up as they pass through many layers. The **residual connection** fixes this by giving
them a straight path, and experiments show that almost anything placed on that path hurts. A theory of **signal propagation**, built with the same tools as [µP](mup-and-width-scaling.md), explains why: what has to stay stable at initialization is the size of the
signals and the angle between them. The theory predicts how deep a plain network can be trained, why normalization helps and where to put it, and how to train a 10,000-layer network with no residual connections at all. The lecture ends with newer designs, hyper-connections and
attention residuals, that improve on the plain residual connection while breaking the simple rule.

This is the course's Lecture 7 and the tenth recording in the catalog. It opens the architecture unit. The deck prints no slide numbers, so "slide N" means PDF page N. Timestamps (≈M:SS) point into the video and the
[transcript](../raw/transcripts/10-signal-propagation-residual-connections.md). Nearly all results come from published papers with other models; only slide 12 is from the course's own [d8 model](d8-model-organism.md).

## Contents

1. [Why depth was hard](#why-depth-was-hard)
2. [The residual connection](#the-residual-connection)
3. [Do not touch the shortcut](#do-not-touch-the-shortcut)
4. [What goes into the stream matters too](#what-goes-into-the-stream-matters-too)
5. [Deep on paper, shallow in effect](#deep-on-paper-shallow-in-effect)
6. [A theory of signal propagation](#a-theory-of-signal-propagation)
7. [Trainable depth: a prediction that works](#trainable-depth-a-prediction-that-works)
8. [What normalization does to the stream](#what-normalization-does-to-the-stream)
9. [Pre-norm, post-norm and both](#pre-norm-post-norm-and-both)
10. [Training without batch norm](#training-without-batch-norm)
11. [Stress test: 10,000 layers without residuals](#stress-test-10000-layers-without-residuals)
12. [Transformers without skips](#transformers-without-skips)
13. [Exceptions: improving on the residual](#exceptions-improving-on-the-residual)
14. [Summary](#summary)
15. [Questions from the class](#questions-from-the-class)

## Why depth was hard

Hashimoto does not offer a grand theory of architectures. They are "a little bit less clear" than optimizers, and most progress has come from large-scale trial and ablation (slide 3, ≈0:05–0:54). So the lecture takes one tractable idea, depth.

For a long time even five layers was a challenge. In a 2010 study by Glorot and Bengio, the top hidden layer's activations fall to almost zero early in training and stay there for about 100 epochs (slide 4, ≈1:40).

![Slide 4 — Deep networks were hard to train for decades](../raw/images/10-signal-propagation-residual-connections/slide-4.jpg)

*Slide 4 — layer 4 (black) is squashed to zero almost at once, while the layers below it stay active. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_07.pdf)*

The first remedy was to avoid training end to end: pre-train each layer by itself, then fine-tune the stack (slide 5, ≈3:12).

![Slide 5 — Initial workarounds: build depth one layer at a time](../raw/images/10-signal-propagation-residual-connections/slide-5.jpg)

*Slide 5 — stacked Restricted Boltzmann Machines, trained greedily one layer at a time. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_07.pdf)*

The second was better scaling: initialization that keeps activations the same size in every layer, batch norm, ReLU, and later orthogonal initialization. These reached dozens of layers (slide 6, ≈4:00–4:46).

![Slide 6 — Advancements in initialization and normalization](../raw/images/10-signal-propagation-residual-connections/slide-6.jpg)

*Slide 6 — left, activations by layer: they shrink layer by layer before the better initialization (top) and keep one shape after it (bottom). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_07.pdf)*

Then progress stopped. A 56-layer plain network has higher *training* error than a 20-layer one. The deeper network could copy the shallower one, so this is not a lack of expressive power and not overfitting. It is an optimization failure (slide 7, ≈4:46–5:33).

![Slide 7 — But, limits to this set of tricks](../raw/images/10-signal-propagation-residual-connections/slide-7.jpg)

*Slide 7 — without residual connections the deeper network is worse, on ImageNet (left) and CIFAR-10, in training error (middle) as well as test error (right). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_07.pdf)*

## The residual connection

Instead of replacing the signal, each block adds a correction to it. The input has a "highway" to the output, and the error signal has the same highway back (≈6:18–7:05). With it, the picture reverses: ResNet-34 beats ResNet-18, with top-1 errors of 25.0 and 27.9 (slide 8).

![Slide 8 — One of the core modern advances: residual connections](../raw/images/10-signal-propagation-residual-connections/slide-8.jpg)

*Slide 8 — with residual connections the 34-layer network (red) ends below the 18-layer one (cyan). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_07.pdf)*

The original design (v1) still had a ReLU on the main path, after each addition. A ReLU zeroes out roughly half the signal, and its gradient there is zero too. Version 2 moves everything off the path, so that the stream is a pure sum:

$$x_L = x_l + \sum_{i=l}^{L-1} F(x_i)$$

where $x_l$ is the stream entering block $l$, $F(x_i)$ is what block $i$ adds and $L$ is the last layer. (The slide writes the sum without its limits.) A 1,001-layer network then reaches 4.92% error instead of 7.61% (slide 10, ≈9:24–10:09).

![Slide 10 — Core to ResNets (v1 and v2)](../raw/images/10-signal-propagation-residual-connections/slide-10.jpg)

*Slide 10 — moving the ReLU off the main path (b) lowers both training loss (dashed) and test error (solid) at 1,001 layers. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_07.pdf)*

## Do not touch the shortcut

He et al. tried many modifications of the shortcut on a 110-layer ResNet. Every one was worse than leaving it alone (slide 11, ≈11:40–13:13).

| On the shortcut | On the branch | Error (%) | Note |
| --- | --- | --- | --- |
| 1 (original) | 1 | **6.61** | |
| 0 | 1 | fail | a plain network |
| 0.5 | 1 | fail | |
| 0.5 | 0.5 | 12.35 | |
| gate $1 - g(x)$ | gate $g(x)$ | fail, 8.70, 9.81 | gate bias 0 to −5, −6, −7 |
| gate $1 - g(x)$ | 1 | 12.86, 6.91 | gate bias 0, −6 |
| $1 \times 1$ convolution | 1 | 12.22 | |
| dropout 0.5 | 1 | fail | |

![Slide 11 — What happens if we mess with the shortcuts?](../raw/images/10-signal-propagation-residual-connections/slide-11.jpg)

*Slide 11 — the six variants; the grey arrow is the shortcut, and (b) to (f) each put something on it. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_07.pdf)*

A factor $\lambda$ on each shortcut compounds to $\lambda^{L-l}$ over the layers between $l$ and $L$, so 0.5 kills the signal. The gates that work are the ones whose bias of −6 or −7 starts them fully open, "basically the same as a constant ResNet" (≈13:13).

**The course's model shows a milder version.** In the Lecture 1 experiment, halving the skip hurts (3.2269 against 2.9267) and Gaussian noise barely matters (slide 12, ≈13:58). Hashimoto suggests that the effect is smaller because the network is much shallower. The numbers are on
[residual connections](residual-connections.md).

**Why is noise harmless and dropout fatal?** Look at the backward pass. Dropping a unit cuts its gradient to zero. Adding noise leaves every gradient path open and only makes the gradient noisier (≈14:45, ≈16:19).

## What goes into the stream matters too

A clean shortcut is not enough. In slide 13, variants (c), (d) and (e) all have one, yet their errors differ (≈15:33).

| Variant | ResNet-110 | ResNet-164 |
| --- | --- | --- |
| (a) original | 6.61 | 5.93 |
| (b) BN after addition | 8.17 | 6.50 |
| (c) ReLU before addition | 7.84 | 6.14 |
| (d) ReLU-only pre-activation | 6.71 | 5.91 |
| (e) full pre-activation | **6.37** | **5.46** |

![Slide 13 — What about the batch norm?](../raw/images/10-signal-propagation-residual-connections/slide-13.jpg)

*Slide 13 — the same parts in five orders; only the full pre-activation (e) beats the original at both depths. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_07.pdf)*

With a ReLU just before the addition, a block can only add positive numbers, so the stream keeps growing. You want blocks that can add positive and negative corrections (≈15:33).

## Deep on paper, shallow in effect

**Most blocks contribute little.** Sorted by size, the layer responses of a ResNet have a few large values and a long tail of small ones, and they are mostly smaller than a plain network's (slide 14, ≈17:52).

![Slide 14 — Residual blocks learn small corrections](../raw/images/10-signal-propagation-residual-connections/slide-14.jpg)

*Slide 14 — size (standard deviation) of each layer's response, in network order (top) and sorted (bottom): the 110-layer ResNet (black) has a long, low tail. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_07.pdf)*

**The unraveled view.** Because the blocks add, you can expand the network into all the routes a signal can take, each block being either used or skipped. Three blocks give eight paths. Veit et al. read a ResNet as an *ensemble* of such paths (slide 15, ≈18:39–19:24).
Removing any one block of a 110-layer ResNet usually changes nothing, while removing a layer of VGG, which has no skips, sends its error to about 0.9 (≈20:11). On the charts a few blocks do matter: the first on CIFAR-10, and three on ImageNet.

![Slide 15 — A ResNet is an ensemble of short paths](../raw/images/10-signal-propagation-residual-connections/slide-15.jpg)

*Slide 15 — top, a three-block network and the same network unrolled into paths; bottom, error after deleting one block: VGG (orange) breaks every time, the ResNets (blue) only at a few blocks. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_07.pdf)*

**The gradient uses the short paths.** Path lengths follow a binomial distribution, centred near 27 in the 54-block example. But a path's gradient shrinks exponentially with its length, so nearly all of the gradient arrives through paths of about 5 to 15 blocks (slide 16, ≈20:57). The network is "shallow in a way" (≈20:57).

![Slide 16 — The gradient comes from the short paths](../raw/images/10-signal-propagation-residual-connections/slide-16.jpg)

*Slide 16 — many long paths (a), times a gradient that decays with length (b), leaves a total concentrated on short paths (c). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_07.pdf)*

**Language models do the same.** In DeepSeek-7B, Qwen3-8B and LLaMa2-13B, deleting one layer past about the 18th barely moves the MMLU score, with a few exceptions, while deleting certain early layers costs 20 to 50 points (slide 17, ≈21:43). The representations of neighbouring late layers are also nearly the same.
(Hashimoto says the "angular distance" there is high, ≈22:29; the chart shows that the distance is *low*, so it is the similarity that is high.)

![Slide 17 — The same experiment on a 2025 LLM](../raw/images/10-signal-propagation-residual-connections/slide-17.jpg)

*Slide 17 — top, the score lost by deleting each layer: near zero for the late layers of (b), (c) and (d); bottom, yellow means two layers hold almost the same representation. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_07.pdf)*

So a residual network is not "a free expressivity lunch" (≈22:29). It is easy to train because it stays close to the identity, and the price is that many layers may do little.

## A theory of signal propagation

Keeping the residual clean is a rule of thumb. A theory should explain finer choices, such as where the norms go, and ideally suggest networks that work *without* residuals (slide 20, ≈27:11–27:57). The model is a plain deep MLP (slide 21, ≈29:30):

$$h^l = W^l \phi(h^{l-1}) + b^l, \qquad W^l_{ij} \sim N(0, \sigma_w^2 / n), \qquad b^l_i \sim N(0, \sigma_b^2)$$

Here $h^l$ is layer $l$'s vector, $\phi$ the activation function and $n$ the width. The only "architecture" choices are the two initialization scales $\sigma_w$ and $\sigma_b$. Unlike in µP, the learning rate and the multipliers are left alone (≈29:30). Two kinds of quantity are tracked:

| | Forward | Backward |
| --- | --- | --- |
| **Magnitude** (as in µP) | $q^l$, the variance of the activations | $\tilde{q}^l$, the variance of the gradients |
| **Geometry** (new) | $c^l$, the correlation of two inputs | the spectrum of the Jacobian $J$ |

The new part is geometry. Send two different inputs $a$ and $b$ through the network and follow their correlation

$$c^l = \frac{q^l_{ab}}{\sqrt{q^l_{aa} \cdot q^l_{bb}}}$$

A single number, $\chi_1$, says how the angle between them is multiplied at each layer (slide 22, ≈32:32–33:19):

- $\chi_1 \lt 1$, **ordered**. The two inputs collapse onto each other, and the network can no longer tell them apart.
- $\chi_1 \gt 1$, **chaotic**. They drift apart until nothing of their original relation is left.
- $\chi_1 = 1$, **critical**. The relation survives to any depth.

![Slide 22 — What is our goal this time?](../raw/images/10-signal-propagation-residual-connections/slide-22.jpg)

*Slide 22 — two input vectors followed through 32 layers: they merge (top), keep their angle (middle) or spread apart (bottom). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_07.pdf)*

The boundary $\chi_1(\sigma_w, \sigma_b) = 1$ is a curve in the plane of the two scales. Large biases give order, large weights give chaos (slide 23, ≈34:52–35:38).

![Slide 23 — The phase diagram](../raw/images/10-signal-propagation-residual-connections/slide-23.jpg)

*Slide 23 — the dashed line in (a) is where signals survive; (b) and (c) show the approach to the fixed point, exponential in depth. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_07.pdf)*

## Trainable depth: a prediction that works

A multiplier per layer implies a depth scale, something like a half-life measured in layers (slide 24, ≈36:25):

$$\xi_c = \frac{1}{-\log \chi_1}$$

If the scale is five layers, the signal is gone after a few multiples of five. Train networks of many depths $L$ and weight variances $\sigma_w^2$, and the region where they reach high accuracy ends close to a curve at about $6 \xi_c$. This holds on MNIST and CIFAR-10, with SGD and RMSProp, and also when dropout
shortens the scale (≈37:12–38:44). The setting is a toy, but a calculation at initialization predicts which networks can be trained.

![Slide 24 — Prediction: trainable depth](../raw/images/10-signal-propagation-residual-connections/slide-24.jpg)

*Slide 24 — red is the accuracy reached at each depth and weight variance; the dashed white curves come from theory alone. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_07.pdf)*

## What normalization does to the stream

Now add residual connections and simply track variances. Suppose each block adds a term with $\alpha^2$ times the variance of the stream, so that $\text{Var}(x_l) = (1 + \alpha^2)^l$ after $l$ blocks of $L$ (slide 25, ≈41:04–42:35):

- **No normalization** ($\alpha = 1$): the variance doubles at every block, $2^l$. The residual is clean, and the network still explodes.
- **Batch norm on the branch:** each block adds one unit, giving $1 + l$.
- **Scaling the branch by** $1/\sqrt{L}$**:** $(1 + 1/L)^l$, which stays below $e$. This is the scaling of depth-µP.

![Slide 25 — Understanding the batch norm via variance calculations](../raw/images/10-signal-propagation-residual-connections/slide-25.jpg)

*Slide 25 — variance of the stream, log scale: 2 to the l without a norm (orange), 1 + l with one on the branch (purple), flat with the 1/√L scaling (blue). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_07.pdf)*

So a norm is not only a stabilizer. It sets **how large each block's contribution is relative to the stream**. The stream grows while each contribution stays the same size, so later blocks change it less and less, and the network is biased towards the identity (slide 26, ≈42:35–43:22).
For this lecture batch norm and layer norm are interchangeable (≈41:04).

![Slide 26 — Norms help because it shrinks the branch](../raw/images/10-signal-propagation-residual-connections/slide-26.jpg)

*Slide 26 — variance on the skip path and the branch: both explode without norms (a); with batch norm the skip path grows linearly and the branch stays at 1 (b); a real network on CIFAR behaves much the same (c). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_07.pdf)*

If the ratio is what matters, you can set it by hand: drop the norm and multiply each branch by a learnable scalar $\alpha$. The table gives test accuracy by depth (slide 27, ≈44:10–46:28).

| Setup | 16 | 100 | 1,000 |
| --- | --- | --- | --- |
| Batch norm | 93.5 | 94.7 | 94.6 |
| No norm, $\alpha$ starts at 1 | 93.0 | fails | fails |
| $\alpha$ starts at $1/\sqrt{d}$ ($d$ is the depth) | 93.0 | 94.2 | 94.2 |
| Divide each residual block by $\sqrt{2}$ | 92.4 | 88.9 | fails |
| $\alpha$ starts at 0 (SkipInit) | 93.3 | 94.2 | 94.3 |
| $\alpha$ starts at 0, no L2 penalty | 89.8 | 91.7 | 92.1 |

Every row has a clean shortcut, and some rows blow up, so **the straight connection alone does not make a network trainable**. The variance has to be controlled in both directions. Dividing by $\sqrt{2}$ is stable going forward but not backward, and it fails at depth (≈45:43).

Starting at $\alpha = 0$ makes the network exactly the identity at first, and training then lets the blocks in slowly. Hashimoto calls this one of the keys to "training cursed architectures": start at the identity (≈47:15).

## Pre-norm, post-norm and both

In a language model the question is where layer norm goes (slide 28, ≈48:03–49:36). The original transformer was **post-norm**: the norm sits *on* the main path, after each addition. By now you can see what is wrong with that. **Pre-norm** moves it into the branch, and almost every
model since has used it. With pre-norm the stream's size grows as $\sqrt{1 + l}$. With post-norm it is reset to 1 at every block, which divides everything already in the stream, so early contributions are attenuated again and again.

![Slide 28 — Similar logic in LMs for LayerNorm: Pre-LN vs Post-LN](../raw/images/10-signal-propagation-residual-connections/slide-28.jpg)

*Slide 28 — (a) post-norm, with the norm on the grey main path, and (b) pre-norm, with it in the branch; right, the size of the stream in each case. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_07.pdf)*

**Consequence for gradients.** At initialization a post-norm transformer's gradients are concentrated in the last layers, which is why early transformers needed a careful [warmup](warmup-and-schedules.md). In a pre-norm one they are much more even (slide 29, ≈49:36–51:07).

![Slide 29 — Gradients at init depend on norm placement](../raw/images/10-signal-propagation-residual-connections/slide-29.jpg)

*Slide 29 — gradient size by layer in (a) and (b): post-norm (orange) rises steeply towards the last layer, pre-norm (blue) stays even. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_07.pdf)*

**Consequence for depth.** Pre-norm has the opposite bias. In a 130M-parameter LLaMa, deleting the last layer costs a post-norm model about 7 points on ARC and deleting an early one about 1. In the pre-norm version the first layer costs about 14 and most others almost nothing (slide 30, ≈51:54).
Pre-norm trains better, but it is "just a different kind of allocation of gradient weights", and its late layers are the redundant ones.

![Slide 30 — Impact of layernorm on depth utilization](../raw/images/10-signal-propagation-residual-connections/slide-30.jpg)

*Slide 30 — the bottom row is the score lost by deleting each layer: with post-norm (c) the last layers matter most, with pre-norm (d) the first. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_07.pdf)*

**Both.** Many recent models normalize the branch's input *and* its output, which also limits how fast the stream grows (slide 31, ≈51:54–52:41). More on this is on [norm placement](normalization-placement.md).

![Slide 31 — Other tricks: layernorms both before and after](../raw/images/10-signal-propagation-residual-connections/slide-31.jpg)

*Slide 31 — during training the variance of a pre-norm stream climbs into the thousands (blue); peri-norm puts norms at both A and B. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_07.pdf)*

## Training without batch norm

The same reasoning gives several networks without norms (slide 32, ≈53:27). **SkipInit** and **ReZero** put a learnable scalar, starting at 0, on each branch. **Fixup** starts each branch at zero, adds learnable scalars, and shrinks the branches so that the update size is $O(\eta / L)$, where $\eta$ is the learning rate.
In its first epoch Fixup matches batch norm at depths from 10 to 1,000.

![Slide 32 — Beyond batchnorm](../raw/images/10-signal-propagation-residual-connections/slide-32.jpg)

*Slide 32 — top, Fixup (red) keeps up with batch norm (green) at every depth; bottom, on a log scale, the singular values of the input-output Jacobian: at 64 layers most collapse (a), and in (b) they start at 1 and spread out as training goes on. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_07.pdf)*

What to take from this part is a habit. Follow a vector through the network and ask whether it grows or shrinks, how much of the stream it makes up, and what happens when the step is repeated many times. That lets you say something about a network before you train it, though you still have to run the experiment (≈54:12–55:46).

## Stress test: 10,000 layers without residuals

So far the theory rests on one piece of evidence, the residual connection, and could be "a post-hoc justification" of it (≈59:39–1:00:26). A real test is to use it to train very deep networks that have *no* residual connection.

That needs a finer measurement than $\chi_1$: the **end-to-end Jacobian**, the derivative of the last layer with respect to the first (slide 37, ≈1:02:01–1:03:34).

$$J^{N_l,1}_ {ij}(x^{N_l}) \equiv \left. \frac{\partial x_i^{N_l}}{\partial x_j^1} \right|_ {x^{N_l}}$$

where $x_i^{N_l}$ is unit $i$ of the last layer $N_l$ and $x_j^1$ unit $j$ of the first. Its singular values say what the whole network does to a small change of the input. If they are all near 1 (**dynamical isometry**), every direction gets through, perhaps rotated. If they are spread out, some directions explode while others vanish.

![Slide 37 — One view: dynamical isometry](../raw/images/10-signal-propagation-residual-connections/slide-37.jpg)

*Slide 37 — singular values of a 100-layer network's Jacobian: at gain g = 0.9 (top row) they are around 0.00002, and at g = 1.1 (bottom row) nearly all are close to 0 while a few reach 3 or more. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_07.pdf)*

**Orthogonal matrices** are the natural choice, since a rotation neither shrinks nor stretches anything. In deep *linear* networks they make the training time independent of depth, while with Glorot initialization it grows (slide 38, ≈1:04:21).

![Slide 38 — Engineering the spectrum](../raw/images/10-signal-propagation-residual-connections/slide-38.jpg)

*Slide 38 — top left, epochs needed against depth: rising for Glorot initialization (blue), flat for orthogonal (red). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_07.pdf)*

**The activation function can spoil it.** With ReLU the spectrum spreads as layers are added, even with orthogonal weights. With a smooth function such as erf it stays much tighter (slide 39, ≈1:05:07–1:05:52).

![Slide 39 — Nonlinearities can be a key bottleneck](../raw/images/10-signal-propagation-residual-connections/slide-39.jpg)

*Slide 39 — distribution of singular values s at 2 to 128 layers (red to blue): at 128 layers the tail reaches about 18 for ReLU (B) and under 3 for erf (D). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_07.pdf)*

**The recipe** for 10,000 layers (slide 40, ≈1:05:52–1:06:38):

1. Use tanh, which is close to linear near 0.
2. Keep the pre-activations small at initialization, so the network starts in that linear region.
3. Choose the weight and bias variances to sit at the critical point $\chi_1 = 1$.
4. Use an orthogonal, or similar, initialization.

It works. Plain convolutional networks of 1,250 to 10,000 layers train along nearly the same curve (slide 41, ≈1:07:25). There is a catch: nothing is gained past about 1,200 layers. In effect it starts as "a big, fat linear model", and the extra depth is not being used. Later work gets further with modified ReLUs
and other changes, using the same kind of variance tracking (slide 42).

![Slide 41 — Training a 10k layer network](../raw/images/10-signal-propagation-residual-connections/slide-41.jpg)

*Slide 41 — left, trainable depth again follows the theory (dashed); right, accuracy curves of plain networks at four depths fall on top of each other. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_07.pdf)*

## Transformers without skips

This is harder, because attention is **contractive**: each layer replaces a token by a weighted average of tokens, and repeated averaging makes them all alike (slide 43, ≈1:08:12–1:08:58). In the notation above, $c$ goes to 1. In the chart, self-attention without skips loses nearly all differences between tokens
after one layer at initialization.

![Slide 43 — Back to language models + transformers](../raw/images/10-signal-propagation-residual-connections/slide-43.jpg)

*Slide 43 — how much of the token representations still differs, by layer: at initialization (top) the variants without skips drop to zero at once, with or without an MLP. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_07.pdf)*

Hashimoto credits both the skip and the MLP with preventing the collapse. In this chart, adding only the MLP does not help at initialization; adding only the skip does.

**The fix is to choose the end result and work backwards** (slide 44, ≈1:09:43–1:10:29). In a simplified model, layer $l$ multiplies the token matrix by an attention matrix, $X_l = A_l X_{l-1}$, and the similarity between tokens is $\Sigma_l = \frac{1}{d} X_l X_l^\top$, with $d$ the dimension. Unrolled,

$$\Sigma_L = (A_L \dots A_1) \enspace \Sigma_0 \enspace (A_L \dots A_1)^\top$$

Decide which $\Sigma_l$ you want at every layer, factor each one as $\Sigma_l = L_l L_l^\top$ (the Cholesky decomposition), and set $A_l = L_l L_{l-1}^{-1}$. The product then telescopes to exactly the pattern you chose. The real method is more complicated, because that $A_l$ is not a valid attention matrix.
The chosen pattern can be, for example, a similarity that decays with the distance between tokens (slide 45).

![Slide 45 — Initializing to force 'reasonable' attention maps in depth](../raw/images/10-signal-propagation-residual-connections/slide-45.jpg)

*Slide 45 — similarity between tokens at layers 1 to 100: all tokens become identical in a standard skipless network (top, solid yellow), not in the two designed ones. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_07.pdf)*

A 36-block transformer without skips goes from not training at all (loss about 7.5) to a loss of 2.79 on WikiText-103. A normal transformer reaches about 1.8 (slide 46, ≈1:10:29).

![Slide 46 — Skipless transformers train…](../raw/images/10-signal-propagation-residual-connections/slide-46.jpg)

*Slide 46 — a normal transformer (blue) stays well ahead, but the skipless e-spa (red, dashed) trains. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_07.pdf)*

It needs about five times as many steps to match a normal one (slide 47). It is "very far from useful", but it suggests that the theory says something real.

![Slide 47 — …about five times slower](../raw/images/10-signal-propagation-residual-connections/slide-47.jpg)

*Slide 47 — top right, the skipless network passes the normal one's 50k-step loss (dashed) only when trained for 300k steps or more; bottom, loss against how much shortcut is kept. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_07.pdf)*

## Exceptions: improving on the residual

By this logic the identity should be the best shortcut. Is that strictly true? (slide 49, ≈1:12:07). Two recent designs say no. The details are on [hyper-connections and attention residuals](hyper-connections-and-attention-residuals.md).

**Hyper-connections** carry several residual streams, with learned weights that mix them, read from them and write to them (slide 50, ≈1:12:54).

![Slide 50 — Core idea: have 'more' residual streams](../raw/images/10-signal-propagation-residual-connections/slide-50.jpg)

*Slide 50 — one stream in a residual network (a), and two in a hyper-connected one (b), mixed by the weights α and β. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_07.pdf)*

Learned weights on the main path are exactly what slide 11 warned about, so they start at the identity and are kept near it during training (slide 51, ≈1:13:42–1:14:27). They then help: an OLMoE mixture-of-experts model reaches the same loss with 1.8 times fewer tokens (slide 52, ≈1:15:13).

![Slide 52 — Hyper connections in action](../raw/images/10-signal-propagation-residual-connections/slide-52.jpg)

*Slide 52 — top, with four streams (blue) loss is lower throughout; bottom, one stream is worse than the baseline, two is better, and four and eight are best. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_07.pdf)*

At larger scale the mixing matrices drift, and DeepSeek measured gradient gains of over 1,000 when they are multiplied across layers (slide 53, ≈1:15:13–1:15:58).

![Slide 53 — But, hyperconnections can be unstable](../raw/images/10-signal-propagation-residual-connections/slide-53.jpg)

*Slide 53 — gain on a log scale: single layers (a) look mostly harmless, but the product over many layers (b) reaches thousands in the backward direction (blue). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_07.pdf)*

Their fix, **manifold-constrained hyper-connections (mHC)**, forces the mixing matrix to be *doubly stochastic*, with non-negative entries and every row and column summing to 1. One eigenvalue is then exactly 1 and none is larger in size, so the signal cannot blow up and at least one direction always survives (slide 54, ≈1:15:58).
The gains now stay between 1 and about 1.7 (slide 55).

![Slide 55 — Manifold hyperconnections propagate signal](../raw/images/10-signal-propagation-residual-connections/slide-55.jpg)

*Slide 55 — the same two plots with the constraint, now on a linear scale from 0 to 2. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_07.pdf)*

The loss is lower by about 0.015 to 0.03, roughly 1 to 1.5%, over the training budgets shown, and DeepSeek-V4 uses mHC (slide 56, ≈1:16:46).

![Slide 56 — Overall impact of this change](../raw/images/10-signal-propagation-residual-connections/slide-56.jpg)

*Slide 56 — the loss gap to the baseline (grey, zero) at different training budgets; lower is better for mHC (blue). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_07.pdf)*

**Attention residuals** go further. Each layer takes a weighted average of *all* earlier layers' outputs, as attention does over tokens, but in the depth direction (slides 57 and 58). The suggested start is a uniform average, which is not the identity at all, and it still works well in practice. Hashimoto ran out
of time here and only announced the topic for the next lecture (≈1:17:35); [Lecture 8](11-time-mixing-lstms-attention-ssms.md#left-over-from-lecture-7-attention-residuals) opens with it.

![Slide 57 — Last quick trick: attention residuals](../raw/images/10-signal-propagation-residual-connections/slide-57.jpg)

*Slide 57 — standard residuals (a) pass on a plain sum; attention residuals (b) let each layer choose its own mixture of all earlier outputs. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_07.pdf)*

![Slide 58 — Details with attention residuals](../raw/images/10-signal-propagation-residual-connections/slide-58.jpg)

*Slide 58 — with attention residuals (red) the outputs stop growing with depth (b) and the gradient no longer piles up in the first blocks (c). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_07.pdf)*

## Summary

Training deep networks needs signal propagation, and residual connections are the simplest way to get it. The theory behind them, variance tracking and the end-to-end Jacobian, is one of the better understood parts of deep learning, because at initialization each layer is simple. It is strong enough to predict trainable depth and to
train skipless networks. But staying close to the identity is not an ironclad law, as mHC and attention residuals show. It is "a very useful rule of thumb" (slide 59, ≈1:18:22).

## Questions from the class

- **What is the sudden drop in the ResNet curves on slide 10?** The learning rate schedule. It was lowered in steps, as was common then (≈10:55).
- **Does the ensemble view explain why you can drop a layer?** Not by itself. You also have to assume that no path is much more important than the others (≈24:52–25:39).
- **Should we then just train shallow networks?** You can prune a trained network and keep its quality, but training the pruned network from the start is harder. And there is an optimal trade-off between width and depth, with a quadratic penalty for leaving it (≈25:39–26:25).
- **How is** $c$ **calculated?** As in µP: take random inputs, compute the size of each layer's output, and find the leading term of how $c$ changes with depth. That term gives $\chi_1$ (≈38:44–40:16).
- **With** $\alpha = 0$**, does the block do anything?** Yes. $\alpha$ is a trained parameter that only *starts* at 0. The model could raise it and blow up, but it does not (≈47:15).
- **Isn't post-norm clearly worse, since the early layers stay random?** Yes, in that sense. Signals should reach every layer. But pre-norm does not solve everything either, because its last layers do little (≈55:46–56:32).
- **Why do the gradient chart and the layer-deletion chart look alike for post-norm but not for pre-norm?** They measure different things. A layer's gradient size is only loosely related to its importance (≈56:32–58:05).

Assignment 4 has students measure these quantities on the d8 model. An instructor warns that the trends may differ from the papers, which also disagree with each other. When Suhas Kotha tried to reproduce slide 30's plot, some trends came out quite different (≈58:05–58:52).

## Related pages

[Lecture 9](13-depth-vs-width-transformer-bottlenecks.md), on what depth adds in theory and in practice · [Signal propagation](signal-propagation.md) · [Residual connections](residual-connections.md) · [Norm placement](normalization-placement.md) · [Hyper-connections and attention residuals](hyper-connections-and-attention-residuals.md) ·
[Recurrent networks](recurrent-networks.md) · [µP and width scaling](mup-and-width-scaling.md) · [Component ablations](component-ablations.md) · [Course logistics](course-logistics.md) ·
[Quiz 4 review](12-architecture-stability-depth-time-quiz.md), whose questions test this lecture's norms and residual designs
