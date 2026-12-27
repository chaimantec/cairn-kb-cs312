# Norm placement: pre-norm, post-norm and both

Where a normalization layer sits decides how large each block's contribution is compared with the residual stream, and through that which layers matter. For this purpose batch norm and layer norm can be treated as the same thing (≈41:04). Source: [Lecture 7](10-signal-propagation-residual-connections.md) unless another lecture is named.

## What a norm does to the stream

Without a norm, a residual block adds something as large as the stream itself, so the variance doubles at each block and explodes. A norm at the start of the branch makes every block add about one unit. The variance then grows only linearly, and each new block is a smaller correction than the one before it, so the network stays close to the
identity (slides 25 and 26, ≈41:04–43:22). The norm "isn't just a stabilizing operation" (≈42:35): it sets the ratio of branch to stream.

If that ratio is all that matters, the norm can be replaced. Multiplying each branch by a learnable scalar that starts at $1/\sqrt{d}$ ($d$ is the depth) or at 0 trains at 1,000 layers with about 94.2–94.3% test accuracy, against 94.6% with batch norm. Starting it at 1 fails at 100 layers (slide 27, ≈44:10–46:28). SkipInit, ReZero and Fixup
are methods of this kind (slide 32, ≈53:27).

## The three placements in a transformer

| | Where | Size of the stream | Which layers matter most |
| --- | --- | --- | --- |
| **Post-norm** | on the main path, after each addition | reset to 1 at every block | the last ones |
| **Pre-norm** | at the start of each branch | grows as $\sqrt{1 + l}$ after $l$ blocks at initialization | the first ones |
| **Peri-norm** | at the start and the end of each branch | what each branch adds is limited | not shown |

(Slides 28–31, ≈48:03–52:41.)

![Slide 28 — Similar logic in LMs for LayerNorm: Pre-LN vs Post-LN](../raw/images/10-signal-propagation-residual-connections/slide-28.jpg)

*Lecture 7, slide 28 — post-norm (a) puts the norm on the grey main path, pre-norm (b) leaves that path clean; right, the stream's size in each design. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_07.pdf)*

**Post-norm** is the original transformer's design. Each norm divides everything already in the stream, so what the early layers wrote is reduced again and again. At initialization the gradients are concentrated in the last layers, and training needed a careful [warmup](warmup-and-schedules.md) (slide 29, ≈49:36–51:07).
Lecture 2 shows the same result as an example of finding a problem by looking at gradients ([Lecture 2](02-hyperparameter-tuning-scaling-laws-debugging.md#looking-inside-the-model), slide 51).

**Pre-norm** keeps the main path clean, and almost every model since has used it. It is easier to train, but it has the opposite bias: the late layers do little. In a 130M-parameter LLaMa, deleting the first layer costs about 14 points on ARC and deleting a later one mostly under 2. With post-norm it is the last layer that costs most, about 7
(slide 30, ≈51:54).

![Slide 30 — Impact of layernorm on depth utilization](../raw/images/10-signal-propagation-residual-connections/slide-30.jpg)

*Lecture 7, slide 30 — bottom row, points lost by deleting each layer: with post-norm (c) the last layers matter, with pre-norm (d) the first. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_07.pdf)*

A student argued that post-norm is still clearly worse, because it leaves the early layers with random features. Hashimoto agreed that signals must reach every layer, and added that pre-norm solves only some of the problems (≈55:46–56:32).

**Peri-norm**, or a norm on both sides, is now common, for example in OLMo and Gemma (slide 31, ≈51:54–52:41). The reason is that pre-norm controls what goes into a block but not what comes out. In the runs shown, the variance of a pre-norm stream climbs into the thousands during training.

![Slide 31 — Other tricks: layernorms both before and after](../raw/images/10-signal-propagation-residual-connections/slide-31.jpg)

*Lecture 7, slide 31 — variance by layer as training goes on: about 1 with post-norm, except in the last layer, and in the thousands with pre-norm; the table shows which positions each design normalizes. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_07.pdf)*

## Order inside the block

In a ResNet the order of the parts in the branch matters even when the main path is clean. Putting a ReLU just before the addition means blocks can only add positive numbers, so the stream keeps growing. Putting the norm and the ReLU *before* each weight layer, called full pre-activation, gives the lowest error (slide 13, ≈15:33; the table is on the
[lecture page](10-signal-propagation-residual-connections.md#what-goes-into-the-stream-matters-too)).

## On the course's model

The [d8 model](d8-model-organism.md) is pre-norm. Without its prenorms it diverges at the default learning rate, but trains at one three times lower, to 3.0766 against 2.9267 (Lecture 1; see [component ablations](component-ablations.md)). Pre-norm also makes most weights scale-invariant, which is why weight decay acts through the
[effective learning rate](weight-decay-and-effective-learning-rate.md) (Lecture 3). Assignment 4 has students measure gradients and layer importance for both placements. An instructor warns that the results may differ from the papers, which also disagree with each other (≈58:05–58:52).

**Measured on trained models** ([Quiz 4 review](12-architecture-stability-depth-time-quiz.md#q1-norms-across-depth)). Across the eight blocks of the d8
model, post-norm keeps the stream at RMS 1, while without pre-norm, $x + F(x)$, the stream grows from about 0.055 to 0.39, and without
residual connections from about 0.23 to 440. For post-norm the gradients run the other way: they are smallest at the first blocks, because
each norm rescales the gradient of everything before it, while without pre-norm the first blocks get the largest gradients (Quiz 4
review, slides 3, 5 and 6, ≈2:24–3:11).

**In a tanh RNN the norms matter much less.** The tanh already keeps every output between −1 and 1. On the assignment's four-block RNN,
adding pre-norm makes the tuned loss 0.034 worse and swapping pre-norm for post-norm improves it by 0.004, while the same changes improve
the transformer by 0.105 and make it 0.216 worse. Either norm still reduces how often the RNN's tanh saturates: without them, about half
of the outputs of layers 3 and 4 sit at −1 and nearly all the rest at +1 (Quiz 4 review, slides 11 and 12, ≈6:17–7:03).

**Freezing the stream's size.** Halfway through training, the size of the stream after each residual addition can be fixed at its
current value at almost no cost: +0.0043 in final loss. Fixed at its size at initialization instead, the model does not train, ending at
6.8746 against 2.9264 (Quiz 4 review, slides 23 and 25). And a norm can hurt where it is not needed: normalizing an RNN's state after a
residual in time fixes its gradients but not its loss, and "you should add norms when they improve your training stability and try to
get rid of them where you can otherwise" (Quiz 4 review, slide 36, ≈27:14).

## Where layer norm came from

Layer norm was first proposed for recurrent networks, to control the size of what is added back into the state at each step (Lecture 8, slide 14, ≈20:07). For sequences it does not replace a gate. Pre-norm and post-norm treat every step alike, while a sequence model needs a control that depends on the data, so that an important input can be let in
(Lecture 8, ≈22:24–23:09). See [recurrent networks](recurrent-networks.md).

## Related pages

[Signal propagation](signal-propagation.md) · [Residual connections](residual-connections.md) · [Warmup and schedules](warmup-and-schedules.md) · [Component ablations](component-ablations.md) · [Debugging training](debugging-training.md)
