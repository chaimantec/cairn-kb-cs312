# Residual connections

A *residual* (or skip) connection adds a layer's input to its output, so each layer only has to contribute an
update to a running state, the *residual stream*. Lecture 1 uses it as the example of how to probe one component
in depth. The finding has two halves: **removing residuals is fatal, but modifying them is often harmless.**
In much deeper networks modifying them is not harmless: almost any change to the skip path hurts.
Sources: [Lecture 1](01-intro-deep-learning-by-prediction.md), for the course's own model, and [Lecture 7](10-signal-propagation-residual-connections.md), for why residuals work and what they cost; slide numbers are PDF pages.

## The default

In block $\ell$ with input $x_\ell$, attention $A_\ell$ and MLP $M_\ell$ (each including its prenorm) compute
$a_\ell = A_\ell(x_\ell)$ and $m_\ell = M_\ell(x_\ell + a_\ell)$. The next state is
$x_{\ell+1} = x_\ell + a_\ell + m_\ell$ (Lecture 1, slide 58).

## Removing it

Without the skip additions the [d8 model](d8-model-organism.md) does not learn. Its final loss is about 6.87,
against 2.93 for the baseline, at four of the five learning rates tried, and about 8.3 at the fifth, 0.01 (Lecture 1, slide 61, ≈1:06:20). The comparison
with other components is on [component ablations](component-ablations.md).

![Slide 61 — Commentary on question 1](../raw/images/01-intro-deep-learning-by-prediction/slide-61.jpg)

*Slide 61 — final loss against learning rate per variant; no prenorm (red) has points only at the two lowest rates. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_01.pdf)*

**One skip per block is nearly enough.** In the [Quiz 4 review](12-architecture-stability-depth-time-quiz.md#q5-residual-designs-across-depth), a d8 model with a
single skip around each whole block, $y = x + M(N_2(A(N_1(x))))$ in place of one skip around attention and one around the MLP, trains,
and ends 0.0995 worse than the default when both are tuned (Quiz 4 review, slide 27). Each block is only two sublayers, so "maybe it is not
catastrophic to train each two layer subnetwork without residuals" (slide 27): "just having one residual is actually enough to get you
like most of the benefits of the residuals" (Quiz 4 review, ≈19:29).

## Scaling it or adding noise

Kotha designed these runs to ask how sensitive training is to the exact value carried by the skip (≈57:03). Each
was run at two peak learning rates, the default 0.003 and 0.03 (Lecture 1, slide 54, ≈57:48).

![Slide 54 — Example exploration part (b)](../raw/images/01-intro-deep-learning-by-prediction/slide-54.jpg)

*Slide 54 — residual variants at two learning rates: only halving the skip stands out, with two spikes in the right panel. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_01.pdf)*

| Residual pathway | LR 0.003 | LR 0.03 |
| --- | --- | --- |
| Baseline | 2.9267 | 3.0214 |
| Skip multiplied by 0.5 | 3.2269 | 3.1752 |
| Skip multiplied by 2 | 2.9500 | 2.9993 |
| Gaussian noise, std 0.1 | 2.9280 | 3.0206 |
| Gaussian noise, std 1 | 2.9662 | 3.0016 |

- **Halving the skip is the one change that clearly hurts**, by 0.30 at the default rate. At 0.03 its curve also
  has two tall spikes late in training. Asked about them, the instructors say the run is probably less stable
  (≈1:01:44).
- **Noise does little damage.** Even with standard deviation 1 the loss rises by only 0.04 at the default rate.
  (Kotha recalls it as about 0.02, ≈1:06:20; the table gives 0.0395.)
- **The order of the noise levels flips.** At 0.003 the smaller noise is better; at 0.03 the larger one is. A
  student spotted this. Kotha had no answer, guessed at an interaction between a high learning rate and high
  noise, and suggested tracking the hidden states in a follow-up run (≈58:36). The guess was that the
  combination is *less* stable, but in the table the larger noise does better at the higher rate, so this is
  best read as an open question.

## Mixing two layers back

The hard sample question replaces $x_\ell$ in the skip with an average of the last two states, leaving the
first block unchanged (Lecture 1, slide 58, ≈1:03:15).

$$x_{\ell+1} = \tfrac{1}{2} x_\ell + \tfrac{1}{2} x_{\ell-1} + a_\ell + m_\ell$$

| Peak LR | Default residual | Mixed residual |
| --- | --- | --- |
| 0.0001 | 3.4828 | 3.4740 |
| 0.0003 | 3.1470 | 3.1443 |
| 0.001 | 2.9770 | 2.9724 |
| 0.003 | **2.9267** | **2.9257** |
| 0.01 | 2.9611 | 2.9514 |
| 0.03 | 3.0214 | 3.0145 |

Best against best, the change is $-0.0010$, which is to say nothing (Lecture 1, slide 62, ≈1:06:20). The sweeps and the
training curves are almost indistinguishable (Lecture 1, slide 63).

![Slide 63 — Commentary on question 2](../raw/images/01-intro-deep-learning-by-prediction/slide-63.jpg)

*Slide 63 — answer to question 2: the default and mixed residual curves almost coincide. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_01.pdf)*

**How you could have predicted it.** The noise experiment showed that the pathway survives large disturbances.
Kotha's summary is that such changes do not matter much "as long as you get the relative magnitude of the
residuals" right (≈1:07:05). The averaged skip keeps its two weights summing to one, and halving the skip, which does
not, is what hurt. Lecture 1 does not explain why doubling it was nearly harmless.

Lecture 3 names residual connections among the changes adopted because they make the loss easier to optimize (Lecture 3, slide 13,
≈18:01); see [optimizers](optimizers.md). Lecture 5 shows the loss surfaces of a network without and with skip connections (Li et al. 2018): the first is jagged, the second one smooth bowl
([Lecture 5](07-loss-landscapes-basins-river-valleys-saddle-points.md#why-a-landscape-is-hard-to-picture), slide 4, ≈2:24).

## Why they work

Before residual connections, making a plain network deeper made its *training* error worse: 56 layers did worse than 20 (Lecture 7, slide 7, ≈5:33). The skip gives activations a straight way forward and gradients a straight way back, so depth no longer destroys the signal. The best form puts nothing at all on the main path, so that the stream is a
pure sum, $x_L = x_l + \sum F(x_i)$. Moving the ReLU off that path cut a 1,001-layer ResNet's error from 7.61% to 4.92% (Lecture 7, slide 10, ≈9:24–10:09). The theory is on [signal propagation](signal-propagation.md).

## In deep networks, any change to the skip hurts

On a 110-layer ResNet with an error of 6.61%, scaling the skip by 0.5 or putting dropout on it made training fail, and a $1 \times 1$ convolution on it gave 12.22%. Gates came close only when they started fully open (Lecture 7, slide 11, ≈11:40–13:13). A factor of 0.5 per block compounds: after $k$ blocks the signal is multiplied by $0.5^k$.

![Slide 11 — What happens if we mess with the shortcuts?](../raw/images/10-signal-propagation-residual-connections/slide-11.jpg)

*Lecture 7, slide 11 — six versions of the shortcut and their errors; only the untouched one (a) trains well. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_07.pdf)*

**Why the course's model is more forgiving.** Hashimoto's answer is mainly depth: He et al.'s networks are "much, much deeper than ours", and language and vision may differ too (Lecture 7, ≈13:58). Noise is harmless where dropout is not, because dropout sets some gradients to zero on the way back, while noise only makes
them noisier (Lecture 7, ≈14:45).

## Many layers do little

The straight path has a cost. A residual network can be unrolled into many paths of different lengths, and nearly all the gradient comes through the short ones, of about 5 to 15 blocks in a 54-block network (Lecture 7, slide 16, ≈20:57). Deleting one block of a trained ResNet usually changes almost nothing (slide 15, ≈20:11). In DeepSeek-7B, Qwen3-8B and LLaMa2-13B,
deleting one layer after about the 18th barely moves the MMLU score (slide 17, ≈21:43).

![Slide 17 — The same experiment on a 2025 LLM](../raw/images/10-signal-propagation-residual-connections/slide-17.jpg)

*Lecture 7, slide 17 — top row, points lost by deleting each layer: large for a few early layers, near zero for most late ones in (b), (c) and (d). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_07.pdf)*

That does not mean you should train a shallow network. Pruning a trained network works, but training the pruned one from the start is harder, and language models have an optimal balance of width and depth (Lecture 7, ≈25:39–26:25). Which layers go idle depends on where the norms are: see [norm placement](normalization-placement.md).

## Improving on them

[Hyper-connections](hyper-connections-and-attention-residuals.md) carry several streams with learned mixing, and attention residuals let each layer average all earlier ones. Both do better than the plain skip in the results shown (Lecture 7, slides 49–58, ≈1:12:07–1:18:22).

## The same idea along a sequence

The LSTM of 1997 has a residual connection in time: a cell state passed from step to step by addition. It is older than the residual connection in depth (Lecture 8, slide 13, ≈17:01). There the clean path was not enough. The state grew until new inputs hardly counted, and a forget gate had to be added, exactly the kind of gate on the main path that
hurts a ResNet. The reason is that a deep network can afford to ignore a layer, while a sequence model cannot afford to ignore an input (Lecture 8, slide 14, ≈18:34–20:53). See [recurrent networks](recurrent-networks.md).

**A plain residual in time fails.** The [Quiz 4 review](12-architecture-stability-depth-time-quiz.md#q6-changing-the-recurrent-update) tests it on the
assignment's tanh RNN: $h_t = h_{t-1} + c_t$ instead of $h_t = c_t$, with $c_t$ the tanh of the new input and the old state. The state's
size then grows roughly in proportion to the position, to about 1,000 after 1,023 steps; the gradient reaches only the earliest positions;
and the best final loss is 5.4757, against 3.5160 for the plain RNN. Normalizing the state after each addition repairs the gradients but
still ends a little worse than the plain RNN, at 3.5565, while the GRU, whose write gate depends on the input, reaches 3.1813 (Quiz 4
review, slides 32, 33 and 35). "If you were like a transformer person your entire life", you might add residuals everywhere, but "adding
residual across time is a horrendous idea" (≈24:08): "you need to add the residual across time, but you also need to have the gate
operation" (Quiz 4 review, ≈24:54).

## Related pages

[Depth versus width](depth-versus-width.md) · [Signal propagation](signal-propagation.md) · [Norm placement](normalization-placement.md) · [Hyper-connections and attention residuals](hyper-connections-and-attention-residuals.md) ·
[Recurrent networks](recurrent-networks.md) · [Component ablations](component-ablations.md) · [Learning-rate sweeps](learning-rate-sweeps.md) ·
[Prediction as understanding](prediction-as-understanding.md)
