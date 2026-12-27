# Residual connections

A *residual* (or skip) connection adds a layer's input to its output, so each layer only has to contribute an
update to a running state, the *residual stream*. Lecture 1 uses it as the example of how to probe one component
in depth. The finding has two halves: **removing residuals is fatal, but modifying them is often harmless.**
Source: [Lecture 1](01-intro-deep-learning-by-prediction.md); slide numbers are PDF pages.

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
not, is what hurt. The lecture does not explain why doubling it was nearly harmless.

Lecture 3 names residual connections among the changes adopted because they make the loss easier to optimize (Lecture 3, slide 13,
≈18:01); see [optimizers](optimizers.md). Lecture 5 shows the loss surfaces of a network without and with skip connections (Li et al. 2018): the first is jagged, the second one smooth bowl
([Lecture 5](07-loss-landscapes-basins-river-valleys-saddle-points.md#why-a-landscape-is-hard-to-picture), slide 4, ≈2:24). Lecture 7 of the course covers signal propagation and residual connections; it is not yet in this knowledge base.

## Related pages

[Component ablations](component-ablations.md) · [Learning-rate sweeps](learning-rate-sweeps.md) ·
[Prediction as understanding](prediction-as-understanding.md)
