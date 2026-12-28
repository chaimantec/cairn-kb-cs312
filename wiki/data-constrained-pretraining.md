# Pre-training with limited data

What should you do when the data is fixed and compute is not? Until the generalization unit, the course trained on unlimited fresh
data, where every sample is new, training loss equals test loss and overfitting cannot happen. This page collects what
[Lecture 10](15-regularization-fine-tuning-limited-data.md) shows about the opposite regime, with one section from [Lecture 11](16-compression-description-length-generalization.md) and one from the [Quiz 6 review](17-dropout-learning-rate-schedules-ema-quiz.md). Slide numbers and times are Lecture 10's unless another source is named,
and slide N is PDF page N. The results are from *Pre-training under infinite compute*, of which Suhas Kotha is an author, and its follow-ups, on
language models of 150M to 1.4B parameters trained on about 200M tokens of DCLM text, not on the course's
[d8 model](d8-model-organism.md), except in the section on that model. Its numbers are specific to that setting.

## Why it matters

Many domains have little data: finance, personalization, agents, robotics and DNA, the setting of the generalization assignment
(slide 7, ≈2:26). Even web text grows only about 3% a year, while frontier training compute grows about five times a year (slides 8–9,
≈2:26–3:59). So compute will increasingly be plentiful relative to data, and the question becomes: what is the best loss on a fixed
dataset as compute goes to infinity (slide 10)? The answer is measured as the **asymptote** of a scaling law, and compared across
recipes by how much more data the standard recipe would need to match it.

![Lecture 10, slide 27 — Empirical investigation of regularization](../raw/images/15-regularization-fine-tuning-limited-data/slide-27.jpg)

*Lecture 10, slide 27 — four recipes on 200M tokens: the standard one stalls near 3.75; regularized scaling, ensembling and both together head to 3.43, 3.34 and 3.17, worth 2.29, 3.03 and 5.17 times the data (right axis). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_10.pdf)*

## The recipes, in order

| Recipe | What it does | Best loss at 200M tokens | Source |
| --- | --- | --- | --- |
| Repeat the data | best at about 4 to 8 epochs; more overfits | ≈3.79 (300M model) | slide 31 |
| Repeat and add parameters | tune learning rate and epochs at each size | ≈3.75, flat from 600M | slides 32–33 |
| Regularized parameter scaling | also tune weight decay, which ends up 8 to 32 times the usual 0.1 | asymptote 3.43 | slides 37–43 |
| Ensembles of 300M models | average the logits of independently trained models | asymptote 3.34 | slides 48–49 |
| Both, in the double limit | ensembles of ever larger members | 3.17 | slides 56–58 |

**Repeating data** helps up to a point. Muennighoff et al. find up to about 4 epochs nearly as good as new data, and repeating
worthless by about 40 (slide 30). In the lecture's runs a 300M model's loss falls from about 4.99 at one epoch to 3.79 at eight, then
climbs back to about 4.97 at 128 (slide 31, ≈24:02).

**Adding parameters** on top barely helps when nothing else changes: the best loss goes from about 3.84 at 150M to 3.75 at 600M and
3.76 at 1.4B (slide 32, ≈24:48).

**Weight decay** changes that. Tuned jointly with learning rate and epochs, the best weight decay grows with size, 0.8, 1.6, 3.2 and 3.2
from 150M to 1.4B, "over 30 times higher than standard practice of 0.1" (slides 37–38, ≈26:19). Loss then follows a power law in the
parameter count $N$ (slide 39):

$$L = 0.05 / N^{1.02} + 3.43$$

with an exponent near 1, where Chinchilla's is 0.34; theory predicts exponent 1 when one resource is finite (slides 40–42, ≈27:04–27:52).
Two further seeds give nearly the same fit, and larger models trained afterwards land on the extrapolation (slide 44). Whether weight
decay acts here as real regularization or, as in one-pass training, mainly as a control on the effective learning rate is left open,
and is a question in the assignment (slide 45, ≈28:37–30:09); see
[weight decay and the effective learning rate](weight-decay-and-effective-learning-rate.md).

![Lecture 10, slide 39 — 2. Regularized parameter scaling](../raw/images/15-regularization-fine-tuning-limited-data/slide-39.jpg)

*Lecture 10, slide 39 — with weight decay tuned (purple), loss falls as a clean power law in parameters; pinned at 0.1 (red), it stalls. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_10.pdf)*

**Ensembles** beat larger models at the same total parameter count once members are large enough (300M here, not 150M), and level off
lower (slides 48–49, ≈30:09–32:26). Three findings go with them:

- **Tune for the ensemble.** The best single 300M model uses 16 epochs and weight decay 1.6 (loss 3.587); the best ensemble asymptote
  comes from 32 epochs and weight decay 0.8 (3.271), whose single member is worse, 3.710. Members should overfit, each in its own
  way (slide 51, ≈33:13–34:02).
- **One seed is enough.** Varying only the data order gives nearly all of the gain, asymptote 3.34 against 3.32 for both seeds and 3.38
  for the initialization alone (slide 52, ≈34:48).
- **Why.** Allen-Zhu and Li's "multi-view" account: several features each fit the training data, one model learns one of them, and an
  ensemble combines several (slide 50, ≈32:26). See [weight averaging and basins](weight-averaging-and-basins.md) for averaging weights
  rather than predictions.

**Composing.** Taking ensembles of ever larger members and fitting a law through their asymptotes reaches 3.17 at 200M tokens, below
either recipe alone, so their benefits are distinct (slides 56–58, ≈37:08–38:49). The general test: if combining two methods beats
both, they help in different ways; if not, they are the same benefit (≈36:21–37:08).

## How it scales with data

Repeating the procedure at 209M, 419M, 839M and 1.67B tokens gives one law in the token count $D$ per recipe (slide 72):
$1.30/D^{0.23} + 1.89$ for the standard recipe, $1.03/D^{0.23} + 1.96$ for regularized scaling and $0.88/D^{0.24} + 1.90$ for
ensembles. The standard recipe needs about five times more data to match the ensembles at 200M tokens; and since the exponents and the
asymptotes as $D \to \infty$ nearly agree, that saving is the same at every data size (slides 74–75, ≈40:24–41:56).

![Lecture 10, slide 72 — 5. Scaling seed token count](../raw/images/15-regularization-fine-tuning-limited-data/slide-72.jpg)

*Lecture 10, slide 72 — right panel: the best loss of each recipe against tokens; the three lines run nearly parallel, the ensembles' (gold) lowest. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_10.pdf)*

## Distillation: the big models are not needed at the end

Sequence-level distillation trains a student from scratch on the real data mixed with unconditional samples from a teacher, one part
real to three parts synthetic (slide 78, ≈42:42–43:28, ≈49:38).

- **Ensemble distillation.** An 8-ensemble of 300M models distilled into one 300M model reaches 3.36, better than any single model up to
  1.4B (slide 79). So the large models help through their training dynamics, not their capacity (slide 80, ≈44:14).
- **Self-distillation.** A 300M student trained on a 300M teacher's samples reaches 3.43, beating the teacher (slide 83). It behaves
  like a two-model ensemble: ensembles of self-distilled models have the same asymptote as ordinary ensembles, 3.32 against 3.31, so
  it is the same benefit (slides 84–85, ≈45:47–47:18). Rephrasing the real data, by contrast, lowers the asymptote, to about 3.18
  (slide 85).

## Dropout

Dropout zeroes a random fraction of activations at each step, an old attempt to get an ensemble's benefit from one run (slide 53,
≈35:34–36:21). The assignment compares it with ensembling, and the composition test above tells whether the two are the same benefit. On the course's model they are: see [below](#on-the-courses-model).

## Architecture, optimizer and data, revisited

[Lecture 11](16-compression-description-length-generalization.md) asks which other choices change when data, not compute, is the limit. It reasons from [description length](minimum-description-length.md); the slide numbers in this section are Lecture 11's.

| Choice | One pass over fresh data | Data repeated many times | Source |
| --- | --- | --- | --- |
| Looping a layer | hurts | can beat unique layers at high compute, by 2.2 times in compute at equal loss | slides 56–57 |
| [Mixture of experts](mixture-of-experts.md) | helps | sparser models overfit sooner; strong dropout may prevent it | slides 59–60 |
| Vocabulary size | large (128K) is best | 32K beats 128K beyond about 8 passes | slide 63 |
| Batch size | smallest is best | an optimum, at 64 sequences for a 153M model | slide 77 |
| [Data filtering](data-filtering-and-augmentation.md) | keep the best | keep everything, for models of 330M or more | slide 84 |

![Lecture 11, slide 57 — Looping](../raw/images/16-compression-description-length-generalization/slide-57.jpg)

*Lecture 11, slide 57 — repeated data: one loop (black, top) turns back up while higher loop counts keep falling. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_11.pdf)*

![Lecture 11, slide 77 — Batch size empirics](../raw/images/16-compression-description-length-generalization/slide-77.jpg)

*Lecture 11, slide 77 — batch size in one pass (left, four optimizers) and with repeated data (right), where the best batch is 64. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_11.pdf)*

These are single studies, some of them weak by Kotha's own account (Lecture 11, ≈38:13–39:45), and the assignment re-tests looping, experts and learning-rate schedules on the course's setting (Lecture 11, slides 61 and 78).

## On the course's model

The [Quiz 6 review](17-dropout-learning-rate-schedules-ema-quiz.md) measures many of these choices on the [d8 model](d8-model-organism.md), trained on 30,000 DNA sequences (30M tokens) for 32 epochs unless stated, with weight decay 3.2. The slide numbers in this section are that review's. The default reaches about 1.262, and gaps up to 0.001 count as ties.

| Change | Loss | Verdict | Slide |
| --- | --- | --- | --- |
| Pre-train on related DNA, then fine-tune | 1.2295 | by far the largest gain | 55 |
| Constant rate with an EMA of the weights, 256 epochs | 1.2529 | best without outside data | 43, 55 |
| 5% WSD schedule at its best rate, 128 epochs | 1.2565 | large gain | 28, 55 |
| Attention dropout 0.05 | 1.2594 | gain | 17, 55 |
| Attention residuals | 1.2602 | gain | 7 |
| Muon | 1.2602 | gain | 35 |
| Stochastic depth, up to 0.05 | 1.2605 | gain, but not on top of dropout | 17 |
| SAM; AdamH (Hyperball) | 1.2637; 1.2718 | slightly worse; worse | 35 |
| More experts per MLP | up to about 1.270 | worse with each expert | 4 |
| Batch 256 and above | 1.270 to 1.390 | worse; 16 ties with 64 | 32 |
| Linear decay for 256 epochs at rate 0.003 | 1.3800 | overfits badly | 43 |

![Quiz 6 review, slide 55 — Problem 7 - Everything](../raw/images/17-dropout-learning-rate-schedules-ema-quiz/slide-55.jpg)

*Quiz 6 review, slide 55 — six packages ranked by loss: pre-training on related data is far ahead, and the choice of schedule or averaging matters more than dropout or the optimizer. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/generalization_answer_slides.pdf)*

**Dropout, stochastic depth and ensembling are one benefit.** Dropout gains 0.0028 for a single model and only 0.0005 for a ten-model ensemble, and stochastic depth adds nothing to either dropout or a five-model ensemble (slides 10 and 16). So dropout acts as a weaker, cheaper ensemble (≈3:56 of the review).

![Quiz 6 review, slide 10 — Problem 2 - Stochastic regularization](../raw/images/17-dropout-learning-rate-schedules-ema-quiz/slide-10.jpg)

*Quiz 6 review, slide 10 — dropout (purple) helps a single model, but its lead fades as ensemble members are added. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/generalization_answer_slides.pdf)*

**What transfers from compute-limited training?** The rule offered is that changes which leave description length and runtime alone, such as attention residuals or Muon, "generally transfer", while adding capacity without regularization does not (slides 8 and 38).
The results are single changes at one model size; the review does not combine them.

## Does lower loss mean a better model?

In this setting, the recipes' order on validation loss largely matches their order on average error over ARC Easy, PiQA and SciQ
(slide 89, ≈53:27). The two can diverge in detail: benchmark error may keep falling where loss levels off, and the over-epoched ensemble
members do a little better on benchmarks than their losses suggest (≈54:13–55:47).

## What it means for the rest of the course

"A lot of the algorithms we developed for compute-efficient training may need to be reworked for the data-efficient setting" (slide
90). Lecture 10 ends by listing what the next week revisits: optimizers (sharpness), architectures (description length) and data
(slide 116). [Lecture 11](16-compression-description-length-generalization.md) does so; see above.

## Related pages

[Quiz 6 review](17-dropout-learning-rate-schedules-ema-quiz.md) · [Lecture 11](16-compression-description-length-generalization.md) · [Minimum description length](minimum-description-length.md) · [Data filtering and augmentation](data-filtering-and-augmentation.md) · [Lecture 10](15-regularization-fine-tuning-limited-data.md) · [Bias, variance and double descent](bias-variance-and-double-descent.md), the statistics behind it ·
[Fine-tuning](fine-tuning.md) · [Scaling laws](scaling-laws.md) · [Weight decay and the effective learning rate](weight-decay-and-effective-learning-rate.md) ·
[Training stochasticity](training-stochasticity.md) · [Weight averaging and basins](weight-averaging-and-basins.md) · [Hyperparameter tuning](hyperparameter-tuning.md)
