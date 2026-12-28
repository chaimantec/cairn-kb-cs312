# Quiz 6 review — Dropout, Learning Rate Schedules & EMA Predictions

Suhas Kotha (named in the video's title), Stanford CS312, Fall 2026 (Thursday, November 19) ·
[video](https://www.youtube.com/watch?v=PNyhoHuoVSo) (25 min) ·
[answer slides (PDF)](https://deep-learning-alchemy.github.io/assets/quizzes/generalization_answer_slides.pdf) ·
[quiz paper (PDF)](https://deep-learning-alchemy.github.io/assets/quizzes/generalization_prediction_quiz.pdf) ·
[interactive quiz with answer key](https://deep-learning-alchemy.github.io/quiz-generalization.html) ·
[slide-by-slide text](../raw/slides/17-dropout-learning-rate-schedules-ema-quiz.md) ·
[quiz paper and answer key as text](../raw/quizzes/17-generalization-quiz.md) ·
[transcript](../raw/transcripts/17-dropout-learning-rate-schedules-ema-quiz.md)

**What this session establishes.** The sixth outcome-prediction quiz, on the generalization unit, trains the course's small model over and over on a fixed set of DNA
sequences and asks which changes lower the validation loss. More experts hurt, while attention residuals help. Dropout, stochastic depth and ensembling
give the same benefit, so they do not add up. Decaying the learning rate, not training for long, is what causes overfitting: a constant rate hardly overfits, a short decay
at the end does better, and averaging the weights of a constant-rate run (an EMA) does better still, because it reaches the bottom of a flat region without moving to a sharp
one. But pre-training on related DNA beats all of these by a wide margin.

The answer slides print no slide numbers, so "slide N" means PDF page N. Timestamps (≈M:SS) point into the video and the
[transcript](../raw/transcripts/17-dropout-learning-rate-schedules-ema-quiz.md). The course site also has an **interactive version** of the quiz, which reveals an answer
key with a short explanation for each question; it is cited as "answer key", and transcribed with the questions in
[the quiz file](../raw/quizzes/17-generalization-quiz.md).

## Contents

1. [How the quiz worked](#how-the-quiz-worked)
2. [Q1: Experts and attention residuals](#q1-experts-and-attention-residuals)
3. [Q2: Dropout, ensembles and stochastic depth](#q2-dropout-ensembles-and-stochastic-depth)
4. [Q3: Fine-tuning with few samples](#q3-fine-tuning-with-few-samples)
5. [Q4: Learning-rate schedules](#q4-learning-rate-schedules)
6. [Q5: Batch size and optimizers](#q5-batch-size-and-optimizers)
7. [Q6: EMA, sharpness and generalization](#q6-ema-sharpness-and-generalization)
8. [Q7: Ranking the six packages](#q7-ranking-the-six-packages)
9. [What comes next](#what-comes-next)
10. [All answers at a glance](#all-answers-at-a-glance)

## How the quiz worked

There are seven questions, 100 points in all, in 40 minutes: Q1 (Easy, 12 points), Q2 (Medium, 20), Q3 (Easy, 12), Q4 (Medium, 20), Q5 (Medium, 12), Q6 (Hard, 12) and Q7
(Hard, 12). As before, each question points to a code diff against the released assignment, and cited evidence and reasoning can recover up to 75% of missed points, except on Q7,
which "does not allow rationales" (quiz paper, pages 1–8; see [course logistics](course-logistics.md#quizzes)).

**The setting** is Assignment 6's: the [d8 model](d8-model-organism.md) on 30,000 DNA sequences of length 1,024, about 30M tokens, repeated for 32 epochs. The vocabulary has 19
tokens. The defaults are AdamW, batch 64, peak learning rate 0.003, weight decay 3.2, 75 warmup updates and then linear decay to zero, with no dropout (quiz paper, page 1). The loss
is the negative log-likelihood (NLL) on 1,000 held-out sequences, and the default model reaches about 1.262.

**Read the differences on their own scale.** On DNA the "Absolute loss diffs are smaller, loss is much higher variance", so the quiz averages every answer over several seeds
(slide 2, ≈0:05) and counts a gap of at most 0.001 as a tie, its estimate of the run-to-run standard deviation (quiz paper, page 2). A gain of 0.003 is a real improvement here,
whereas on the text setting of the earlier quizzes it would be [noise](training-stochasticity.md). The baseline itself comes out at 1.2618, 1.2618 or 1.2623 depending on which seeds are averaged
(slides 7, 50 and 17), so compare numbers within one chart.

Kotha describes generalization as "more about a problem statement", where architecture and optimization are methods, so the unit revisits both (≈0:05), and adds that "a lot of
the assignment and quiz problems this time are actually unknown in the literature" (≈0:05–0:52).

## Q1: Experts and attention residuals

### (a) How many experts?

**The question** (6 points). Replace each MLP by a [mixture of experts](mixture-of-experts.md) with 1, 2, 3, 4, 6 or 8 full-size experts, of which each token uses one, and change nothing else. One expert is the
ordinary dense model. Which of four plots shows the loss?

**Answer: B, the loss rises with every added expert**, from 1.262 with one to about 1.270 with eight (slide 4).

![Slide 4 — Problem 1 - Architecture](../raw/images/17-dropout-learning-rate-schedules-ema-quiz/slide-4.jpg)

*Slide 4 — the four candidate plots; in B, the measured one, the loss climbs from the dense model's dashed line with every added expert. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/generalization_answer_slides.pdf)*

**Why.** More experts mean more parameters to overfit with. Without extra regularization, "the additional parameters that you get from an MoE are a bad idea relative to the fact that
your inference compute is still constrained" (≈0:52). The slide points to the study shown in
[Lecture 11](16-compression-description-length-generalization.md), where the sparsest mixtures are best on fresh data and worst once it is repeated 32 times (slide 5). "You can do that with a
different recipe, but at least a naive recipe doesn't benefit" (≈1:38). The quiz holds all hyperparameters at the dense model's values.

### (b) Attention residuals

**The question** (6 points). Replace the residual sums by [attention residuals](hyper-connections-and-attention-residuals.md), in which each sublayer takes a learned softmax average of all earlier outputs. Is the loss lower,
the same or higher?

**Answer: lower**, 1.260208 against 1.261790, a gain of 0.0016, with all three seeds improving (slide 7).

![Slide 7 — Problem 1 - Architecture](../raw/images/17-dropout-learning-rate-schedules-ema-quiz/slide-7.jpg)

*Slide 7 — left, each grey line is one seed, and all three fall; right, the mean difference lies outside the grey ±0.001 tie band. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/generalization_answer_slides.pdf)*

**Why.** The rule of thumb is that "interventions that don’t affect description length or program runtime generally transfer between compute and data-efficient regimes" (slide 8).
[Description length](minimum-description-length.md) is the unit's measure of how complex a model is. Changes that only make training more stable can help in both regimes, so "not everything is diametrically opposed" (≈2:24).

A student objected that attention residuals do add a little description length. Kotha agreed, but called it "a very, very tiny bit", less than 1% of the parameters, outweighed by the gain in
stability (≈2:24). Another asked why looping, which adds no description length, did not help in the assignment. That may be "a limitation of the looping recipe we're using" (≈3:11).

## Q2: Dropout, ensembles and stochastic depth

### (a) Dropout and ensembles

**The question** (12 points). With attention dropout of probability 0.05, does the loss change by more than 0.001 for (i) a single model, (ii) an ensemble of ten models, and (iii) one trained model evaluated by averaging its
predictions over five random dropout masks, compared with ordinary evaluation, where dropout is off?

**Answers: (i) <, dropout helps; (ii) =; (iii) =.** Dropout gains 0.0028 for a single model over five seeds. For a ten-model ensemble the gain shrinks to 0.00048, a tie (slide 10).

![Slide 10 — Problem 2 - Stochastic regularization](../raw/images/17-dropout-learning-rate-schedules-ema-quiz/slide-10.jpg)

*Slide 10 — loss against ensemble size: with dropout (purple) a single model starts well ahead, but the two curves close up as members are added. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/generalization_answer_slides.pdf)*

Both curves follow the power law of [Lecture 10](15-regularization-fine-tuning-limited-data.md#ensembles), with an exponent close to 1 in the number of members $K$ (slide 10):

$$L_{\text{no dropout}}(K) = 1.252815 + 0.009189\thinspace K^{-1.018}, \qquad L_{\text{dropout}}(K) = 1.252549 + 0.006781\thinspace K^{-1.010}$$

The constants, the losses of an infinite ensemble, differ by less than 0.0003. Dropout mostly shrinks the second term, the part that ensembling removes anyway.

**Why.** Dropout and ensembling "contribute to the same form of regularization" and "are unlikely to compose" (slide 11). Dropout is an implicit and weaker form of ensembling: "It doesn't capture the full benefit"
(≈3:56). Slide 11 shows that from a paper of 2016, in which averaging over dropout masks levels off far above a true ensemble. This is the composition test of
[Lecture 10](15-regularization-fine-tuning-limited-data.md#ensembles) with a clear outcome: if two methods together do no better than the best of them, they give the same benefit.

![Slide 11 — Problem 2 - Stochastic regularization](../raw/images/17-dropout-learning-rate-schedules-ema-quiz/slide-11.jpg)

*Slide 11 — Lakshminarayanan et al. (2016): averaging over dropout masks (green) improves with more samples but stays far above ensembles of separately trained networks. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/generalization_answer_slides.pdf)*

**Inference masks.** Averaging five masks gives 1.259158 against 1.259339 for ordinary evaluation, a gain of 0.000181 (slide 13). A single mask is worse than ordinary evaluation.

![Slide 13 — Problem 2 - Stochastic regularization](../raw/images/17-dropout-learning-rate-schedules-ema-quiz/slide-13.jpg)

*Slide 13 — averaging predictions over more dropout masks (purple) passes ordinary evaluation (dotted red) after a few masks, but by far less than the 0.001 tie rule. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/generalization_answer_slides.pdf)*

**Why.** Turning dropout off and rescaling the weights is already an average over all masks, taken in weight space: "you're effectively averaging all of the masks and then evaluating the average"
(≈4:42). [Averaging weights](weight-averaging-and-basins.md) works when the models lie in one basin, and masks trained together should (slide 14).

![Slide 14 — Problem 2 - Stochastic regularization](../raw/images/17-dropout-learning-rate-schedules-ema-quiz/slide-14.jpg)

*Slide 14 — a unit kept with probability p in training is always present at test time, with its outgoing weights scaled by p. Here p is the chance of keeping the unit, not of dropping it. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/generalization_answer_slides.pdf)*

### (b) Stochastic depth

**The question** (8 points). **Stochastic depth** (SD) randomly skips whole attention or MLP branches during training. With $f$ the branch and $h$ the residual stream, branch $i$ is skipped with probability $p_i$ (quiz paper, page 3):

$$h \leftarrow h + \frac{m}{1 - p_i} f(h), \qquad m = 0 \text{ with probability } p_i, \text{ otherwise } 1$$

The division keeps the branch's average contribution unchanged. The probability grows with depth over the six interior blocks up to 0.05, the first and last blocks are never skipped, and nothing is skipped at evaluation. Alone, SD lowers the loss of dense d8 by about 0.0018.
Does it still help (i) on top of attention dropout, and (ii) on top of a five-model ensemble?

**Answer: neither; both are ties** (slide 16). The measured losses (slides 16 and 17):

| | Without SD | With SD | Difference |
| --- | --- | --- | --- |
| Single model | 1.262276 | 1.260477 | −0.0018 |
| Single model with attention dropout 0.05 | 1.259436 | 1.260270 | +0.0008 |
| Five-model ensemble | 1.254899 | 1.254998 | +0.0001 |

![Slide 16 — Problem 2 - Stochastic regularization](../raw/images/17-dropout-learning-rate-schedules-ema-quiz/slide-16.jpg)

*Slide 16 — adding stochastic depth to dropout (left) or to a five-model ensemble (right): both differences fall inside the grey tie band. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/generalization_answer_slides.pdf)*

**Why.** "Stochastic depth is a dropout-like augmentation" (slide 17), so the same logic applies: it helps a single model and adds little after dropout or ensembling (≈5:31). As the ensemble grows,
the gap closes and is gone by four members (slide 17).

![Slide 17 — Problem 2 - Stochastic regularization](../raw/images/17-dropout-learning-rate-schedules-ema-quiz/slide-17.jpg)

*Slide 17 — left, stochastic depth (purple) helps without dropout and not with it; right, its lead over the plain model disappears as the ensemble grows. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/generalization_answer_slides.pdf)*

## Q3: Fine-tuning with few samples

Four starting points are [fine-tuned](fine-tuning.md) on the DNA task, all parameters, for 16 passes: a model pre-trained on related DNA, one pre-trained on web text (DCLM), one
pre-trained on random nucleotides drawn with the right frequencies ("nucleotide noise"), and an untrained model ("scratch") (quiz paper, page 4; ≈6:19).

### (a) Which one wants the smallest learning rate?

**Answer: related DNA** (6 points). With 3,000 sequences, its best rate is 1e-5, against 1e-4 for DCLM, 1e-3 for noise and 1e-2 for scratch (slide 19).

![Slide 19 — Problem 3 - Fine-tuning](../raw/images/17-dropout-learning-rate-schedules-ema-quiz/slide-19.jpg)

*Slide 19 — four learning-rate sweeps, each with its own loss scale: the red ring moves right as the starting point becomes less useful. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/generalization_answer_slides.pdf)*

**Why.** Related-DNA pre-training has "the most useful features", and a large rate damages them (slide 20). The others "don't really have anything useful for you. So you want
higher learning rates to override whatever they've learned" (≈7:04). The cost of a wrong rate is large: at 1e-3 the related-DNA model's loss is about 2.85, far worse than starting from scratch (slide 19). An
earlier single-seed sweep on all 30,000 sequences shows the same order, with related DNA best at 1e-5 and the other three at 1e-3 (slide 20).

![Slide 20 — Problem 3 - Fine-tuning](../raw/images/17-dropout-learning-rate-schedules-ema-quiz/slide-20.jpg)

*Slide 20 — on 30,000 sequences, related DNA (purple, bottom left) wins by about 0.03, but only at learning rates a hundred times smaller than the others'. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/generalization_answer_slides.pdf)*

### (b) Which starting point, if related DNA is not available?

**The question** (6 points). At learning rate 0.003, choose between scratch, noise and DCLM, with 30 sequences and with 30,000.

**Answer: noise at 30, scratch at 30,000** (slide 22):

| Starting point | 30 sequences | 30,000 sequences |
| --- | --- | --- |
| Scratch | 1.682180 | **1.263640** |
| Nucleotide noise | **1.399301** | 1.267640 |
| DCLM | 2.416366 | 1.264859 |

![Slide 22 — Problem 3 - Fine-tuning](../raw/images/17-dropout-learning-rate-schedules-ema-quiz/slide-22.jpg)

*Slide 22 — the best start flips from noise (green, left) to scratch (red, right) as data grows. The two panels have very different loss scales. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/generalization_answer_slides.pdf)*

**Why.** With almost no data the model stays near where it started, and the noise model at least outputs the right tokens at the right frequencies, whereas DCLM "is going to output different types of tokens" (≈7:51). With enough data that head
start is worthless, because neither pre-trained model has features useful for DNA, so "it's better to just start learning from scratch" (≈7:51). The lesson: "Lower pre-training loss doesn’t imply lower
fine-tuning loss when unmatched" (slide 23). [Lecture 10](15-regularization-fine-tuning-limited-data.md) made the same point about language models that fine-tune badly
([fine-tuning](fine-tuning.md#pre-training-loss-does-not-predict-fine-tunability)).

## Q4: Learning-rate schedules

Six [schedules](warmup-and-schedules.md) are compared at 16, 32, 64, 128 and 256 epochs: a constant rate, linear decay over the whole run, and four warmup-stable-decay (WSD) schedules, which hold the peak rate and
then decay to zero over the last 5%, 10%, 20% or 50% of the updates.

### (a) At the default learning rate

**Answer** (10 points, peak fixed at 0.003; slide 25):

| Epochs | 16 | 32 | 64 | 128 | 256 |
| --- | --- | --- | --- | --- | --- |
| Best | Linear | Linear | 50% WSD | 20% WSD | 20% WSD (10% ties) |

![Slide 25 — Problem 4 - Learning rate schedules](../raw/images/17-dropout-learning-rate-schedules-ema-quiz/slide-25.jpg)

*Slide 25 — at a fixed peak of 0.003, linear decay (blue) is best up to 32 epochs and then overfits badly; the longer the run, the shorter the best decay. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/generalization_answer_slides.pdf)*

**Why.** Two effects work against each other (slide 26, ≈9:23–10:56).

- *In short runs, the rate is wrong for the others.* The value 0.003 was tuned for linear decay. Constant and WSD schedules spend longer at the peak and want a lower one.
- *In long runs, linear decay overfits.* Its loss climbs from about 1.261 at 32 epochs to 1.380 at 256. WSD keeps the rate high for longer, a high rate keeps [sharpness](edge-of-stability.md) low, and "lower sharpness usually leads to lower
  overfitting" (≈10:09).

A student asked why 20% is best at 256 epochs and not something more extreme. "You want both the sharpness regularization. You also want to get to the bottom of the basin" (≈10:56), and decaying is what gets you there.

### (b) After tuning the learning rate

**Answer** (10 points, each schedule at its own best rate; slide 28):

| Epochs | 16 | 32 | 64 | 128 | 256 |
| --- | --- | --- | --- | --- | --- |
| Best | 5% WSD (10% ties) | 5% WSD (20% ties) | 5% WSD (10% ties) | 5% WSD | Constant (5% ties) |

So 5% WSD earns full credit everywhere (≈11:46). The lowest loss of all is 1.2565, for 5% WSD at 128 epochs.

![Slide 28 — Problem 4 - Learning rate schedules](../raw/images/17-dropout-learning-rate-schedules-ema-quiz/slide-28.jpg)

*Slide 28 — with the rate tuned for each point, 5% WSD (orange) is lowest or tied everywhere, and the constant rate (red) stays nearly flat in long runs, where the other schedules turn up. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/generalization_answer_slides.pdf)*

The chosen peaks explain it. "After tuning learning rate, WSD can use smaller learning rates to do better" (slide 29): the constant rate always chooses 0.0003, 5% WSD 0.0003 to 0.001, and linear decay 0.003 to 0.01. The less a schedule decays, the lower the peak it wants, because what
has to stay under control is roughly the area under the schedule (≈11:46–12:31).

**It is the decay that overfits, not the training.** With a constant rate "you can keep pumping up the epoch count, and you just basically never overfit" (≈12:31): from 16 to 128 epochs its loss falls from about 1.2657 to 1.2621, and at 256 it is 1.2627, within the noise.
Kotha calls this "one concrete sense in which we know the overfitting is not actually coming from the training, but it's coming from decaying the learning rate" (≈12:31). Some decay is still needed "to get to the bottom of the valley", so "minimal decay is good" (slide 30): if the decay is quick, "the sharpness does
not increase that fast" (≈13:19).

Two cautions. The curves are jagged, since the learning-rate grid is coarse and gaps of 0.001 are noise. And the last point of linear decay rests on two seeds of three (slide 29).

## Q5: Batch size and optimizers

### (a) Batch size

**The question** (6 points). Change the batch size $B$ from 16 to 4,096 at a fixed 32 epochs, scaling both the learning rate and the weight decay by $\sqrt{B/64}$. Which of six plots shows the loss?

![Slide 31 — Problem 5 - Optimization](../raw/images/17-dropout-learning-rate-schedules-ema-quiz/slide-31.jpg)

*Slide 31 — the question with its six candidate plots; C and E differ only in the leftmost point. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/generalization_answer_slides.pdf)*

**Answer: C.** The loss is flat at about 1.262 for batches of 16 and 64, then rises to 1.270 at 256, 1.296 at 1,024 and 1.390 at 4,096 (slide 32).

![Slide 32 — Problem 5 - Optimization](../raw/images/17-dropout-learning-rate-schedules-ema-quiz/slide-32.jpg)

*Slide 32 — the measured curve: nothing is gained or lost below a batch of 64, and large batches cost a great deal. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/generalization_answer_slides.pdf)*

**Why.** "smaller batch sizes generalize better", which is again tied to sharpness (≈14:04), and slide 33 shows the same shape for four optimizers in a published chart. The hard part is telling C from E, where the loss turns up slightly at 16. Asked how, Kotha acknowledged that "it's pretty hard to tell", but in principle "It should
never hurt you to decrease your batch size, as long as you tune your hyperparameters correctly" (≈15:36). Here the hyperparameters were transferred, not tuned at each size (slide 32). [Lecture 11](16-compression-description-length-generalization.md) shows a study with repeated data that did find an optimum, also at 64 sequences.

![Slide 33 — Problem 5 - Optimization](../raw/images/17-dropout-learning-rate-schedules-ema-quiz/slide-33.jpg)

*Slide 33 — loss against batch size for four optimizers (source not named on the slide): all do best with the smallest batches, and Muon (red) degrades last. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/generalization_answer_slides.pdf)*

### (b) Muon, SAM and AdamH

**The question** (6 points). Tune the learning rate of each and rank them: [Muon](muon.md), [SAM](flat-minima-and-sam.md) with radius 0.05, and AdamH, the Adam version of [Hyperball](hyperball.md), which uses no weight decay.

**Answer: Muon < SAM < AdamH**, with losses 1.260218, 1.263687 and 1.271780 (slide 35). For comparison, the AdamW baseline is at about 1.262.

![Slide 35 — Problem 5 - Optimization](../raw/images/17-dropout-learning-rate-schedules-ema-quiz/slide-35.jpg)

*Slide 35 — left, one-seed sweeps: AdamH (orange) needs a rate ten times higher; right, three seeds at each optimizer's best rate. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/generalization_answer_slides.pdf)*

**Why**, one at a time:

- **AdamH** fixes the weight norms and so recovers most of what tuning weight decay gives, but not all. In the assignment AdamW reaches 1.4057 with weight decay 0.1 and 1.2627 with 3.2, and Hyperball 1.2665 (slide 36). It loses
  "some of the weight decay benefit that we know comes from tuning learning rate and weight decay" (≈16:21). That run tuned the rate more finely, to 0.047; the quiz's coarser grid picks 0.03 and ends higher.
- **SAM** is "basically the same" as AdamW (≈16:21), slightly ahead or behind depending on the seeds (slide 37). Kotha calls it "a sad story for SAM, at least in our setting": the extra sharpness regularization does not help the loss (≈17:06).
- **Muon** is better than AdamW when compute is the limit, and "many compute-efficient improvements transfer to data-efficient regimes" (slide 38), provided they do not touch the things that govern generalization, "like sharpness and description length" (≈17:06). In answer to a
  student, Kotha said that Muon changes sharpness much less than SAM does, and weight decay less than Hyperball does (≈17:54).

![Slide 36 — Problem 5 - Optimization](../raw/images/17-dropout-learning-rate-schedules-ema-quiz/slide-36.jpg)

*Slide 36 — left, Hyperball (purple) recovers nearly all of the gap between weight decay 0.1 and 3.2; right, its best rate still ends above tuned AdamW (dashed). [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/generalization_answer_slides.pdf)*

![Slide 37 — Problem 5 - Optimization](../raw/images/17-dropout-learning-rate-schedules-ema-quiz/slide-37.jpg)

*Slide 37 — right panel: over three seeds, SAM's gain over the fixed AdamW baseline has an interval that spans zero. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/generalization_answer_slides.pdf)*

## Q6: EMA, sharpness and generalization

An **exponential moving average** (EMA) keeps a running average of the weights during training and evaluates that instead of the latest weights. Here the decay is $\beta = 0.99$ per update, so the average covers roughly the last hundred updates. The training run itself does not
change. The question compares a constant learning rate, the same run with an EMA, and linear decay.

### (a) Which is flattest?

**The question** (6 points). Rank the three by sharpness after 32 epochs at learning rate 0.003. Sharpness is the largest eigenvalue of $D^{-1/2} H D^{-1/2}$, where $H$ is the Hessian of the loss and $D$ holds Adam's per-weight scales, as in
[Lecture 6](08-sharpness-edge-of-stability-flat-minima.md).

**Answer: EMA < constant < linear**, 6,832, 15,467 and 100,962 (slide 40). Linear decay ends about fifteen times sharper than the EMA.

![Slide 40 — Problem 6 - EMA](../raw/images/17-dropout-learning-rate-schedules-ema-quiz/slide-40.jpg)

*Slide 40 — sharpness on a logarithmic axis: the averaged weights are flatter than the run they average, and linear decay is far sharper than both. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/generalization_answer_slides.pdf)*

**Why.** Sharpness settles at a level set by the learning rate, so lowering the rate lets it rise ([edge of stability](edge-of-stability.md)). An EMA reaches the bottom in another way: "It tracks the bottom of current region without
entering a sharper region" (slide 41). It "selects out the bottom of the basin" where the run already is (≈18:42).

### (b) Which gives the best and the worst loss?

**The question** (6 points). Tune the learning rate of each recipe at 32 and at 256 epochs, on a grid from 0.0001 to 0.003.

**Answer: best, EMA at 256 epochs; worst, linear decay at 256** (slide 43):

| Recipe | 32 epochs | 256 epochs |
| --- | --- | --- |
| Constant | 1.263203 | 1.262741 |
| Constant with EMA | 1.255432 | **1.252932** |
| Linear decay | 1.260802 | 1.379972 |

![Slide 43 — Problem 6 - EMA](../raw/images/17-dropout-learning-rate-schedules-ema-quiz/slide-43.jpg)

*Slide 43 — six recipes with the rate tuned: the two EMA runs (purple) are lowest, and linear decay over 256 epochs is far above the rest. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/generalization_answer_slides.pdf)*

The size of linear decay's failure depends on the grid. This question's grid stops at 0.003; in Q4(b), with 0.01 allowed, linear decay at 256 epochs reaches about 1.273 (slides 28 and 29). That is still the worst of the six.

**Why.** The EMA combines the two things that schedules trade against each other. It has the constant rate's flatness, so it does not overfit, and it still gets to the bottom of the basin (≈20:13). It also makes better use of long training: from 32 to 256 epochs the constant run
gains only 0.0005, and its EMA 0.0025. Slide 45 compares this with published runs in which every long high-rate stretch pays off once the rate is decayed.

![Slide 45 — Problem 6 - EMA](../raw/images/17-dropout-learning-rate-schedules-ema-quiz/slide-45.jpg)

*Slide 45 — left, more epochs barely help the constant rate (red) and clearly help its EMA (purple); right, hidden progress at a high rate (dark blue) revealed by each cooldown. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/generalization_answer_slides.pdf)*

**Against every schedule.** With the EMA added to the chart of Q4(b), it is below all six schedules at every horizon (slide 46). The advice: "it's a good idea to just keep a constant learning rate and do EMA rather than tune these learning rate schedules and just
train for as many epochs as you can" (≈20:59). Kotha adds, "I think there's papers that might have hinted at this, but I don't think this is a known result in the literature" (≈20:59); the slide cites Izmailov et al. (2018), on averaging weights.

![Slide 46 — Problem 6 - EMA](../raw/images/17-dropout-learning-rate-schedules-ema-quiz/slide-46.jpg)

*Slide 46 — a constant rate with an EMA (dashed black, measured at 32 and 256 epochs) lies below all six tuned schedules. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/generalization_answer_slides.pdf)*

**This reverses a result of [Quiz 3](09-optimization-loss-landscapes-quiz.md#q3-weight-averaging-with-an-ema).** With one pass over fresh text, an EMA of a constant-rate run closed only part of the gap to linear decay, and "decay is generally more effective than EMA" (Quiz 3 review, slide 19). There overfitting was impossible, so the
sharpness that decay brings cost nothing. With repeated data it is what does the damage. (The comparison is ours.)

## Q7: Ranking the six packages

**The question** (12 points, no rationales). Take the best choice from each question and rank the six by loss.

**Answer: 3 < 6 < 4 < 2 < 5 < 1** (slide 55). The gain column is our subtraction from the last row:

| Place | Package | Loss | Gain over the baseline |
| --- | --- | --- | --- |
| 1 | Q3: pre-train on related DNA, then fine-tune | 1.229503 | 0.0323 |
| 2 | Q6: constant rate with EMA, 256 epochs | 1.252932 | 0.0089 |
| 3 | Q4: 5% WSD, 128 epochs | 1.256530 | 0.0053 |
| 4 | Q2: attention dropout 0.05 | 1.259436 | 0.0024 |
| 5 | Q5: Muon | 1.260218 | 0.0016 |
| 6 | Q1: best expert count, which is one, the baseline itself | 1.261844 | — |

![Slide 55 — Problem 7 - Everything](../raw/images/17-dropout-learning-rate-schedules-ema-quiz/slide-55.jpg)

*Slide 55 — the final ranking on one axis: five methods lie within 0.01 of each other, and pre-training on related data is far to the left of all of them. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/generalization_answer_slides.pdf)*

**What to take from it.** Regularizing through the schedule is "a pretty huge deal in this specific data-efficient regime" (≈23:18), worth more than dropout or a better optimizer. Kotha finds it remarkable how much the EMA gives, since it is "not really something that people do in practice" (≈23:18). But "pretraining obliterates all of
these other things", so "You should curate your pretraining data set" before polishing the rest (≈24:04). All of this is one model size on one DNA dataset, and the packages were not combined.

The single EMA model at 256 epochs, 1.2529, is also about as good as the ten-model ensembles of Q2, 1.2537 without dropout and 1.2532 with it (slides 10 and 43; our comparison, across different seeds).

## What comes next

The next unit leaves pre-training for [reinforcement learning](18-reinforcement-learning-deep-policy-gradients.md) "in the context of control tasks", with a quiz on December 3 (slide 56, ≈24:04). Lecture 12 introduces it; the quiz itself has no recording in the catalog, and this knowledge base does not cover it.

## All answers at a glance

| Question | Answer | Measured value | Slide |
| --- | --- | --- | --- |
| Q1(a) loss against expert count | B, rises | 1.262 with one expert to about 1.270 with eight | 4 |
| Q1(b) attention residuals vs dense | < | 1.260208 vs 1.261790 | 7 |
| Q2(a) dropout: single model, ten-model ensemble, five inference masks | <, =, = | gains 0.0028, 0.00048, 0.000181 | 10, 13 |
| Q2(b) stochastic depth on top of dropout, of a five-model ensemble | =, = | +0.0008, +0.0001 | 16 |
| Q3(a) smallest best learning rate | Related DNA | 1e-5 | 19 |
| Q3(b) best start at 30 and 30,000 sequences | Noise, scratch | 1.399301, 1.263640 | 22 |
| Q4(a) schedule at rate 0.003, 16 to 256 epochs | Linear, linear, 50%, 20%, 20% (10%) | about 1.263, 1.261, 1.263, 1.265, 1.265 | 25 |
| Q4(b) schedule with tuned rate | 5% (10%), 5% (20%), 5% (10%), 5%, constant (5%) | about 1.2576, 1.2587, 1.2571, 1.2565, 1.2627 | 28 |
| Q5(a) loss against batch size | C, flat then rising | 1.262 at 16 and 64, 1.390 at 4,096 | 32 |
| Q5(b) optimizers | Muon < SAM < AdamH | 1.260218, 1.263687, 1.271780 | 35 |
| Q6(a) sharpness | EMA < constant < linear | 6,832, 15,467, 100,962 | 40 |
| Q6(b) best and worst loss | D and F: EMA and linear, both at 256 epochs | 1.252932 and 1.379972 | 43 |
| Q7 packages | 3 < 6 < 4 < 2 < 5 < 1 | 1.229503 to 1.261844 | 55 |

## Related pages

[Lecture 10](15-regularization-fine-tuning-limited-data.md) and [Lecture 11](16-compression-description-length-generalization.md), the lectures this quiz follows · [Quiz 5 review](14-depth-width-looped-transformers-moe-quiz.md), the quiz before ·
[Pre-training with limited data](data-constrained-pretraining.md) · [Warmup and learning-rate schedules](warmup-and-schedules.md) · [Weight averaging and basins](weight-averaging-and-basins.md) ·
[Fine-tuning](fine-tuning.md) · [Flat minima and SAM](flat-minima-and-sam.md) · [Edge of stability](edge-of-stability.md) · [Mixture of experts](mixture-of-experts.md) ·
[Hyper-connections and attention residuals](hyper-connections-and-attention-residuals.md) · [Muon](muon.md) · [Hyperball](hyperball.md) · [Training stochasticity](training-stochasticity.md) · [Course logistics](course-logistics.md)
