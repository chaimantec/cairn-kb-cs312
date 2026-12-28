# Quiz 1 review — Basic Hyperparameter Tuning and Scaling Predictions

Suhas Kotha (named in the video's title), Stanford CS312, Fall 2026 (Tuesday, September 29) ·
[video](https://www.youtube.com/watch?v=GaUI0MqNx-Q) (31 min) ·
[answer slides (PDF)](https://deep-learning-alchemy.github.io/assets/quizzes/basics_answer_slides.pdf) ·
[quiz paper (PDF)](https://deep-learning-alchemy.github.io/assets/quizzes/basics_prediction_quiz.pdf) ·
[interactive quiz with answer key](https://deep-learning-alchemy.github.io/quiz-basics.html) ·
[slide-by-slide text](../raw/slides/03-basic-hyperparameter-tuning-scaling-quiz.md) ·
[quiz paper and answer key as text](../raw/quizzes/03-basics-quiz.md) ·
[transcript](../raw/transcripts/03-basic-hyperparameter-tuning-scaling-quiz.md)

**What this session establishes.** The first outcome-prediction quiz, "Basics", asked eight questions about changes to the course's
default [d8 model](d8-model-organism.md), and this review gives the measured answer to each, with the experiments behind it. Several
answers turn into numbers worth remembering for this setting. The run-to-run standard deviation of the final validation loss is about
0.003, so smaller differences are not meaningful. The step-to-step jitter of the training loss is about 0.04, set almost entirely by
the batch size. Skipping warmup costs about 0.1 in loss. A warmup-stable-decay schedule needs about the last 20% of training to decay.
The best warmup is far longer than the default 1%. Each answer comes with papers on the same topic and with "potential mental model
updates", which the slides warn "will likely be flawed" (slide 4).

This is the third recording in the catalog. It comes between the course's Lectures 2 and 3, and it is not a lecture: its slides are
the quiz's answer slides, a separate PDF from the lecture decks. The deck prints no slide numbers, so "slide N" means PDF page N.
Timestamps (≈M:SS) point into the video and the [transcript](../raw/transcripts/03-basic-hyperparameter-tuning-scaling-quiz.md).
The questions are quoted from the quiz paper, transcribed in [the quiz file](../raw/quizzes/03-basics-quiz.md). The course site also has
an **interactive version** of the quiz, which reveals an answer key with a short explanation for each question; it is cited as "answer
key", and is in the same file.

> **Provenance flag.** Claude Opus 5.6 read every page of the answer slides and the quiz paper for this build. Its safeguards then
> flagged the session, with the category `[frontier_llm]`, and Claude Opus 5.5 wrote this page, the slide file and the edited
> transcript in the same session, from the same page images. No separate figure audit was run on this deck. The full record is in
> [BUILD_LOG.md](../BUILD_LOG.md).

## Contents

1. [How the quiz worked](#how-the-quiz-worked)
2. [Q1: What normal training noise looks like](#q1-what-normal-training-noise-looks-like)
3. [Q2: Loss-curve microstructure](#q2-loss-curve-microstructure)
4. [Q3: Skipping warmup](#q3-skipping-warmup)
5. [Q4: Trimming the decay phase](#q4-trimming-the-decay-phase)
6. [Q5: Peak learning rate and warmup](#q5-peak-learning-rate-and-warmup)
7. [Q6: Norm trajectories under schedule and weight decay](#q6-norm-trajectories-under-schedule-and-weight-decay)
8. [Q7: Extrapolating your scaling ladders](#q7-extrapolating-your-scaling-ladders)
9. [Q8: One flipped token](#q8-one-flipped-token)
10. [Next assignment](#next-assignment)
11. [All answers at a glance](#all-answers-at-a-glance)

## How the quiz worked

Students had 40 minutes for eight questions, worth 95 points, with no notes and no access to their reports (slide 1; quiz paper,
page 1). Each question is a change to the Assignment 1 code, given as a diff, and the paper's appendix contains the code that turns the
logged runs into the answer key. Partial credit comes from two sources. A neighbouring bin earns a stated share of the points on most
questions, and a sound rationale that cites the student's own assignment experiments earns up to 75% of a question. The paper set
expectations low: strong students might reach 80%, and most scores were expected around 50%. See
[course logistics](course-logistics.md#quizzes) for how the results came out.

The review opens with a calibration (slide 3). The instructors, without running experiments specific to the assignment, scored about
70%. So did Opus without such experiments. Opus scored about 100% when it could run the experiments and read the report. "It is okay
and expected to not get 100% on these quizzes."

Kotha frames the papers shown for each question as "extra experiments that we didn't have the time to run". A paper may be true, false,
or "true, but for their specific setting and … not true for your setting", so it is a starting point for an experiment rather than an
answer (≈0:05). The mental model updates are "opinionated takeaways"; "the experiment itself is real. These mental model updates are
not" (≈0:51).

## Q1: What normal training noise looks like

**The question** (10 points). The standard recipe was run with ten paired seeds, model seed and data seed both set to $s$ for
$s = 4, \ldots, 13$. Part (a) asks for the sample standard deviation of the ten final validation losses, from 0.0003, 0.001, 0.003,
0.01 and 0.03. Part (b) asks for the average *late-training jitter*: the standard deviation of the per-step train loss minus its
centred 51-step running mean, over the last 2,000 steps, from 0.004, 0.013, 0.04 and 0.13.

**Answer (a): 0.003.** The measured standard deviation was 0.002807 (slide 6, ≈1:36).

![Slide 6 — Question 1: What normal training noise looks like (answer 1a)](../raw/images/03-basic-hyperparameter-tuning-scaling-quiz/slide-6.jpg)

*Slide 6 — final validation loss of ten runs varying both seeds, only the initialization, or only the data order: all three spreads are about 0.0026 to 0.0028, and the deterministic control repeats exactly. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/basics_answer_slides.pdf)*

The staff also varied one seed at a time. Varying only the initialization gave about 0.0026 and only the data about 0.0026, nearly the
same as varying both, and two deterministic runs matched exactly. A natural guess is that two independent sources should add their
variances, making the joint standard deviation $\sqrt{2}$ times larger. It does not work that way: one source of randomness is enough
to produce almost all the variance (≈3:56). Kotha calls this an intuition "an empiricist would know very well" without a good
explanation behind it.

Summers and Dineen (2021) and Jordan (2024) report the same pattern, with more of a gap between one source and all of them when
training is short (slide 7, ≈2:22). Jordan's CIFAR-10 figure, also shown in Lecture 2, has one-epoch training with a 25-40% smaller
variance from any single source, which disappears by 64 epochs. Here, with one epoch, the sources are even closer together: "the shape
was right, but the exact numbers were wrong" for this setting. See [training stochasticity](training-stochasticity.md).

![Slide 7 — Question 1: Varying one source of randomness](../raw/images/03-basic-hyperparameter-tuning-scaling-quiz/slide-7.jpg)

*Slide 7 — Jordan's CIFAR-10 figure: at 1 epoch, varying all three sources (red) spreads accuracy more than any single one, while by 64 epochs the four coincide. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/basics_answer_slides.pdf)*

**Answer (b): 0.04.** Every run's jitter lay within about 3% of 0.04, whichever seed was varied (slide 8, ≈4:42).

![Slide 8 — Question 1: Late-training jitter (answer 1b)](../raw/images/03-basic-hyperparameter-tuning-scaling-quiz/slide-8.jpg)

*Slide 8 — late-training jitter for the same runs: the y-axis spans only 0.0388 to 0.0409, so every point is close to 0.04. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/basics_answer_slides.pdf)*

**Train loss against validation loss.** The validation loss of the ten runs is nearly flat over the last few hundred steps, while
the train loss swings by about 0.2 at every step (slide 9, ≈4:42–6:14). The train loss is measured on a new batch each step and
the validation loss on fixed data. So the jitter mostly reflects how much one batch differs from another, not how the model changes.

![Slide 9 — Question 1: Jitter in train loss and validation loss](../raw/images/03-basic-hyperparameter-tuning-scaling-quiz/slide-9.jpg)

*Slide 9 — the last 375 steps of the ten runs: train loss (left) swings between about 2.80 and 3.00 at every step, validation loss (right) barely moves. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/basics_answer_slides.pdf)*

Two further ablations, not needed for the quiz (≈5:28). Jitter measured in a 2,000-step window rises slightly over training, from
about 0.037 to 0.040, and the learning-rate schedule hardly changes its shape (slide 10). Only constant learning rate with no warmup
sits lower, through most of the run. With five different data orders the same rising shape appears, so it is "a function of training
dynamics" (slide 11).

![Slide 10 — Question 1: Jitter over training and the schedule](../raw/images/03-basic-hyperparameter-tuning-scaling-quiz/slide-10.jpg)

*Slide 10 — jitter in a moving 2,000-step window for five schedules (left), which are drawn on the right: linear, cosine, WSD and constant with warmup nearly coincide. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/basics_answer_slides.pdf)*

![Slide 11 — Question 1: Jitter with different data seeds](../raw/images/03-basic-hyperparameter-tuning-scaling-quiz/slide-11.jpg)

*Slide 11 — the same measurement for five data orders: each wanders between about 0.037 and 0.041, but all dip early and rise later. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/basics_answer_slides.pdf)*

**Mental model updates** (slide 12, ≈6:14–6:59). Run-to-run variation is 0.003 in this setting, so a gain around that size is not
significant, while a gain of 0.02 is "probably a real improvement". Training is inherently unstable, and one source of variation
fills the whole range (see Q8). And validation loss is a much cleaner measurement than train loss.

*From the class.* A student reasoned from the square root of the number of samples, and Kotha agreed that it is one way to see
why quadrupling the batch should halve the jitter, the point of Q2 (≈4:42–5:28). Partial credit was also explained here. The options
are spaced by factors of about 3, so an answer one bin off is within a factor of about 9 and still earns some credit (≈3:56–4:42).

## Q2: Loss-curve microstructure

**The question** (10 points). Using Q1's jitter, the standard recipe was rerun on the same 600,000 sequences at batch sizes 16 and 256.
For each, choose the ratio of its jitter to the batch-64 run's: ×1/4, ×1/2, ×1, ×2 or ×4.

**Answer: ×2 for batch 16 and ×1/2 for batch 256** (slide 13, ≈6:59–7:45). Measured jitter falls from about 0.077 at batch 16 to
about 0.020 at batch 256, almost exactly on a $1/\sqrt{B}$ reference curve, with $B$ the batch size. In the same runs, batch 256 ends
with a visibly worse train loss.

![Slide 13 — Question 2: Loss-curve micostructure (answer)](../raw/images/03-basic-hyperparameter-tuning-scaling-quiz/slide-13.jpg)

*Slide 13 — jitter against batch size (left) on the dashed 1/√B reference line, and the last train-loss steps at each batch size (right): batch 16 (purple) swings widest. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/basics_answer_slides.pdf)*

The peak learning rate, by contrast, leaves the jitter flat at about 0.04 from 0.0003 to 0.03, even though it moves the loss itself
(slide 14, ≈7:45).

![Slide 14 — Question 2: Jitter against the learning rate](../raw/images/03-basic-hyperparameter-tuning-scaling-quiz/slide-14.jpg)

*Slide 14 — jitter is flat across a hundredfold range of learning rates (left), though the curves sit at different loss levels (right). [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/basics_answer_slides.pdf)*

**Why.** Treat the examples in a batch as independent random variables. The variance of their sum grows linearly with the number of
samples, so the variance of their mean falls as $1/B$ and its standard deviation as $1/\sqrt{B}$ (slide 15, ≈8:31, ≈10:51). The second
ingredient is that the noise from the batch is much larger than any change in the model over a few steps. Then only the batch size
matters, and starting from batch 64's value "will give you almost exact answer". Kotha notes that this was the one question you could
reason through without running anything (≈11:38). Reasoning about the variance of the loss and the gradient returns in the next
assignment; the slide suggests Malladi (2024) and Zhang et al. (2019). The mental model update: jitter comes from variance in the training
data and is mostly controlled by batch size (slide 16).

*From the class.* A student asked whether larger batches, which take fewer optimizer steps, should change the jitter through the
optimization itself. The jitter does change a little over a run, but by the end of training the loss is nearly flat, so within the
window the jitter is "not dominated by the loss improvement" (≈8:31–9:17).

## Q3: Skipping warmup

**The question** (10 points). Remove the 1% warmup and change nothing else. Choose the bin for
$\Delta = L_{\text{no warmup}} - L_{\text{standard}}$: below 0.01, 0.01 to 0.04, 0.04 to 0.15, 0.15 to 0.5, or 0.5 and above (or
divergence).

**Answer: 0.04 to 0.15.** Averaged over five seeds, $\Delta$ was 0.106, and all five seeds fell in that bin (slide 17, ≈9:17–10:04).
The slide writes the bin as "0.05-0.15", and the quiz paper's bin is $0.04 \le \Delta \lt 0.15$.

The run without warmup starts far worse and closes most of the gap, but not all of it. Parameter and gradient norms look nearly normal.
The difference is in the activations: their root mean square spikes to about 62 in the first hundred steps and then comes down, while
with warmup it stays below about 3.5 (slide 18, ≈10:04). Kotha does not "have a full mental model for why this happens". Related reading
is Wortsman et al. (2023) (slide 19), and Q5 takes warmup further.

![Slide 18 — Question 3: Parameter statistics with and without warmup](../raw/images/03-basic-hyperparameter-tuning-scaling-quiz/slide-18.jpg)

*Slide 18 — with (purple) and without (blue) warmup: loss, parameter norm and gradient norm look alike; only the activation RMS (bottom right) spikes, to about 62. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/basics_answer_slides.pdf)*

## Q4: Trimming the decay phase

**The question** (10 points). A `wsdX` schedule (warmup-stable-decay) warms up for the standard 1%, holds the peak learning rate, and
decays linearly to zero over the final fraction X of training. What is the smallest X, among 2%, 5%, 10%, 20% and 50%, whose final loss
comes within 0.02 of the default linear schedule's? "None of these" is also an option.

**Answer: 20%** (slide 20, ≈11:38). Final loss falls steadily with the decay fraction: about 3.100 with no decay, 3.027 at 1%, 2.978 at
5%, 2.955 at 10% and 2.936 at 20%, the first point inside the 0.02 tolerance. 50% is slightly better than the linear default, about 2.920
against 2.925.

![Slide 20 — Question 4: Trimming the decay phase (answer)](../raw/images/03-basic-hyperparameter-tuning-scaling-quiz/slide-20.jpg)

*Slide 20 — final loss against decay fraction: 20% is the first point below the dotted tolerance line, and 50% dips below the linear default (dashed). [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/basics_answer_slides.pdf)*

The schedules range from 0% decay, flat throughout, to 99%, which is nearly linear (slide 21, ≈11:38–12:24). Their loss curves mirror
them. While the learning rate is at its peak the loss falls slowly along one shared curve, and once decay starts it drops sharply
(slide 22, ≈12:24). A decay that starts too late runs out of time.

![Slide 21 — Question 4: The schedules](../raw/images/03-basic-hyperparameter-tuning-scaling-quiz/slide-21.jpg)

*Slide 21 — the eight schedules: warm up, hold 0.003, then decay linearly to zero over the last 99%, 50%, 20%, 10%, 5%, 2%, 1% or 0% of training. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/basics_answer_slides.pdf)*

![Slide 22 — Question 4: Loss curves for the decay fractions](../raw/images/03-basic-hyperparameter-tuning-scaling-quiz/slide-22.jpg)

*Slide 22 — validation loss for each schedule: the curves ride together at high learning rate and plunge when their decay begins. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/basics_answer_slides.pdf)*

**Two explanations from papers** (slide 23, ≈12:24–13:09). In the [river-valley](river-valley.md) picture of Wen et al. (2024), a high learning rate
bounces between the walls of a valley while making progress along the river, and a low one descends to the valley floor. Schaipp et
al. (2024) derive similar shapes from convex optimization theory. Their experiments look like the course's plots, and they also point to
a confounder (slide 24, ≈13:09): theory says a WSD schedule has a different best learning rate from a linear or cosine one. Here the
peak rate was tuned for linear decay and reused for every schedule, so the WSD runs might do better at a rate of their own. The quiz
question is still fair; this is a point for designing future experiments.

![Slide 23 — Question 4: Why WSD has this shape](../raw/images/03-basic-hyperparameter-tuning-scaling-quiz/slide-23.jpg)

*Slide 23 — the river-valley picture: during the stable phase the iterate zigzags between the valley walls, and the decay brings it down to the river. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/basics_answer_slides.pdf)*

![Slide 24 — Question 4: A confounder](../raw/images/03-basic-hyperparameter-tuning-scaling-quiz/slide-24.jpg)

*Slide 24 — Schaipp et al.: with the base rate tuned per schedule, later cooldowns get lower rates (left); their measured loss curves (right) resemble slide 22. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/basics_answer_slides.pdf)*

**Mental model updates** (slide 25, ≈13:09–13:56). WSD has a sharp annealing period, and it needs time to decay to get its benefit,
about 20% of training for d8. Kotha got this question wrong, estimating 10%. Language-model reports such as MiniCPM settle on 10% or
20%. Loss also varies more early in a trajectory than at the end.

Kotha adds that in this system both warmup and decay seem to matter more than in larger runs, with no mechanistic explanation yet
(≈13:56). Asked whether 20% generalizes, the answer is that the number will not. DeepSeek-V2 decays at about 60% of training and again
later, MiniCPM over the last 10%, and many decays work. The right length is "very instance-dependent", and the next assignment looks at
how to choose it for large runs (≈14:41–15:27).

*From the class.* A student expected linear decay to beat WSD, so 50% should beat 20%. It does, but it is worse than 99%. That linear
or cosine decay is the best schedule "doesn't actually end up being true in lots of settings"; tuning the decay percentage sometimes makes
WSD better. People use linear as a compromise because it is one less hyperparameter to tune (≈17:47).

## Q5: Peak learning rate and warmup

**The question** (15 points). Change the peak learning rate and the warmup together, for three runs: 0.009 with 5% warmup, 0.027 with
5%, and 0.027 with 20%. Choose each run's bin for final validation loss: below 2.94, 2.94 to 3.05, 3.05 to 3.6, or 3.6 and above (or NaN).

**Answer** (slide 26, ≈15:27):

| Learning rate | Warmup | Final loss | Bin |
| --- | --- | --- | --- |
| 0.009 | 5% | 2.91646 | below 2.94 |
| 0.027 | 5% | 2.97501 | 2.94–3.05 |
| 0.027 | 20% | 2.95563 | 2.94–3.05 |

The first run is better than the default recipe (learning rate 0.003, 1% warmup). A threefold higher learning rate helps once warmup
is longer.

**The full sweep** (slides 27–28, ≈15:27–16:12), denser than a student could afford: ten warmup fractions from 0% to 100%, and
learning rates from 0.0003 to 0.3.

![Slide 27 — Question 5: Loss against learning rate and warmup](../raw/images/03-basic-hyperparameter-tuning-scaling-quiz/slide-27.jpg)

*Slide 27 — final loss against peak learning rate for ten warmup fractions: 100% warmup (cyan) is far worse everywhere; the rest form a band until about 0.1. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/basics_answer_slides.pdf)*

![Slide 28 — Question 5: The range of interest](../raw/images/03-basic-hyperparameter-tuning-scaling-quiz/slide-28.jpg)

*Slide 28 — the detail up to 0.03: with 0% or 0.1% warmup the curve is jagged and best near 1e-3 to 2e-3; with 10% to 30% it is smooth and best near 6e-3. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/basics_answer_slides.pdf)*

Three trends (slide 28, ≈16:12). Warmup raises the best learning rate. With 0% or 0.1% warmup it is about 1e-3 or 2e-3 (Kotha says
"1 or negative 3 or two or negative 3"); with 30% it is closer to 5e-3, and the chart's minimum is at 6e-3, about 2.91. Warmup makes the
curve smoother: the short warmups give jagged curves with a bump at 3e-3. And the best warmup for this setting is not the default 1% but
about 20-30%, which Kotha finds "pretty surprising". The slide guesses at a reason: "Maybe because our step count is so low?". Warmup can
also be overdone: 80% is worse than 30%, and 100% is far worse.

The picture holds for a smaller and a larger model, d4 and d12, trained on the same number of tokens. Their best warmup is still about
30% (slide 29, ≈17:02). Kotha adds, from a plot not in the deck, that with a longer token horizon the best warmup fraction becomes
shorter. That suggests thinking of warmup as a fixed number of steps rather than a percentage, even though the code sets a percentage.

![Slide 29 — Question 5: Other model sizes](../raw/images/03-basic-hyperparameter-tuning-scaling-quiz/slide-29.jpg)

*Slide 29 — the same sweep for d4 (top) and d12 (bottom): again 100% warmup is far worse, and 10% to 30% are best at the higher learning rates. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/basics_answer_slides.pdf)*

Wortsman et al. (2023) ran a similar study of what makes training stable, covering QK norm, weight decay, warmup, µP and AdamW. Their
shapes are similar in some ways and different in others (slide 30, ≈19:18). Their claim is that warmup's main purpose is tolerance to
higher learning rates. Kotha offers an intuition for the smoother curves: a run that tolerates higher learning rates has fewer jumps.
Too much warmup costs loss, which is why warmup is not made as long as possible.

![Slide 30 — Question 5: Previous work](../raw/images/03-basic-hyperparameter-tuning-scaling-quiz/slide-30.jpg)

*Slide 30 — Wortsman et al.: loss against learning rate for seven model sizes, coloured by warmup steps; short warmups (magenta) lose ground at high rates, more so for large models. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/basics_answer_slides.pdf)*

**Mental model updates** (slide 31). Warmup improves tolerance to high learning rates and gives more stable scaling, and model size does
not play a huge role.

*From the class.* A student suggested that warmup depends on steps rather than percentage because AdamW's momentum buffers need a number
of steps to fill. Kotha calls it "a really interesting experiment" and proposes a test: change AdamW's momentum parameters and see
whether the best warmup moves (≈17:47–18:33). See [warmup and learning-rate schedules](warmup-and-schedules.md).

## Q6: Norm trajectories under schedule and weight decay

**The question** (10 points). Four runs cross the schedule (linear decay or constant) with weight decay (0.1 or 0). Part (a): for each,
where does the final total parameter norm sit relative to its peak over the run, within 3%, 3–15% below, or more than 15% below? Part (b):
in which runs does the pre-clip gradient norm at least double, comparing the median of the last 10% of steps with that of the first 10%?

**Answer (a).** Only linear decay with weight decay 0.1 ends below its peak, 3–15% below. The other three end within 3% of their peak,
because their norm is still at its highest at the end (slide 32, ≈20:05).

A lower learning rate means less growth: linear decay grows less than constant. Weight decay also slows the growth. What is distinctive is
that only the two together make the norm turn down. Either one alone just slows its rise (slide 33, ≈20:05–20:51).

**Answer (b): none.** No run's gradient norm doubles (slide 34, ≈20:51). Kotha got this one wrong too. The gradient norm starts very high
and settles, perhaps because of how these models are initialized.

**A paper that disagrees.** AdamC (Defazio 2025) shows the gradient norm more than doubling towards the end of a 120M-parameter run on
FineWeb-Edu, and reports that large runs often show this rise (slide 35, ≈20:51–21:40). The course's runs do not, perhaps because of the
initialization or because they are much shorter. Kotha calls AdamC a well-executed and widely used paper. It is an example of why a paper
should generate a hypothesis to test, not a fact to assume.

![Slide 35 — Question 6: A paper that disagrees](../raw/images/03-basic-hyperparameter-tuning-scaling-quiz/slide-35.jpg)

*Slide 35 — the AdamC paper's Figure 1: a gradient norm that rises from about 0.08 to about 0.16 in the second half of training. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/basics_answer_slides.pdf)*

**Other statistics** (slides 36–38, ≈21:40–22:26). In the same four runs, the gradient norm seems driven more by weight decay than by the
schedule: the two runs with weight decay end highest (slide 36).

![Slide 36 — Question 6: Loss and other statistics](../raw/images/03-basic-hyperparameter-tuning-scaling-quiz/slide-36.jpg)

*Slide 36 — the four runs of Q6: loss, parameter norm, gradient norm, and activation RMS, where the constant runs (cyan, green) spike at the start. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/basics_answer_slides.pdf)*

In this figure the two constant runs start at the same loss as the no-warmup runs of slide 37, and show the same activation spikes. With a
constant schedule, warmup does not change the parameter norm, which is set by weight decay, but it does change the early gradient norm,
the loss and the activations (slide 37). Without warmup and without weight decay, the activation RMS also keeps climbing, to about 25 at
the end.

![Slide 37 — Question 6: Constant schedule with and without warmup](../raw/images/03-basic-hyperparameter-tuning-scaling-quiz/slide-37.jpg)

*Slide 37 — constant learning rate with and without warmup: the parameter norm pairs by weight decay (about 1640 without, 780 with), while only the no-warmup runs show the activation spike. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/basics_answer_slides.pdf)*

Changing the learning rate instead (slide 38) moves the norm a lot. At 0.01 with weight decay the norm rises fastest, to about 1195, and
then falls to about 1020. At 0.001 it hardly moves from its initial value of about 250, reaching only about 315.

![Slide 38 — Question 6: Different learning rates](../raw/images/03-basic-hyperparameter-tuning-scaling-quiz/slide-38.jpg)

*Slide 38 — learning rates 0.001, 0.003 and 0.01 with weight decay, and 0.003 without: the higher the rate, the higher the norm climbs before decay pulls it back. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/basics_answer_slides.pdf)*

**Why norms grow** (slide 39, ≈22:26–24:43). Because of pre-norm, almost every layer satisfies $f(cw) = f(w)$, where $w$ is its weights
and $c$ any positive scale. The loss then does not care about the size of the weights, so the gradient is orthogonal to them. A step at
right angles to the weights lengthens them, and as they grow the gradient shrinks further. Without weight decay the norm grows with every
update, faster at a higher learning rate, so linear decay grows more slowly towards the end. Weight decay pulls the norm back towards
zero. Here it is strong enough to win against the shrinking steps of linear decay, but not against a constant learning rate. Van Laarhoven
(2017) argues that the norm should settle at an equilibrium; Lecture 3 develops this in full on
[weight decay and the effective learning rate](weight-decay-and-effective-learning-rate.md).

![Slide 39 — Question 6: Why norms grow (van Laarhoven)](../raw/images/03-basic-hyperparameter-tuning-scaling-quiz/slide-39.png)

*Slide 39 — the gradient update (teal) is at right angles to the weights and pushes them outward; weight decay (purple) pulls them back towards the origin. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/basics_answer_slides.pdf)*

*From the class.* A student asked why the schedule should matter, since the weight-decay strength is already tied to the learning rate.
Kotha agrees that the strength is normalized correctly. The learning rate matters from the other side: why the norm grows at all. With
layer norm "the loss doesn't tell you about what size the parameter should be", so the norm drifts. A slower learning rate drifts less,
weight decay pulls it back, "and so those two factors are kind of interacting in complex ways" (≈23:58–24:43).

**Mental model updates** (slide 40). Lower learning rate and higher weight decay control the parameter norm, enough to make it fall. Warmup
mostly affects the activation norm, and slightly the gradient norm; with a constant learning rate it may affect only the loss and the
activation norm.

## Q7: Extrapolating your scaling ladders

**The question** (15 points). Assignment 1's Problem 2(a) built d4–d9 ladders for four recipes: the baseline (learning rate 0.003,
linear decay), constant learning rate, dropout 0.2, and learning rate 0.03. Part (a) trains all four at d16 (251.7M parameters, the same
614.4M tokens) and asks for each recipe's gap to the baseline: below 0, 0–0.08, 0.08–0.18, 0.18–0.4, or 0.4 and above. The paper reminds
students of the gaps at d4 and d6. Part (b) applies two interventions at d4 and d9, eight epochs over the first 75,000 sequences, and no
QK norm at learning rate 0.006. The baseline's $L(d9) - L(d4)$ is $-0.41$; choose each intervention's bin: below −0.25, −0.25 to 0, 0 to
+0.5, or above +0.5.

**Answer (a)** (slide 41, ≈24:43): "Dropout is fine, fixed high LR is okay, constant LR schedule is much worse."

| Recipe | d16 loss | Gap to baseline | Bin |
| --- | --- | --- | --- |
| Constant learning rate | 2.97011 | +0.24228 | 0.18–0.4 |
| Dropout 0.2 | 2.79431 | +0.06648 | 0–0.08 |
| Learning rate 0.03 | 2.86156 | +0.13373 | 0.08–0.18 |

The staff ran the ladders from d4 to d16, filling in every depth, and fitted laws on d4–d9 only (slide 42, ≈24:43–25:29). Some
extrapolate well (the baseline) and some are "a lot more" suspect (Kotha's word is captioned "sauce"): the constant-schedule fit lands
above its d16 point, and the dropout fit below. Still, the d4–d9 fits got the ranking right and the bins roughly right. Dropout is worse
than the baseline at small sizes but improves faster: its gap falls from about 0.16 at d4 to about 0.07 at d16, while the constant
schedule's grows from about 0.13 to about 0.24. A student could have read this off the early trend.

![Slide 42 — Question 7: Ladders fitted on d4–d9](../raw/images/03-basic-hyperparameter-tuning-scaling-quiz/slide-42.jpg)

*Slide 42 — ladders from d4 to d16 with fits through d4–d9 only (left), and each recipe's gap to the baseline by depth (right): dropout's gap (cyan) shrinks, constant's (blue) grows. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/basics_answer_slides.pdf)*

Fitted on every depth, the laws look excellent (slide 43, ≈26:16). That is the trap: a fit that matches all the data you have says little
about how far it will extrapolate. "Scaling laws are hard!" See [scaling laws](scaling-laws.md).

![Slide 43 — Question 7: Fitted on every depth](../raw/images/03-basic-hyperparameter-tuning-scaling-quiz/slide-43.jpg)

*Slide 43 — the same points fitted on all depths: every dashed line now hugs its data, which is why an in-sample fit cannot be trusted to extrapolate. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/basics_answer_slides.pdf)*

**Answer (b)** (slide 44, ≈26:16–27:03):

| Recipe | d4 | d9 | $L(d9) - L(d4)$ | Bin |
| --- | --- | --- | --- | --- |
| Baseline | 3.29085 | 2.88283 | −0.40802 | reference |
| Eight epochs | 3.32460 | 3.09510 | −0.22950 | −0.25 to 0 |
| No QK norm, learning rate 0.006 | 3.29834 | 3.87079 | +0.57245 | above +0.5 |

With eight epochs, d9 still beats d4, by less than the baseline does. Without QK norm, d9 is much worse than d4. The depths in between
show where it breaks: the no-QK-norm ladder tracks the baseline to depth 7 and then jumps, to about 3.66 at depth 8 (slide 45). Larger
models, relative to their token count, eventually tolerate fewer epochs (Kim et al. 2025). QK norm improves stability at high learning
rates, which matters more as models grow.

![Slide 45 — Question 7: Why the ladders bend](../raw/images/03-basic-hyperparameter-tuning-scaling-quiz/slide-45.jpg)

*Slide 45 — loss by depth: eight epochs (blue) flattens from depth 7, and no QK norm (cyan) follows the baseline until depth 7 and then jumps above 3.6. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/basics_answer_slides.pdf)*

**Mental model updates** (slide 46, ≈27:03). Different recipes scale differently, some more cleanly than others, and it is hard to judge
a fit without an extrapolation run.

*From the class.* Why does removing QK norm hurt only the larger model? QK norm matters for stability at high learning rates and in
high-variance regimes; d4 does not need it, and 0.006 is too high a learning rate for d9 without it (≈27:49). The caption has Kotha saying
QK norm makes you "sensitive to higher learning rates", which contradicts slide 45; the transcript marks it. Asked whether tuning the
learning rate would remove the effect, Kotha predicts that with tuned learning rates and no QK norm, d9 would do much better than d4.

## Q8: One flipped token

**The question** (15 points). With full determinism, two runs differ in exactly one training token: position 100 of the first sequence of
step 0's batch is changed to token 17. The pair is run at five paired seeds, at the standard learning rate 0.003 and at 0.009. Part (a):
at 0.009, the five-seed average of the peak per-step $\vert \Delta \text{train loss} \vert$ between the two runs is below $2 \times 10^{-2}$,
between that and $2 \times 10^{-1}$, or above. Part (b): at the standard recipe, the five-seed average of the final
$\vert \Delta \text{val} \vert$ is less than $0.2\sigma$, between $0.2\sigma$ and $5\sigma$, or more than $5\sigma$, where $\sigma$ is
Q1's seed-to-seed standard deviation.

**Answers** (slide 47, ≈27:49–29:22): (a) the middle bin, with a mean peak of 0.08817 (seeds range from 0.052 to 0.158); (b) between
$0.2\sigma$ and $5\sigma$. The mean final gap at 0.003 is 0.001230, about $0.44\sigma$ with $\sigma = 0.002807$.

| Seed | Peak train gap, LR 0.003 | Final validation gap, LR 0.003 | Peak train gap, LR 0.009 | Final validation gap, LR 0.009 |
| --- | --- | --- | --- | --- |
| 42 | 0.06251 | 0.002311 | 0.10270 | 0.005198 |
| 43 | 0.04615 | 0.000101 | 0.05200 | 0.006462 |
| 44 | 0.06397 | 0.000843 | 0.15840 | 0.013318 |
| 45 | 0.05937 | 0.001595 | 0.06940 | 0.005411 |
| 46 | 0.04115 | 0.001298 | 0.05838 | 0.002864 |
| Mean | 0.05463 | 0.001230 | 0.08817 | 0.006651 |

The train-loss gap appears early and fades: almost all of the peak comes in the first few hundred steps, when the changed token has the
most effect (slide 48, ≈28:35).

![Slide 48 — Question 8: When the gap appears](../raw/images/03-basic-hyperparameter-tuning-scaling-quiz/slide-48.jpg)

*Slide 48 — absolute train-loss gap between the paired runs: at learning rate 0.009 (blue) it spikes to about 0.16 in the first few hundred steps, then stays small. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/basics_answer_slides.pdf)*

![Slide 49 — Question 8: Final validation gap (answer 8b)](../raw/images/03-basic-hyperparameter-tuning-scaling-quiz/slide-49.jpg)

*Slide 49 — the final validation gap per seed: at 0.003 (purple) every pair is below the seed standard deviation (dashed), at 0.009 (blue) every pair is at or above it. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/basics_answer_slides.pdf)*

So one token out of 614.4 million gets "half of the standard deviation of doing everything else" (≈28:35–29:22). At the higher learning
rate the final gap is much larger: on average 0.0067, about twice the gap between runs with fresh seeds (slide 50).

![Slide 50 — Question 8: Compared with other sources of randomness](../raw/images/03-basic-hyperparameter-tuning-scaling-quiz/slide-50.jpg)

*Slide 50 — mean final-loss gap: one token at 0.003 (purple) about 0.0012, one token at 0.009 (blue) about 0.0067, fresh seeds about 0.0031–0.0033. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/basics_answer_slides.pdf)*

Summers and Dineen (2021) flipped one bit of one initial parameter and got basically all the variance of training (slide 51, ≈29:22).
Their table has a perplexity standard deviation of 0.19 ± 0.01 for a random bit change, against 0.18 to 0.20 for initialization, stochastic
operations, or all sources together. The course's result "agrees qualitatively but disagrees quantitatively": at a matched learning rate,
one token gave about a third of the standard deviation. Kotha calls this "a pretty counterintuitive phenomenon". See
[training stochasticity](training-stochasticity.md).

## Next assignment

Assignment 2 was released the same day, about hyperparameters and their relationships (slide 52, ≈29:22–30:07). It covers the relationship
between learning rate and token horizon, and between learning rate and weight decay. It also tests two toy models: the
[noisy quadratic model](noisy-quadratic-model.md), for predictions on learning rate, batch size and weight decay, and the maximal update
parametrization ([µP](mup-and-width-scaling.md)), for initialization and learning rate as functions of width and depth. Some instructor
sweeps are provided to save compute, since everyone would run the same ones. Students are asked to launch runs early while the course waits
for more concurrency on Modal, to work together, and, if on the waitlist, to email for compute access.

## All answers at a glance

| Question | Answer | Measured |
| --- | --- | --- |
| Q1(a) seed standard deviation | 0.003 | 0.002807 |
| Q1(b) late-training jitter | 0.04 | about 0.039 to 0.041 per run |
| Q2 jitter ratio, batch 16 / batch 256 | ×2 / ×1/2 | on the $1/\sqrt{B}$ line |
| Q3 cost of skipping warmup | 0.04–0.15 | 0.106, five-seed mean |
| Q4 smallest WSD decay within 0.02 | 20% | about 2.936 against 2.925 |
| Q5 lr 0.009, 5% / lr 0.027, 5% / lr 0.027, 20% | below 2.94 / 2.94–3.05 / 2.94–3.05 | 2.91646 / 2.97501 / 2.95563 |
| Q6(a) final parameter norm against peak | linear, wd 0.1: 3–15% below; the other three: within 3% | |
| Q6(b) gradient norm doubles | none | |
| Q7(a) d16 gap: constant / dropout / lr 0.03 | 0.18–0.4 / 0–0.08 / 0.08–0.18 | +0.24228 / +0.06648 / +0.13373 |
| Q7(b) $L(d9) - L(d4)$: eight epochs / no QK norm | −0.25 to 0 / above +0.5 | −0.22950 / +0.57245 |
| Q8(a) peak train gap at lr 0.009 | $2 \times 10^{-2}$ to $2 \times 10^{-1}$ | 0.08817 |
| Q8(b) final validation gap at lr 0.003 | $0.2\sigma$ to $5\sigma$ | 0.001230, about $0.44\sigma$ |

**The site's answer key gives the same answers with slightly different measurements.** The values above are the answer slides'. The key
has 0.002915 for Q1(a) and 0.0399 for Q1(b); jitters of 0.0769, 0.0404 and 0.0198 at batches 16, 64 and 256 for Q2; +0.097, +0.111 and
+0.094 at three matched seeds for Q3; gaps to linear of 0.085, 0.051, 0.030 and 0.009 at decay fractions of 2%, 5%, 10% and 20% for Q4;
2.9165, 2.9745 and 2.9563 for Q5; +0.244, +0.058 and +0.122 for Q7(a), and −0.226 and +0.608 for Q7(b); and 0.095 and $0.57\sigma$ for Q8
(answer key). Neither source explains the differences. They leave every answer in the same bin, but the last
digits of these numbers should not be relied on.

## Related pages

[Training stochasticity](training-stochasticity.md) · [Warmup and learning-rate schedules](warmup-and-schedules.md) ·
[Scaling laws](scaling-laws.md) · [Weight decay and the effective learning rate](weight-decay-and-effective-learning-rate.md) ·
[Hyperparameter tuning](hyperparameter-tuning.md) · [The d8 model organism](d8-model-organism.md) ·
[Course logistics](course-logistics.md) · [Prediction as understanding](prediction-as-understanding.md)
