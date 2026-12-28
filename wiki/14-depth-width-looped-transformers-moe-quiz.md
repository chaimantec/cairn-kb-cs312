# Quiz 5 review — Depth vs. Width, Looped Transformers & MoE Routing Predictions

Suhas Kotha (named in the video's title), Stanford CS312, Fall 2026 (Tuesday, November 10) ·
[video](https://www.youtube.com/watch?v=EtQ5aZvzEew) (22 min) ·
[answer slides (PDF)](https://deep-learning-alchemy.github.io/assets/quizzes/capacity_answer_slides.pdf) ·
[quiz paper (PDF)](https://deep-learning-alchemy.github.io/assets/quizzes/capacity_prediction_quiz.pdf) ·
[interactive quiz with answer key](https://deep-learning-alchemy.github.io/quiz-capacity.html) ·
[slide-by-slide text](../raw/slides/14-depth-width-looped-transformers-moe-quiz.md) ·
[quiz paper and answer key as text](../raw/quizzes/14-capacity-quiz.md) ·
[transcript](../raw/transcripts/14-depth-width-looped-transformers-moe-quiz.md)

**What this session establishes.** The fifth outcome-prediction quiz, on the second architecture unit (capacity), asked six questions
built on Assignment 5, and this review gives the measured answer to each with the reasoning that would have found it. The questions ask
where a fixed budget of parameters or compute is best spent. At a fixed parameter count, a network can be made much deeper than the default
at little cost, but making it much wider costs a lot. A looped model, which reuses one block several times, works only at the number of
passes it was trained with, and pays about 0.02 in loss for each pass it shares. A trick for the output layer's rank bottleneck helps only
where that bottleneck exists, unless, like CPLM, it helps for other reasons too. In a mixture of experts, a router that is frozen at random
does as well as a learned one, a load-balancing loss is the best of four fixes, and an unbalanced router is erratic across layers but
grows more confident with depth. Put together, on this course's recipes, trading layers for experts at fixed memory and compute does not
pay: the plain dense model wins.

The course site's schedule calls this quiz "Quiz: Architecture 2", the paper and the quiz page "Outcome Prediction Quiz: Capacity", the
slides "Quiz 5 - Capacity" and the video's title "Quiz 5 Review"; all agree that it is the fifth quiz, after the
[Quiz 4 review](12-architecture-stability-depth-time-quiz.md). The slides call the questions "Problem 1" to "Problem 6". The deck prints no
slide numbers, so "slide N" means PDF page N. Timestamps (≈M:SS) point into the video and the
[transcript](../raw/transcripts/14-depth-width-looped-transformers-moe-quiz.md). The course site also has an **interactive version** of
the quiz, which reveals an answer key with a short explanation and the measured values for each question; it is cited as "answer key",
and transcribed with the questions in [the quiz file](../raw/quizzes/14-capacity-quiz.md).

> **Provenance flag.** Claude Opus 5.6 began this build: it downloaded the paper and the answer slides, fetched the captions, read the
> paper, the captions and the answer key, and started the slide transcription. A safety classifier stopped it before it wrote any page,
> without giving a category. The user then switched the session to Claude Opus 5.5 and asked for a retry. Claude Opus 5.5 wrote this
> page, the quiz file and the edited transcript. Claude Sonnet 5.6 transcribed the answer slides and Claude Opus 5.5 checked that
> transcription against the page renders and the answer key. The full record is in [BUILD_LOG.md](../BUILD_LOG.md).

## Contents

1. [How the quiz worked](#how-the-quiz-worked)
2. [Q1: Depth against width at a fixed parameter count](#q1-depth-against-width-at-a-fixed-parameter-count)
3. [Q2: Looped models](#q2-looped-models)
4. [Q3: The rank bottleneck of the vocabulary head](#q3-the-rank-bottleneck-of-the-vocabulary-head)
5. [Q4: MoE routing methods](#q4-moe-routing-methods)
6. [Q5: Router balance and confidence across layers](#q5-router-balance-and-confidence-across-layers)
7. [Q6: Loops against experts](#q6-loops-against-experts)
8. [What comes next](#what-comes-next)
9. [All answers at a glance](#all-answers-at-a-glance)

## How the quiz worked

There are six questions, 90 points in all, in 40 minutes: Q1 (Easy, 12 points), Q2 (Easy, 20), Q3 (Medium, 16), Q4 (Medium, 18), Q5
(Hard, 16) and Q6 (Hard, 8) (quiz paper, pages 1–10). As in the [Quiz 4 review](12-architecture-stability-depth-time-quiz.md), each
question points to a code diff in the paper's appendix, the exact patch to the released Assignment 5 starter that produced the answer key.
The answer sheet grew to four pages, and as before "evidence and reasoning can recover up to 75% of missed points" (quiz paper, page 1;
see [course logistics](course-logistics.md#quizzes)). Only Q4(b) gives partial credit for a wrong choice: 10 points for the best package,
3 for the second or third, 0 for the worst.

The reference recipe is Assignment 5's default: the [d8 model](d8-model-organism.md) (depth $D = 8$, width $W = 512$), vocabulary 4096,
context 1024, 600,000 training sequences (614.4M tokens), batch 64, peak learning rate .003 with 1% warmup and linear decay, and seed 42.
Losses are on the full validation set. Learning-rate searches keep the seed, the data order and the token budget fixed and pick the lowest
final validation loss. Parameter counts include the embeddings and the output layer (quiz paper, page 1). Every measured value below comes
from one seed of this recipe, so differences of a few thousandths are within the noise the course measured in
[Quiz 1](03-basic-hyperparameter-tuning-scaling-quiz.md); the quiz's own tie rules (.02 in Q1 and Q3, .01 in Q4(a)) allow for that.

The review takes the questions in order and ends while a student is asking a question (≈21:37).

## Q1: Depth against width at a fixed parameter count

**The question** (12 points, "Easy"). Seven shapes of roughly the d8 budget of 34.6M parameters are trained from scratch at learning rate
.003. "Normal" is d8 itself, with $W/D = 64$, and the others change that ratio: super wide ($D = 1$, $W = 1280$), $8\times$ normal ratio ($D = 2$,
$W = 960$), $2\times$ ($D = 5$, $W = 640$), $\tfrac{1}{2}\times$ ($D = 13$, $W = 416$), $\tfrac{1}{8}\times$ ($D = 34$, $W = 256$) and super narrow ($D = 62$, $W = 192$).
Compare four pairs with <, = or >, treating gaps below .02 as ties: (a) super narrow against super wide, (b) $\tfrac{1}{2}\times$ against $2\times$, (c) $\tfrac{1}{8}\times$
against $8\times$, and (d) super narrow against normal (quiz paper, page 2; slide 2).

**Answer: (a) <, (b) =, (c) <, (d) >.** The slide puts it as "narrow < fat, 2x = 1/2x, 8x > 1/8x, narrow > normal" (slide 3). The
measured losses are 3.4325 for super wide, 3.0771 for $8\times$, 2.9526 for $2\times$, 2.9318 for normal, 2.9473 for $\tfrac{1}{2}\times$, 2.9587 for $\tfrac{1}{8}\times$ and 3.0173 for
super narrow (slide 3, answer key). So (b) is a tie by 0.005, and super narrow, 62 layers deep, is 0.42 better than super wide and 0.09
worse than normal.

![Slide 3 — Problem 1: Depth vs Width](../raw/images/14-depth-width-looped-transformers-moe-quiz/slide-3.jpg)

*Slide 3 — the seven shapes' losses on one axis: the deep shapes cluster near the normal d8 (red), while the two widest drift far to the right. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/capacity_answer_slides.pdf)*

**Why.** "From assignment, larger regret from going too wide after a certain point", and "For a fixed parameter count, preferable to go
deeper than wider" (slide 4). The assignment's plot sweeps model sizes at five width-to-depth ratios, from 16 to 256. Around the default ratio of
64 "things are pretty reasonable. It doesn't matter that much", but "if you start making your network too wide, you're going to start
incurring some pretty significant regret" (≈0:51). The asymmetry is the point: "as you make your network way deeper you don't incur as much
regret as if you make your network way wider" (≈0:51). The $2\times$ and $\tfrac{1}{2}\times$ shapes are close enough to 64 to be fine, while the extra-wide ones
"really struggle with getting the same loss as an extra deep network" (≈1:36).

![Slide 4 — Problem 1: Depth vs Width](../raw/images/14-depth-width-looped-transformers-moe-quiz/slide-4.jpg)

*Slide 4 — loss against parameters for five width-to-depth ratios; at a given size the narrower ratios sit on or slightly below the wider ones. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/capacity_answer_slides.pdf)*

The answer key adds a caution: "Equal stored parameters do not imply equal readout width, sequential computation or optimization. [...]
Neither a blanket 'more width is better' nor 'more depth is better' rule matches all these comparisons." Lecture 9 makes the same point
from the literature: shapes over a wide range of ratios perform alike, and only the extremes are clearly worse (see
[depth versus width](depth-versus-width.md) and [Lecture 9](13-depth-vs-width-transformer-bottlenecks.md#depth-against-width-in-real-models)).
Super wide, with a single layer, is also the backbone of Q3.

## Q2: Looped models

A **looped** model reuses parameters across depth. Assignment 5's version has a prelude block, a shared core of one or more blocks that is
run $R$ times, and a coda block, so that the model executes eight layers in all but stores fewer (quiz paper, page 3). With a three-block
core run twice, a two-block core three times or a one-block core six times, it stores five, four or three distinct blocks instead of
eight. In these models, after every pass the stream is renormalized and the prelude's output is added back:
$h \leftarrow \operatorname{RMSNorm}(h) + h_{\text{prelude}}$, with $h$ the hidden state. Lecture 9 met the idea in MobileLLM, which
repeats layers to save parameters on a phone ([Lecture 9](13-depth-vs-width-transformer-bottlenecks.md#depth-against-width-in-real-models)).

### (a) More passes at inference

**The question** (10 points). Train the two-, three- and six-pass models at learning rate .003, then, without changing any weight, run them
for $m$ passes with $m$ equal to 1, $R$, $R + 1$ and $2R$. Which of four plots shows the loss against $m/R$? All four agree at one pass and
at the trained count, and differ beyond it: in A the loss rises slightly, in B it keeps falling, in D it climbs steeply, and in C even a
single pass costs almost nothing (quiz paper, page 3; slide 5).

![Slide 5 — Problem 2: Looping](../raw/images/14-depth-width-looped-transformers-moe-quiz/slide-5.jpg)

*Slide 5 — the four candidate plots; every option drops to its minimum at the trained pass count (dashed line) and they part ways to the right of it. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/capacity_answer_slides.pdf)*

**Answer: A.** Running fewer passes than in training costs a lot, and running more does not help: the loss "doesn't get better, but it
roughly stays the same" (≈1:36; slide 6). The measured losses, from the answer key:

| Training passes $R$ | $m = 1$ | $m = R$ | $m = R + 1$ | $m = 2R$ |
| --- | --- | --- | --- | --- |
| 2 | 3.1103 | 2.9510 | 2.9684 | 2.9851 |
| 3 | 3.2895 | 2.9740 | 2.9928 | 3.0066 |
| 6 | 3.4645 | 3.0149 | 3.0350 | 3.0275 |

Every extra pass raises the loss a little, by up to 0.034. The answer key notes that "only A is measured; the alternatives are
constructed".

![Slide 6 — Problem 2: Looping](../raw/images/14-depth-width-looped-transformers-moe-quiz/slide-6.jpg)

*Slide 6 — the measured curves: the loss is lowest at the trained pass count and creeps up, not down, with more passes. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/capacity_answer_slides.pdf)*

**Why.** "Without explicit training, models don't generalize well past the loop count they were trained with" (slide 7). In Kotha's words,
"the model only does well at the loop count that it was trained at, and there's no magical generalization where it's going to start doing
better at loop counts that it wasn't trained at" (≈2:22). Slide 7 calls this "a common phenomenon in deep learning": a transformer trained
at a fixed context length does not reliably generalize past it, and a reasoning model trained at low, medium and high effort cannot be set
to "extra high" and expected to do better (≈2:22).

A student asked what a reasoning model's effort level actually is. Kotha did not know how it is done in practice, and guessed that a tag in
the prompt could ask for low, medium or high effort, with the reinforcement-learning reward penalized by the length of the response, all in
the same underlying model (≈3:10). A second question, about an "alpha" for the injection of the prelude's output, he could not answer
from memory (≈3:10); no such parameter appears on the slides or in the paper.

### (b) Growing a looped model

**The question** (10 points). Take the plain six-pass model, without the extra renormalization and re-injection, and compare three plans at
learning rate .003 and the full token budget: **Loop** keeps the shared block throughout; **Grow** clones it halfway into six independent
copies and trains on; **Dense** trains standard d8 throughout. All reset Adam halfway. With $M$ the midpoint of the dense and looped
losses, where does $L_{\text{grow}}$ fall? A, no better than the loop; B, between them but closer to the loop (or exactly midway); C,
between them and closer to dense; D, better than dense (quiz paper, page 4; slide 8).

**Answer: C.** "Loss is closer to dense than looped (option C)" (slide 9): dense 2.9333, grow 2.9805, loop 3.0538, so the midpoint is
2.9935 and growing ends 0.013 below it (slide 9, answer key). "It is a little close" (≈3:55).

![Slide 9 — Problem 2: Looping](../raw/images/14-depth-width-looped-transformers-moe-quiz/slide-9.jpg)

*Slide 9 — the three plans' final losses: growing (green) lands nearer the dense model than the loop. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/capacity_answer_slides.pdf)*

**Why.** "Looped model starts off much worse, but dense allows it to recover most of the performance lost by looping" (slide 10). In the
training curves, the grown model follows the looped one exactly until the halfway point; once the copies are untied it pulls away and
ends well below the loop, though still above the model that was dense all along (slide 10, ≈3:55–4:40). All three curves jump briefly at
the halfway point, where Adam is reset. Slide 10 concludes that "Looping can mostly be constrained by representation, overcome with
sufficient dense training". The answer key adds the mechanism: "Cloning preserves the forward function immediately, but the copies then
receive different occurrence gradients."

![Slide 10 — Problem 2: Looping](../raw/images/14-depth-width-looped-transformers-moe-quiz/slide-10.jpg)

*Slide 10 — validation loss through training: the grown model (green) tracks the loop (dashed purple) until the halfway line, then breaks away towards the dense model (blue). [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/capacity_answer_slides.pdf)*

So "if you have a looped model lying around, you can actually use it as an initialization for a lot of dense training" (≈4:40). As run,
this "is not exactly something that would save compute in its current form", but Kotha suggests schemes that might: train at a small loop
count, grow the loop count over training, then convert to a dense model (≈4:40).

## Q3: The rank bottleneck of the vocabulary head

The output layer maps a hidden state of width $W$ onto 4,096 vocabulary entries, so its logits can have rank at most $W$; that is the
softmax bottleneck of [Lecture 9](13-depth-vs-width-transformer-bottlenecks.md#the-softmax-bottleneck) (see
[rank bottlenecks](rank-bottlenecks.md)). The question uses three remedies from Assignment 5's Problem 2, which the review and paper
describe only briefly: **Sigsoftmax**, which applies a sigmoid in the softmax of the output layer (≈5:26); **MoS-4**, a mixture of four
softmaxes, each of the given rank (quiz paper, page 5); and **CPLM**, the copy-paste language model, whose copy branch is not limited by
the rank (quiz paper, page 5). A bottleneck of rank 64 is induced by projecting the hidden state down to 64 dimensions and back up before
the output layer (≈5:26).

### (a) Interventions on two wide models

**The question** (6 points). On Q1's one-layer super-wide model ($W = 1280$), at full rank and with a rank-64 bottleneck, compare
Sigsoftmax, MoS-4 and CPLM each with the plain Softmax head of the same rank: <, = or >, with gaps below .02 counting as equal, one point
per comparison (quiz paper, page 5; slide 11). Extra head parameters are allowed.

**Answer: at rank 64, Sigsoftmax =, MoS-4 <, CPLM <; at rank 1280, Sigsoftmax =, MoS-4 =, CPLM <.** "MoS-4 helps only at rank 64. CPLM
helps at both ranks. Otherwise equal" (slide 12). The measured losses (slide 12, answer key):

| Rank | Softmax | Sigsoftmax | MoS-4 | CPLM |
| --- | --- | --- | --- | --- |
| 64 | 3.6619 | 3.6672 | 3.5514 | 3.3988 |
| 1280 | 3.4325 | 3.4309 | 3.4428 | 3.2415 |

![Slide 12 — Problem 3: Rank bottleneck](../raw/images/14-depth-width-looped-transformers-moe-quiz/slide-12.jpg)

*Slide 12 — the four heads at rank 64 and at full rank, with a grey band of ±0.02 around Softmax: Sigsoftmax stays inside it at both ranks, MoS-4 leaves it only at rank 64, CPLM is far below at both. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/capacity_answer_slides.pdf)*

**Why.** The assignment ran these heads on the default model, not this wide one, at ranks 32 to 512 (slide 13, ≈6:13), and its chart
carries four lessons. First, "1280 shouldn't have an issue with rank bottleneck" (slide 13): the bottleneck is "a big issue at the small
ranks, but it is not that big of an issue at the very large ranks" (≈6:13–7:00), and a width of 1,280 is close to the vocabulary of 4K.
Second, "sigsoftmax has no effect": "adding a nonlinearity doesn't remove the actual softmax bottleneck from the model" (slide 14). In
Kotha's words, "even though you're breaking the linearity in the head, you're making it a sigmoid. You're not actually solving the rank
bottleneck issue" (≈6:13). Third, "MoS-4 helps most at small ranks": it "can be thought of as an effective rank multiplier, so unimportant
when there isn't a strong rank bottleneck" (slide 15). Fourth, "CPLM helps at all ranks": "Though CPLM alleviates rank bottleneck, it seems
to have benefits beyond this" (slide 16). "One of the core motivations for CPLM is to solve this rank bottleneck issue. But it seems to
also have additional benefits that are not related to rank bottleneck" (≈7:45).

![Slide 13 — Problem 3: Rank bottleneck](../raw/images/14-depth-width-looped-transformers-moe-quiz/slide-13.jpg)

*Slide 13 — the assignment's chart on the default model: Softmax and Sigsoftmax lie on top of each other, MoS (green) is far better at low rank and converges with them by 512, and CPLM (orange) is level with MoS at 256 and lowest at 512. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/capacity_answer_slides.pdf)*

The general strategy, says slide 17, is to use what an algorithm helps with "to understand what issues the algorithms is alleviating".

### (b) Matching the bottleneck rank

**The question** (10 points). On the same wide backbone, Softmax heads of rank 64, 128, 256 and 512 reach 3.6619, 3.5658, 3.5080 and
3.4800 (slide 18). Replace the rank-64 head with MoS-4 at rank 64 per component: which Softmax rank has the closest loss? A, 64; B, 128;
C, 256; D, 512 (quiz paper, page 6).

**Answer: B, rank 128.** MoS-4 reaches 3.5514, 0.014 below rank 128 and 0.043 above rank 256 (slide 19; to more digits in the answer key,
3.551373 against 3.565801 and 3.507975). The answer key adds that "this is an empirical loss match, not formal rank equivalence".

![Slide 19 — Problem 3: Rank bottleneck](../raw/images/14-depth-width-looped-transformers-moe-quiz/slide-19.jpg)

*Slide 19 — the Softmax rank ladder with MoS-4's loss as a dashed line: it crosses the ladder just past rank 128, which is ringed. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/capacity_answer_slides.pdf)*

**Why.** With four softmaxes one might expect four times the rank, but "the mixture of softmax is not perfectly effective at solving this
problem. It's only half as effective as the number of heads that you're adding" (≈8:30). In the assignment, MoS-4 made the effective rank
about twice as large at every rank: "Even though the effective dimension is 4x larger, can see that 4 heads leads to a 2x rank multiplier
across ranks" (slide 20). On the assignment's chart, the MoS curve at each rank matches the Softmax curve at about double that rank.

![Slide 20 — Problem 3: Rank bottleneck](../raw/images/14-depth-width-looped-transformers-moe-quiz/slide-20.jpg)

*Slide 20 — arrows from each MoS point across to the Softmax curve: each lands at roughly twice the rank it started from. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/capacity_answer_slides.pdf)*

## Q4: MoE routing methods

The questions on mixtures of experts use Assignment 5's d8 MoE: every MLP is replaced by four full-size experts, each token goes to one of
them (top-1 routing), and the chosen expert's output is multiplied by $4p_{e^\ast}$, four times its router probability (quiz paper, page
7). It stores about three times as many parameters as dense d8 (100.7M against 34.6M, slide 40) at about the same compute per token. See
[mixture of experts](mixture-of-experts.md) for how routing and load balancing work.

### (a) Basic router packages

**The question** (8 points). At learning rate .003, rank four packages by final loss, with = for gaps below .01: **A**, random top-1, a
fresh uniform choice of expert for every token and a unit combine weight; **B**, frozen top-1, a random router matrix held fixed while the
rest trains; **C**, learned top-1 without a balancing loss; **D**, dense d8 (quiz paper, page 7; slide 21).

**Answer: B = C < D < A.** Frozen 2.8917 and learned 2.8916 tie; dense is 2.9318 and random 3.0818 (slide 22, answer key). The answer
key notes that "this is not a fixed-parameter-budget comparison".

![Slide 22 — Problem 4: MoE loss comparisons](../raw/images/14-depth-width-looped-transformers-moe-quiz/slide-22.jpg)

*Slide 22 — the four packages' losses: frozen and learned routing are indistinguishable, both beat dense, and random routing is far behind. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/capacity_answer_slides.pdf)*

**Why.** "Random routing should do poorly because the model can not specialize the experts to different inputs, so each expert gets a
fourth of the total gradient. Learned routing should do better than dense" (slide 23). With random routing "the model doesn't have any
control over where the data goes to in terms of its experts", and an expert gets a gradient only when it is chosen, a quarter of the time
(≈9:16).

The surprise is that the frozen router works at all, and as well as the learned one. Slide 23 shows the same thing in Fan et al. (2024):
in a multilingual model, layer-wise frozen routing reaches a validation perplexity of 10.601 against 10.666 for learned routing, and random
routing 11.685. Kotha relates it to hash layers (Roller et al. 2021), an older MoE method in which "each token just gets uniquely mapped
to one expert", fixed and never learned, which still helps (≈10:01; slide 24). "So maybe the router being consistent allows the model to
still specialize the experts" (≈10:01). Unlike a hash, the frozen router still depends on the data: "even though the router is frozen, the
model can still adapt its embeddings because the frozen router still has embeddings as input" (≈10:47), or, as slide 24 puts it, "Even if
router is frozen, model can adapt embeddings to match router".

![Slide 24 — Problem 4: MoE loss comparisons](../raw/images/14-depth-width-looped-transformers-moe-quiz/slide-24.jpg)

*Slide 24 — the hash layer of Roller et al. (2021): a token's hash, not a learned score, picks its expert ("taco" goes to FFN 3). [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/capacity_answer_slides.pdf)*

### (b) Improving the router

**The question** (10 points). Starting from the learned top-1 router, which single change gives the lowest loss after each is tuned over
seven learning rates from .001 to .0135? **A**, cloned expert initialization (all four experts start from the same weights, then train
independently); **B**, an auxiliary load-balancing loss with $\lambda = .01$; **C**, quantile load balancing (after each step, per-expert
biases chosen from quantiles of the router scores steer an equal share of tokens to each expert, for dispatch only); **D**, dropping the
router probability from the combine weight, which becomes 1 (quiz paper, pages 7 and 12; slide 25).

**Answer: B, auxiliary balancing.** The selected losses are A 2.9140, B 2.8690, C 2.8940 and D 2.9456 (slide 26, answer key), so the
scoring of 10/3/3/0 gives 3 points each for A and C and none for D.

![Slide 26 — Problem 4: MoE loss comparisons](../raw/images/14-depth-width-looped-transformers-moe-quiz/slide-26.jpg)

*Slide 26 — the four interventions at their best learning rates: auxiliary balancing (green) is lowest, the unit combine weight (red) highest. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/capacity_answer_slides.pdf)*

The sweep matters to this answer: each package has its best learning rate somewhere else, .003 for cloned experts, .009 for auxiliary
balancing, .006 for quantile balancing and .0045 for the unit weight (slide 27). Auxiliary balancing is still improving at rates where the
others have turned up. Dropping the combine weight is, in Kotha's words, "actually a worse idea than doing nothing" (≈11:32): even the
learned router without any change reached 2.8916 at .003 in part (a).

![Slide 27 — Problem 4: MoE loss comparisons](../raw/images/14-depth-width-looped-transformers-moe-quiz/slide-27.jpg)

*Slide 27 — all 28 runs of the sweep, with each package's best run ringed; auxiliary balancing (green) keeps improving up to .009. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/capacity_answer_slides.pdf)*

**Why.** "Quantile balancing more aggressively enforces load balancing relative to aux loss with the benefit of being more stable" (slide
28). It forces the routers to be balanced, while "the auxiliary load balancing loss is kind of like a softer penalty", added to the main
loss, which lets the model work out how to reallocate tokens instead of having it enforced at every update (≈11:32–12:18). So "quantile
balancing would be nicer if your router was more unstable"; if the auxiliary loss already keeps training stable, the simple method works
fine (≈12:18). "Since aux loss is sufficiently stable at our scale for balancing, we prefer it over quantile balancing. On the other hand,
larger scales may opt for the safer choice a the loss detriment (for example, Marin uses QB)" (slide 28; "a the" is printed for "at the").

## Q5: Router balance and confidence across layers

Both parts use one checkpoint: the plain learned top-1 router, with no balancing, trained at learning rate .006, measured on eight
validation sequences of 128 positions (quiz paper, page 8).

### (a) Expert load across layers

**The question** (8 points). With $n_{\ell,e}$ the number of tokens that layer $\ell$ sends to expert $e$, the coefficient of variation
of the load is

$$\mathrm{CV}_ \ell = \frac{\operatorname{std}_ e(n_{\ell,e})}{\operatorname{mean}_ e(n_{\ell,e})},$$

0 for a perfectly even load and about 1.73 when every token goes to one of the four experts. Which of four plots shows it across the eight
layers? A falls steadily, B rises steadily, C is jagged and high, D is flat near 0.6 (quiz paper, page 8; slide 29).

![Slide 29 — Problem 5: MoE router balance](../raw/images/14-depth-width-looped-transformers-moe-quiz/slide-29.jpg)

*Slide 29 — the four candidate patterns of load imbalance across layers: falling, rising, jagged and flat. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/capacity_answer_slides.pdf)*

**Answer: C.** The measured CV by layer is 1.730, 0.152, 0.706, 1.604, 1.284, 1.640, 0.824 and 1.732 (slide 30, answer key): "Layers 1 and
8 nearly collapse to one expert, while layer 2 is much better balanced. The pattern is not monotonic" (answer key).

![Slide 30 — Problem 5: MoE router balance](../raw/images/14-depth-width-looped-transformers-moe-quiz/slide-30.jpg)

*Slide 30 — the measured load imbalance: high and erratic, with the first and last layers at the maximum of about 1.73. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/capacity_answer_slides.pdf)*

**Why.** "Basically, the plain learned router does a really bad job of balancing everything" (≈13:04). The assignment's metrics show it
with a mean CV of 1.209 and a maximum of 1.732, against about 0.1 and 0.16 for the auxiliary and quantile balancing of Q4(b), which "rules
out Option D" (slide 31). Which layers are worst has no pattern: "it's mostly a failure of not optimizing for router loss appropriately"
(slide 32), and "plain learned is just bad and it doesn't have any preference for earlier layers or worse layers" (≈13:51).

| Recipe | Learning rate | Validation loss | Mean CV | Max CV | Entropy $H/\log 4$ | Mean top probability |
| --- | --- | --- | --- | --- | --- | --- |
| Plain learned | .006 | 2.9235 | 1.209 | 1.732 | 0.534 | 0.717 |
| A: Cloned experts | .003 | 2.9140 | 1.007 | 1.732 | 0.645 | 0.631 |
| B: Auxiliary balance | .009 | 2.8690 | 0.119 | 0.159 | 0.602 | 0.656 |
| C: Quantile balance | .006 | 2.8940 | 0.103 | 0.161 | 0.668 | 0.623 |
| D: Unit combine | .0045 | 2.9456 | 0.545 | 0.986 | 0.999 | 0.265 |

The table is slide 31's; the routing metrics come from eight sequences of 128 positions, the losses from the full 1,000-sequence
validation set.

![Slide 32 — Problem 5: MoE router balance](../raw/images/14-depth-width-looped-transformers-moe-quiz/slide-32.jpg)

*Slide 32 — load imbalance by layer for the plain router and the four Q4(b) packages: the two balancing methods sit near zero, the plain router (thick red) and cloned experts (purple) swing between layers. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/capacity_answer_slides.pdf)*

A student asked whether the frozen router balances any better. "It's possible that frozen might be more flat on this plot", Kotha said,
and on the loss, "you both want the balancing, but you also want the model flexibility, having more flexible routers allows a model to
express more complicated functions" (≈14:42). Asked why some layers are worse, he had no good explanation, but noted that a bad first
layer is "a thing that people talk about in MoE land. Some MoE models actually do dense MLP for the very first layer to stabilize the
dynamics and make it train more nicely" (≈14:42–15:29). For the last layer he offered no explanation; the captions are unclear at that
point (≈15:29).

### (b) Router entropy across layers

**The question** (8 points). On the same checkpoint and inputs, average each token's router entropy over the four experts and normalize it,

$$H_\ell = -\frac{1}{T \log 4} \sum_{t=1}^{T} \sum_{e=1}^{4} p_{\ell,t,e} \log p_{\ell,t,e},$$

where $T$ is the number of tokens and $p_{\ell,t,e}$ the router probability of expert $e$ for token $t$ at layer $\ell$. This is 1 for a
uniform router and 0 for a certain one. Which plot matches, judging "the broad depth pattern, rather than individual wiggles"? A rises,
B is flat near 0.7, C is V-shaped, D stays high for four layers and then falls (quiz paper, page 9; slide 33).

![Slide 33 — Problem 5: MoE router balance](../raw/images/14-depth-width-looped-transformers-moe-quiz/slide-33.jpg)

*Slide 33 — the four candidate entropy patterns: rising, flat, V-shaped, and high then falling. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/capacity_answer_slides.pdf)*

**Answer: D.** The measured entropy by layer is 0.620, 0.760, 0.655, 0.808, 0.559, 0.345, 0.396 and 0.130 (slide 34, answer key): "relatively
high in early/middle layers, then falls in later layers, without strict monotonicity" (answer key).

![Slide 34 — Problem 5: MoE router balance](../raw/images/14-depth-width-looped-transformers-moe-quiz/slide-34.jpg)

*Slide 34 — the measured entropy: around 0.6 to 0.8 for the first four layers, then down to 0.13 at layer 8. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/capacity_answer_slides.pdf)*

**Why.** "Later layers have more available information from better embeddings, so they can make more confident predictions about routing.
In general, earlier layers have a harder time specializing the experts for this reason" (slide 35, ≈15:29–16:17). And it is not specific to
this router: "The later layers having lower entropy is relatively robust across a couple of different architectures" (slide 36), "a
pretty generally robust phenomenon that routers are going to be more confident for later layers" (≈17:02). The packages of Q4(b) show it
too, except the unit combine weight, whose entropy is 1 at every layer.

![Slide 36 — Problem 5: MoE router balance](../raw/images/14-depth-width-looped-transformers-moe-quiz/slide-36.jpg)

*Slide 36 — router entropy by layer for the plain router and the four Q4(b) packages: every trained router grows more confident towards layer 8, while the unit combine weight (gold) stays uniform. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/capacity_answer_slides.pdf)*

The answer key draws the distinction between the two parts: "Aggregate expert utilization and per-token confidence measure different
things. Lower entropy indicates sharper probabilities, not necessarily better routing or useful specialization."

## Q6: Loops against experts

**The question** (8 points, "Hard"). Suppose a model must fit in dense d8's memory and run with its compute, for example on a device with
little memory that must still answer quickly (≈17:02). Looping saves stored parameters, which can then be spent on experts. Four packages
of width 512, each with a dense prelude and coda and eight block applications, repeat a shared core with as many experts as passes: **A**,
6 passes of 1 core block with 6 experts (29.37M unique parameters); **B**, 3 passes of 2 blocks with 3 experts (30.42M); **C**, 2 passes
of 3 blocks with 2 experts (31.47M); **D**, 1 pass of 6 blocks with 1 expert, which is dense d8 (34.61M). After a sweep over six learning
rates, which has the lowest loss (quiz paper, page 10; slide 37)?

**Answer: D, the dense model.** The selected losses are A 2.983593, B 2.975187, C 2.955496 and D 2.932391, all at learning rate .003, so
the dense model leads the runner-up by 0.023 (answer key). It is lowest at every learning rate of the sweep (slide 38).

![Slide 38 — Problem 6: MoE + Looping](../raw/images/14-depth-width-looped-transformers-moe-quiz/slide-38.jpg)

*Slide 38 — the four packages' learning-rate sweeps: the more passes and experts, the higher the curve, and the dense model (red) is lowest everywhere. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/capacity_answer_slides.pdf)*

**Why.** Reason about the two effects separately and then add them (slide 39). Looping costs "roughly 0.02 regret per loop" (slide 39):
in the assignment, sharing a core over two, three and six passes raised the loss by about 0.04, 0.07 and 0.13 over unique d8 (slide 39;
spoken as "0.04, three loops at 0.06, six at 0.12", ≈17:48). "Every time you loop, you're going to be losing like 0.02 loss that you're
leaving on the table" (≈18:34).

![Slide 39 — Problem 6: MoE + Looping](../raw/images/14-depth-width-looped-transformers-moe-quiz/slide-39.jpg)

*Slide 39 — left, loss against distinct parameters for unique d8 and three looped models; right, each looped model's penalty, growing with the number of passes. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/capacity_answer_slides.pdf)*

Experts help less. "From MoE's, we know that plain learned with 4 experts offers a 0.04 benefit on top of dense model. We can roughly
estimate every factor of 2 experts helps loss by 0.02" (slide 40): the 4-expert model reached 2.8916 against dense d8's 2.9318, a gain of
0.0401. The assignment did not vary the number of experts, so the 0.02 per doubling is a rule of thumb (≈18:34).

![Slide 40 — Problem 6: MoE + Looping](../raw/images/14-depth-width-looped-transformers-moe-quiz/slide-40.jpg)

*Slide 40 — the 4-expert model stores three times the parameters of dense d8 and buys 0.040 of loss with them. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/capacity_answer_slides.pdf)*

The trade-off is "more rigorously established" in Tian et al. (2025) (slide 41), which Kotha called *Towards Greater Leverage* (≈19:21). It
measures efficiency leverage: how much more compute a dense model needs to match an MoE. In its charts, leverage grows as fewer experts
are active per token (panel a, up to about 7.5 at an activation ratio of 0.8%), rises then levels off with finer experts (panel b), and,
in the paper's measure, grows with the compute budget (panel c), which Kotha called "a surprising phenomenon" (≈20:06). For this question
only the first matters: "as you increase your number of experts, you're going to continue to get better and better loss" (≈20:06).

![Slide 41 — Problem 6: MoE + Looping](../raw/images/14-depth-width-looped-transformers-moe-quiz/slide-41.jpg)

*Slide 41 — efficiency leverage in Tian et al. (2025), against the share of active experts (a), expert granularity (b) and compute (c). [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/capacity_answer_slides.pdf)*

Adding the two "gives you the fact that the MoEs are going to help you less than the looping is going to hurt you" (≈20:52). With six
passes and six experts, for example, the loop costs 0.13 on slide 39, while four experts gained 0.04 on slide 40, and by that slide's rule of
thumb six would gain only about 0.01 more (our arithmetic from the two slides).

**A caveat about recipes.** "Composing these facts gives that loops hurt more than MoE's help. Part of this is a consequence of our
recipes, if we use better looping and better MoE recipes, the gap exists but is smaller. Better recipes may flip the trend" (slide 42).
Rerun with the looped models' renormalization and re-injection ("RMS/recall") and quantile balancing, the four packages come within 0.03
of each other, A 2.9593, B 2.9386, C 2.9369 and D 2.9324, but "the dense model is still eking out by a little bit" (slide 42, ≈20:52). With
better looping and MoE recipes, it might then make sense to loop with experts in this fixed-memory, fixed-compute setting (≈20:52); with
the course's recipes, "it's a very specific consequence of the recipes that we were using in this class" that it does not (≈17:48). The
answer key: "This is a single-seed recipe ranking, not a universal optimum."

![Slide 42 — Problem 6: MoE + Looping](../raw/images/14-depth-width-looped-transformers-moe-quiz/slide-42.jpg)

*Slide 42 — with improved looping and quantile balancing (right, solid purple) the packages' losses close up towards the dense model's, but the dense model is still lowest. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/capacity_answer_slides.pdf)*

## What comes next

The Generalization assignment was to be released that night, due at the next quiz on Thursday, November 19, and after it "our (final)
Exotic assignment, which is currently planned to be RL" (slide 43).

## All answers at a glance

| Question | Answer | Measured value (seed 42) | Slide |
| --- | --- | --- | --- |
| Q1 (a) super narrow vs super wide, (b) $\tfrac{1}{2}\times$ vs $2\times$, (c) $\tfrac{1}{8}\times$ vs $8\times$, (d) super narrow vs normal | <, =, <, > | 3.0173 vs 3.4325; 2.9473 vs 2.9526; 2.9587 vs 3.0771; 3.0173 vs 2.9318 | 3 |
| Q2(a) more passes at inference | A | loss rises slightly past the trained count | 6 |
| Q2(b) grow a six-pass loop halfway | C, closer to dense | dense 2.9333, grow 2.9805, loop 3.0538 | 9 |
| Q3(a) Sigsoftmax, MoS-4, CPLM against Softmax, at rank 64 and 1280 | =, <, < and =, =, < | CPLM 3.3988 and 3.2415 against 3.6619 and 3.4325 | 12 |
| Q3(b) rank closest to MoS-4 at rank 64 | B, rank 128 | 3.5514 against 3.5658 | 19 |
| Q4(a) random, frozen, learned, dense | B = C < D < A | 3.0818, 2.8917, 2.8916, 2.9318 | 22 |
| Q4(b) best router change | B, auxiliary balancing | 2.8690 | 26 |
| Q5(a) load CV across layers | C, jagged | mean 1.209, max 1.732 | 30 |
| Q5(b) router entropy across layers | D, falls after layer 4 | 0.808 at layer 4, 0.130 at layer 8 | 34 |
| Q6 loops and experts at fixed memory and compute | D, dense | 2.932391, 0.023 ahead | 38 |

## Related pages

[Lecture 9](13-depth-vs-width-transformer-bottlenecks.md), the lecture this quiz follows · [Lecture 10](15-regularization-fine-tuning-limited-data.md), the next lecture · [Quiz 6 review](17-dropout-learning-rate-schedules-ema-quiz.md), the next quiz · [Quiz 4 review](12-architecture-stability-depth-time-quiz.md) ·
[Depth versus width](depth-versus-width.md) · [Mixture of experts](mixture-of-experts.md) · [Rank bottlenecks](rank-bottlenecks.md) ·
[Scaling laws](scaling-laws.md) · [Learning-rate sweeps](learning-rate-sweeps.md) · [Training stochasticity](training-stochasticity.md) ·
[The d8 model organism](d8-model-organism.md) · [Course logistics](course-logistics.md)
