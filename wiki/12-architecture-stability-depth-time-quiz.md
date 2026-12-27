# Quiz 4 review — Architecture Stability Across Depth/Time Predictions

Suhas Kotha (named in the video's title), Stanford CS312, Fall 2026 (Thursday, October 29) ·
[video](https://www.youtube.com/watch?v=k5J1pvMsSdQ) (30 min) ·
[answer slides (PDF)](https://deep-learning-alchemy.github.io/assets/quizzes/stability_answer_slides.pdf) ·
[quiz paper (PDF)](https://deep-learning-alchemy.github.io/assets/quizzes/stability_prediction_quiz.pdf) ·
[interactive quiz with answer key](https://deep-learning-alchemy.github.io/quiz-stability.html) ·
[slide-by-slide text](../raw/slides/12-architecture-stability-depth-time-quiz.md) ·
[quiz paper and answer key as text](../raw/quizzes/12-stability-quiz.md) ·
[transcript](../raw/transcripts/12-architecture-stability-depth-time-quiz.md)

**What this session establishes.** The fourth outcome-prediction quiz, on the first architecture unit (stability across depth and time),
asked six questions built on Assignment 4, and this review gives the measured answer to each with the reasoning that would have found it.
Three ideas carry most of the answers. Across depth, the size of the residual stream is set by the residual connections and the
normalizations, not by what kind of layer sits in each block: a tanh RNN's stream grows about as fast as a transformer's, post-norm pins
it at 1 and shrinks the gradient of every earlier layer, and once training has settled the stream's size can even be frozen at little
cost. Across time, a plain RNN's gradient decays exponentially with distance, so it barely uses its context, while a transformer is hurt
most when context is removed. And the tricks of one axis do not carry over blindly to the other: a residual connection in time makes the
state grow with every step and wrecks training, a norm repairs the stability but not the loss, and what actually works is a gate that
depends on the input, which a well-tuned constant cannot replace.

This is the twelfth recording in the catalog. It comes after the course's [Lecture 8](11-time-mixing-lstms-attention-ssms.md) and before
Lecture 9, and it is not a lecture: its slides are the quiz's answer slides. **Naming:** the course site's schedule calls this session
"Quiz: Architecture 1", the paper and the quiz page "Outcome Prediction Quiz: Stability", the slides "Quiz 4 - Stability" and the video's
title "Quiz 4 Review"; all agree that it is the fourth quiz, after [Quiz 1](03-basic-hyperparameter-tuning-scaling-quiz.md),
[Quiz 2](06-optimization-hyperparameter-invariants-quiz.md) and [Quiz 3](09-optimization-loss-landscapes-quiz.md). The slides call the
questions "Problem 1" to "Problem 6". The deck prints no slide numbers, so "slide N" means PDF page N. Timestamps (≈M:SS) point into the
video and the [transcript](../raw/transcripts/12-architecture-stability-depth-time-quiz.md). The course site also has an **interactive
version** of the quiz, which reveals an answer key with a short explanation for each question; it is cited as "answer key", and
transcribed with the questions in [the quiz file](../raw/quizzes/12-stability-quiz.md).

> **Provenance flag.** Claude Opus 5.6 began this build: it downloaded the paper and the answer slides, fetched the captions and viewed the
> pages. A safety classifier stopped it as it began writing, without giving a category, and the user asked for the run to be redone with
> Claude Opus 5.5. Claude Opus 5.5 wrote this page, the quiz file and the edited transcript. Claude Sonnet 5.6 transcribed the answer
> slides and Claude Opus 5.5 checked that transcription against the page renders. The full record is in [BUILD_LOG.md](../BUILD_LOG.md).

## Contents

1. [How the quiz worked](#how-the-quiz-worked)
2. [Q1: Norms across depth](#q1-norms-across-depth)
3. [Q2: RNNs and transformers across depth](#q2-rnns-and-transformers-across-depth)
4. [Q3: RNNs and transformers across time](#q3-rnns-and-transformers-across-time)
5. [Q4: Pinning residual-stream norms](#q4-pinning-residual-stream-norms)
6. [Q5: Residual designs across depth](#q5-residual-designs-across-depth)
7. [Q6: Changing the recurrent update](#q6-changing-the-recurrent-update)
8. [What comes next](#what-comes-next)
9. [All answers at a glance](#all-answers-at-a-glance)

## How the quiz worked

There are six questions, 100 points in all, in 40 minutes: Q1 (Easy, 12 points), Q2 (Medium, 16), Q3 (Easy, 20), Q4 (Hard, 10), Q5
(Medium, 22) and Q6 (Hard, 20) (quiz paper, pages 1–7). As in [Quiz 3](09-optimization-loss-landscapes-quiz.md), each question points to
a code diff in the paper's appendix, the exact patch to the released Assignment 4 starter that produced the answer key; here Questions 1–3
change only the measurements and Questions 4–6 add model variants. "Detailed experimental evidence and sound reasoning can recover up to
75% of missed points", and "adjacent loss-regret intervals earn half credit" (quiz paper, page 1; see
[course logistics](course-logistics.md#quizzes)).

Three models appear (quiz paper, page 1). The **transformer** is the course's default 8-block model, the
[d8 model](d8-model-organism.md), with RMSNorm, QK normalization, RoPE and SwiGLU MLPs. The **Modern tanh baseline** is the assignment's
four-block ModernRNN: "each block contains a tanh recurrence and a SwiGLU MLP, both with depth residuals and pre-LayerNorm". The **GRU**
keeps that depth stack and changes only the recurrent update (see [recurrent networks](recurrent-networks.md)). The recipe is width 512,
vocabulary 4096, context 1024, batch 64, 9,375 updates of fresh data, AdamW with linear decay after a 1% warmup, masked weight decay .1,
clipping at 1, and seed 42. Unless a question says otherwise, each variant is trained from scratch and the run with the lowest final
validation loss on its learning-rate grid is taken. Activations "across depth" are the outputs of complete blocks, before the readout
norm, with the embeddings left out.

Two kinds of answer recur. Q4 and Q5(a) ask for a **loss regret** $\Delta = L_{\text{changed}} - L_{\text{control}}$, the final
validation loss of the changed model minus that of the control, in one of five intervals: A, $\Delta \lt -.02$ (improves); B,
$-.02 \le \Delta \lt .02$ (little change); C, $.02 \le \Delta \lt .05$; D, $.05 \le \Delta \le .15$; and E, $\Delta \gt .15$ or every run
diverges (quiz paper, page 5). The others ask to match curves to models or to rank designs.

The review presents the questions in order. Suhas Kotha warns after Q3 that the rest "are going to get a little trickier and a little bit
harder than the first three questions" (≈14:46).

## Q1: Norms across depth

**The question** (12 points, "Easy"). Three trained transformer variants change both the attention and the MLP sublayers. With $x$ the
incoming stream, $F$ the sublayer and $N$ its RMSNorm, they are **no pre-norm**, $x' = x + F(x)$; **post-norm**, $x' = N(x + F(x))$; and
**no residual**, $x' = F(N(x))$. At each block output $x_\ell$, match the variants to three plots of the activation size
$\mathrm{RMS}(x_\ell)$ in part (a), and to three plots of the gradient size $\mathrm{RMS}(\partial L/\partial x_\ell)$ in part (b), with
$L$ the mean loss over all next-token targets (quiz paper, page 2; slide 2). In (a), A rises slowly from about 0.055 to 0.39 over the eight
blocks, B stays at 1, and C climbs from about 0.23 to about 440. In (b), on a broken logarithmic axis, A rises from about
$3 \times 10^{-6}$ to $1.5 \times 10^{-5}$, B rises from about $2 \times 10^{-20}$ to $6 \times 10^{-9}$, and C falls from about
$4 \times 10^{-4}$ in the first blocks to $4 \times 10^{-5}$ at the last.

**Answer (a): no pre-norm A, post-norm B, no residual C.** "No pre-norm has norm growing over the layers, post-norm keeps the norms flat,
no residual has much faster growth" (slide 3).

![Slide 3 — Problem 1: Norms](../raw/images/12-architecture-stability-depth-time-quiz/slide-3.jpg)

*Slide 3 — the activation sizes, block by block on a log axis, labelled with the answer: no pre-norm (A) creeps up, post-norm (B) is pinned at 1, no residual (C) climbs to the hundreds. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/stability_answer_slides.pdf)*

**Why (a).** Post-norm is the easy one: "post-norm, by definition, is going to keep the activation norm flat" (≈0:05), since it rescales
the stream to RMS 1 after every addition (slide 4). Without residuals "the norm growth is a lot more uncontrolled" (slide 4); in the
assignment, "for residuals, the norms are just completely out of whack" (≈1:37). For the stream's growth without pre-norm, Kotha uses the
unraveled view from [Lecture 7](10-signal-propagation-residual-connections.md#deep-on-paper-shallow-in-effect): written out as a sum of
paths, the network lets "whatever the first layer does to the residual stream" reach all the future layers, so the first layers have more
influence on the output than the later ones (≈0:52). The slide's intuition is that "later layers naturally have exponentially less
contribution. Therefore, later layers need larger magnitude to compensate and contribute" (slide 4): "the later layers are going to want
to have more influence over the stream, and the way they do this is by competing for more contribution to the residual stream" (≈1:37).

![Slide 4 — Problem 1: Norms](../raw/images/12-architecture-stability-depth-time-quiz/slide-4.jpg)

*Slide 4 — a three-block residual network (left) equals the same network unraveled into parallel paths (right); the first block, f1, lies on the most paths. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/stability_answer_slides.pdf)*

**Answer (b): no pre-norm C, post-norm A, no residual B.** "Post-norm has smaller gradients for earlier layers, no residuals has extra
small gradients, and no pre-norm has larger gradients for earlier layers" (slide 5). Without residuals the gradient at block 1 is about
$2 \times 10^{-20}$, "crazy small gradients throughout all of the depth" (≈2:24).

![Slide 5 — Problem 1: Norms](../raw/images/12-architecture-stability-depth-time-quiz/slide-5.jpg)

*Slide 5 — the gradient sizes, labelled with the answer: post-norm (A) is smallest at the first blocks, no residual (B) sits around 1e-20 below the axis break, no pre-norm (C) is largest at the first blocks. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/stability_answer_slides.pdf)*

**Why (b).** In the unraveled view the earlier layers contribute to the output through many more paths, so it is natural that they get
larger gradients, which explains no pre-norm (slide 6, ≈2:24). Post-norm reverses this. Each block lets the stream grow a little and then
shrinks it back with the norm, and in the backward pass "these shrink factors are going to accumulate over the course of the gradient":
the earliest layers have the factor applied many times over, once for every norm between them and the output (≈3:11). The slide puts
it as "every time we apply the norm, we rescale all gradients for earlier layers. This is unlike pre-norm, where there exist pathways to
the earlier gradient that are unscaled" (slide 6). It matches what Lecture 7 showed at initialization: a
post-norm transformer's gradient is concentrated in the last layers, a pre-norm one's is much more even (see
[norm placement](normalization-placement.md) and [signal propagation](signal-propagation.md)).

## Q2: RNNs and transformers across depth

**The question, part (a)** (4 points, "Medium" for the whole question). Train the four-block Modern tanh baseline and the eight-block
transformer at their default learning rates, .001 and .003. With $x_\ell$ the stream after complete block $\ell$, measure

$$R = \frac{\mathrm{RMS}(x_4)}{\mathrm{RMS}(x_1)}$$

for both on the same four held-out sequences. Which has the larger $R$? Choose "Within 50%" if
$\max(R_T, R_R)/\min(R_T, R_R) \le 1.50$, with $R_T$ the transformer's ratio and $R_R$ the RNN's (quiz paper, page 3; slide 7).

**Answer (a): within 50%.** The transformer's stream grows 1.95 times from block 1 to block 4 and the RNN's 2.29 times (slide 8), a ratio of about
1.17. "The stream norm growth is comparable for both" (slide 8).

![Slide 8 — Problem 2: RNNs vs Transformers, depth](../raw/images/12-architecture-stability-depth-time-quiz/slide-8.jpg)

*Slide 8 — the stream's size relative to block 1: the transformer (blue) reaches 1.95 times at block 4 and the Modern tanh RNN (orange) 2.29 times, close enough to count as the same. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/stability_answer_slides.pdf)*

**Why (a).** "The phenomena of activations growing over depth is not specific to attention, maybe later layers simply want to contribute
more" (slide 8, as printed). The growth "may be more related to this residual view of the unraveling of the network and less dependent on
the actual layer type that you're using at each layer" (≈3:56). The slides add an ablation: a plain four-layer tanh RNN, with no MLPs,
residuals or pre-norm, has activation sizes 0.443, 0.845, 0.875 and 0.869 by layer, so after layer 2 "there is no norm growth", which "may
impact why our plain 4 layer RNN's were not training well" (slide 9). So the growth is "tied to the standard training tricks that we've
been using, like the residual and MLPs and such" (≈4:43).

![Slide 9 — Problem 2: RNNs vs Transformers, depth](../raw/images/12-architecture-stability-depth-time-quiz/slide-9.jpg)

*Slide 9 — a plain tanh RNN without residuals or MLPs: its activation size jumps from 0.44 to 0.85 at layer 2 and then stays flat. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/stability_answer_slides.pdf)*

**The question, part (b)** (12 points, 4 per row). Apply each change to both families, tune every before and after model separately (the
transformer over $\lbrace .00075, .0015, .003, .006, .012 \rbrace$, the RNN over $\lbrace .00025, .0005, .001, .002, .004 \rbrace$), and
compute the gain $I = L^\star_{\text{before}} - L^\star_{\text{after}}$, where $L^\star$ is the tuned final validation loss and $N$ is
RMSNorm in the transformer, LayerNorm in the RNN. The rows are (i) no pre-norm, $x + F(x)$, to pre-norm, $x + F(N(x))$; (ii) pre-norm to
post-norm, $N(x + F(x))$; and (iii) no RoPE to RoPE. Answer "Transformer" if $I_T - I_R \ge .02$, "RNN" if $I_R - I_T \ge .02$, and
"Similar" otherwise (quiz paper, page 3; slide 10).

**Answer (b): (i) transformer, (ii) RNN, (iii) transformer.** "Pre-norm helps transformer more, post-norm hurts transformer more (so RNN is
better), RoPE helps transformer more" (slide 11). The measured gains:

| Change | Transformer | Modern tanh RNN | $I_T - I_R$ |
| --- | --- | --- | --- |
| (i) add pre-norm | +0.105 | −0.034 | +0.139 |
| (ii) add post-norm | −0.216 | +0.004 | −0.220 |
| (iii) add RoPE | +0.139 | −0.050 | +0.189 |

The first two columns are slide 11's; the differences are ours. Kotha rounds them in the talk: pre-norm's improvement "is 0.1 versus the
RNN is like 0.03 damage", post-norm "hurts the transformer quite a bit, but it basically just doesn't impact the RNN at all", and RoPE
"doesn't really help the RNN, in fact, slightly hurts it" (≈5:31–6:17).

![Slide 11 — Problem 2: RNNs vs Transformers, depth](../raw/images/12-architecture-stability-depth-time-quiz/slide-11.jpg)

*Slide 11 — each change's gain in loss for the transformer (blue) and the RNN (orange): the transformer's bars are large in both directions, the RNN's are all near zero. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/stability_answer_slides.pdf)*

**Why (i) and (ii).** "The RNN actually has some natural norm control built into the model because of the fact that the RNN has a tanh
output", which keeps every output between −1 and 1 (≈6:17). "Therefore, norms have little effect on training stability or loss.
Nonetheless, either norm reduces tanh saturation" (slide 12). The slide shows it as the cumulative distribution of the raw tanh outputs in
each layer. With neither norm, layers 3 and 4 are almost entirely saturated: about 46% and 51% of their outputs sit at −1 and nearly all
the rest at +1. With pre-norm or post-norm the curves rise gradually across the range, and only part of the mass sits at the ends. The
transformer, by contrast, is "naturally pretty unbounded", so "the transformer needs the norms a lot more than the RNN does" (≈7:03). The
transformer half of the answer comes from the assignment: "pre-norm helps transformers and post-norm hurts transformers" (slide 13,
≈7:50).

![Slide 12 — Problem 2: RNNs vs Transformers, depth](../raw/images/12-architecture-stability-depth-time-quiz/slide-12.jpg)

*Slide 12 — the cumulative distribution of each RNN layer's tanh outputs: with neither norm (right), layers 3 and 4 are flat steps, so their outputs sit almost entirely at −1 or +1; either norm spreads them out. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/stability_answer_slides.pdf)*

**Why (iii).** "RNN's already have temporal structure so they do not need positional encodings" (slide 14): the RNN "is just, by
definition, sequentially designed", while "the positional embeddings matter a lot for the transformer" (≈7:50). A student recalls that
Lecture 1 found RoPE mattering little for transformers; Kotha answers that the lecture compared it with the residual connections, attention
and the MLP, and that it "still helps like over nothing" (≈8:37; see [component ablations](component-ablations.md)).

![Slide 14 — Problem 2: RNNs vs Transformers, depth](../raw/images/12-architecture-stability-depth-time-quiz/slide-14.jpg)

*Slide 14 — an RNN folded (left) and unfolded in time (right): the order of the inputs is built into the chain of states, so it needs no positional encoding. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/stability_answer_slides.pdf)*

## Q3: RNNs and transformers across time

**The question, part (a)** (12 points, "Easy" for the whole question). For each of 128 targets, keep only the most recent $K$ inputs and
the initial BOS token, restart the recurrent states, keep the transformer's positions, and measure how much the loss on the final target
rises compared with keeping all 1,023 inputs. Match the three averaged curves A, B and C to the GRU, the Modern tanh baseline and the
transformer (quiz paper, page 4; slide 15). With one input kept, A's loss rises by about 2.2, B's by about 6.2 and C's by about 1.9; all
three are close to zero by $K$ = 256.

![Slide 15 — Problem 3: RNNs vs Transformers, time](../raw/images/12-architecture-stability-depth-time-quiz/slide-15.jpg)

*Slide 15 — the loss increase when only the last K inputs are kept (log axis): curve B rises far above A and C as context is removed. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/stability_answer_slides.pdf)*

**Answer (a): B is the transformer, A the GRU, C the RNN** (slide 16). "Transformers actually leverage their context so they would be hurt
the most by removing tokens" (slide 16). "The transformer gets to attend to all of the previous tokens, and the RNN has a memory in which it
needs to cram all the tokens into" (≈9:24), so "because it depends a lot on the previous tokens, when you remove them, it's going to hurt the
performance a lot more than the other architectures" (≈10:10). Between the two RNNs, "the GRU is designed to better leverage the earlier
tokens", so it loses more when they are removed (≈10:10). The slide's sentence on the GRU is cut off ("RNN's are horrible at leveraging
context, GRU slightly", slide 16).

**The question, part (b)** (8 points). For the Modern tanh baseline, take the gradient with respect to the layer-1 hidden state
$h_{1,t}$ at each position $t$, either of the last target's loss alone, $g_{\text{last}}(t) = \mathrm{RMS}(\partial L_T/\partial h_{1,t})$,
or of the mean loss over the sequence, $g_{\text{full}}(t) = \mathrm{RMS}(\partial \bar L/\partial h_{1,t})$ with
$\bar L = T^{-1}\sum_{s=1}^{T} L_s$. Pick one of four normalized, smoothed sketches for each (quiz paper, page 4; slide 17): A is V-shaped,
B falls from 1 to about $10^{-17}$, C rises from about $10^{-17}$ to 1, and D is flat.

![Slide 17 — Problem 3: RNNs vs Transformers, time](../raw/images/12-architecture-stability-depth-time-quiz/slide-17.jpg)

*Slide 17 — the four candidate gradient profiles over token positions 1 to 1023, on a log axis: V-shaped (A), falling (B), rising (C) and flat (D). [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/stability_answer_slides.pdf)*

**Answer (b): last-token loss C, full loss D.** "The last token loss gradient is exponentially decreasing in distance from last token (C)
and the full sequence loss gradient is flat (D)" (slide 18). A low gradient means "the final loss does not depend on what that hidden state
was" (≈10:55). In the talk, Kotha first says the last-token loss gives the flat curve as well (≈11:42); the slide and the answer key give
the flat curve to the full loss.

![Slide 18 — Problem 3: RNNs vs Transformers, time](../raw/images/12-architecture-stability-depth-time-quiz/slide-18.jpg)

*Slide 18 — the Modern tanh RNN's measured gradients: for the last token's loss (purple) a near-straight line on the log axis from about 1e-17 at the first token to 1 at the last; for the full loss (blue), flat. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/stability_answer_slides.pdf)*

**Why, for the last token.** "RNN's have horrible dependence across time and earlier tokens have little influence on later tokens.
Therefore, the gradient is quite poor. This is much better for GRU, but it's still far less even than transformer" (slide 19): "the naive
RNN does not know how to properly manage its memory" (≈12:29). The slides show the gradient of the last target's loss with respect to each
input embedding for all three models. The RNN's starts near $10^{-18}$ at the first position and climbs steadily to about $10^{-1}$; the
transformer's stays around $10^{-4}$ and the GRU's around $10^{-5}$ to $10^{-4}$, both rising over the last few hundred positions. On a
closer view the GRU's still falls off with distance more than the transformer's (≈12:29–13:14).

The same plot shows two more things about the transformer (slide 20). It has "extra sensitivity to the most recent tokens", an uptick at
the end that "corresponds to the model, like paying extra attention to the most recent tokens" (≈13:14). And the first position gets a
gradient about ten times larger than the others, which is the [attention sink](attention-and-attention-sinks.md): "at position 1, this
gradient is like 10x bigger than all the other positions. And that's because there's an attention sink over there" (≈13:14). A student
asks about the shaded area under the curves; Kotha thinks it is "probably like error bars or something" but does not know (≈14:46).

![Slide 20 — Problem 3: RNNs vs Transformers, time](../raw/images/12-architecture-stability-depth-time-quiz/slide-20.jpg)

*Slide 20 — the last target's gradient on each input: left, the RNN (orange) starts some 14 decades below the transformer (blue) and GRU (purple); right, a zoom on those two, with red ellipses round the transformer's spike at position 1 (the attention sink) and the rise over the most recent tokens. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/stability_answer_slides.pdf)*

**Why, for the full sequence.** "Since we now get to average over all the tokens, the final gradient will depend equally on all of the
tokens. This is straightforward if the loss only depended on the previous token, though it's true more generally" (slide 21). In the
simplest picture, where each token depends only on the one before, "the full sequence loss is a mixture of all the tokens' losses", so it
depends on each hidden state about equally (≈14:00). Measured, all three models' full-loss gradients are flat across positions: about
$10^{-4}$ for the RNN, $3 \times 10^{-5}$ for the GRU and $2 \times 10^{-5}$ for the transformer (slide 21).

![Slide 21 — Problem 3: RNNs vs Transformers, time](../raw/images/12-architecture-stability-depth-time-quiz/slide-21.jpg)

*Slide 21 — the full-sequence loss's gradient on each input: noisy but flat for all three models. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/stability_answer_slides.pdf)*

More on why recurrent gradients decay, and how gates and attention address it, is on [recurrent networks](recurrent-networks.md) and in
[Lecture 8](11-time-mixing-lstms-attention-ssms.md).

## Q4: Pinning residual-stream norms

**The question** (10 points, "Hard"). Train the default transformer at learning rate .003 and, at update 4,688 (halfway), fork two
continuations. One continues unchanged. In the other, after each attention or MLP residual addition $y$, apply

$$y \leftarrow s_j \thinspace y / \mathrm{RMS}(y),$$

where $s_j$ is the mean tokenwise RMS at that point on 16 validation sequences at the fork, fixed from then on. All weights keep
learning. How much does the final loss change at update 9,375? Choose the loss-regret interval (quiz paper, page 5; slide 22).

**Answer: B, little change.** "The loss gap is 0.0043, so effectively no impact from pinning (choice B)" (slide 23). The two validation
curves almost coincide. The pinned run's regret jumps to about 0.017 just after the fork, falls back near zero within a few hundred
updates, and creeps up slowly over the last fifth of training to end at +0.0043 (slide 23). "There's a small spike at the start where the
model has to adjust to the new format" (≈15:33).

![Slide 23 — Problem 4: Pinning residual stream norms](../raw/images/12-architecture-stability-depth-time-quiz/slide-23.jpg)

*Slide 23 — top, the control (blue) and the run with frozen stream sizes (purple) are almost on top of each other; bottom, their difference stays inside the ±0.02 "little change" band and ends at +0.0043. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/stability_answer_slides.pdf)*

**Why.** "After a certain amount into training, the norms are still changing, but the shape is somewhat stable. Perhaps it's fine to pin
the norms because the model retains the same expressivity?" (slide 24). Measured block by block on the same run, the stream is small at
update 0 (about 0.6 to 2.4), larger at update 100, largest at update 4,688 (about 8 at block 1 to 40 at block 8), and smaller again at the
end (about 4.5 to 24): "it grows higher, and then it shrinks a bit lower over the course of training" (≈17:09), staying roughly "in the same
neighborhood" (≈17:54). A student asks why pinning hardly matters; Kotha separates "the scale of the activations" from "the operation that
the weights are doing": "even if the scale is pretty pinned, you can still do interesting operations" (≈17:09).

![Slide 24 — Problem 4: Pinning residual stream norms](../raw/images/12-architecture-stability-depth-time-quiz/slide-24.jpg)

*Slide 24 — the residual stream's size by block at updates 0, 100, 4,688 and 9,375: the profile keeps its rising shape while its scale goes up and then down. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/stability_answer_slides.pdf)*

**When matters.** Pinning to the sizes at *initialization* instead "would get horrible performance. It just basically does not train"
(≈17:54): from scratch, the init-pinned run stays near 6.9 and ends at 6.8746, against 2.9264 for the default, "the same loss as no
residuals" (slide 25). "This question only works because after some amount of training, you get to reasonable activation norms" (≈17:54).
Asked why a change mid-run causes a spike at all, Kotha calls it an intuition: "whenever you change the architecture or change the dataset
or something, there's going to be like a small spike when something changes" (≈16:20).

![Slide 25 — Problem 4: Pinning residual stream norms](../raw/images/12-architecture-stability-depth-time-quiz/slide-25.jpg)

*Slide 25 — trained from scratch with the stream frozen at its initial sizes (purple), the loss never leaves about 6.9, while the default (blue) falls to 2.93. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/stability_answer_slides.pdf)*

## Q5: Residual designs across depth

**The question, part (a)** (10 points, "Medium" for the whole question). The default block has an attention skip and an MLP skip,
$u = x + A(N_1(x))$ and $y = u + M(N_2(u))$, with $A$ attention, $M$ the MLP and $N_1$, $N_2$ RMSNorms. Replace it by one skip around the
whole block,

$$y = x + M(N_2(A(N_1(x)))),$$

train from scratch over $\lbrace .001, .003, .009 \rbrace$, and compare with the separately tuned default. Choose the loss-regret interval
(quiz paper, page 6; slide 26).

**Answer (a): D, a regret of about 0.1.** The whole-block skip's best run, about 3.026 at .001, is 0.0995 worse than the default's best,
2.926 at .003 (slide 27).

![Slide 27 — Problem 5: Residual design](../raw/images/12-architecture-stability-depth-time-quiz/slide-27.jpg)

*Slide 27 — final loss against learning rate: the whole-block skip (purple, best ringed at .001) sits about 0.1 above the default (blue, best ringed at .003). [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/stability_answer_slides.pdf)*

**Why (a).** "It is interesting this trains at all. The blocks are only two layers, so maybe it is not catastrophic to train each two layer
subnetwork without residuals" (slide 27). Removing every residual stops the model training, as the first lecture showed, "but somehow,
just having one residual is actually enough to get you like most of the benefits of the residuals", and the rest costs about 0.1 (≈19:29).
Asked later how to reason about it, Kotha says it is hard to reason about in advance; the intuition comes from trying different residual
schemes, as in the assignment's exploratory part (≈22:36–23:23). See [residual connections](residual-connections.md).

**The question, part (b)** (12 points). Train the full attention-residual transformer at learning rate .006. In it, each sublayer reads a
learned softmax mixture of all earlier outputs instead of a plain sum (see
[attention residuals](hyper-connections-and-attention-residuals.md#attention-residuals-choosing-among-all-earlier-layers)). Which strip
matches the final read, just before the output head, over its 17 sources: source 0 the embedding, and sources 1 to 16 the raw attention
and MLP outputs in depth order (odd: attention; even: MLP)? One strip is measured and three are made up (quiz paper, page 6; slide 28).

![Slide 28 — Problem 5: Residual design](../raw/images/12-architecture-stability-depth-time-quiz/slide-28.jpg)

*Slide 28 — the four candidate strips: A puts 55% on the last source and C 55% on the embedding, both decaying geometrically; B and D spread the weight unevenly and are each other's mirror image. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/stability_answer_slides.pdf)*

**Answer (b): D**, "which pays slightly more attention to the later layers" (slide 29). The largest weight is 23.3% on source 15, the
last attention output, then 11.7% on source 16 and 10.5% on source 14; the embedding gets 7.6%, and no source gets less than 0.4%
(slide 29). Kotha describes the alternatives as a strip that "pays a lot to the most recent, and it decays pretty quickly", one that pays
the most to the first layer, and two less concentrated ones (≈20:17).

![Slide 29 — Problem 5: Residual design](../raw/images/12-architecture-stability-depth-time-quiz/slide-29.jpg)

*Slide 29 — the measured final read as bars by source: the last attention output (source 15) stands out at 23.3%, and the weight leans towards the later sources without collapsing onto one. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/stability_answer_slides.pdf)*

**Why (b).** In the assignment you could build the whole matrix, one row per read (slide 30). "For all the later layers, there is more
attention to the latest layer instead of the earliest layer. One intuition: later layers already contain earlier layers" (slide 30). In
the talk: "It's not like exactly well established why this happened", but "the later layers already have some attention that they pay to
the earlier layers in the first place", so "by paying attention to the later layers, you're also paying attention to the earlier layers"
(≈21:03). How spread out the weights are is "more of an empirical thing", and attention residuals start from a uniform mixture, "roughly
uniform over all of the layers" (≈21:49). In the matrix, the first MLP reads 94.4% from the embedding, and the embedding keeps between
about 7% and 26% in every later row (slide 30).

![Slide 30 — Problem 5: Residual design](../raw/images/12-architecture-stability-depth-time-quiz/slide-30.jpg)

*Slide 30 — the full learned routing: each row is one read (A1 to M8, then Final) over the earlier sources; the darkest cells tend to lie just left of the diagonal, and the Final row, outlined in red, is strip D. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/stability_answer_slides.pdf)*

**Questions from the class.** Could one add an [attention sink](attention-and-attention-sinks.md) across depth? Kotha thinks so, or a
QK-norm on the attention residual's queries and keys, and draws a theme from it: "a lot of the transformer machinery was built over depth
because they didn't really have to struggle with the time dimension. And a lot of the RNN machinery was built across time", and there may
be much to carry from one to the other (≈21:49–22:36). A student asks why a pattern is not seen; Kotha points out that the rows do pay the
most attention "to the very first layer, relative to the other layers" (≈22:36). What if the mixture did not start uniform? "I don't
actually know what happens if you don't initialize uniformly. That would be an interesting experiment" (≈23:23).

## Q6: Changing the recurrent update

**The question, part (a)** (12 points, "Hard" for the whole question). Change only the temporal update of the Modern tanh baseline. With
$x_t$ the normalized input to a recurrent cell, $h_t$ its state and $c_t = \tanh(W x_t + U h_{t-1} + b)$, rank four designs by their best
final validation loss over the learning rates $\lbrace .001, .002, .004 \rbrace$, using $=$ for losses within 0.01; each correctly
ordered pair earns 2 points (quiz paper, page 7; slide 31):

- A, the **Modern tanh baseline**: $h_t = c_t$.
- B, a **time residual**: $h_t = h_{t-1} + c_t$.
- C, a **normalized time residual**: $s_t = h_{t-1} + c_t$, then $h_t$ is $s_t$ divided by its root mean square over the 512 channels
  (plus $10^{-5}$ inside the root).
- D, the **full GRU**: a reset gate $r_t$ and a write gate $z_t$, both sigmoids of $x_t$ and $h_{t-1}$, the candidate
  $\tilde{h}_ t = \tanh(W_h x_t + U_h (r_t \odot h_{t-1}) + b_h)$, and $h_t = (1 - z_t) \odot h_{t-1} + z_t \odot \tilde{h}_ t$.

The quiz calls $z_t$ the write gate; [Lecture 8](11-time-mixing-lstms-attention-ssms.md#the-gru-and-what-actually-matters) calls it the
update gate.

**Answer (a): D < A < C < B**, that is, "GRU < RNN < normed time residual < time residual" (slide 32). The best final losses are 3.1813 for
the GRU (at .004), 3.5160 for the baseline (.002), 3.5565 for the normalized time residual (.002) and 5.4757 for the time residual (.001),
which gets worse at every higher rate, to about 6.84 at .004 (slide 32).

![Slide 32 — Problem 6: Changing the recurrent update](../raw/images/12-architecture-stability-depth-time-quiz/slide-32.jpg)

*Slide 32 — final loss of the four designs at three learning rates, best runs ringed: the time residual (red) is far above the rest, and the GRU (purple) below; the table gives each best loss. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/stability_answer_slides.pdf)*

**Why the time residual fails.** "If you were like a transformer person your entire life", the residual connection saved you, and you
might add residuals across time too; but "adding residual across time is a horrendous idea, and your model just doesn't train very well"
(≈24:08). "Adding residuals would lead to accumulation in hidden state norm over time" (slide 33): the baseline's state stays near 0.7 to
0.9 at every position, while the time residual's grows roughly in proportion to the position, to about 1,000 by the last token (slide 33,
≈25:40).

![Slide 33 — Problem 6: Changing the recurrent update](../raw/images/12-architecture-stability-depth-time-quiz/slide-33.jpg)

*Slide 33 — the state's size along the sequence, per layer: flat below 1 in the baseline (left), climbing to about 1,000 with a time residual (right). [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/stability_answer_slides.pdf)*

"As we discussed for transformers, this would result in larger gradients for earlier time steps. This can result in crazy unstable
gradients for this architecture (vanishing for default, exploding for time residuals)" (slide 34). On the slides' gradient plots, the
baseline's gradient on the tanh input vanishes towards the start of the sequence, from about $10^{-2}$ at the last position to about
$10^{-19}$ at the first in layer 1, and much faster in layers 3 and 4. The time residual's has spikes only over roughly the first 200
positions and nothing for the recent ones, "the gradients that we don't care about" (slide 35, ≈26:26). This is the same pattern as Q1's
no-pre-norm transformer, where accumulation along depth gave the earliest layers the largest gradients (≈26:26).

![Slide 35 — Problem 6: Changing the recurrent update](../raw/images/12-architecture-stability-depth-time-quiz/slide-35.jpg)

*Slide 35 — the gradient on each position's tanh input, log axis: the baseline (left) vanishes towards the start, the time residual (middle) has gradient only at the earliest positions, and the normalized time residual (right) is back to a smooth climb towards the recent tokens. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/stability_answer_slides.pdf)*

**Why the norm helps, but not enough.** "Normalization would fix the gradient stability. It is harder to predict this beforehand, but
normalization still hurts performance. One intuition is that normalization can hurt because it prevents input-dependent norm changes"
(slide 36). "Adding a norm can salvage it, but it's still worse than just doing the default RNN" (≈24:54). The general advice: "you should
add norms when they improve your training stability and try to get rid of them where you can otherwise" (≈27:14). What works is the gate:
"you need to add the residual across time, but you also need to have the gate operation", which is how gated RNNs such as GRUs and LSTMs
came about, and "another motivation for why people in transformer land are now trying to do gated residuals rather than just residuals"
(≈24:54). See [recurrent networks](recurrent-networks.md#the-lstm) on why the LSTM's forget gate is essential in time and not in depth.

**The question, part (b)** (8 points). Keep the GRU's learned reset gate and candidate, but replace its write gate with one constant $z$
shared by every channel, layer and time step: $h_t = (1 - z) h_{t-1} + z \tilde{h}_ t$. Tune $z$ over
$\lbrace 0.0, 0.25, 0.5, 0.75, 1.0 \rbrace$ and the learning rate over $\lbrace .001, .002, .004 \rbrace$. In which interval is the gap
between the best such model and the tuned full GRU? A, at most 0; B, up to .05; C, up to .10; D, up to .15; E, above .15 (quiz paper,
page 7; slide 37).

**Answer (b): E, a gap of +0.1982** (slide 38; answer key). The best fixed gate, $z$ = 0.25, reaches about 3.380; 0.5, 0.75 and 1.0 reach
about 3.393, 3.403 and 3.428, and $z$ = 0 about 4.87, against 3.181 for the full GRU (slide 38). "The choice of write gate between 0.25,
0.5, and 0.75 had little impact. However, this significantly underperformed a data-dependent gate" (slide 38). With a write gate of 0,
"you're just not going to look at the next input at all" (≈28:00).

![Slide 38 — Problem 6: Changing the recurrent update](../raw/images/12-architecture-stability-depth-time-quiz/slide-38.jpg)

*Slide 38 — best loss for each fixed write gate (purple) against the full GRU (green dashed): every fixed value is at least 0.198 worse, and the inset shows how little the values from 0.25 to 1 differ. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/stability_answer_slides.pdf)*

**Why (b).** The learned gates are nothing like one constant. "Different layers have different mean values and different inputs have
different choices" (slide 39): the mean write gate falls from 0.726 in layer 1 to 0.566, 0.346 and 0.228 in layers 2 to 4, and at a fixed
channel and position it still varies across inputs with a standard deviation of about 0.25 in layer 1 down to 0.11 in layer 4 (slide 39,
≈28:00–28:46).

![Slide 39 — Problem 6: Changing the recurrent update](../raw/images/12-architecture-stability-depth-time-quiz/slide-39.jpg)

*Slide 39 — top, the mean learned write gate per layer (0.73, 0.57, 0.35, 0.23), against the best fixed value of .25 (red dashed); bottom, how much it varies overall (purple) and across inputs at one channel and position (blue). [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/stability_answer_slides.pdf)*

"Importantly, the write gate is often 0 or 1, ~40% outside 0.1-0.9). Therefore, its ability to turn on/off is important, not just its
average value" (slide 40, as printed). In layer 4 about 60% of the gate values fall in the first bin, next to 0, and in layer 3 about 41%
(slide 40). "Most of the write gate values are, like at least half of them are like 0 or 1, and very few of them are actually in this
middle regime" (≈28:46), so a constant in the middle "wouldn't be able to get the correct gate dependence, which is gate sometimes write
and sometimes, don't write anything at all" (≈28:46).

![Slide 40 — Problem 6: Changing the recurrent update](../raw/images/12-architecture-stability-depth-time-quiz/slide-40.jpg)

*Slide 40 — the distribution of learned write-gate values per layer: piled up near 0 (60% of layer 4's in the first bin) and rising again near 1, with little mass in between. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/stability_answer_slides.pdf)*

## What comes next

"So far, we've reasoned about how to maintain stable training and signal propagation in various architectures" (slide 41). The next unit
is capacity: "how expressive is my model, how much capacity can we get for fixed compute/parameters, and how can we overcome bottlenecks"
(slide 41). The assignment was to be released that night, and there was no class on the following Tuesday, "because you guys should vote"
(≈29:34).

## All answers at a glance

| Question | Answer | Measured value (seed 42) | Slide |
| --- | --- | --- | --- |
| Q1(a) activation size: no pre-norm, post-norm, no residual | A, B, C | 0.055 to 0.39; 1; 0.23 to 440 | 3 |
| Q1(b) gradient size: no pre-norm, post-norm, no residual | C, A, B | falls from 4e-4; rises from 3e-6; about 1e-20 at block 1 | 5 |
| Q2(a) stream growth, block 1 to 4 | within 50% | transformer 1.95 times, RNN 2.29 times | 8 |
| Q2(b) who gains more: (i) pre-norm, (ii) post-norm, (iii) RoPE | transformer, RNN, transformer | $I_T - I_R$ = +0.139, −0.220, +0.189 | 11 |
| Q3(a) context removal: GRU, Modern tanh, transformer | A, C, B | loss rise at one input 2.2, 1.9, 6.2 | 16 |
| Q3(b) last-token gradient, full-loss gradient | C, D | about 1e-17 at token 1 for C; D flat | 18 |
| Q4 pin the stream's size at update 4,688 | B, little change | +0.0043 | 23 |
| Q5(a) one skip per block | D | +0.0995 | 27 |
| Q5(b) final read of attention residuals | D | 23.3% on source 15 | 29 |
| Q6(a) rank the recurrent updates | D < A < C < B | 3.1813, 3.5160, 3.5565, 5.4757 | 32 |
| Q6(b) fixed write gate against the GRU | E | +0.1982 | 38 |

## Related pages

[Lecture 9](13-depth-vs-width-transformer-bottlenecks.md), which opens the capacity unit · [Quiz 5 review](14-depth-width-looped-transformers-moe-quiz.md), the next quiz · [Lecture 7](10-signal-propagation-residual-connections.md) · [Lecture 8](11-time-mixing-lstms-attention-ssms.md) ·
[Quiz 3 review](09-optimization-loss-landscapes-quiz.md) · [Signal propagation](signal-propagation.md) ·
[Residual connections](residual-connections.md) · [Norm placement](normalization-placement.md) ·
[Hyper-connections and attention residuals](hyper-connections-and-attention-residuals.md) ·
[Recurrent networks](recurrent-networks.md) · [Attention and attention sinks](attention-and-attention-sinks.md) ·
[Component ablations](component-ablations.md) · [The d8 model organism](d8-model-organism.md) · [Course logistics](course-logistics.md)
