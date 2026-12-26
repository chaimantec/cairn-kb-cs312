# Lecture 1 — Deep Learning by Prediction: Intro

Tatsunori Hashimoto and Suhas Kotha, Stanford CS312, Fall 2026 (Tuesday, September 22) ·
[video](https://www.youtube.com/watch?v=JLcCYvUawsM) (69 min) ·
[slides (PDF)](https://deep-learning-alchemy.github.io/assets/slides/lecture_01.pdf) ·
[slide-by-slide text](../raw/slides/01-intro-deep-learning-by-prediction.md) ·
[transcript](../raw/transcripts/01-intro-deep-learning-by-prediction.md)

**What this lecture establishes.** Deep learning works far better than classical theory says it
should, and the theories proposed to explain it break when hyperparameters are tuned properly. The
course therefore treats deep learning as *alchemy*: something learned by running experiments, with
understanding measured by whether you can **predict an experiment's outcome before running it**.
The first half, by Hashimoto, argues for that view and explains how the class runs. The second half,
by Kotha, narrows the subject to pre-training a small language model with a fixed default recipe
(the "d8" model, whose final validation loss is about 2.93), then walks through a sample
assignment, a sample report and a two-question sample quiz with its answers.

The deck prints no slide numbers, so "slide N" below means PDF page N. Timestamps (≈M:SS) point into
the video and the [transcript](../raw/transcripts/01-intro-deep-learning-by-prediction.md).

## Contents

1. [Why "alchemy"](#why-alchemy)
2. [Learning by prediction](#learning-by-prediction)
3. [How the class runs](#how-the-class-runs)
4. [From all of deep learning to pre-training](#from-all-of-deep-learning-to-pre-training)
5. [The four parts of a training algorithm](#the-four-parts-of-a-training-algorithm)
6. [The testbed: the default d8 run](#the-testbed-the-default-d8-run)
7. [A first experiment: sweeping the learning rate](#a-first-experiment-sweeping-the-learning-rate)
8. [Sample assignment, part (a): remove one component](#sample-assignment-part-a-remove-one-component)
9. [Sample assignment, part (b): change the residual connection](#sample-assignment-part-b-change-the-residual-connection)
10. [The sample quiz and its answers](#the-sample-quiz-and-its-answers)
11. [Questions from the class](#questions-from-the-class)

## Why "alchemy"

Language models, Waymo's cars, AlphaFold and AlphaGo use very different data and were developed in
very different ways, yet all of them rest on deep learning (slide 3, ≈2:22). Advancing all of them at
once means understanding deep learning, and Hashimoto's opening claim is that our understanding
"remains quite poor".

![Slide 3 — Deep Learning Everywhere](../raw/images/01-intro-deep-learning-by-prediction/slide-3.jpg)

*Slide 3 — four systems built on deep learning: a language model, Waymo cars, AlphaFold and AlphaGo. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_01.pdf)*

**The classical picture is wrong.** A statistics course teaches that a model that is too complex
overfits, one that is too simple underfits, and a sweet spot in between is why we can generalize from
limited data. Deep networks have more parameters than data and generalize anyway (≈3:07–3:52). *Double
descent* was proposed as a repair: test error follows the classical U-shape up to the point where the
model can fit its training data exactly, then falls again as capacity keeps growing. Hashimoto calls
it a better intuition, "but also not perfectly accurate either" (slide 4, ≈3:52).

![Slide 4 — On the unreasonable effectiveness of deep learning](../raw/images/01-intro-deep-learning-by-prediction/slide-4.jpg)

*Slide 4 — left, the classical U-shaped error curve with one optimum; right, double descent, where test risk falls again past the interpolation threshold. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_01.pdf)*

**The replacement phenomena are brittle.** If hyperparameters are tuned well, for instance by adding
the right regularization, the double-descent curve can turn back into a single descent (≈4:40). The
chart on slide 5 makes the point with loss against parameter count: an "epoched recipe" improves up to
600M parameters and then gets slightly worse at 1.4B, while a "regularized recipe" keeps improving the
whole way. The lesson drawn is that there is "no crisp, simple explanation for all of deep learning".

![Slide 5 — … and these phenomena are brittle!](../raw/images/01-intro-deep-learning-by-prediction/slide-5.jpg)

*Slide 5 — loss against parameter count: the epoched recipe (red) gets worse at 1.4B parameters, the regularized recipe (purple) keeps improving. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_01.pdf)*

**Optimization does not look convex either.** The textbook picture has a learning rate that is too low
(slow), too high (bouncing) or just right. In real training the parameters jump back and forth across
the walls of a valley, and only drop to the valley floor when the learning rate is lowered late in the
schedule (slide 6, ≈5:27–6:15). Hashimoto credits the figure to Kaiyue's
paper; Kaiyue Wen is one of the course's CAs.

![Slide 6 — Other examples of “new” intuitions..](../raw/images/01-intro-deep-learning-by-prediction/slide-6.jpg)

*Slide 6 — left, the convex picture of learning rates; right, training that bounces between valley walls until the learning rate decays. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_01.pdf)*

The name comes from Ali Rahimi's 2017 Test of Time talk at NeurIPS, which complained that deep learning
had become alchemy: trying random things and keeping what works (≈7:02). Three years later Noam
Shazeer's paper introducing gated linear unit variants, now used in most language models, ended with
"We offer no explanation as to why these architectures seem to work; we attribute their success, as all
else, to divine benevolence" (slide 7, ≈7:48). In 2026, Hashimoto says, the situation is not much
better, so the class embraces the alchemy instead of waiting for a theory.

![Slide 7 — Alchemy](../raw/images/01-intro-deep-learning-by-prediction/slide-7.jpg)

*Slide 7 — Ali Rahimi giving the 2017 Test of Time talk, and the GLU paper crediting "divine benevolence". [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_01.pdf)*

## Learning by prediction

Three ways of teaching the subject are ruled out (slide 8, ≈8:35–9:20). Classical theory describes the
wrong world. Memorizing phenomena from papers makes you overfit to settings that do not transfer. And
project-based learning no longer guarantees that the student is the one learning, when Claude Code can do
the project.

What replaces them is a loop: you are shown an experiment, you predict what will happen, and the result
corrects your *world model* of deep learning (slide 9, ≈9:20–10:06). Hashimoto is open that this is
itself an experiment. Two arguments support it:

- **Prediction is how science works before there is a theory.** Elliptical orbits won because they
  predicted eclipses better, and Eddington's 1919 eclipse observations tested relativity (slide 11, ≈11:41).
- **Prediction is how machine learning works.** Held-out accuracy is how models are judged, and
  language models learn by making predictions. In the analogy, assignments are your pre-training and
  quizzes are your deployment (slide 12, ≈12:27–13:14).

![Slide 11 — Why prediction?](../raw/images/01-intro-deep-learning-by-prediction/slide-11.jpg)

*Slide 11 — prediction in science: Kepler, and starlight bent by the Sun as observed in the 1919 eclipse. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_01.pdf)*

![Slide 12 — Why prediction?](../raw/images/01-intro-deep-learning-by-prediction/slide-12.jpg)

*Slide 12 — prediction in machine learning: an ImageNet leaderboard and next-word prediction. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_01.pdf)*

**What you predict.** Deep learning is treated as a black box. Optimizers, architectures, data and
losses go in; loss curves and internal metrics, such as activations and gradient norms, come out
(slide 13, ≈13:14). The internal metrics matter because reading them is "kind of like peeking inside the
box" (≈14:00). More on this idea is on [prediction as understanding](prediction-as-understanding.md).

![Slide 13 — What do we predict?](../raw/images/01-intro-deep-learning-by-prediction/slide-13.jpg)

*Slide 13 — deep learning as a black box: choices go in, and loss and internal metrics come out. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_01.pdf)*

## How the class runs

There are seven assignments, worth essentially 0% of the grade; seven 40-minute prediction quizzes,
worth 85%; and small-group tutorials, worth 15% (≈14:47–27:07). Assignments still matter, because
citing an experiment you ran is the only route to partial credit on a quiz. Every quiz question comes
with a code diff, so it has a single checkable answer. The details, including the AI policy, the bonus
question, compute and the waitlist, are on [course logistics](course-logistics.md).

One worry gets a direct answer: is it unfair to be asked for arbitrary numbers? The staff promise
outcome metrics that matter, and treat a question that the whole class misses as their own failure.
But predictions are also what real work demands: is this run stable, will this method still lose when
scaled up, is this baseline loss reasonable? Getting those wrong wastes compute (slide 20,
≈23:15–24:49).

![Slide 20 — Logistics (Quizzes)](../raw/images/01-intro-deep-learning-by-prediction/slide-20.jpg)

*Slide 20 — three practical predictions: whether a run is stable, whether orange will beat blue at greater depth, and whether a baseline is reasonable. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_01.pdf)*

## From all of deep learning to pre-training

Kotha narrows the subject in steps (≈34:02). A practical deep learning project specifies a task, curates
data, trains a model, evaluates it and deploys it; the running example is detecting cancer from X-rays.
This class covers only the **training** step. That is "not necessarily the most important one", but it is
the one the staff enjoy (slide 32, ≈34:48–35:33).

![Slide 32 — This class focuses on understanding training](../raw/images/01-intro-deep-learning-by-prediction/slide-32.png)

*Slide 32 — the deep learning pipeline, with the one step this class studies highlighted. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_01.pdf)*

Among kinds of training, the class focuses almost entirely on **pre-training**: training a model to
imitate a broad data distribution, such as internet text, by giving high likelihood to samples from it
(≈36:18). Lower pre-training loss has repeatedly made models better at things they were never directly
trained for. Slide 35 gives three cases: in-context learning at GPT-3's scale, alignment that helps
stronger base models more, and faster reinforcement learning from better pre-trained chess models
(≈37:06). The reasons for studying it, and for studying it *at small scale*, are on
[pre-training](pretraining.md). The first four to six assignments use language; after that the class
moves to another modality, such as DNA, to test which intuitions carry over (≈40:11).

![Slide 35 — Goal of pre-training](../raw/images/01-intro-deep-learning-by-prediction/slide-35.jpg)

*Slide 35 — what better pre-training brought: in-context learning, alignment gains for larger models, and faster RL in chess. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_01.pdf)*

## The four parts of a training algorithm

A pre-training algorithm is specified by four choices (≈41:43):

- **Data** gives the distribution over inputs, for example internet text.
- **Architecture** says how the parameters $\theta$ turn an input into a prediction. Here the
  prediction is a likelihood.
- **Objective** measures how wrong the prediction is, for example cross-entropy loss.
- **Optimization** says how the parameters are updated in response to the loss.

These form a loop from input to loss and back to the parameters (slide 42). The course experiments with
optimization and architecture first, and mostly leaves data and objective alone (≈42:30).

![Slide 42 — Cartoon of pre-training](../raw/images/01-intro-deep-learning-by-prediction/slide-42.png)

*Slide 42 — the full loop: input, model, prediction, loss, and the update back to the parameters. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_01.pdf)*

## The testbed: the default d8 run

All experiments branch off one default run, "d8". It is an 8-layer Llama-style transformer with about
35M parameters (slide 43; Kotha says 30 million aloud), trained on 600 million tokens. It takes about
10 minutes on one H100 GPU. The slide puts the cost at 0.50 dollars, which Kotha corrects to around 1
dollar because extra metrics are now logged (≈43:16). The full configuration table is on
[the d8 model organism](d8-model-organism.md).

**Objective.** The model $Q_\theta$ is autoregressive: it factors the likelihood of a sequence $x$ into
the likelihood of each token $x_i$ given the tokens before it,

$$Q_\theta(x) = \prod_i Q_\theta(x_i \mid x_{\lt i}).$$

Its error against the true distribution $P$ is the cross-entropy loss, the average negative
log-likelihood it gives to real samples, normalized by length to give a loss per token (slide 44,
≈44:02–44:49). Lower is better.

**Architecture.** An embedding layer, eight identical layers and an unembedding layer with a softmax.
Each layer has attention, which mixes information across tokens; an MLP, which computes on each token
separately; and residual connections and normalization, which keep training stable (slide 45,
≈44:49–45:34).

![Slide 45 — Default architecture](../raw/images/01-intro-deep-learning-by-prediction/slide-45.png)

*Slide 45 — the default architecture, read from bottom to top; the block in the middle repeats eight times. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_01.pdf)*

**Optimization.** Gradient descent moves the parameters a step against the gradient of the loss, with the
learning rate $\alpha$ setting the step size. Each gradient is estimated from 64 sequences, and the actual optimizer is
AdamW. The learning rate rises quickly and then decays linearly (slide 46, ≈46:22–47:09). The loss curve drawn
on that slide carries its own warning: "do not trust schematic!"

![Slide 46 — Default optimization](../raw/images/01-intro-deep-learning-by-prediction/slide-46.jpg)

*Slide 46 — one gradient-descent step on a schematic loss curve that the slide itself says not to trust. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_01.pdf)*

**Data.** DCLM, a filtered crawl of internet text, converted to a vocabulary of 4096 tokens,
concatenated and cut into sequences of 1024 tokens (slide 47, ≈47:09–47:56). It stays fixed, and most
experiments can be done without thinking about the fact that it is text.

![Slide 47 — Default data (fixed)](../raw/images/01-intro-deep-learning-by-prediction/slide-47.jpg)

*Slide 47 — how DCLM is filtered: 1.4% of the original documents reach DCLM-Baseline. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_01.pdf)*

## A first experiment: sweeping the learning rate

Kotha trained the default model at six learning rates (slide 49, ≈48:42). The final validation loss
traces a U-shape: 3.483 at 1e-4, falling to a best of **2.928 at 3e-3**, then rising to 3.027 at 3e-2.
You will see 2.93 so often, Kotha promises, that hearing "2.91" will sound like a really good run (≈49:27).

![Slide 49 — Example runs](../raw/images/01-intro-deep-learning-by-prediction/slide-49.jpg)

*Slide 49 — the default model at six learning rates: loss during training (left) and final loss (right), best at 3e-3. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_01.pdf)*

This is the model for everything that follows. Even knowing nothing about the internals, the learning
rate is an external probe: vary it, watch the loss, and you have a first layer of understanding. See
[learning-rate sweeps](learning-rate-sweeps.md).

## Sample assignment, part (a): remove one component

The sample problem asks how much each transformer component contributes (slide 50, ≈52:31). Playing a
student, Kotha launched six runs at the default learning rate of 0.003: the baseline and five versions
with one component removed (slide 51, ≈54:01–54:46). From best to worst the finite results are the
baseline (2.9267), no RoPE (3.0671), no MLP (3.2199), no attention (4.8641) and no residuals (6.8747).
The run without prenorm diverged and has no final loss.

![Slide 51 — Example exploration part (a)](../raw/images/01-intro-deep-learning-by-prediction/slide-51.jpg)

*Slide 51 — six runs at one learning rate: removing residuals or attention hurts most, and no prenorm diverges. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_01.pdf)*

The report that goes with it (slide 52) is short: the plots, an observation, an interpretation, and a
limitations section that turns out to matter: "Failure at one LR is not evidence of failure at all LRs."
Students should let a model write the plotting code and spend their own time designing and visualizing
experiments (≈55:31). The results are collected on [component ablations](component-ablations.md).

![Slide 52 — Example report part (a)](../raw/images/01-intro-deep-learning-by-prediction/slide-52.jpg)

*Slide 52 — a sample report page with plots, observation, interpretation and limitations. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_01.pdf)*

## Sample assignment, part (b): change the residual connection

The second part is open-ended. Kotha tried multiplying each skip connection by a constant (0.5 or 2) and
adding Gaussian noise to it (standard deviation 0.1 or 1), each at learning rates 0.003 and 0.03
(≈57:03). At the default rate, noise barely matters: 2.9280 and 2.9662 against the baseline's 2.9267.
Halving the skip hurts clearly, at 3.2269, and its curve at the higher rate shows two tall spikes
(slide 54, ≈57:48). See [residual connections](residual-connections.md).

![Slide 54 — Example exploration part (b)](../raw/images/01-intro-deep-learning-by-prediction/slide-54.jpg)

*Slide 54 — residual variants at two learning rates: only halving the skip stands out, with two spikes in the right panel. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_01.pdf)*

## The sample quiz and its answers

**Question 1 (easy)** ranks the same six variants, with one difference: each is trained at five learning
rates and judged by its *best* final loss (slide 56, ≈1:02:29). The answer, from lowest to highest, is
baseline, no RoPE, no prenorm, no MLP, no attention, no residuals (slide 60, ≈1:05:33).

![Slide 60 — Answer to question 1](../raw/images/01-intro-deep-learning-by-prediction/slide-60.jpg)

*Slide 60 — answer to question 1: each variant at its own best learning rate, where no prenorm (red) now trains. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_01.pdf)*

The trap is no prenorm. It failed in the assignment run, but at a learning rate three times lower (0.001)
it trains well and reaches 3.0766, close to no RoPE's 3.0671. It simply cannot tolerate the default rate
or anything higher (slide 61). That slide's text says "prenorm doesn't train at default/higher learning
rates"; its chart shows the variant *without* prenorm is meant. Removing residuals, by contrast, fails at
every learning rate tried.

![Slide 61 — Commentary on question 1](../raw/images/01-intro-deep-learning-by-prediction/slide-61.jpg)

*Slide 61 — final loss against learning rate per variant; no prenorm (red) has points only at the two lowest rates. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_01.pdf)*

**Question 2 (hard)** replaces the skip input with an even mix of the previous two layers' states, and asks
for the change in best loss over six learning rates (slide 58, ≈1:03:15). The answer is that it does not
matter: $2.9257 - 2.9267 = -0.0010$ (slide 62, ≈1:06:20). The two sweeps lie almost on top of each other
(slide 63). Nobody was expected to have run this exact experiment, but part (b) had already shown that the
residual pathway tolerates large disturbances, and that is the generalization being tested (≈1:07:05).

![Slide 63 — Commentary on question 2](../raw/images/01-intro-deep-learning-by-prediction/slide-63.jpg)

*Slide 63 — answer to question 2: the default and mixed residual curves almost coincide. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_01.pdf)*

## Questions from the class

- **Do these findings transfer to bigger models?** A specific number, such as 3e-3 giving a loss of 2.93, does not.
  The method does: repeat the sweep at 12 and 24 layers, and look for how the optimum moves with depth.
  For pre-training loss, many such relationships are clean (≈50:13–51:00).
- **When do I have enough data to stop?** Spacing learning rates about 3x apart gives a reasonable curve.
  With 30 runs left and the optimum already located, spend them on something less certain (≈59:22–1:00:08).
- **Will assignments get feedback or solutions?** Feedback comes in tutorials. The intent is to publish
  solutions describing what the staff expected students to find (≈1:00:08–1:00:54).
- **Why did one curve spike?** That run is probably less stable, and "touching the residual is always
  risky business" (≈1:01:44).
- **How can a model with no positional encoding work at all?** Attention with causal masking leaks some
  positional information. The lecturer mentions a paper on this, "NoPE" (≈1:07:52).
