# Pre-training, and why the course studies it

*Pre-training* trains a model to imitate a broad data distribution, such as text on the internet. Any sequence
gets a likelihood from the model, and training pushes that likelihood up for real data (Lecture 1, slide 34,
≈36:18). It is the setting for nearly all of CS312. Source:
[Lecture 1](01-intro-deep-learning-by-prediction.md); slide numbers are PDF pages.

## Where it sits

Pre-training is one of several kinds of training. Fine-tuning uses a limited set of data curated for a task,
and reinforcement learning trains on samples drawn from the model itself (Lecture 1, slide 33, ≈35:33). [Lecture 10](15-regularization-fine-tuning-limited-data.md) takes up the stage after pre-training; see [fine-tuning](fine-tuning.md). Training is
in turn only one step of a deep learning project, between curating data and evaluating the model (Lecture 1, slide 32).

![Slide 32 — This class focuses on understanding training](../raw/images/01-intro-deep-learning-by-prediction/slide-32.png)

*Slide 32 — the deep learning pipeline, with the one step this class studies highlighted. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_01.pdf)*

## Why imitating data is worth so much

The surprise of recent years is that getting better at imitation makes models better at much else. Lecture 1
gives three examples (slide 35, ≈37:06–37:52).

![Slide 35 — Goal of pre-training](../raw/images/01-intro-deep-learning-by-prediction/slide-35.jpg)

*Slide 35 — what better pre-training brought: in-context learning, alignment gains for larger models, and faster RL in chess. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_01.pdf)*

- **In-context learning.** GPT-3, trained only to imitate internet text, could pick up a pattern from examples
  in its prompt.
- **Alignment.** Fine-tuning to human preferences works well only when the pre-trained model is strong enough.
  In the chart shown, RLHF lowers zero-shot accuracy for small models and raises it for the largest.
- **Reinforcement learning.** Better pre-trained models learn faster from RL; the slide's example is chess. [Lecture 12](18-reinforcement-learning-deep-policy-gradients.md) suggests why: pre-training covers many possible actions, so it acts as [exploration](exploration-in-rl.md) (Lecture 12, slide 70, ≈1:05:56–1:06:42).

## Why study it at small scale

Three practical reasons make it suit a class in which students run hundreds of experiments (Lecture 1, slide 36).

1. **One meaningful, quiet metric.** Validation loss, measured on held-out data, predicts how useful a model
   will be downstream and has little noise, so it supports clean experiments (≈37:52–38:38). Lecture 2 adds the
   contrast with reinforcement learning, where even healthy reward curves wander (Lecture 2, slide 48, ≈59:02–59:49).
2. **Small runs predict large ones.** *Scaling laws* let you train at several small sizes and extrapolate to a
   large one. The match is not perfect, but careful small experiments extrapolate well (≈38:38–39:24). See
   [scaling laws](scaling-laws.md) for how they work and how they fail.
3. **Every run starts from random weights.** There is no earlier model whose quirks have to be explained, so
   runs are reproducible and easier to reason about (≈39:24).

Language is the first modality because pre-training is most established there and the instructors know it best.
Later in the course the data switches to something else, such as DNA, to see what carries over (≈39:24–40:11). It does in the generalization unit, whose assignment uses DNA with a fixed 30M tokens; see [pre-training with limited data](data-constrained-pretraining.md).

## The four parts

Lecture 1's "cartoon" describes any pre-training algorithm by four parts (slide 42, ≈41:43).

![Slide 42 — Cartoon of pre-training](../raw/images/01-intro-deep-learning-by-prediction/slide-42.png)

*Slide 42 — the full loop: input, model, prediction, loss, and the update back to the parameters. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_01.pdf)*

| Part | What it specifies | In this course |
| --- | --- | --- |
| Data | the distribution over inputs | DCLM web text, held fixed |
| Architecture | how parameters $\theta$ map an input to a prediction | an 8-layer transformer |
| Objective | the error of $\theta$, as a loss | cross-entropy per token |
| Optimization | how $\theta$ is updated from the loss | AdamW with a linear learning-rate decay |

The course varies optimization and architecture first and largely leaves the other two alone (≈42:30). The
concrete settings are on [the d8 model organism](d8-model-organism.md).

## If the vocabulary is new

The course ran a supplementary "LLMs 101" session on Wednesday 9/23 for students without the background
(Lecture 1, slide 37, ≈40:11–40:58). Its [handout](https://deep-learning-alchemy.github.io/assets/slides/llms_101_handout.pdf)
and [slides](https://deep-learning-alchemy.github.io/assets/slides/llms_101_slides.pdf) are on the course site.
They are not transcribed here.
