# Stanford CS312 — Deep Learning Alchemy (Fall 2026)

A course on the empirical side of deep learning, taught at Stanford by **Tatsunori Hashimoto** and
**Suhas Kotha**, with course assistants Kaiyue Wen and Tristan Thrush. Instead of theory, it builds
intuition by having students run many experiments on a small language model and then predict the outcomes
of experiments they have not seen. Its units cover hyperparameters and scaling, optimization, architecture,
generalization, and a final unit in a different setting. The course website is
<https://deep-learning-alchemy.github.io/>.

> **Coverage: 1 of the 18 recordings in the catalog.** Only **Lecture 1** (the introduction) is here: its
> transcript, its slides as text, 22 slide images, and the topic pages it starts. Lectures 2–12, the quiz
> reviews, the assignments and the LLMs 101 handout are **not** covered. [sources.md](sources.md) links to
> their official materials. If a question is about one of those, say that this knowledge base does not hold it.

## How to read this knowledge base

- Start with the **wiki** pages below. They cite the slide ("slide N") or the time in the video (≈M:SS) for
  their claims, and link to each other.
- The **slide file** in `raw/slides/` has the full text of every slide, with figures described in prose. Prefer
  it for exact numbers, equations and code. The deck prints no slide numbers, so slide N is PDF page N.
- The **transcript** in `raw/transcripts/` is lightly copy-edited from the video's captions. The captions do not
  label speakers, so names appear only where the words make the speaker clear.
- Loss values are specific to this course's small default model and to the run shown. Values not printed on a
  chart were read by eye and are marked approximate.

### Images

Only Lecture 1 has images: 22 of its 64 slides. Each is shown under its `## Slide N` heading in
[the slide file](raw/slides/01-intro-deep-learning-by-prediction.md), and in the wiki passages that cite it.

- Use an image path you have actually read in a file. Never construct one from the pattern, and never assume a
  slide has an image because a neighbouring one does.
- Image links are relative. To show one, read its path; what comes back is the URL to display.
- Prefer the slide file for numbers and equations. Show one image at a time and keep its slide citation.

## Lecture pages

- [Lecture 1 — Deep Learning by Prediction: Intro](wiki/01-intro-deep-learning-by-prediction.md): why the course
  calls deep learning alchemy, why it teaches by prediction, the pre-training setting and default model, a sample
  assignment and report, and the sample quiz with its answers and the class's questions.
  ([transcript](raw/transcripts/01-intro-deep-learning-by-prediction.md),
  [slides](raw/slides/01-intro-deep-learning-by-prediction.md))

## Topic pages

**The course's approach**

- [Prediction as understanding](wiki/prediction-as-understanding.md): the argument that predicting experiments is
  the test of understanding, what makes a prediction worth making, and habits for building a "world model".
- [Course logistics](wiki/course-logistics.md): grading, assignments, quizzes and partial credit, tutorials, the AI
  policy, compute, and who the class suits.

**The experimental setting**

- [Pre-training](wiki/pretraining.md): what pre-training is, why imitating data is so useful, why it can be studied at
  small scale, and the four parts of a training algorithm.
- [The d8 model organism](wiki/d8-model-organism.md): the default run in full: the hyperparameter table, architecture,
  objective, optimizer, data, cost, and the 2.93 loss to remember.

**Experiments and results**

- [Learning-rate sweeps](wiki/learning-rate-sweeps.md): the reference sweep, how to space a grid and when to stop, why
  every method needs its own tuning, and what transfers to larger models.
- [Component ablations](wiki/component-ablations.md): what removing prenorm, residuals, the MLP, attention or RoPE costs,
  at a fixed learning rate and at each variant's best one.
- [Residual connections](wiki/residual-connections.md): removing, scaling, adding noise to and mixing the skip
  connection, and why only some of these hurt.

## Raw materials and records

- [`raw/transcripts/`](raw/transcripts/): copy-edited transcripts with `[MM:SS]` marks that match the video.
- [`raw/slides/`](raw/slides/): slide decks as text, one heading per slide.
- [sources.md](sources.md): every deck, handout, assignment, quiz and reading on the course site, with its URL.
- [SEE_ALSO.md](SEE_ALSO.md): other courses' knowledge bases that cover the background this course assumes.
- [LICENSE.md](LICENSE.md): who owns what, and the source of each reproduced image.
- [kb.json](kb.json): coverage and provenance in machine-readable form. Build progress is in [TODO.md](TODO.md).
