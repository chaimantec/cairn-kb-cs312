---
title: Lecture 1 — Deep Learning by Prediction: Intro (slide deck)
lecture: 1
slides: 64
source_pdf: https://deep-learning-alchemy.github.io/assets/slides/lecture_01.pdf
numbering: "the deck prints no slide numbers; slide N = PDF page N (1-64)"
figure_audit: "Transcribed by Claude Sonnet 5.6. All 64 slides were compared with page renders by Claude Opus 5.6 on 2026-12-27, the small charts at higher zoom. Series, colours, labels and printed values agree. Corrected then: the x axis of slide 5, which is logarithmic and was described as evenly spaced, and four values read by eye on slide 49. Values not printed on a chart are read by eye and approximate."
images: "22 slides are rendered and shown under their headings (3-7, 11-13, 20, 32, 35, 42, 45-47, 49, 51, 52, 54, 60, 61, 63). Not rendered: title, section and text-only slides; slide 2, staff photographs; slides 26-31 and 38-41, incremental builds of 32 and 42; slides 59 and 64, QR codes; slide 22, a logo; and slides 10, 16, 18, 43, 50, 56, 57, 58 and 62, whose text, code, tables and equations are transcribed exactly below."
---

# Lecture 1 — Deep Learning by Prediction: Intro: slide-by-slide

Text and figures of the Stanford CS312 "Deep Learning Alchemy" (Fall 2026) Lecture 1 deck, by Tatsunori Hashimoto and Suhas Kotha, transcribed from the page images of the PDF. Cite these as "slide N", which is PDF page N. Diagrams, photographs, screenshots and plots are described in prose since the KB is read as text. Printed typos are kept as printed.

Companion pages: [wiki page for this lecture](../../wiki/01-intro-deep-learning-by-prediction.md) · [transcript](../transcripts/01-intro-deep-learning-by-prediction.md)

## Contents

| Slides | Section |
| ------ | ------- |
| 1–3 | Title, teaching staff, deep learning everywhere |
| 4–8 | Why "alchemy": new intuitions, brittle phenomena, chaotic training, how to teach it |
| 9–13 | Learning by prediction: the course's view, an example problem, what gets predicted |
| 14–24 | Logistics: assignments, quizzes, tutorials, compute, waitlist, who the class is for |
| 25–32 | Setting of the class: the deep learning pipeline and the focus on training |
| 33–37 | Types of training and why pre-training of language models |
| 38–42 | Cartoon of pre-training: data, architecture, objective, optimization |
| 43–47 | The class testbed: default recipe, objective, architecture, optimization, data |
| 48–54 | Experiment walkthrough: learning rate runs, assignment problem, component ablations, residual variants |
| 55–63 | Pop quiz: two example questions, answers and commentary |
| 64 | Closing |

---

## Slide 1 — Deep learning alchemy

Title page, white text on a dark grey background:

Deep learning alchemy

CS312

## Slide 2 — Teaching staff

A row of four portrait photographs, each captioned with a printed name, in this order from left to right:

- Suhas Kotha
- Tatsunori Hashimoto
- Kaiyue Wen
- Tristan Thrush

Bottom: (Note: this course is recorded by CGOE and recordings will be uploaded publicly)

## Slide 3 — Deep Learning Everywhere

![Slide 3 — Deep Learning Everywhere](../images/01-intro-deep-learning-by-prediction/slide-3.jpg)

Many domains (and settings), but deep learning in all of them

Four images in a row, each with a caption below:

- "LLMs": a diagram with a box labelled "GPT-2" (with the OpenAI logo). A row of input cells labelled "Input" reads "recite", "the", "first", "law" (green cells) and a dollar sign (blue cell), followed by empty cells. An arrow points up from the input row to the GPT-2 box, and another from the box up to a row of empty cells labelled "Output".
- "Waymo": a photograph of light blue vehicles with roof-mounted sensors, the front one marked "WAYMO".
- "AlphaFold": a graphic with the text "AlphaFold Accelerating breakthroughs in biology with AI" next to a 3D ribbon rendering of a protein (blue) bound to a double helix (green).
- "AlphaGo": a photograph of two people seated on opposite sides of a Go board, with a sign in front reading "AlphaGo" (above a United Kingdom flag) and "Lee Sedol" (above a South Korean flag).

## Slide 4 — On the unreasonable effectiveness of deep learning

![Slide 4 — On the unreasonable effectiveness of deep learning](../images/01-intro-deep-learning-by-prediction/slide-4.jpg)

Left heading: Pre-deep learning intuition..

Right heading: Post-deep learning phenomena

Bottom: We need new intuitions for deep learning

**Left figure** (schematic chart, no numeric ticks). x axis "Model Complexity", y axis "Error". A vertical dotted line is labelled "Optimum Model Complexity". Three curves:

- Black, "Total Error": U-shaped, high at low complexity, minimum at the dotted line, high again at high complexity.
- Dark red, "Bias²": starts high and decreases toward a low flat level.
- Teal, "Variance": starts low and flat, then rises steeply at high complexity.

The red and teal curves cross just to the right of the dotted line.

**Right figure** (schematic chart, no numeric ticks). x axis "Capacity of $\mathcal{H}$", y axis "Risk". A vertical dotted line marks the "interpolation threshold"; left of it is labelled "under-parameterized" and "“classical” regime", right of it "over-parameterized" and "“modern” interpolating regime". Two curves:

- Solid black, "Test risk": falls, reaches a minimum, rises to a sharp peak at the interpolation threshold, then falls again toward a low level.
- Dashed black, "Training risk": falls steadily, reaches zero at the interpolation threshold and stays at zero.

## Slide 5 — … and these phenomena are brittle!

![Slide 5 — … and these phenomena are brittle!](../images/01-intro-deep-learning-by-prediction/slide-5.jpg)

Even this might be false if we properly tune the hyperparameters. Our theories of deep learning still requires empirical know-how, and we are still unsure when our cute mental models lead us astray

**Chart** titled "Regularized parameter scaling". x axis "Parameter count", log scale (ticks 150M, 300M, 600M, 1.4B); y axis "Loss", linear, ticks 3.45 to 3.85 in steps of 0.05. Two data series (values read from the chart, approximate):

| Series | 150M | 300M | 600M | 1.4B |
| ------ | ---- | ---- | ---- | ---- |
| Red solid line with dots, "Epoched recipe" | 3.84 | 3.79 | 3.75 | 3.76 |
| Purple dashed curve with dots, "Regularized recipe (Fit: 0.05/N^1.02 + 3.43)" | 3.75 | 3.59 | 3.51 | 3.46 |

The red series falls until 600M and then rises slightly at 1.4B; the purple one falls throughout.

## Slide 6 — Other examples of “new” intuitions..

![Slide 6 — Other examples of “new” intuitions..](../images/01-intro-deep-learning-by-prediction/slide-6.jpg)

Left heading: “Ideal” convex intuition

Right heading: Deep learning training reality

Bottom: Highly chaotic training

**Left figure** (credited "SCALER Topics"): three panels, each a convex curve with axes $f(\theta)$ and $\theta$, a starting point and red arrows for gradient steps.

- "Too low": many tiny steps down one side. Caption: "A small learning rate requires many updates before reaching the minimum point"
- "Just right": a few steps reaching the bottom. Caption: "The optimal learning rate swiftly reaches the minimum point"
- "Too high": long arrows bouncing from one wall of the curve to the other, climbing higher. Caption: "Too large of a learning rate causes drastic updates which leads to divergent behaviors"

**Right figure, left part:** an aerial photograph of a river valley with an overlaid path. Blue dots are joined by blue arrows that zig-zag from one valley wall to the other (four dots, three arrows), labelled "Stable". The last blue dot is labelled $w$; from it a wavy teal arrow labelled "Decay" runs down to a teal dot near the river, from which a short blue line continues off the bottom.

**Right figure, right part,** captioned "(b) Gradient Descent Dynamics": a contour plot (blue shading, with an unlabelled colour bar) with x axis $x_1$ (ticks 0 to 6) and y axis $x_2$ (ticks -1.0 to 1.5), linear. Two point series:

- Red, "GD Iterates $w_\eta(k)$": at first jumps back and forth across a sine-shaped valley (between about $x_2 = 0$ and $1.0$ for $x_1$ below about 1.3), then settles onto it and follows it, peaking at 1.0 near $x_1 = 1.7$, bottoming at -1.0 near $x_1 = 4.8$ and rising to about 0 near $x_1 = 6.3$.
- Blue, "Projections $x(T_0 + \tilde{t})$": points on the sine-shaped curve from about $(0.3, 0.25)$ to about $(1.3, 0.95)$; further along a thin blue line continues under the red points.

An inset plots "Progress" against "Steps $k$" (no ticks) with two lines, blue (labelled $T_0 + \tilde{t}$ in the legend) and red (labelled $\eta k$ in the legend), which rise almost linearly and nearly parallel, the blue slightly above the red.

## Slide 7 — Alchemy

![Slide 7 — Alchemy](../images/01-intro-deep-learning-by-prediction/slide-7.jpg)

No general theory of deep learning (yet). Intuition and trial-and-error dominate.

Teaching (and research) often does not reflect this reality

**Left image:** a video still of a speaker standing on a stage, with the on-screen caption "Simple experiments, simple theorems are the building blocks" and the label "Ali Rahimi - NIPS 2017 Test-of-Time Award presentation".

**Right images:** two screenshots of a paper. The first is its title block: "GLU Variants Improve Transformer", "Noam Shazeer", "Google", "noam@google.com", "February 14, 2020". The second is its conclusion, headed "4 Conclusions": "We have extended the GLU family of layers and proposed their use in Transformer. In a transfer-learning setup, the new variants seem to produce better perplexities for the de-noising objective used in pre-training, as well as better results on many downstream language-understanding tasks. These architectures are simple to implement, and have no apparent computational drawbacks. We offer no explanation as to why these architectures seem to work; we attribute their success, as all else, to divine benevolence."

## Slide 8 — Embracing the alchemy

What is the right way to teach (and understand) deep learning in 2026?

We think there are “wrong” ways

- Deep learning with “classical” theory (convex opt, uniform generalization)
- Reading and memorizing phenomena (these are often brittle!)
- Project based learning (the only one doing learning is claude)

## Slide 9 — Our view

Reliably predicting the outcome of experiments leads to understanding

**This class itself is an experiment!** Based on two ideas..

- Understanding requires interaction and mastery
- Prediction forces you to experiment and build your own ‘world model’

## Slide 10 — Example prediction problem

**From the website (Difficulty Hard):** We train the default 8 layer transformer as well as a variant where instead of having the residual connection come from the previous layer, we take 0.5 contribution from the previous layer and 0.5 contribution from two layers before (except for the first layer). For each method, we take the best loss over six learning rates {10−4, 3 × 10−4, 10−3, 3 × 10−3, 10−2, 3 × 10−2}. What is your prediction of the loss difference between each method (Lmixed residual − Ldefault)?

(The slide prints the exponents and subscripts flat, as above: "10−4" is printed where the power of ten $10^{-4}$ would normally be set with a superscript.)

Bottom left: a screenshot of a collapsible panel titled "Core diff" holding a code diff (removed line in red, added lines in green):

```diff
@@ -34,3 +34,9 @@ Transformer.forward
 x_two_back = None
 for i, block in enumerate(self.blocks):
-    x = block(x)
+    update = block.update(x)
+    residual = (
+        x if i == 0
+        else 0.5 * x + 0.5 * x_two_back
+    )
+    x_two_back, x = x, residual + update
```

## Slide 11 — Why prediction?

![Slide 11 — Why prediction?](../images/01-intro-deep-learning-by-prediction/slide-11.jpg)

Prediction is central to science!

**Left:** a painted portrait with gold lettering reading "Ioannis Keppleri, Mathematici Cæsarei hanc Imaginem, Argentoratensi Bibliothecæ. Consecr. Matthias Berneggervs M.DC.XXVII." Caption: Early astronomy based on predictions of eclipses and other phenomena

**Right:** a diagram of light bending around the Sun. Text in it: "Einstein’s general theory of relativity suggests that the sun’s gravity bends the path of light from distant stars. It’s a testable prediction, but only during a total solar eclipse. The eclipse of 1919 fit the bill nicely." A white dot labelled "Earth" is at left, a dark disc with a corona labelled "Sun" in the middle. A line labelled "Path of starlight" runs from a star labelled "Actual location of star" (lower right), bends just above the Sun and reaches Earth; the straight extension of the line from Earth past the Sun leads up to a star labelled "Apparent location of star". Caption: Eddington’s experiments on relativity

## Slide 12 — Why prediction?

![Slide 12 — Why prediction?](../images/01-intro-deep-learning-by-prediction/slide-12.jpg)

Prediction is central to machine learning!

**Left:** a screenshot titled "ImageNet Leaderboard", credited "@PapersWithCode", with a timeline bar from 2012 to 2019 and "Date: 2019-07-23":

| Rank | Top 1 Accuracy | Model | Date |
| ---- | -------------- | ----- | ---- |
| #1 | 86.4% | FixResNeXt-101 32×48d | 2019-06-14 |
| #2 | 85.4% | ResNeXt-101 32×48d | 2018-05-02 |
| #3 | 85.1% | ResNeXt-101 32×32d | 2018-05-02 |
| #4 | 84.4% | EfficientNet | 2019-05-28 |
| #5 | 84.3% | GPIPE | 2018-11-16 |
| #6 | 84.2% | ResNeXt-101 32×16d | 2018-05-02 |
| #7 | 83.9% | AmoebaNet-A | 2018-02-05 |
| #8 | 83.7% | FixPNASNet-5 | 2019-06-14 |
| #9 | 83.6% | MultiGrain PNASNet | 2019-02-14 |
| #10 | 83% | MultiGrain SENet154 | 2019-02-14 |

**Right:** a language-modeling illustration: the phrase "the students opened their ______" with blue arrows from the blank to four blue bubbles: "books", "laptops", "exams", "minds".

Bottom:

Much like language modeling, you’ll be asked to (pre) train however you want (in assignments)

And then, you’ll be tested on your ability to predict the behavior of a complex system

## Slide 13 — What do we predict?

![Slide 13 — What do we predict?](../images/01-intro-deep-learning-by-prediction/slide-13.jpg)

We want you to have a ‘world model’ for deep learning

Diagram. On the left a list of inputs: "Optimizer", "Architecture", "Data", "Loss (and more)". A white arrow points from them to a black box (a cube) labelled "“Deep learning”". A second arrow points from the box to the right, to "Performance (loss)" and a small loss plot. Below the box is an icon of a multimeter with two probes, with an arrow from it to "Internal metrics (activations, norms)".

**Loss plot** titled "model loss": x axis "epoch" (0 to about 420, ticks every 100), y axis "loss", linear (ticks 10, 20, 30, 40, 50). Two series:

- Blue, "train": starts near 50, drops steeply to about 20 by epoch 30, then oscillates noisily between about 11 and 18, ending near 14.
- Orange, "test": starts near 22, falls to about 12 by epoch 25, then oscillates between about 4 and 13, ending near 12; it lies mostly below the train curve.

## Slide 14 — Logistics (Assignments)

**Core topics: 7 Assignments**

1. Basic deep learning skills (Hyperparams, debugging, etc)
2. Optimization 1 (Scaling, invariants, hyperparameters)
3. Optimization 2 (Sharpness, chaos)
4. Architecture 1 (Representation, model capacity)
5. Architecture 2 (Stability and signal propagation)
6. Generalization (Data efficiency)
7. Exotic (Chef’s choice)

Assignments are most of the work, but they count for (basically) zero percent.

We are calibrated for 5 units, so >= 15 hrs per week.

## Slide 15 — Logistics (Assignments)

**Why are assignments 0% of the grade?**

- Many of you will claude code it. At best this is useless, at worst unfair.
- This lets us have a permissive AI policy (do whatever you want)

**Why do the assignments if it’s 0% of the grade?**

- They are quiz prep (and quizzes are 85% of the grade)
- You cannot get quiz partial credit without citing your assignments
- Tutorials will test your understanding in person

## Slide 16 — Logistics (Assignment - bonus)

The one exception is the “bonus question”

A screenshot from an assignment handout (purple headings; the problem is in a purple-bordered box):

> **Optional exploration**
>
> To explore the topics in this assignment more broadly, construct your own prediction problem. This final exercise is not related to a quiz question, but can lead to bonus points on the quiz.
>
> **Problem 9: Your own prediction problem**
>
> You have now explored the phenomena in this assignment thoroughly, and may have found unexpected or surprising phenomena. We would like to help make better, more interesting quizzes based on your insights.
>
> Include the following in your exploration:
>
> (a) A question writeup, similar to the sample questions in this assignment. Answers should be objectively checkable based on the execution of a piece of code (ideally, multiple choice or numerical prediction).
>
> (b) A code diff and executable code which resolves to an answer in the question (e.g. prints the loss). The code diff should be compact (<100 lines of code)
>
> Aim for a fair, novel question: its outcome should be possible to reason about using the assignment, while testing an insight beyond the supplied examples. Course staff may use interesting questions in a future quiz.

We expect to use 0-2 quiz question per quiz from students. Bonus points for being selected *and for difficulty*

## Slide 17 — Logistics (Quizzes)

We have 7 quizzes, one for each assignment

- Quizzes happen roughly every 1.5 weeks (except the first one, in 1 week).
- Each quiz is a series of “prediction problems”
  - Every question comes with a diff that *fully specifies a run and metrics*
  - There is a objective answer to each question that can be mechanically graded
- Partial credit
  - You can “cite” your assignment in your quiz rationale. Citations to valid assignment experiments get up to 75% of the points back.
  - You *cannot* bring in your assignments to the quiz. You need to know what you ran.

AI use disclosure: we will use LLMs for mechanical aspects of grading (e.g. matching quiz rationales to assignments)

## Slide 18 — Problem difficulty

Quiz questions have varying difficulty

- **Easy**: If you did the assignment, and memorized the runs, you would get these
- **Medium**: If you follow guided, open-ended extrapolations, you would get these
- **Hard**: If you follow guided extrapolations + have intuition, you would get partial credit

On the left, a screenshot of two example quiz questions:

> **Example Quiz Question (Difficulty Easy)**: We train each of the following depth-8 transformer variants using the same training recipe and hyperparameters. Rank the variants from lowest to highest final validation loss. Use <, >, or = between the letters; use = when the losses are within 0.01.
>
> A. Baseline
> B. No prenorm
> C. No residual
> D. No MLP
> E. No attention
> F. No positional embeddings
>
> (collapsed panels in purple: "No prenorm diff", "No residual diff", "No MLP diff", "No attention diff", "No positional embeddings diff")
>
> **Example Quiz Question (Difficulty Hard)**: We train the default 8 layer transformer as well as a variant where instead of having the residual connection come from the previous layer, we take 0.5 contribution from the previous layer and 0.5 contribution from two layers before (except for the first layer). For each method, we take the best loss over six learning rates $\lbrace 10^{-4}, 3 \times 10^{-4}, 10^{-3}, 3 \times 10^{-3}, 10^{-2}, 3 \times 10^{-2} \rbrace$. What is your prediction of the loss difference between each method ($L_{\text{mixed residual}} - L_{\text{default}}$)?
>
> (collapsed panel in purple: "Core diff")

## Slide 19 — Logistics (Quizzes)

**How can I prepare for the quiz / how does the partial credit work?**

- Run a broad range of experiments incl basic ones (so you can cite them)
- Understand and digest the experiments so you know what you’re citing
- Come to tutorials prepared (do assignment, think about quiz solution)

**7x 40 minute Quizzes is alot!**

- Yes, but this also means each question is lower stakes and gets averaged out
- Also, assignments are already ‘quiz prep’ - no extra time expected or required

## Slide 20 — Logistics (Quizzes)

![Slide 20 — Logistics (Quizzes)](../images/01-intro-deep-learning-by-prediction/slide-20.jpg)

**Isnt it unfair to predict arbitrary experiments? Why do i care if the loss is 3.1234…**

- We will pick outcome metrics that are relevant
- We view the whole class doing badly as our failure
- But also, the real world is unfair: your experiments depend on your prediction

Three charts in a row, captioned from left to right "Is this a stable run?", "Will orange beat blue?", "Is my baseline reasonable?"

Bottom, in yellow bold: Note: don’t overfit to our setting! We want to teach you a process and mindset

**Chart 1** ("Is this a stable run?"): x axis "Optimizer step" (ticks 0 to 8000), y axis "Residual-stream RMS", log scale $10^0$ to $10^6$. Three series, each a line with dots: blue "Layer 1", orange "Layer 3", green "Layer 6". Values are approximate, read from the chart:

| Optimizer step (approx.) | Layer 1 (blue) | Layer 3 (orange) | Layer 6 (green) |
| ------ | ------ | ------ | ------ |
| 0 | 0.6 | 1.5 | 2.3 |
| just after 0 | 5e4 | 5e4 | 5e4 |
| 100 | 4e5 | 5e5 | 5e5 |
| 470 | 1e5 | 1.4e5 | 1.5e5 |
| 940 | 7e4 | 8e4 | 9e4 |
| 2350 | 5e4 | 5e4 | 5e4 |
| 4700 | 1.1e4 | 1.7e4 | 1.7e4 |
| 7000 | 5.5e3 | 5.7e3 | 4.5e3 |
| 8400 | 5.3e3 | 5.6e3 | 3.3e3 |
| 9400 | 4.7e3 | 4.9e3 | 3.0e3 |

All three shoot up by more than five orders of magnitude at the very start, peak near step 100, then decay steadily and level off.

**Chart 2** ("Will orange beat blue?"): x axis "Depth (width = 64 × depth)" (ticks 4, 5, 6, 8, 10), y axis "Validation loss", linear (ticks 3.50 to 4.75 in steps of 0.25). Two series, each with dots at depths 4, 5, 6 and a dashed fitted curve extending to 10 (values approximate):

- Blue, "Context 1024": 3.42 at 4, 3.37 at 5, 3.37 at 6; the curve flattens at about 3.36 out to 10.
- Orange, "Context grows with depth": 4.85 at 4, 3.81 at 5, 3.55 at 6; the curve keeps falling to about 3.44 at 8 and 3.42 at 10, staying above the blue one.

**Chart 3** ("Is my baseline reasonable?"): titled "Final Loss", x axis "Learning rate" (log; 1e-04, 3e-04, 1e-03, 3e-03, 1e-02, 3e-02), y axis "Final validation loss", linear (ticks 2.9 to 3.5). One series: points joined by a grey line, coloured by learning rate from purple (1e-04) to light blue (3e-02), with a colour bar labelled "Learning rate". A red ring marks the best point, legend "best: 3e-03". Printed values:

| Learning rate | 1e-04 | 3e-04 | 1e-03 | 3e-03 | 1e-02 | 3e-02 |
| ------------- | ----- | ----- | ----- | ----- | ----- | ----- |
| Final validation loss | 3.483 | 3.148 | 2.977 | 2.928 | 2.951 | 3.027 |

## Slide 21 — Logistics (Tutorials)

**Tutorials are 30 minute, in-person discussions.**

- 4 students, 1 instructor/CA
- Starts week 3 (past add/drop)
  - We will plan scheduling/groups in week 2-3
- Discuss previous assignment (and quiz)
- 15% of grade. Graded loosely on fail/low pass/high pass.
  - Fail: clearly did not do the assignment (or just ran claude code)
  - Low pass: understands the basics of what was run and why
  - High pass: demonstrates some level of generalization on assignment concepts
- If everyone does the assignment, this is just fun small group ML chats.

## Slide 22 — Logistics (Compute)

Compute generously sponsored by Modal (shown as the Modal logo: two green blocks and the word "Modal")

Send us your stanford email - we will set you up for the class

We will send out slack, modal, code, and first assignment by tonight

Use common sense, DO NOT USE CLASS CREDITS FOR RESEARCH

- We have monitoring instrumentation
- We will refer you to OCS for honor code violations

## Slide 23 — Logistics (waitlist)

We are aware that demand for this class is high and we’re maxed on waitlist.

If you want to take this course..

- If you’re a graduating senior, fill out the google form
- Stay in the course, take the quizzes and do assignments (ask us for compute)
- If you can’t join the waitlist, we will have a waitlistwaitlist.

Sorry for the capacity issues! We are doing our best.

## Slide 24 — Who is this class for?

Two columns.

Pros:

- Learn ‘deep learning intuition’
- Learn via hands-on experiments
- Hear about cutting edge deep learning empirics
- Small group tutorials with expert instruction staff
- Feeling of mastery in a very specific small LM setting

Cons:

- This is a new course (and LM centric)!
- This is a very experimental course!
- There are alot of long exams!
  - Some questions will feel unfair
- You will learn about a very niche, small model.
- This is not a basic course
  - (I will not teach you backprop)
- We may lower your GPA

Bottom:

We think this is a fun experiment in a new way to teach ‘alchemy’

If you also think this might be fun, this is a good course for you.

## Slide 25 — Setting of this class

Section title slide:

Setting of this class

(what aspects of deep learning are we studying?)

## Slide 26 — Deep learning pipeline in practice

Title only; the body is empty. It is the first step of an incremental build that continues on slides 27–31.

## Slide 27 — Deep learning pipeline in practice

Build of the previous slide; adds the first box of a pipeline diagram.

Purple box:

- Specify task (detect cancer in patients)

## Slide 28 — Deep learning pipeline in practice

Build of the previous slide; adds the second box, with a curved purple arrow running from the first box down to it.

Purple boxes, top to bottom:

- Specify task (detect cancer in patients)
- Curate data (collect X-rays from patients)

## Slide 29 — Deep learning pipeline in practice

Build of the previous slide; adds the third box, with a curved arrow from the second to it.

Purple boxes joined top to bottom by curved arrows:

- Specify task (detect cancer in patients)
- Curate data (collect X-rays from patients)
- Train model (train a classifier to predict diagnosis)

## Slide 30 — Deep learning pipeline in practice

Build of the previous slide; adds the fourth box, with a curved arrow from the third to it.

Purple boxes joined top to bottom by curved arrows:

- Specify task (detect cancer in patients)
- Curate data (collect X-rays from patients)
- Train model (train a classifier to predict diagnosis)
- Evaluate model (measure error on different groups)

## Slide 31 — Deep learning pipeline in practice

Build of the previous slide; adds the fifth box, with a curved arrow from the fourth to it.

Purple boxes joined top to bottom by curved arrows:

- Specify task (detect cancer in patients)
- Curate data (collect X-rays from patients)
- Train model (train a classifier to predict diagnosis)
- Evaluate model (measure error on different groups)
- Deploy model (add workflow to doctor software)

## Slide 32 — This class focuses on understanding training

![Slide 32 — This class focuses on understanding training](../images/01-intro-deep-learning-by-prediction/slide-32.png)

The same five-box pipeline with a new title; the "Train model" box is now highlighted in teal, the other four stay purple, and curved purple arrows run from each box to the next.

- Specify task (detect cancer in patients)
- Curate data (collect X-rays from patients)
- Train model (train a classifier to predict diagnosis) (highlighted)
- Evaluate model (measure error on different groups)
- Deploy model (add workflow to doctor software)

Text at the right:

Not necessarily the most important

Instructors find it pretty interesting and fun

## Slide 33 — Different types of training

Pre-training

Fine-tuning

Reinforcement learning

Alignment

Contrastive learning

RLHF

Most of this class focuses on pre-training

## Slide 34 — Goal of pre-training

The goal of pre-training is to imitate a given data distribution (e.g. the internet).

## Slide 35 — Goal of pre-training

![Slide 35 — Goal of pre-training](../images/01-intro-deep-learning-by-prediction/slide-35.jpg)

Build of the previous slide; adds a second sentence and three figures.

The goal of pre-training is to imitate a given data distribution (e.g. the internet). The last few years have found that minimizing pre-training loss leads to models that can be rapidly adapted to downstream tasks

Three figures with italic captions, followed at the far right by four scattered question marks:

- *GPT-3 level pre-training unlocked in-context learning*
- *Anthropic’s stronger base models benefited more from alignment*
- *Better pre-trained chess models led to exponentially faster RL*

**Figure 1:** a numbered list of six translation examples with a long downward blue arrow labelled "In-context learning": "thanks => merci", "hello => bonjour", "mint => menthe", "wall => mur", "otter => loutre", "bread => pain".

**Figure 2,** chart titled "Mean Zero-Shot Accuracy": x axis "Number of Parameters" (log, $10^7$ to $10^{10}$ labelled), y axis "Mean Eval Acc", linear (0.2 to 0.6). Two series (values approximate):

| Parameters (approx.) | $1.3 \times 10^7$ | $4.2 \times 10^7$ | $2 \times 10^8$ | $8 \times 10^8$ | $2.7 \times 10^9$ | $1.3 \times 10^{10}$ | $5.2 \times 10^{10}$ |
| ------ | ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| Blue, "Plain Language Model" | 0.22 | 0.24 | 0.28 | 0.32 | 0.36 | 0.49 | 0.61 |
| Orange, "RLHF" | 0.19 | 0.19 | 0.25 | 0.32 | 0.35 | 0.50 | 0.63 |

The orange line is below the blue one for small models and above it for the two largest.

**Figure 3,** chart titled "20M − Pass@1": x axis "Total Compute (Log-scale FLOPs)" (log, $10^{17}$ to $10^{19}$), y axis "Pass@k (%)", linear (ticks 10 to 40). There is no legend. A thick dark curve rises from about 3% at $7 \times 10^{16}$ to about 32% near $7 \times 10^{18}$, its dots shading from black through purple to crimson as compute grows. Branch curves in the same colour ramp start at open circles lower down (nine open circles after the black starting one, at increasing compute and between about 4% and 11%). The earlier branches rise gently and run below the thick curve; the later ones shoot up almost vertically from about 10% toward it, and the last one reaches about 32% near $9 \times 10^{18}$. Printed labels with leader lines along the thick curve, from left to right: 5%, 18%, 23%, 24%, 35%, 32%, 31%.

## Slide 36 — Why does this class study pre-training

1. Validation loss is predictive of downstream utility with relatively little noise
2. Pre-training can be studied at small scale due to scaling laws (runs at small scale can predict the results of large scale experiments)
3. Pre-training is easier to reason about since all training starts from scratch

## Slide 37 — Pre-training language models

Since pre-training is most established for language models, this will be the settings for the first four assignments following standard practices

It is okay if you don’t recognize all the terms we’re going to discuss! On Wednesday 9/23, 5-7 PM, we will be hosting a supplementary lecture introducing basic concepts in deep learning and language modeling, following the LLMs 101 handout on the website (planning on being recorded). Will be direct/dry compared to the rest of this class

## Slide 38 — Cartoon of pre-training

Four main parts when specifying a deep learning algorithm

Diagram, first step of an incremental build: a single large purple box at the right labelled "Model with parameters theta".

## Slide 39 — Cartoon of pre-training

Build of the previous slide; the text changes and a teal "Input" box is added below the model, with a white arrow pointing up from it into the model.

<u>Data</u> specifies a distribution over inputs to the model (e.g. internet text)

Diagram, bottom to top: "Input" (teal, highlighted) → "Model with parameters theta" (purple).

## Slide 40 — Cartoon of pre-training

Build of the previous slide; adds a "Prediction" box above the model, with an arrow from the model up to it.

<u>Data</u> specifies a distribution over inputs to the model (e.g. internet text)

<u>Architecture</u> specifies how theta maps to a model prediction (e.g. transformer produces log likelihoods)

Diagram, bottom to top with white arrows: "Input" (now purple) → "Model with parameters theta" (now highlighted in teal) → "Prediction" (teal).

## Slide 41 — Cartoon of pre-training

Build of the previous slide; adds a "Loss" box above "Prediction" and the Objective paragraph.

<u>Data</u> specifies a distribution over inputs to the model (e.g. internet text)

<u>Architecture</u> specifies how theta maps to a model prediction (e.g. transformer produces log likelihoods)

<u>Objective</u> specifies error of theta via the loss function (e.g. cross-entropy loss on predicted likelihoods)

Diagram, bottom to top with white arrows: "Input" (purple) → "Model with parameters theta" (purple) → "Prediction" (teal) → "Loss" (teal).

## Slide 42 — Cartoon of pre-training

![Slide 42 — Cartoon of pre-training](../images/01-intro-deep-learning-by-prediction/slide-42.png)

Build of the previous slide; adds the Optimization paragraph and a long curved white arrow from "Loss" back down into the model box.

<u>Data</u> specifies a distribution over inputs to the model (e.g. internet text)

<u>Architecture</u> specifies how theta maps to a model prediction (e.g. transformer produces log likelihoods)

<u>Objective</u> specifies error of theta via the loss function (e.g. cross-entropy loss on predicted likelihoods)

<u>Optimization</u> specifies how the model should update itself based on its loss (e.g. gradient descent on cross-entropy loss)

Diagram, bottom to top with white arrows: "Input" (purple) → "Model with parameters theta" (teal) → "Prediction" (purple) → "Loss" (teal), plus the feedback arrow "Loss" → "Model with parameters theta".

## Slide 43 — Experiments in this class

We have developed a simple small scale testbed with a default training recipe that you will all become very familiar with

Reflects many aspects of large scale deep learning while differing in others

The default run has ~35M parameters and 600M tokens, takes ~10 minutes on 1 H100 GPU, costs 0.50 dollars on Modal

(The slide prints the cost with a dollar sign before 0.50.)

On the right, a screenshot of a hyperparameter table with four sections:

| Hyperparameter | Default | Notes |
| -------------- | ------- | ----- |
| **Optimizer** | | |
| `learning_rate` | 0.003 | peak learning rate |
| `optimizer_name` | `adamw` | `adamw` or `sgd` |
| `beta1` | 0.9 | Adam $\beta_1$ (momentum) |
| `beta2` | 0.95 | Adam $\beta_2$ |
| `lr_schedule` | `linear` | `linear`, `cos`, `constant`, `wsd<frac>` (e.g. `wsd0.2`: stable then linear decay over the last 20%) |
| `warmup_percent` | 0.01 | linear warmup, as a fraction of total steps |
| `weight_decay` | 0.1 | masked: no decay on embeddings, norms, or biases |
| `grad_norm` | 1.0 | gradient-clipping threshold; set to `None` to disable |
| **Data** | | |
| `num_train_sequences` | 600,000 | training horizon; each sequence is 1024 tokens |
| `num_epochs` | 1.0 | fractional values allowed, > 1 repeats data |
| `batch_size` | 64 | sequences per optimizer step |
| context length | 1024 | fixed by the preprocessed dataset |
| `data_seed` | 42 | shuffle order of training sequences |
| **Model** | | |
| depth (`d4`–`d18`) | `d8` | built-in ladder: layers = depth, hidden = 64·depth, heads = hidden/64, MLP = 3.5× hidden, `head_dim`=64, `vocab_size`=4096, context length 1024. Custom `LMConfig`s can override these choices. |
| `qk_norm` | true | normalize queries and keys before attention dot products |
| `tie_word_embeddings` | false | share input and output embedding weights when true |
| `model_seed` | 42 | initialization randomness |
| `dropout` | 0.0 | shared attention and residual-branch dropout probability |
| **Systems** | | |
| `num_micro_batches` | 1 | gradient accumulation chunks per optimizer step; usually only needed above batch size 256 |
| `deterministic` | false | request deterministic PyTorch behavior when possible |
| `precision` | `mp` | `mp`, `bf16`, or `fp32` |

## Slide 44 — Default objective

Our model $Q_\theta$ predicts the likelihood of a sequence x from ground-truth distribution P. We will use auto-regressive models $Q_\theta$, which represent

$$Q_\theta(x) = \Pi_i \thinspace Q_\theta(x_i \mid x_{\lt i})$$

We measure $Q_\theta$’s error via cross-entropy loss $L(\theta)$, or the negative log likelihood assigned by $Q_\theta$ to real samples (often a held-out validation set)

$$L(\theta) = \mathbb{E}_ {x \sim P} [- \log Q_\theta(x)] = \mathbb{E}_ {x \sim P} [- \sum_i \log Q_\theta(x_i \mid x_{\lt i})]$$

We then normalize by the sequence length to measure loss per token. We want the loss to be as low as possible.

## Slide 45 — Default architecture

![Slide 45 — Default architecture](../images/01-intro-deep-learning-by-prediction/slide-45.png)

We will be using a Llama-style architecture with 8 layers

- Embedding layer
- 8 layers, each consisting of
  - Attention (with RoPE positional embeddings and QK norm)
  - MLP (with SwiGLU activation)
  - Residual connections and prenorm
- Unembedding layer with softmax

We typically train deeper models with a fixed aspect ratio

This architecture will process sequences of length 1024

Diagram on the right, read bottom to top: a teal box "Input tokens"; a purple trapezoid "Embedding" (narrowing upward, wide at the bottom); a purple block marked "8x" containing, on the left, a tall upward arrow labelled "Residual stream" and, on the right, a stack of boxes from bottom to top "RMS norm", "Attention", "RMS norm", "MLP"; a purple trapezoid "Unembedding" (widening upward); and a teal box "Next token probabilities". No arrows are drawn between the separate blocks.

## Slide 46 — Default optimization

![Slide 46 — Default optimization](../images/01-intro-deep-learning-by-prediction/slide-46.jpg)

We optimize our models using stochastic gradient descent

Minibatch training with batch size 64 and the AdamW optimizer

We schedule the learning rate α to quickly warm up and linearly decay for the rest. We improve stability via weight decay and gradient clipping

**Schematic** on the right: x axis $\theta$, y axis $L(\theta)$, no ticks. One white non-convex curve: it falls to a deep minimum, rises to a local peak, falls to a shallower minimum and then climbs steeply. A purple dot labelled $\theta_t$ sits on the steep right-hand part; a thick white arrow points from it down and to the left. A second, unlabelled purple dot sits on the curve lower down, near the shallow minimum. Under the arrow:

$$\theta_{t+1} = \theta_t - \alpha \nabla_\theta L(\theta)$$

Bottom right: Disclaimer: do not trust schematic! You will build your own intuition in Opt 1 + 2

## Slide 47 — Default data (fixed)

![Slide 47 — Default data (fixed)](../images/01-intro-deep-learning-by-prediction/slide-47.jpg)

We will be using DCLM, data curated from internet web dumps. We will represent the text with 4096 discrete tokens. Following standard practice, we will take all the documents, concatenate them, and form 1024 token sequences representing natural data. Later in the class, we will switch to another data modality like DNA

**Figure** (screenshot of a paper figure), a left-to-right flow diagram (Sankey style). Caption: "Figure 4: **Construction of DCLM-BASELINE from DCLM-POOL.** Before this pipeline, we extracted DCLM-Pool from Common Crawl with `resiliparse`. Percentages are based on the total number of original documents."

A purple bar "DCLM-Pool (CommonCrawl)" is the source. Three stage headings: "Heuristic cleaning (Sections 4.1 & 4.2)" with "(Reproduction of RefinedWeb)", "Deduplication (4.3)" and "Model-based filtering (4.4)". Flows:

| From | To | Percentage of original documents |
| ---- | -- | -------------------------------- |
| DCLM-Pool | removed by URL filter | 0.8% |
| DCLM-Pool | removed by English filter | 50.8% |
| DCLM-Pool | removed by Other filters (e.g., Word-length, Ellipsis count, Stop words) | 9.0% |
| DCLM-Pool | removed by Page length filter | 7.9% |
| DCLM-Pool | removed by Repetition filter | 9.6% |
| DCLM-Pool | removed by Word removal ratio filter | 2.0% |
| DCLM-Pool | survives heuristic cleaning | 19.9% |
| after cleaning | removed by Bloom filter dedup | 6.2% |
| after cleaning | survives deduplication | 13.7% |
| after deduplication | removed by FastText filter | 12.3% |
| after deduplication | DCLM-Baseline | 1.4% |

## Slide 48 — Experiment walkthrough

Section title slide: Experiment walkthrough

## Slide 49 — Example runs

![Slide 49 — Example runs](../images/01-intro-deep-learning-by-prediction/slide-49.jpg)

Here is a default model trained for six different learning rates

**Left chart,** titled "Loss Trajectories": x axis "Optimizer step" (log; ticks 100, 300, 1k, 3k, 10k), y axis "Validation loss" (log; ticks 3, 4, 5, 6). Six series, legend title "LR", coloured from purple to light blue. All start at about step 94 and end at about step 9,400; values are approximate, the final values being the ones printed in the right chart.

- Dark purple, "1e-04": starts near 6.2, falls slowly and smoothly; highest at the end, 3.48.
- Purple, "3e-04": starts near 5.65, about 3.9 at step 1k, ends at 3.15.
- Violet-blue, "1e-03": starts near 5.2, about 3.55 at step 1k, ends at 2.98.
- Periwinkle, "3e-03": starts near 5.07, about 3.5 at step 1k; lowest throughout and at the end, 2.93.
- Light-medium blue, "1e-02": starts near 5.3, about 3.6 at step 1k, drops faster near the end to 2.95.
- Light blue, "3e-02": starts near 6.15, about 3.9 at step 1k, has a small spike near step 7k and then drops steeply to 3.03.

**Right chart,** titled "Final Loss": x axis "Learning rate" (log), y axis "Final validation loss", linear (2.9 to 3.5). One series of points joined by a grey line, coloured by a "Learning rate" colour bar (1e-04 purple to 3e-02 light blue); a red ring marks "best: 3e-03". Printed values:

| Learning rate | 1e-04 | 3e-04 | 1e-03 | 3e-03 | 1e-02 | 3e-02 |
| ------------- | ----- | ----- | ----- | ----- | ----- | ----- |
| Final validation loss | 3.483 | 3.148 | 2.977 | 2.928 | 2.951 | 3.027 |

## Slide 50 — Example assignment question

At the start of the unit, you will get an assignment suggesting exploration. Some parts will be more structured, whereas others will be more exploratory

A screenshot of an assignment problem in a purple-bordered box:

> **Problem 1: What does each transformer component contribute?**
>
> A transformer consists of many architectural components. In this assignment problem, we will determine the relative importance of each transformer component in its ability to both represent functions and optimize smoothly.
>
> (a) **Change one component at a time.** Start from the reference model and independently bypass the block prenorms, both residual connections in every block, the MLPs, attention, and rotary position encoding. Use the definitions on the following pages. Before running each comparison, write down a prediction and the information or computation that remains available to the modified model. Keep the data, training horizon, and optimization settings fixed. Plot the validation trajectories and report the final loss difference from the reference.
>
> (b) **Investigate the residual pathway.** Propose a different way to carry information across blocks, such as scaling a skip connection. Write its update rule and specify the treatment of the first block. Compare it with the reference using matched learning-rate searches.

## Slide 51 — Example exploration part (a)

![Slide 51 — Example exploration part (a)](../images/01-intro-deep-learning-by-prediction/slide-51.jpg)

Part (a) suggests I try training models while removing each component. Therefore, I launched 6 default runs while modifying each component and measure loss

**Left chart,** titled "One recipe: LR 0.003 for every method": x axis "Optimizer step" (log, $10^2$ to $10^4$), y axis "Validation loss", linear (ticks 3 to 7). Six legend entries: five curves and one lone marker (values approximate, final values as printed in the right chart):

- Purple, "A: Baseline": starts near 5.1, about 3.9 at step 375, about 3.5 at step 1,000, ends at 2.93 (lowest).
- Red with a cross, "B: No prenorm (non-finite final loss)": only a single cross near step 94 at about 7.6; no curve.
- Teal, "C: No residuals": flat from about 6.91 to 6.87.
- Green, "D: No MLP": starts near 5.3, about 3.75 at step 1,000, ends at 3.22.
- Orange, "E: No attention": nearly flat, from about 5.2 to 4.86.
- Blue, "F: No RoPE": starts near 5.2, stays higher until about step 400 (about 4.7), drops quickly, crosses the green curve near step 1,000 and ends at 3.07.

**Right chart,** titled "Fixed-LR comparison (no tuning)": x axis "Final validation loss", linear (2 to 7). One dot per method, in the matching colour, values printed; a dashed line separates the unranked method:

| Method | Final validation loss |
| ------ | --------------------- |
| A: Baseline | 2.9267 |
| F: No RoPE | 3.0671 |
| D: No MLP | 3.2199 |
| E: No attention | 4.8641 |
| C: No residuals | 6.8747 |
| B: No prenorm | Non-finite; not ranked |

## Slide 52 — Example report part (a)

![Slide 52 — Example report part (a)](../images/01-intro-deep-learning-by-prediction/slide-52.jpg)

In my report, I might add these plots as well as an explanation of what I ran

On the right, a screenshot of a sample report page:

> **Part (a): Start with the default learning rate**
>
> I trained the reference and each independent ablation using the same default recipe, including peak LR 0.003. This was six runs, not an LR sweep. The figure uses the full 600,000-sequence runs and their final evaluations; no alternative learning rates enter this comparison.
>
> (the two charts, see below)
>
> **Observation.** From lowest to highest finite final loss, the ordering is reference, no RoPE, no MLP, no attention, then no residuals. No prenorm becomes non-finite and is not assigned a finite rank. Its last finite evaluation is not substituted for the final loss; the cross on its trajectory shows a finite observation before numerical failure.
>
> **Interpretation.** The components have different effects under one shared recipe. Removing attention or both residuals produces much worse loss than removing RoPE or the MLP. The no-prenorm run raises a separate question about numerical stability and optimization, not just prediction quality.
>
> **Limitations and next steps.** I have only compared these methods at one LR. A learning rate that works for the reference need not work for an ablation. I would next test whether a smaller LR rescues no prenorm and whether the other methods prefer different LRs, giving each method the same search budget. Failure at one LR is not evidence of failure at all LRs. Repeating the runs with paired model/data seeds would help assess the reliability of smaller gaps.

The two charts in the report are the same as on slide 51, except that the labels carry no letters:

- Left, "One recipe: LR 0.003 for every method" (validation loss against optimizer step, log x): six legend entries, "Baseline" (purple), "No prenorm (non-finite final loss)" (red cross), "No residuals" (teal), "No MLP" (green), "No attention" (orange), "No RoPE" (blue). Curve shapes and values as on slide 51.
- Right, "Fixed-LR comparison (no tuning)": Baseline 2.9267, No RoPE 3.0671, No MLP 3.2199, No attention 4.8641, No residuals 6.8747, No prenorm "Non-finite; not ranked".

## Slide 53 — Example exploration part (b)

We need to understand the role of the residual connection in training. I designed the following eight runs to improve my understanding

- Scaling each skip connection by a fixed constant (0.5 or 2.0)
- Adding random gaussian noise to each (std 0.1 or 1.0)
- Ran each experiment at two learning rates (0.003 (default) and 0.03)

## Slide 54 — Example exploration part (b)

![Slide 54 — Example exploration part (b)](../images/01-intro-deep-learning-by-prediction/slide-54.jpg)

A screenshot with two charts side by side and a table below. Both charts: x axis "Optimizer step" (log, $10^2$ to $10^4$), y axis "Validation loss", linear (ticks 3.0 to 7.0 in steps of 0.5, labelled on the left chart and shared by the right). Each has five series: "Baseline" (purple), "Skip scale 0.5" (teal), "Skip scale 2" (green), "Gaussian noise, std 0.1" (light blue), "Gaussian noise, std 1" (orange). Values below are approximate.

**Left chart, "Peak LR 0.003":**

- Purple, Baseline: starts near 5.08, mostly hidden under the light blue curve, ends near 2.93.
- Teal, Skip scale 0.5: starts near 6.6, about 4.2 at step 1,000, ends near 3.23; clearly the highest throughout.
- Green, Skip scale 2: starts near 4.98, about 3.55 at step 1,000, ends near 2.95.
- Light blue, noise std 0.1: starts near 5.09, about 3.5 at step 1,000, ends near 2.93.
- Orange, noise std 1: starts near 5.32, about 3.55 at step 1,000, ends near 2.97.

**Right chart, "Peak LR 0.03":**

- Purple, Baseline: starts near 6.1, mostly hidden under the light blue curve, about 3.85 at step 1,000, ends near 3.02.
- Teal, Skip scale 0.5: starts near 6.85, about 4.3 at step 1,000, with two tall narrow spikes near steps 4,700 (to about 5.25) and 5,700 (to about 5.05), ends near 3.18.
- Green, Skip scale 2: starts near 5.52, about 3.8 at step 1,000, ends near 3.00.
- Light blue, noise std 0.1: starts near 6.12, about 3.9 at step 1,000, ends near 3.02.
- Orange, noise std 1: starts near 5.77, about 3.85 at step 1,000, ends near 3.00.

Table (values printed):

| Residual pathway | LR 0.003 | LR 0.03 |
| ---------------- | -------- | ------- |
| Baseline | 2.9267 | 3.0214 |
| Skip scale 0.5 | 3.2269 | 3.1752 |
| Skip scale 2 | 2.9500 | 2.9993 |
| Gaussian noise, std 0.1 | 2.9280 | 3.0206 |
| Gaussian noise, std 1 | 2.9662 | 3.0016 |

## Slide 55 — Pop quiz?!

Section title slide: Pop quiz?!

## Slide 56 — Example question 1 (easy)

A screenshot of a quiz question, with a green badge "Difficulty: Easy".

Train A–F independently with otherwise default d8 settings at peak LRs

$$\mathcal{G} = \lbrace 3 \cdot 10^{-4}, 10^{-3}, 3 \cdot 10^{-3}, 10^{-2}, 3 \cdot 10^{-2} \rbrace .$$

Rank their best *final* validation losses: $L_j^{\ast} = \min_{\eta \in \mathcal{G}} L_j(\eta)$. Order from lowest to highest using $\lt$.

| Label | Variant | Change |
| ----- | ------- | ------ |
| A | Reference | Native d8, with all standard components. |
| B | No prenorm | Replace both block-input norms with identities. |
| C | No residuals | Apply normalized attention followed by normalized MLP, with no skip additions. |
| D | No MLP | Bypass each MLP branch. |
| E | No attention | Bypass each attention branch. |
| F | No RoPE | Use identity rotations for queries and keys. |

## Slide 57 — Example question 1 (easy) diff

A screenshot of code diffs, one hunk per variant B to F of the question on slide 56 (removed lines in red, added lines in green, hunk headers in grey):

```diff
@@ Block.__init__ (B: no prenorm)
-self.input_layernorm = layer.input_layernorm
-self.post_attention_layernorm = layer.post_attention_layernorm
+self.input_layernorm = nn.Identity()
+self.post_attention_layernorm = nn.Identity()

@@ Block.forward (C: no residuals)
-h = x + self.attention_update(x, position_embeddings, attention_mask)
-return h + self.mlp_update(h)
+a = self.attention_update(x, position_embeddings, attention_mask)
+return self.mlp_update(a)

@@ Block.mlp_update (D: no MLP)
-m = self.mlp(self.post_attention_layernorm(x))
-return F.dropout(m, p=self.dropout, training=self.training)
+return torch.zeros_like(x)

@@ Block.attention_update (E: no attention)
-a = self.self_attn(self.input_layernorm(x),
-                   position_embeddings, attention_mask)
-return F.dropout(a, p=self.dropout, training=self.training)
+return torch.zeros_like(x)

@@ Backbone.forward (F: no RoPE)
 position_embeddings = self.rotary_emb(x, position_ids)
+cos, sin = position_embeddings
+position_embeddings = (torch.ones_like(cos), torch.zeros_like(sin))
```

## Slide 58 — Example question 2 (hard)

Two screenshots. On the left, the question, with a red badge "Difficulty: Hard":

Compare default d8 with a mixed-skip variant. Both compute

$$a_\ell = A_\ell(x_\ell), \qquad m_\ell = M_\ell(x_\ell + a_\ell).$$

Here $x_\ell$ is block $\ell$’s input; $A_\ell, M_\ell$ include prenorm.

$$\text{Reference:} \quad x_{\ell+1} = x_\ell + a_\ell + m_\ell,$$

$$\text{Modified:} \quad x_{\ell+1} = \tfrac{1}{2} x_\ell + \tfrac{1}{2} x_{\ell-1} + a_\ell + m_\ell.$$

The first block stays unchanged. Gradients flow through both skip inputs. Train both architectures with otherwise default settings at peak LRs

$$\mathcal{G} = \lbrace 10^{-4}, 3 \cdot 10^{-4}, 10^{-3}, 3 \cdot 10^{-3}, 10^{-2}, 3 \cdot 10^{-2} \rbrace .$$

Using *final* validation loss, predict

$$\Delta L = \min_{\eta \in \mathcal{G}} L_{\text{mixed}}(\eta) - \min_{\eta \in \mathcal{G}} L_{\text{reference}}(\eta).$$

A negative value favors the mixed variant.

On the right, the code diff:

```diff
@@ Backbone.forward
+x_prev = None
 for block in self.layers:
-    x = block(x, position_embeddings, attention_mask)
+    block_input = x
+    if x_prev is None:
+        x = block(x, position_embeddings, attention_mask)
+    else:
+        a, m = block.updates(x, position_embeddings, attention_mask)
+        residual = 0.5 * x + 0.5 * x_prev
+        x = (residual + a) + m
+    x_prev = block_input
```

## Slide 59 — Example questions

Now, take the quiz! (while providing some demographic information)

The quiz questions are available on the form

bit.ly/312quiz0 (shown as a link)

A QR code is at the bottom right.

## Slide 60 — Answer to question 1

![Slide 60 — Answer to question 1](../images/01-intro-deep-learning-by-prediction/slide-60.jpg)

Table (left):

| Variant | Intervention | Best LR | Final loss | Gap to A |
| ------- | ------------ | ------- | ---------- | -------- |
| A | Baseline | 0.003 | 2.9267 | +0.0000 |
| B | No prenorm | 0.001 | 3.0766 | +0.1498 |
| C | No residuals | 0.03 | 6.8745 | +3.9478 |
| D | No MLP | 0.003 | 3.2199 | +0.2931 |
| E | No attention | 0.003 | 4.8641 | +1.9373 |
| F | No RoPE | 0.003 | 3.0671 | +0.1403 |

**Chart** (right), titled "Best LR selected per method": x axis "Optimizer step" (log, $10^2$ to $10^4$), y axis "Validation loss", linear (ticks 3.0 to 7.0 in steps of 0.5). Six series, starting near step 94 (values approximate, final values as in the table):

- Purple, "A: Baseline, LR 0.003": starts near 5.08, about 3.9 at step 375, about 3.5 at step 1,000, ends at 2.93 (lowest).
- Red, "B: No prenorm, LR 0.001": starts near 5.35, about 3.65 at step 1,000, ends at 3.08.
- Teal, "C: No residuals, LR 0.03": flat from about 6.90 to 6.87.
- Green, "D: No MLP, LR 0.003": starts near 5.3, about 3.75 at step 1,000, ends at 3.22.
- Orange, "E: No attention, LR 0.003": nearly flat, from about 5.2 to 4.86.
- Blue, "F: No RoPE, LR 0.003": starts near 5.2, stays higher until about step 400, drops quickly and ends at 3.07, just under the red curve.

## Slide 61 — Commentary on question 1

![Slide 61 — Commentary on question 1](../images/01-intro-deep-learning-by-prediction/slide-61.jpg)

Though our experiments in the assignment gave us some insight, it missed the fact that prenorm doesn’t train at default/higher learning rates

(As printed. The chart below attributes the failure to the "No prenorm" variant.)

**Chart** titled "Component ablations: learning-rate sensitivity": x axis "Learning rate" (log; 3e-04, 1e-03, 3e-03, 1e-02, 3e-02), y axis "Final validation loss", linear (ticks 3 to 9). Red text inside the plot: "No prenorm: non-finite at LR 0.003, 0.01, 0.03". Six series of dots joined by lines; a red ring marks the best point of each. Values approximate:

| Series (colour) | 3e-04 | 1e-03 | 3e-03 | 1e-02 | 3e-02 | Ringed at |
| --------------- | ----- | ----- | ----- | ----- | ----- | --------- |
| A: Baseline (purple) | 3.15 | 2.98 | 2.93 | 2.96 | 3.02 | 3e-03 |
| B: No prenorm (red) | 3.36 | 3.08 | non-finite | non-finite | non-finite | 1e-03 |
| C: No residuals (teal) | 6.88 | 6.88 | 6.88 | 8.32 | 6.87 | 3e-02 |
| D: No MLP (green) | 3.45 | 3.26 | 3.22 | 3.23 | 3.25 | 3e-03 |
| E: No attention (orange) | 4.88 | 4.87 | 4.86 | 4.87 | 4.88 | 3e-03 |
| F: No RoPE (blue) | 3.33 | 3.13 | 3.07 | 3.10 | 3.16 | 3e-03 |

## Slide 62 — Answer to question 2

A screenshot:

$$\Delta L = 2.9257 - 2.9267 = -0.0010.$$

| Peak LR | Default residual | Mixed residual |
| ------- | ---------------- | -------------- |
| 0.0001 | 3.4828 | 3.4740 |
| 0.0003 | 3.1470 | 3.1443 |
| 0.001 | 2.9770 | 2.9724 |
| 0.003 | **2.9267** | **2.9257** |
| 0.01 | 2.9611 | 2.9514 |
| 0.03 | 3.0214 | 3.0145 |

## Slide 63 — Commentary on question 2

![Slide 63 — Commentary on question 2](../images/01-intro-deep-learning-by-prediction/slide-63.jpg)

In line with some of our sample experiments, the residuals are relatively robust to major modifications

**Left chart,** titled "Tune each method separately": x axis "Learning rate" (log; 1e-04, 3e-04, 1e-03, 3e-03, 1e-02, 3e-02), y axis "Final validation loss", linear (ticks 2.9 to 3.5). Two series of dots joined by lines, almost coincident, with a red ring at the minimum (3e-03); values as in the table on slide 62:

- Purple, "Default residual": 3.48, 3.15, 2.98, 2.93, 2.96, 3.02.
- Light blue, "Mixed residual": 3.47, 3.14, 2.97, 2.93, 2.95, 3.01.

**Right chart,** titled "Best-run gap: -0.0010": x axis "Optimizer step" (log, $10^2$ to $10^4$), y axis "Validation loss", linear (ticks 3.0 to 5.0). Two series, nearly indistinguishable (values approximate):

- Purple, "Default residual, LR 0.003": starts near 5.07, about 3.9 at step 375, about 3.5 at step 1,000, ends near 2.93.
- Light blue, "Mixed residual, LR 0.003": starts near 5.07, slightly above the purple one (about 3.93) at step 375, then overlaps it and ends near 2.93.

## Slide 64 — Thanks for coming!

We’re excited to have you in our class!

Grab a Hi-chew on the way out!

If you are not able to enroll on the waitlist for technical reasons, please utilize the following form to enter our waitlist for the waitlist. Practically, this will only matter for graduating students

bit.ly/312wlwl (shown as a link)

A QR code is at the top right.
