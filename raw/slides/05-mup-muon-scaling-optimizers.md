---
title: "Lecture 4 — µP & Muon: Scaling Optimizers to Infinite Width (slide deck)"
lecture: 4
slides: 49
source_pdf: https://deep-learning-alchemy.github.io/assets/slides/lecture_04.pdf
numbering: "the deck prints no slide numbers; slide N = PDF page N (1-49)"
figure_audit: "Transcribed by Claude Sonnet 5.6. All 49 slides were compared with page renders by Claude Opus 5.6 on 2026-12-27, the dense charts of slides 2, 7, 9, 31-33, 44 and 47 at higher zoom. Printed text, equations and tables had no errors; the description of slide 7 and two values on slide 46 were corrected. Values not printed on a chart are read by eye and approximate."
images: "16 slides are rendered and shown under their headings (2, 7-9, 13, 14, 19, 31-33, 36, 42-44, 46, 47). Not rendered: title, logistics and text-only slides (1, 3-6, 12, 15, 20, 27, 35, 48); slides 37 and 49, which repeat the figures of 36, 31, 46 and Lecture 3; slide 10, which shows two paper headers; and slides 11, 16-18, 21-26, 28-30, 34, 38-41 and 45, whose equations, tables, algorithm or quoted text are transcribed exactly below."
---

# Lecture 4 — µP & Muon: Scaling Optimizers to Infinite Width: slide-by-slide

Text and figures of the Stanford CS312 "Deep Learning Alchemy" (Fall 2026) Lecture 4 deck, "Optimizers 1: Parametrization and Preconditioning", by Tatsunori Hashimoto, transcribed from the page images of the PDF. Cite these as "slide N", which is PDF page N. Diagrams, photographs, screenshots and plots are described in prose since the KB is read as text. Printed typos are kept as printed. Values read by eye from charts are approximate.

Companion pages: [wiki page for this lecture](../../wiki/05-mup-muon-scaling-optimizers.md) · [transcript](../transcripts/05-mup-muon-scaling-optimizers.md)

## Contents

| Slides | Section |
| ------ | ------- |
| 1–6 | Title, Quiz 1 results, partial credit, logistics |
| 7–9 | Motivation: model scale, norms, learning rates against size |
| 10–12 | Game plan, the simple model, stable and nontrivial limits |
| 13–15 | NTK asides, feature learning, from NTK to muP |
| 16–22 | abc parametrization; activations and gradients at init; optimizer updates |
| 23–28 | Stability during training, leading-order caveat, nontriviality |
| 29–35 | Constraints, valid parametrizations, empirical results, muP recap |
| 36–41 | From muP to Muon: geometry, idealized and practical Muon, Newton-Schultz |
| 42–45 | Muon at scale, Kimi patches, why it works |
| 46–49 | Newton-Schultz behaviour, questioning Muon, recaps |

---

## Slide 1 — Lecture 4

Title page:

Lecture 4

Optimizers 1: Parametrization and Preconditioning (set in small capitals, blue)

CS312

Tatsu H

## Slide 2 — Logistics

![Slide 2 — Logistics](../images/05-mup-muon-scaling-optimizers/slide-2.png)

**Assignments and Quiz**

- Q1 graded and returned. Regrade requests *in person* at OH

**Figure:** two grouped bar histograms of quiz scores with an overlaid curve. Both have x "Score (of 95)", linear, ticks 0 to 90 every 10, and y "% of group", linear, ticks 0 to 30 every 5 (labelled on the left chart only; the right chart shares it). Bars are in bins 5 points wide. A thin grey vertical line marks 33.8. Legend, in both: "Random guessing (mean 33.8)" (dark grey line with dot markers), "Has assignment (n=70, mean ...)" (blue bars), "No assignment (n=37, mean 49.4)" (orange bars). The random-guessing curve is the same in both: a bell from about 0 at score 2.5, through 4.5 at 17.5, 11 at 22.5, 18 at 27.5, a peak of 21 at 32.5, 18.5 at 37.5, 13 at 42.5, 7 at 47.5, 3 at 52.5, to about 0 from 67.5.

Left chart, titled "Exam marks only (with off-by-one credit, no rationale credit)": blue mean 54.6.
Right chart, titled "Final total (current scheme)": blue mean 67.5. The orange bars are the same as on the left.

| Score bin | 15–20 | 30–35 | 35–40 | 40–45 | 45–50 | 50–55 | 55–60 | 60–65 | 65–70 | 70–75 | 75–80 | 80–85 | 85–90 |
| --------- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- |
| Orange, both charts (%) | 2.7 | 5.4 | 2.7 | 16.2 | 18.9 | 24.3 | 18.9 | 10.8 | 0 | 0 | 0 | 0 | 0 |
| Blue, left (%) | 0 | 1.4 | 11.4 | 4.3 | 15.7 | 17.1 | 20.0 | 12.9 | 10.0 | 2.9 | 4.3 | 0 | 0 |
| Blue, right (%) | 0 | 0 | 0 | 1.4 | 4.3 | 2.9 | 14.3 | 15.7 | 20.0 | 12.9 | 17.1 | 8.6 | 2.9 |

- Don’t panic if you see a low number – the median is ~50.
  Many more quizzes and we drop 2!
- Doing the assignments are helpful!

## Slide 3 — Logistics (partial credit, criterion 1)

**Assignments and Quiz**

Partial credit – what do we consider different types

**Criterion 1:** Knowing the experiments you’ve run.

- **Ex A:** Across my 5 seeds in my seed variation experiments, I saw that [..]
- **Ex B:** I saw in my experiments that validation loss could vary [..]
- **None: [**Not citing any assignment or not submitting]

Our intent – Ex A makes it clear that you know what experiments you were actually running. Since Ex B is generic, it makes it difficult to know if there’s an actual experiment you know about, or if it’s purely your vibes.
**We want to reward students who know the experiments they ran in detail**

## Slide 4 — Logistics (partial credit, criterion 2)

**Assignments and Quiz**

Partial credit – what do we consider different types

**Criterion 2:** Knowing what the experiments did.

- **Ex A:** I saw that the standard deviation of my run was ~ 0.03 (matches report)
- **Ex B:** I saw that the standard deviation of my run was ~ 0.05 (misremembered report, small error)
- **Ex C:** I saw that the standard deviation of my run was 0.001 (off by many orders of magnitude)
- **Ex C:** I saw that the standard deviation of my run was high (generic)

Our intent – Ex A makes it clear that you know the outcome of the experiments you ran. Ex B and C are different levels of errors in experiment outcomes. At the level of Ex C, it’s hard to know if you know your experiments beyond extremely vague generalities.

## Slide 5 — Logistics (partial credit, criterion 3)

**Assignments and Quiz**

Partial credit – what do we consider different types

**Criterion 3:** Relevance and coherence

- **Ex A:** I saw in my seed variation experiment that ..
- **None:** I ran my RMS norm experiment in problem 6 and I remember that the norm value is 1e-5. So I think the seed variation is..

We didn’t see any cases of this in Q1, but there is a loophole that you can kind of cite anything in our current criteria, so we reserve the right to zero out any partial credit that’s obviously gaming the system..

We’re going to have 3 fields (Citation, Outcome, Rationale) for each of the 3 to make grading more transparent to you.

## Slide 6 — Logistics (A2, Q2, tutorials)

**Assignments and Quiz**

- A2 is due on Thu
  There’s still time to do a good chunk of A2!
- Q2 will be on Thu
  Please make use of partial credit + explicitly cite your experiments

**Tutorial scheduling**

- Emails going out today

## Slide 7 — Pushing things to the limit

![Slide 7 — Pushing things to the limit](../images/05-mup-muon-scaling-optimizers/slide-7.jpg)

**Models are getting larger**

**Figure 1:** a step chart titled "Open frontier model size over time". Subtitle: "Total parameters of each company's flagship model, Jul 2025 - Jul 2026" and "solid = released as of Jul 16, 2026 · dotted = frontier held, no new release since · right label = company · latest size". Footnote: "Only open models and flagship models are included." y "Total parameters", linear, ticks 0, 500B, 1T, 1.5T, 2T, 2.5T, 3T; x dates, ticks Jul 2025, Oct 2025, Jan 2026, Apr 2026, Jul 2026, Oct 2026. A dashed vertical line marked "today" sits at about mid-July 2026, and each step line becomes dotted to the right of it. Company lines:

- Moonshot AI · 2.8T (red): "Kimi K2" at about 1.04T from mid-July 2025, then a vertical jump at "today" to "Kimi K3" at 2.8T, circled.
- DeepSeek · 1.6T (blue): about 670B from the left edge, stepping up to "DeepSeek V4 Pro" at 1.6T in late April 2026.
- Xiaomi · 1.02T (khaki): "MiMo V2 Flash" at about 310B from mid-December 2025, stepping to "MiMo V2.5 Pro" at 1.02T in late April 2026.
- Thinking Machines · 975B (grey): a single point, "Inkling", at about mid-July 2026.
- Z.AI · 744B (dark blue): "GLM 4.5" at about 355B from late July 2025, stepping to "GLM 5" at about 744B in mid-February 2026.
- MiniMax · 428B (dark red): starts at the "MiniMax M2" point, about 230B in late October 2025, stepping to "MiniMax M3" at about 428B at the start of June 2026.
- Alibaba · 397B (orange): about 235B from the left edge, stepping to "Qwen 3.5" at about 397B in mid-February 2026.

**The stakes are higher**

**Figure 2:** scatter plot of training cost, "Cost (2023 USD)", with "59 models" at top right. y logarithmic, ticks 1k, 10k, 100k, 1M, 10M, 100M, 1B; x "Publication date", ticks 2018, 2020, 2022, 2024, 2026. One series of teal dots, and a pink straight trend line labelled "2.7x/year" running from about 5k in late 2016 to about 55M in 2026. Labelled points (values read by eye): GNMT (about 200k, late 2016), AlphaGo Zero and AlphaGo Master (about 600k and 500k, late 2017), GPT-3 (about 2M, mid 2020), DALL-E (about 130k, early 2021), PaLM (about 3M, early 2022), GPT-4 (about 40M, early 2023), Gemini Ultra (about 30M, late 2023). The most expensive point, unlabelled, is about 500M in mid 2025.

**Figure 3:** a dark-background screenshot of a SemiAnalysis article (logo "semianalysis", buttons "Subscribe" and "Sign in"):

> Today’s attention often centers on hardware for inference and post-training, yet pre-training a frontier model remains the hardest and most resource-intensive challenge in AI hardware. The TPU platform has passed that test decisively. This stands in sharp contrast to rivals: OpenAI’s leading researchers have not completed a successful full-scale pre-training run that was broadly for a new frontier model since GPT-4o in May 2024,

The text from the colon after "rivals" onward is highlighted in yellow. The page cuts the screenshot off partway through the line "frontier model since GPT-4o in May 2024,"; the end of that line is read from the image embedded in the PDF, which also continues (not shown on the slide) "highlighting the significant technical hurdle that".

## Slide 8 — Advanced topics in scaling and norms

![Slide 8 — Advanced topics in scaling and norms](../images/05-mup-muon-scaling-optimizers/slide-8.jpg)

**Optimization in the infinite model limit**

**Figure 1:** two network diagrams. "A)", underlined in green and labelled "Classical DNN architecture": two input nodes (x, "Input"), a hidden layer of four nodes, two output nodes (y, "Output"), fully connected with arrows. A hollow arrow with an ∞ sign under it points to "B)", underlined in red and labelled "DNN at infinite width": two inputs, a very wide hidden layer drawn as circles with "..." between them, two outputs, with grey trapezoids standing for the connections. The right edge of the figure is cropped (the tip of another hollow arrow shows).

Beside it: “What’s the maximum step we can take?”

**What is the ‘right’ norm for optimization?**

**Figure 2:** three columns, each a picture, a box, a down arrow and a second box.

- Purple: a black-and-white photograph of a man looking at his distorted reflection; "Bregman divergence" → "mirror descent".
- Green: a rendering of a coloured curved manifold; "Riemannian metric" → "Riemannian gradient descent".
- Orange: a diamond ($\ell_1$), circle ($\ell_2$) and square ($\ell_\infty$) unit balls with three arrows from the centre; "non-Euclidean norm" → "norm-based steepest descent".

Beside it: “What step should we take?”

## Slide 9 — Scaling limits of learning rates

![Slide 9 — Scaling limits of learning rates](../images/05-mup-muon-scaling-optimizers/slide-9.jpg)

**Why do learning rates have to change with model size?**

**Figure, top left:** "(a) Batch size scaling curve". x "Non-Embedding Training FLOPs", logarithmic, ticks $10^{16}$ to $10^{24}$ every two powers; y "Optimal Batch Size (Tokens)", logarithmic base 2, ticks $2^{16}, 2^{18}, 2^{20}, 2^{22}, 2^{24}, 2^{26}$. Grey circles (small runs), a dashed grey fit line with a grey band around it, and two blue stars ("7B MHA 2T Token" small star, "67B GQA 2T Token" larger star). The line rises from about $2^{15.6}$ at $10^{16}$ to about $2^{25.3}$ at $10^{25}$. The circles lie between about $10^{17}$ and $2 \times 10^{20}$ FLOPs, from $2^{17}$ to $2^{21}$. The stars are labelled 9.2M (near $10^{23}$) and 19.7M (near $10^{24}$), both on the line.

**Figure, top right:** "(b) Learning rate scaling curve". Same x axis; y "Optimal Learning Rate", logarithmic, ticks 1.25e-4, 2.5e-4, 5e-4, 1e-3, 2e-3, 4e-3, 8e-3. Grey circles at about 2.8e-3, 2e-3, 1.4e-3 and 1e-3, between about $10^{17}$ and $2 \times 10^{19}$ FLOPs; a dashed fit line with grey band falling from about 3.1e-3 at $10^{16}$ to about 2.3e-4 at $10^{25}$; the two stars on the line, labelled 4.2e-04 and 3.2e-04.

**Figure, bottom:** four panels sharing one legend, titled "AdamW", "AdamH", "MuonW", "MuonH". x "Learning rate", logarithmic, ticks 2.5e-3, 5e-3, 1e-2, 2e-2; y "Validation loss", linear, ticks 3.75, 4.00, 4.25, 4.50 (shared). Eight series per panel, one per depth, coloured from dark purple to yellow: 4, 8, 16, 32, 64, 128, 256 and 512 layers; the legend also lists a dashed line "best per scale" and a star "best loss". Every curve is nearly flat for shallow models, and the deeper ones bend upward at large learning rates. Approximate best loss per depth (about the same in all four panels): 4.55, 4.40, 4.27, 4.16, 4.04, 3.94, 3.84, 3.76. Learning rate at the star, for 4 to 512 layers:

| Panel | 4 | 8 | 16 | 32 | 64 | 128 | 256 | 512 |
| ----- | - | - | -- | -- | -- | --- | --- | --- |
| AdamW | 1e-2 | 1.4e-2 | 7e-3 | 1e-2 | 7e-3 | 1e-2 | 5e-3 | 5e-3 |
| AdamH | 1e-2 | 1.4e-2 | 1e-2 | 1e-2 | 1e-2 | 1e-2 | 1e-2 | 1e-2 |
| MuonW | 2e-2 | 2e-2 | 5e-3 | 5e-3 | 5e-3 | 5e-3 | 5e-3 | 5e-3 |
| MuonH | 1e-2 | 1e-2 | 1e-2 | 1e-2 | 1e-2 | 1e-2 | 7e-3 | 7e-3 |

The dashed "best per scale" line joining the stars zig-zags in AdamW and is close to vertical in AdamH and MuonH.

## Slide 10 — Our game plan: theory (lite)

In a pale blue box:

1. **Start with a simple model**
2. **Write down our ‘interventions’**
3. **Study scaling limits of this toy model**
4. **Specialize to the transformers**

Two paper headers are reproduced beside the list:

- "Scaling Exponents Across Parameterizations and Optimizers", by Katie Everett, Lechao Xiao, Mitchell Wortsman, Alexander A. Alemi, Roman Novak, Peter J. Liu, Izzeddin Gur, Jascha Sohl-Dickstein, Leslie Pack Kaelbling, Jaehoon Lee, Jeffrey Pennington.
- "A Spectral Condition for Feature Learning", by Greg Yang (xAI), James B. Simon (UC Berkeley & Imbue), Jeremy Bernstein (MIT).

Below the second: (also a easy to follow paper)

## Slide 11 — The simple model

**Limit**

Width to infinity

**Fixed**

Depth, Steps, Input norm, Loss gradients

**Why this model?**

Simple enough to be tractable, rich enough to be interesting

In a grey-bordered box:

$$z_1 = \phi(n^{-a_1} W_1 \cdot x)$$

$$z_l = \phi(n^{-a_l} W_l \cdot z_{l-1}), \quad l \in [2, L]$$

$$z_{L+1} = n^{-a_{L+1}} W_{L+1} \cdot z_L$$

## Slide 12 — The goal: a ‘stable’ limit

As the width goes to infinity, we want 2 key properties to hold

In a pale blue box:

**Stable:** Activations have constant scale $(z^t = \Theta(1))$ and logits O(1) throughout training

**Nontrivial:** Change in logits is at least constant scale $(\Delta z = \Omega(1))$ for some timestep

(This rules out the case of zero init or zero learning rate, which are stable but useless)

## Slide 13 — Aside: feature learning (and why we care)

![Slide 13 — Aside: feature learning (and why we care)](../images/05-mup-muon-scaling-optimizers/slide-13.jpg)

**One well known ‘stable’ limit: NTK**

- As we scale up width, keep a=O(1), w=O(1)
- Output of layers as $\frac{1}{\sqrt{m}} \sum_i a_i \phi(w_i^\top x)$ ($\frac{1}{\sqrt{m}}$ scaling)
- Keep LR O(1)

**What happens?**

Lots of weights → Weights change $O\left(m^{-\frac{1}{2}}\right)$
The model becomes a ‘local’ version of init

**Reduction to kernels**

Roughly equivalent to regression in $\nabla_\theta f(x)$ space

**Diagram:** a shallow network. Three input nodes ("Input, **x**") connect to four hidden nodes, each drawn with a light blue ReLU-shaped line ("Activations, $a[f_{0,d}[x, \phi_0]]$"), which all connect to one output node ("Output, $f_1[x, \phi_1]$", weights $\omega_1$). The incoming edges of each hidden node share a colour and a label: $\omega_{0,0}$ dark slate, $\omega_{0,1}$ red, $\omega_{0,2}$ purple, $\omega_{0,3}$ teal.

## Slide 14 — Aside 2: we don’t want the NTK limit

![Slide 14 — Aside 2: we don’t want the NTK limit](../images/05-mup-muon-scaling-optimizers/slide-14.jpg)

**The NTK misses a lot of important phenomena..**

- “Feature learning” (in the NTK, the first layer is nearly constant)
- In practice, *a lot* worse than the standard NN settings

**Figure:** three scatter panels without axis ticks, titled "NTK", "Width 64" and "Width ∞ (Feature Learning)", with a legend "type": state (blue), city (orange). In the NTK panel blue and orange points are mixed throughout one cloud. In "Width 64" the states gather at the lower left and the cities across the top left and in a band to the right, with a few cities among the states. In "Width ∞" the two groups are separated, states lower left.

Caption: "Figure 1. PCA of Word2Vec embeddings of top US cities and states, for NTK, width-64, and width-∞ feature learning networks (Definition 4.1). NTK embeddings are essentially random (thus trivializing any “transfer” learning), while cities and states get naturally separated in embedding space as width increases in the feature learning regime."

**Table 3.** Test Accuracies on Word Analogy after Pretraining with CBOW Word2Vec. The column header is "number = $\log_2 width$" for the numbered columns.

| Dataset | 6 | 8 | 10 | µP | GP/NTK |
| ------- | - | - | -- | ------ | ------ |
| text8 | 33.35 | 41.58 | 42.56 | **43.31** | 0.0 |
| fil9 | 44.39 | 54.24 | 55.69 | **56.45** | 0.0 |

Clearly, stability isn’t the be all end all of scaling!

## Slide 15 — From NTK to muP

**Observation:** we made various choices about or limit

- Output scale of each block/layer
- Initialization scale
- Learning rate scale

In a pale blue box: Are there stable and nontrivial limits if we manipulate these variables?

This is the premise of ‘µP’ style parametrization methods

## Slide 16 — ABC parametrization

**Recall the formal model:** The *abc parametrization* is

- Parameter multiplier: $n^{-a_l}$
- Parameter initialization: $W_l \sim N(0, n^{-2b_l})$
- Learning rate: $n_l \propto n^{-c_l}$

(The learning rate is printed as $n_l$, where $\eta_l$ is evidently meant.)

(Basic assumptions)

- Inputs $x$ are $O(1)$

In a grey-bordered box:

$$z_1 = \phi(n^{-a_1} W_1 \cdot x)$$

$$z_l = \phi(n^{-a_l} W_l \cdot z_{l-1}), \quad l \in [2, L]$$

$$z_{L+1} = n^{-a_{L+1}} W_{L+1} \cdot z_L$$

Below the box:

- $W_1 \in \mathbb{R}^{n \times d}$ for the embedding layer
- $W_2, \ldots W_L \in \mathbb{R}^{n \times n}$ for the hidden layers, and
- $W_{L+1} \in \mathbb{R}^{d \times n}$ for the readout layer.

In a pale blue box: We want to find combinations (a,b,c) that lead to stable, nontrivial limits.

## Slide 17 — Warmup: activation stability

Let’s start with something simple we’ve already looked at *activation stability at init*

**Base case:** (boxed) $z_1 = \phi(n^{-a_1} W_1 \cdot x)$, with a block arrow to

$$z_1 = O\left(n^{-a_1 - b_1}\right)$$

(where the big O notation means $-b_1 = \lim_{n \to \infty} \log_n(\Vert U \Vert_{RMS})$ )

**Argument:**

1. We a vector-vector product for each dim, and each product is (O(d)) with a scaling constant $\mathrm{n}^{\mathrm{b}_ 1}$ from init.
2. Thus the ‘typical size of an entry’ (the RMS norm) is ~ $\mathrm{n}^{\mathrm{b}_ 1}$
3. The output scalar is the other exponent term $\mathrm{n}^{\mathrm{a}_ 1}$
4. And we can (mostly) ignore ϕ since its scales things by roughly a constant.

(Steps 1 to 3 print the exponents $b_1$ and $a_1$ without minus signs; the formula above has $-a_1 - b_1$.)

## Slide 18 — Warmup: activation stability 2

**Inductive case:** Assume $z_{l-1}$ is RMS O(1). Then, $z_l = O\left(n^{-a_l - b_l + \frac{1}{2}}\right)$

**Argument:**

1. We now have a *growing* vector-vector product of dim O(n)
2. Inner product of random unit gaussian matrix with a vector is $O\left(n^{\frac{1}{2}}\right)$
3. Combine with the matrix scale $n^{-b_l}$ and output scale $n^{-a_l}$

In a pale blue box:

**Stability conditions for activation**

- $a_1 + b_1 = 0$ (layer 1 has $O\left(n^{-a_1 - b_1}\right)$ )
- $a_l + b_l = \frac{1}{2}$ (layer l has $O\left(n^{-a_l - b_l + \frac{1}{2}}\right)$ )
- $a_{L+1} + b_{L+1} \geq \frac{1}{2}$ (we only need layer L readouts to be O(1), not $\Theta(1)$

## Slide 19 — Warmup: kaiming init and activation stability

![Slide 19 — Warmup: kaiming init and activation stability](../images/05-mup-muon-scaling-optimizers/slide-19.jpg)

Left heading: Recall our discussion of the Xavier init

**Figure:** two panels of normalized histograms of activation values, one curve per layer: Layer 1 (red), Layer 2 (green), Layer 3 (blue), Layer 4 (black), Layer 5 (cyan). Both x axes "Activation value", linear, -1 to 1 every 0.2.

- Top (y linear, 0 to 15): all peak at 0 and narrow with depth. Approximate peaks: Layer 1 1.4, Layer 2 2.5, Layer 3 4.3, Layer 4 7.8, Layer 5 13.7. Layer 1 spreads to about ±0.9, Layer 5 only to about ±0.15.
- Bottom (y linear, 0 to 2): the five curves nearly coincide, a broad bell spanning about ±0.95 with peak about 1.3 to 1.5 (Layer 1 slightly highest, Layer 5 slightly lowest).

Caption: "Figure 6: Activation values normalized histograms with hyperbolic tangent activation, with standard (top) vs normalized initialization (bottom). Top: 0-peak increases for higher layers."

**He Initialization**

$$W \sim \mathrm{N}\left(0, \sqrt{\frac{2}{D_{in}}}\right)$$

**Reminder:** Glorot and He initializations keep activation values ‘stable’ across layers at initialization.

No changes to output scale ($a_l = 0$) but ($b_l = 1/2$) from the init scale. Stabilizes the interior and last layers!

## Slide 20 — Activations are not enough!

In a pale blue box, with the words shown here as "in red" printed in red:

**Stable:** Activations have constant scale $(z^t = \Theta(1))$ and logits O(1) throughout training ("throughout training" in red)

**Nontrivial:** Change in logits is at least constant scale $(z^t = \Omega(1))$ for some timestep (the whole line in red)

(Slide 12 writes this condition as $\Delta z = \Omega(1)$.)

**We’re missing two big chunks of things:**

- Reasoning about the updates (‘nontrivial’) criterion
- Ensuring this holds throughout training (dynamics)

## Slide 21 — Gradients at init

**Now let’s reason about gradients..**

Same work, in a backwards way where we chain everything..

$$\frac{\partial \mathcal{L}}{\partial W_l} = \frac{\partial \mathcal{L}}{\partial z_{L+1}} \frac{\partial z_{L+1}}{\partial z_L} \cdots \frac{\partial z_{l+1}}{\partial z_l} \frac{\partial z_l}{\partial W_l}$$

Let’s assume that our loss function is stable $(\frac{\partial L}{\partial W_{L+1}} = \Theta(1))$.

By the same argument as the *forward* case, $O\left(\frac{\partial L}{\partial W_l}\right) = n^{-g_l}$ where,

$$g_l = a_{L+1} + b_{L+1} + \left(\sum_{i=l+1} \left(a_i + b_i - \frac{1}{2}\right)\right) + a_l$$

(The sum is printed with a lower limit $i = l+1$ and no upper limit.) Three underlines annotate the terms:

- under $a_{L+1} + b_{L+1}$: Similar logic to ‘input layer’ from before
- under $a_i + b_i - \frac{1}{2}$: Same sqrt(n) calculation (just backwards)
- under $+ a_l$: No b term since we take grad wrt W

**Additional constraints:** $g_l = a_l + a_{L+1} + b_{L+1}$, and $g_{L+1} = a_{L+1}$

(The stability assumption is printed with $W_{L+1}$ in the denominator; the chain rule above it, and $g_{L+1} = a_{L+1}$, call for the logits $z_{L+1}$.)

## Slide 22 — Beyond init: reasoning about optimizer behavior

That was the *easy* part. Now to try to work out the whole training process.

**This is really hard!** We are going to use very aggressive simplifications..

$$\text{SGD: } \Delta W_l = \eta_l \cdot \nabla_{W_l} \mathcal{L} \qquad = O(n^{-g_l - c_l})$$

$$\text{Adam: } \Delta W_l = \eta_l \cdot \frac{\nabla_{W_l} \mathcal{L}}{\Vert \nabla_{W_l} \mathcal{L} \Vert} \qquad = O(n^{-c_l})$$

**We will only track coarse grained optimizer behavior.**
For SGD, weight updates are roughly gradient sized.
For Adam, updates are actually roughly O(1) (sign of gradient has ~ O(1) RMS)

## Slide 23 — Tracking changes in updates

Let’s track how activations change over time.. At time t,

$$z_l = n^{-a_l} (W_l + \Delta W_l)(z_{l-1} + \Delta z_{l-1})$$

$$= n^{-a_l} (W_l \cdot z_{l-1} + \cdot W_l \Delta z_{l-1} + \Delta W_l \cdot z_{l-1} + \Delta W_l \cdot \Delta z_{l-1})$$

(The second line prints a stray dot after the first plus sign.) Three underlines annotate the terms:

- under $W_l \cdot z_{l-1}$: Init activation (already controlled)
- under $W_l \Delta z_{l-1} + \Delta W_l \cdot z_{l-1}$: Alignment between updates and init
- under $\Delta W_l \cdot \Delta z_{l-1}$: Alignment between updates

We will define these alignment exponents as variables

let $r_l := -\lim_{n \to \infty} \log_n \Vert \Delta z_l \Vert$, so that $\Delta z_l \sim n^{-r_l}$.

$$\alpha_l = \lim_{n \to \infty} \log_n \frac{\Vert \Delta W_l z_{l-1} \Vert}{\Vert \Delta W_l \Vert \Vert z_{l-1} \Vert} \quad \text{so that} \quad \Delta W_l z_{l-1} \sim n^{\alpha_l} \Vert \Delta W_l \Vert \Vert z_{l-1} \Vert,$$

$$\omega_l = \lim_{n \to \infty} \log_n \frac{\Vert W_l \Delta z_{l-1} \Vert}{\Vert W_l \Vert \Vert \Delta z_{l-1} \Vert} \quad \text{so that} \quad W_l \Delta z_{l-1} \sim n^{\omega_l} \Vert W_l \Vert \Vert \Delta z_{l-1} \Vert,$$

$$u_l = \lim_{n \to \infty} \log_n \frac{\Vert \Delta W_l \Delta z_{l-1} \Vert}{\Vert \Delta W_l \Vert \Vert \Delta z_{l-1} \Vert} \quad \text{so that} \quad \Delta W_l \Delta z_{l-1} \sim n^{u_l} \Vert \Delta W_l \Vert \Vert \Delta z_{l-1} \Vert.$$

## Slide 24 — Layer by layer..

Let’s work out the second step layer by layer.

**Layer 1**

$$z_1^1 = n^{-a_1} (W_1^0 + \Delta W_1^1) x$$

$$= n^{-a_1} W_1^0 x + n^{-a_1} \Delta W_1^1 x$$

$$= z_1^0 + n^{-a_1} \Delta W_1^1 x.$$

We want $z_1^1 = \Theta(1)$ and know $z_1^0 = \Theta(1)$ from init.
**The change $n^{-a_1} \Delta W_1^1 x$ must be low order (O(1))**

In a pale blue box:

**Implications**

If our optimizer is Adam, $\Delta W_1^1 = O(n^{-c_1})$ and so, $n^{-a_1} \Delta W_1^1 x = O(n^{-a_1 - c_1})$
**Which adds a new constraint of $a_1 + c_1 \geq 0$**

## Slide 25 — Stability during training (intermediate layer)

**Layer l**

$$z_l^1 = n^{-a_l} W_l^1 z_{l-1}^1 = n^{-a_l} (W_l^0 + \Delta W_l^1)(z_{l-1}^0 + \Delta z_{l-1}^1)$$

$$= n^{-a_l} W_l^0 z_{l-1}^0 + n^{-a_l} W_l^0 \Delta z_{l-1}^1 + n^{-a_l} \Delta W_l^1 z_{l-1}^0 + n^{-a_l} \Delta W_l^1 \Delta z_{l-1}^1$$

Each of the four terms is underlined and annotated:

- first term: Init activation (already controlled)
- second term: $O\left(n^{-\frac{1}{2} - r_{l-1} + \omega_l}\right)$
- third term: $O(n^{-a_l - c_l + \alpha_l})$
- fourth term: $O(n^{-a_l - c_l - r_{l-1} + u_l})$

In a pale blue box:

**Implications**

If our optimizer is Adam, we have 3 new constraints (one for each term)

- $\frac{1}{2} + r_{l-1} - \omega_l \geq 0$
- $a_l + c_l - \alpha_l \geq 0$
- $a_l + c_l + r_{l-1} - u_l \geq 0$

## Slide 26 — Stability during training (final logit)

**Last layer (logits)**

$$z_{L+1}^1 = n^{-a_{L+1}} W_{L+1}^1 z_L^1 = n^{-a_{L+1}} (W_{L+1}^0 + \Delta W_{L+1}^1)(z_L^0 + \Delta z_L^1)$$

$$= n^{-a_{L+1}} W_{L+1}^0 z_L^0 + n^{-a_{L+1}} W_{L+1}^0 \Delta z_L^1 + n^{-a_{L+1}} \Delta W_{L+1}^1 z_L^0 + n^{-a_{L+1}} \Delta W_{L+1}^1 \Delta z_L^1$$

Each of the four terms is underlined and annotated:

- first term: Init activation (already controlled)
- second term: $O\left(n^{-a_{L+1} - b_{L+1} - r_L + \omega_{L+1}}\right)$
- third term: $O(n^{-a_{L+1} - c_{L+1} + \alpha_{L+1}})$
- fourth term: $O(n^{-a_{L+1} - c_{L+1} - r_L + u_{L+1}})$

(these latter two terms are basically the same)

In a pale blue box:

**Implications**

If our optimizer is Adam, we have 3 constraints (like before)

- $a_{L+1} + b_{L+1} + r_L - \omega_{L+1} \geq 0$
- $a_{L+1} + c_{L+1} - \alpha_{L+1} \geq 0$
- $a_{L+1} + c_{L+1} + r_L - u_{L+1} \geq 0$

## Slide 27 — Aside: physics math

**What am I doing that’s kind of concerning (and sketchy)?**

In a pale blue box:

Our setup is something like

$$\Theta(n) - O(n) = \Theta(n)$$

But now note that.. We can have something like

$$(n + \log(n)) - n = O(\log(n))$$

So you can have catastrophic cancellation of leading order terms!

Below the box:

We are assuming that the various terms are ‘orthogonal enough’ to not cancel out.
Some areas of physics use these leading order term calculations

## Slide 28 — Nontriviality

**Nontrivial:** Change in logits is at least constant scale $(z^t = \Omega(1))$ for some timestep

**Last layer (logits)**

The same two-line expansion and four underlined terms as slide 26:

$$z_{L+1}^1 = n^{-a_{L+1}} W_{L+1}^1 z_L^1 = n^{-a_{L+1}} (W_{L+1}^0 + \Delta W_{L+1}^1)(z_L^0 + \Delta z_L^1)$$

$$= n^{-a_{L+1}} W_{L+1}^0 z_L^0 + n^{-a_{L+1}} W_{L+1}^0 \Delta z_L^1 + n^{-a_{L+1}} \Delta W_{L+1}^1 z_L^0 + n^{-a_{L+1}} \Delta W_{L+1}^1 \Delta z_L^1$$

- Init activation (already controlled)
- $O\left(n^{-a_{L+1} - b_{L+1} - r_L + \omega_{L+1}}\right)$
- $O(n^{-a_{L+1} - c_{L+1} + \alpha_{L+1}})$
- $O(n^{-a_{L+1} - c_{L+1} - r_L + u_{L+1}})$

One of the three terms should be at $\Theta(1)$ to ensure the logits change past initialization

## Slide 29 — Complete constraints

A table reproduced from a paper, with columns SGD, Adam and Adafactor and four row groups. In the paper the three entries of each "min" are stacked beside a brace; here they are written as arguments separated by commas.

**Stability at initialization** (one entry spanning all three optimizers):

$$a_1 + b_1 = 0$$

$$a_l + b_l = 1/2 \text{ for } l \in [2, L]$$

$$a_{L+1} + b_{L+1} \geq 1/2$$

| | SGD | Adam | Adafactor |
| --- | --- | --- | --- |
| Stable activations during training, first layer | $r_1 := g_1 + a_1 + c_1 \geq 0$ | $r_1 := a_1 + c_1 \geq 0$ | $r_1 := c_1 \geq 0$ |
| Stable activations during training, layer $l$ | $r_l := \min(g_l + a_l + c_l - \alpha_l, \thinspace g_l + a_l + c_l + r_{l-1} - u_l, \thinspace 1/2 + r_{l-1} - \omega_l) \geq 0$ | $r_l := \min(a_l + c_l - \alpha_l, \thinspace a_l + c_l + r_{l-1} - u_l, \thinspace 1/2 + r_{l-1} - \omega_l) \geq 0$ | $r_l := \min(1/2 + c_l - \alpha_l, \thinspace 1/2 + c_l + r_{l-1} - u_l, \thinspace 1/2 + r_{l-1} - \omega_l) \geq 0$ |
| Stable activations during training, extra | where $g_i := \max(a_{L+1} + b_{L+1}, 2a_{L+1} + c_{L+1}) + a_i$ | (empty) | $c_l \geq 0$ |
| Stable logits during training | $\min(a_{L+1} + b_{L+1} + r_L - \omega_{L+1}, \thinspace 2a_{L+1} + c_{L+1} - \alpha_{L+1}, \thinspace 2a_{L+1} + c_{L+1} + r_L - u_{L+1}) \geq 0$ | $\min(a_{L+1} + b_{L+1} + r_L - \omega_{L+1}, \thinspace a_{L+1} + c_{L+1} - \alpha_{L+1}, \thinspace a_{L+1} + c_{L+1} + r_L - u_{L+1}) \geq 0$ | $\min(a_{L+1} + b_{L+1} + r_L - \omega_{L+1}, \thinspace a_{L+1} + b_{L+1} + c_{L+1} - \alpha_{L+1}, \thinspace a_{L+1} + b_{L+1} + c_{L+1} + r_L - u_{L+1}) \geq 0$, and $c_{L+1} \geq 0$ |
| Nontriviality, first option | $a_{L+1} + b_{L+1} + r_L - \omega_{L+1} = 0$ | $a_{L+1} + b_{L+1} + r_L - \omega_{L+1} = 0$ | $a_{L+1} + b_{L+1} + r_L - \omega_{L+1} = 0$ |
| Nontriviality, or | $2a_{L+1} + c_{L+1} - \alpha_{L+1} = 0$ | $a_{L+1} + c_{L+1} - \alpha_{L+1} = 0$ | $a_{L+1} + b_{L+1} + c_{L+1} - \alpha_{L+1} = 0$ |
| Nontriviality, or | $2a_{L+1} + c_{L+1} + r_L - u_{L+1} = 0$ | $a_{L+1} + c_{L+1} + r_L - u_{L+1} = 0$ | $a_{L+1} + b_{L+1} + c_{L+1} + r_L - u_{L+1} = 0$ |

This generates a large series of constraints over all of our scaling coefs (a,b,c) and alignment parameters (r, $\alpha$, $\omega$, $u$).

## Slide 30 — Valid parametrizations under the constraints

A table reproduced from a paper. Added labels above its columns read “b” (over Initialization Variance), “a” (over Parameter Multiplier), “c” (over the three Full Align learning-rate columns) and “c” (over the three No Align columns).

| Parametrization | Layer | Initialization Variance | Parameter Multiplier | Gradient | SGD LR, Full Align | Adam LR, Full Align | Adafactor LR, Full Align | SGD LR, No Align | Adam LR, No Align | Adafactor LR, No Align |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Standard | Embedding | $1$ | $1$ | $1/\sqrt{n}$ | $\sqrt{n}$ | $1$ | $1$ | $\sqrt{n}$ | $1$ | $1$ |
| Standard | Hidden | $1/n$ | $1$ | $1/\sqrt{n}$ | $1/\sqrt{n}$ | $1/n$ | $1/\sqrt{n}$ | $1$ | $1/\sqrt{n}$ | $1$ |
| Standard | Readout | $1/n$ | $1$ | $1$ | $1/n$ | $1/n$ | $1/\sqrt{n}$ | $1/\sqrt{n}$ | $1/\sqrt{n}$ | $1$ |
| NTK | Embedding | $1$ | $1$ | $1/\sqrt{n}$ | $\sqrt{n}$ | $1$ | $1$ | $\sqrt{n}$ | $1$ | $1$ |
| NTK | Hidden | $1$ | $1/\sqrt{n}$ | $1/n$ | $\sqrt{n}$ | $1/\sqrt{n}$ | $1/\sqrt{n}$ | $n$ | $1$ | $1$ |
| NTK | Readout | $1$ | $1/\sqrt{n}$ | $1/\sqrt{n}$ | $1$ | $1/\sqrt{n}$ | $1/\sqrt{n}$ | $\sqrt{n}$ | $1$ | $1$ |
| muP | Embedding | $1/n$ | $\sqrt{n}$ | $1/\sqrt{n}$ | $1$ | $1/\sqrt{n}$ | $1$ | $1$ | $1/\sqrt{n}$ | $1$ |
| muP | Hidden | $1/n$ | $1$ | $1/n$ | $1$ | $1/n$ | $1/\sqrt{n}$ | $\sqrt{n}$ | $1/\sqrt{n}$ | $1$ |
| muP | Readout | $1/n$ | $1/\sqrt{n}$ | $1/\sqrt{n}$ | $1$ | $1/\sqrt{n}$ | $1$ | $1$ | $1$ | $1$ |
| MFP | Embedding | $1$ | $1$ | $1/n$ | $n$ | $1$ | $1$ | $n$ | $1$ | $1$ |
| MFP | Hidden | $1$ | $1/\sqrt{n}$ | $1/n^{1.5}$ | $n$ | $1/\sqrt{n}$ | $1/\sqrt{n}$ | $n^{1.5}$ | $1$ | $1$ |
| MFP | Readout | $1$ | $1/n$ | $1/n$ | $n$ | $1$ | $1$ | $n$ | $\sqrt{n}$ | $1$ |

We can pick various alignment parameters (e.g. $\alpha_l = u_l = 1$ or $\alpha_l = u_l = \frac{1}{2}$ ).

Canonically, $\omega_l = \frac{1}{2}$ for this paper, and we minimize $r_l$ (maximizing feature learning $n^{-r_l}$)

## Slide 31 — Results from original muP

![Slide 31 — Results from original muP](../images/05-mup-muon-scaling-optimizers/slide-31.jpg)

Paper header reproduced at top right: "Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer", by Greg Yang, Edward J. Hu, Igor Babuschkin, Szymon Sidor, Xiaodong Liu, David Farhi, Nick Ryder, Jakub Pachocki, Weizhu Chen, Jianfeng Gao (Microsoft Corporation, OpenAI).

**Left figure, captioned "Small-step stability":** a grid of two rows by three columns of line charts. Columns: "logits", "attn logits", "word embedding". Rows: "SP" (top) and "µP" (bottom), y label $std(x_t - x_0)$. x "width", linear, 0 to about 4900 (ticks 0, 2000, 4000). All y axes are linear. Legend "t": 0, 1, 2, 3, 4, coloured from pale pink (0) to near-black (4). In the attn logits and word embedding columns, t = 0 and t = 1 both lie at zero. Values are approximate.

- SP logits (y 0 to 1.5): t=1 rises linearly to 0.56 at the largest width; t=2 to 1.1; t=3 to 1.4; t=4 to a peak of 1.7 at width 4100, then 1.6.
- SP attn logits (y 0 to 60): t=2 rises to about 8; t=3 to about 24; t=4 to about 50, steeply beyond width 2000.
- SP word embedding (y 0 to 0.0020): flat in width: t=2 about 0.0007, t=3 about 0.00125, t=4 about 0.0017 (t=3 and t=4 dip at small widths).
- µP logits (y 0 to 0.15): flat: t=1 0.03, t=2 0.067, t=3 0.108, t=4 0.15.
- µP attn logits (y 0 to 0.125): roughly flat: t=2 0.035, t=3 0.075, t=4 0.12.
- µP word embedding (y 0 to 0.0015): nearly flat, slightly declining: t=2 about 0.00065, t=3 about 0.0011, t=4 about 0.00155.

**Right figure, captioned "Learning rate transfer":** two panels, "Standard Practice" and "Our Work". y "Training Loss", linear, ticks 3.5 to 7.0 (shared); x $\log_2 LearningRate$, ticks -20 to -10 every 2. Seven series, legend "Width": 128, 256, 512, 1024, 2048, 4096, 8192, from pale pink to near-black. A black dotted horizontal line at about 4.05 spans both panels. Approximate minima, as (log2 learning rate, loss):

| Width | Standard Practice | Our Work |
| ----- | ----------------- | -------- |
| 128 | (-10, 4.71) | (-10, 4.71) |
| 256 | (-11, 4.48) | (-10, 4.47) |
| 512 | (-11.5, 4.30) | (-10, 4.25) |
| 1024 | (-12.5, 4.15) | (-10, 4.05) |
| 2048 | (-13.5, 4.07) | (-10, 3.89) |
| 4096 | (-14.5, 4.09) | (-9.5, 3.77) |
| 8192 | (-16, 4.11) | (-9.5, 3.66) |

In Standard Practice each curve falls as the learning rate rises and then jumps up sharply past its minimum, with the minimum moving left as width grows; an arrow marks "optimum shifts". In Our Work the curves coincide up to about -14, fan out, and all reach their minimum near -10, wider models lower; an arrow marks "optimum stable".

## Slide 32 — Alignment in practice

![Slide 32 — Alignment in practice](../images/05-mup-muon-scaling-optimizers/slide-32.jpg)

Paper header reproduced at top right: "Scaling Exponents Across Parameterizations and Optimizers" (authors as on slide 10).

Alignment during training varies – between 0.5 and 1.0

**Figure:** four panels titled "Adam standard, D=4096, LR=2^-11.25", "Adam NTK, D=4096, LR=2^-4.25", "Adam muP, D=4096, LR=2^-10.75" and "Adam mean field, D=4096, LR=2^-3.5". x "Steps", logarithmic, ticks $10^1$ to $10^4$; y "Alignment", linear, 0.4 to 1.0. A dashed vertical line at $10^3$ steps marks "end of warmup". Series: "readout" (orange), and B0 to B7 mlp_0 (blues, light to dark) and mlp_1 (greens, light to dark). All curves start at 0.5. Approximate:

| Panel | Readout | Hidden layers, mlp_0 (blue) | Hidden layers, mlp_1 (green) |
| ----- | ------- | --------------------------- | ---------------------------- |
| Standard | 0.70 at $10^3$, highest 0.72 near $10^4$, 0.67 at the end | peak about 0.60 to 0.63 near $10^3$, end 0.50 to 0.56 | peak about 0.65 near $10^3$, end 0.52 to 0.58 |
| NTK | highest 0.74 just after $10^3$, 0.68 at the end | peak about 0.69 near $2 \times 10^3$, end 0.61 to 0.66 | spikes near $10^3$, end 0.59 to 0.71 (the darkest ends above the readout) |
| muP | peak 0.98 near 400 steps, 0.70 at the end | peak 0.78 near $2.5 \times 10^3$, end 0.62 to 0.69 | peak 0.76 near 500, end 0.52 to 0.63 |
| Mean field | peak 0.945 near 170 steps, 0.68 at the end | peak 0.79 near $1.2 \times 10^3$, end 0.63 to 0.74 | sharp spike to about 0.84 at $10^3$, end 0.54 to 0.65 |

Caption: "Figure 2. **Alignment is intermediate and highly dynamic throughout training, with parameterization-specific patterns.** The log alignment ratio metric in readout and hidden (MLP) layers across training steps for each parameterization, for Adam $1.9B$ parameter models ($H = 32, D = 4096, B = 256$) using optimal global learning rates. Blue and green curves are for the first and second MLP layers, respectively, in each Transformer block. Transformer blocks are denoted B0 through B7 in the legend. Orange curves are the readout layer."

## Slide 33 — Per-layer LRs

![Slide 33 — Per-layer LRs](../images/05-mup-muon-scaling-optimizers/slide-33.jpg)

**Figure, top (four panels):** "Global LR + default constants", "Per-layer LR (full alignment) + default constants", "Per-layer LR (full alignment) + optimal constants", "Per-layer LR (no alignment) + optimal constants". x "Parameters", logarithmic, ticks 1.1B, 1.9B, 4B, 7B, 15B, 27B; y "Adam Best Eval Loss", linear, 2.55 to 2.80. Four series of dots with dashed fit curves: Standard (blue), NTK (orange), muP (green), Mean-Field (purple). All fall as parameters grow. Approximate values at 1.1B, 1.9B, 4B, 7B, 15B, 27B:

| Panel | Standard | NTK | muP | Mean-Field |
| ----- | -------- | --- | --- | ---------- |
| Global LR + default | 2.78, 2.74, 2.69, 2.67, 2.64, 2.63 | 2.78, 2.74, 2.67, 2.65, 2.61, 2.59 | above the axis, 2.80, 2.76, 2.74, 2.73, 2.73 | 2.82, 2.77, 2.72, 2.70, 2.67, 2.64 |
| Full align + default | 2.77, 2.72, 2.67, 2.64, 2.60, 2.58 | 2.79, 2.74, 2.70, 2.67, 2.63, 2.62 | 2.80, 2.76, 2.71, 2.69, 2.66, 2.65 | 2.81, 2.76, 2.71, 2.69, 2.65, 2.63 |
| Full align + optimal | 2.76, 2.71, 2.66, 2.63, 2.59, 2.57 | 2.76, 2.72, 2.67, 2.65, 2.61, 2.59 | 2.77, 2.73, 2.68, 2.65, 2.62, 2.60 | 2.78, 2.75, 2.71, 2.69, 2.65, 2.63 |
| No align + optimal | 2.76, 2.71, 2.66, 2.63, 2.60, 2.58 | 2.76, 2.72, 2.67, 2.64, 2.60, 2.58 | 2.77, 2.73, 2.67, 2.65, 2.61, 2.59 | 2.79, 2.74, 2.69, 2.68, 2.64, 2.64 |

With a global LR, NTK (orange) is lowest at large sizes and muP (green) highest by a wide margin; with per-layer LRs Standard (blue) is lowest.

Caption: "Figure 3. **All parameterizations for Adam benefit from per-layer learning rates and tuning per-layer constant learning rate multipliers.** Eval loss comparisons for all parameterizations using Adam across a sequence of interventions. From left to right panels: (a) global lr exponents + default constants, (b) per-layer lr exponents assuming full alignment + default constants, (c) per-layer lr exponents assuming full alignment + optimal constants, (d) per-layer lr exponents assuming no alignment + optimal constants."

**Figure, bottom (four panels):** "Adam + Standard (LR Exponent Fit: -0.05)", "Adam + NTK (LR Exponent Fit: -0.02)", "Adam + muP (LR Exponent Fit: -0.06)", "Adam + Mean-Field (LR Exponent Fit: 0.26)". x "Base Learning Rate", logarithmic base 2, with different ranges: Standard $2^{-13}$ to $2^{-7}$, NTK $2^{-7}$ to $2^{-1}$, muP $2^{-11}$ to $2^{-5}$, Mean-Field $2^{-7}$ to $2^{-1}$. y "Eval Loss", linear, ticks 2.6 to 3.4. Legend: D=128, 256, 512, 768, 1024, 1536, 2048, 2560, 3072, 4096, 6144, 8192, 12288, 16384, all blue with different marker shapes; the best point of each curve is orange and unconverged or extrapolated tails are dotted. Curves for D from 512 up are visible (the two narrowest lie above the axis range), and wider models have lower loss, from about 3.26 to 3.30 at D=512 down to about 2.57 to 2.63 at D=16384. The orange best points sit near $2^{-9.5}$ to $2^{-9}$ for Standard, $2^{-4.5}$ to $2^{-3.5}$ for NTK and $2^{-8.75}$ to $2^{-8}$ for muP. In Mean-Field they range from about $2^{-4}$ for narrow models up to $2^{-2}$ or $2^{-2.75}$ for some wide ones.

Per-layer LRs dictated by the scaling exponents generally improve performance

## Slide 34 — Significant gains from respecting the scaling

A table. In the "Printed" cells below, bold is as on the slide; "(red)" marks the values the slide prints in bold red.

| Optimizer | Parametrization | Global LR + default constants | Per-layer LR (full align) + default constants | Per-layer LR (full align) + optimal constants | Per-layer LR (no align) + optimal constants |
| --- | --- | --- | --- | --- | --- |
| SGD | STP | 3.657 | 3.510 | 3.385 | **3.318** |
| SGD | NTK | 3.732 | 3.627 | **3.313** (red) | 3.324 |
| SGD | muP | 4.224 | 4.184 | **3.809** | 4.222 |
| SGD | MFP | 4.092 | 4.319 | 4.092 | **3.898** |
| Adam | STP | 2.625 | 2.576 | **2.572** (red) | 2.575 |
| Adam | NTK | 2.592 | 2.615 | 2.591 | **2.581** |
| Adam | muP | 2.727 | 2.646 | 2.599 | **2.590** |
| Adam | MFP | 2.638 | **2.630** | 2.633 | 2.638 |
| Adam+PS | STP | 2.580 | 2.613 | 2.675 | **2.577** |
| Adam+PS | NTK | 2.570 | 2.623 | 2.667 | **2.566** (red) |
| Adam+PS | muP | **2.574** | 2.655 | 2.606 | 2.575 |
| Adam+PS | MFP | 2.624 | 2.640 | 2.772 | **2.623** |

As we go the right and pick the ‘right’ LR scalings we get significant improvements

## Slide 35 — Recap: muP

Three pale blue boxes:

- We want stability and ‘feature learning’ at once as we scale (width)
- Rough order-of-magnitude calculations are very helpful tools
- Practical scaling constraints (a,b,c)-parametrization derived from the math

## Slide 36 — From muP to muon

![Slide 36 — From muP to muon](../images/05-mup-muon-scaling-optimizers/slide-36.jpg)

**Story so far:** we want activations and logits to be stable and maximal $(\Delta z_l = \Theta(1))$

**For muP**: find a series of inits and scalings that roughly enable this
**Another view:** find parameter updates that naturally follow this

**Figure:** a contour plot. Axes $w_1$ (linear, -1 to 4) and $w_2$ (linear, ticks 0 to 3). Grey tilted elliptical contours centred on the minimum (dark dot at the origin), elongated from lower left to upper right; the inner ones close inside the plot, the outer ones run off it. A black dot at about (2.55, 1.7) is the centre of a large shaded disc with a dashed blue boundary, crossed by parallel, slightly falling blue lines (level lines of the linearized objective). A black arrow goes from the dot down to the point of the disc's boundary at about (2.45, 0.47), where a short black tangent line touches it. A second, thinner dashed circle of the same size is centred on that point. From there a blue zig-zag path with dot markers (points at about (1.7, 1.12), (1.65, 0.33), (1.16, 0.74), (1.1, 0.23), (0.78, 0.49), and so on) shrinks toward the origin.

## Slide 37 — Core idea: what’s the right geometry for optimization?

Gradient descent can be viewed as optimizing a linearization within a neighborhood

$$\theta_t = \theta_{t-1} + \arg\min_{\Delta\theta} \left( \lt g_t, \Delta\theta \gt + \frac{1}{2\eta} \Vert \Delta\theta \Vert_2^2 \right)$$

How should we be picking this neighborhood? Why l2?

**Figure:** the same contour plot as slide 36.

## Slide 38 — Neighborhoods from muP style ideas

What does muP have to say about the ‘right’ metric?

$$z_{L+1}^1 = n^{-a_{L+1}} W_{L+1}^1 z_L^1 = n^{-a_{L+1}} (W_{L+1}^0 + \Delta W_{L+1}^1)(z_L^0 + \Delta z_L^1)$$

$$= n^{-a_{L+1}} W_{L+1}^0 z_L^0 + n^{-a_{L+1}} W_{L+1}^0 \Delta z_L^1 + n^{-a_{L+1}} \Delta W_{L+1}^1 z_L^0 + n^{-a_{L+1}} \Delta W_{L+1}^1 \Delta z_L^1$$

There is actually a term we can very easily control with the optimizer..

$\Vert n^{-a_l} \Delta W_l z_l \Vert = n^{-a_l} \Vert z_l \Vert$ if we have that $\Delta W_l$ is an *isometry (for square W).*

(As printed. The incoming activations are $z_{l-1}$ in the notation of the other slides.)

In a pale blue box:

*Can we update our parameters via an isometry?*

$$\Delta W^t = \arg\min_{\Vert \Delta W \Vert_{op} \leq \rho} \lt G, \Delta W \gt_F$$

## Slide 39 — Idealized Muon

By the duality between operator and nuclear norms, for the SVD $G = U \Sigma V^\top$,

$$\Delta W^t = \arg\min_{\Vert \Delta W \Vert_{op} \leq \rho} \lt G, \Delta W \gt_F = -\rho U V^\top$$

This gives rise to what I’d call the ‘idealized muon’

In a pale blue box:

**Idealized muon.** Inputs: scalar LR η, matrix LR ρ

For each matrix valued parameters, set

$$W^t = W^{t-1} + \arg\min_{\Vert \Delta W \Vert_{op} \leq \rho} \lt G, \Delta W \gt_F = W^{t-1} - \rho U V^\top$$

For each scalar valued parameters, set

$$W^t = W^{t-1} + \arg\min_{\Vert \Delta W \Vert_2 \leq \eta} \lt G, \Delta W \gt_F = W^{t-1} - \eta G$$

(As printed. The exact minimizer over an $\ell_2$ ball of radius $\eta$ would be $-\eta G / \Vert G \Vert_2$; the slide writes $-\eta G$, the plain gradient step.)

## Slide 40 — Practical Muon (newton schultz)

**Algorithm 2** Muon (reproduced box)

**Require:** Learning rate $\eta$, momentum $\mu$

1. Initialize $B_0 \leftarrow 0$
2. **for** $t = 1, \ldots$ **do**
3. $\quad$ Compute gradient $G_t \leftarrow \nabla_\theta \mathcal{L}_ t(\theta_{t-1})$
4. $\quad$ $B_t \leftarrow \mu B_{t-1} + G_t$
5. $\quad$ $O_t \leftarrow \mathrm{NewtonSchulz5}(B_t)$
6. $\quad$ Update parameters $\theta_t \leftarrow \theta_{t-1} - \eta O_t$
7. **end for**
8. **return** $\theta_t$

**Changes from idealized Muon**

1. Use momentum $B_t$, not the gradient
2. Use NewtonSchultz5, not SVD + sign
3. Use AdamW (or some other advanced optimizer) for the other parameters, not SGD.

(The algorithm box spells the routine "NewtonSchulz5"; the slide's own text spells it "Schultz".)

## Slide 41 — What’s Newton Schultz..?

**Systems concern:** Doing the SVD is very slow. Newton-Schultz is a fast, loose approx.

**Core trick:** Instead of the SVD, consider $\mathrm{G} \to G (G^\top G)^{-\frac{1}{2}} = \mathrm{U V}^\top$.

In a pale blue box:

How do we compute $(G^\top G)^{-\frac{1}{2}}$ efficiently? (3rd order) Newton-Schultz is the following eq.

$$Y_{k+1} = \frac{1}{2} Y_k (3I - (G^\top G) Y_k^2)$$

Once we have $(G^\top G)^{-\frac{1}{2}}$, multiply once by G to get what we want. It’s all matmuls!

Below the box:

The ‘real’ Muon uses the quintic expansion with nonstandard coefficients (but the idea is the same)

$$\mathrm{Y_{k+1}} = \mathrm{Y_k} \left[ a \mathrm{I} - b (\mathrm{G}^\top \mathrm{G}) \mathrm{Y_k^2} + c \left( (\mathrm{G}^\top \mathrm{G}) \mathrm{Y_k^2} \right)^2 \right]$$

## Slide 42 — From nanoGPT to scale

![Slide 42 — From nanoGPT to scale](../images/05-mup-muon-scaling-optimizers/slide-42.jpg)

Two charts, joined by a blue arrow; a second arrow after the right chart points off toward the edge of the page.

**Left chart:** "Optimizer comparison by time (NanoGPT speedrun)". x "Wallclock time on 8xH100", linear, 0 to 25; y "Validation loss", linear, ticks 3.3 to 4.1. Five series (with step times from the legend):

- Adam (blue), 139ms/step: about 3.61 at time 5, 3.42 at 10, ends about 3.34 at 11.8.
- DistributedShampoo (UpdateFreq=10) (orange), 179ms/step: about 3.58 at 5, 3.45 at 10, ends 3.28 at 15.2.
- DistributedShampoo (UpdateFreq=32) (green), 154ms/step: about 3.56 at 5, 3.42 at 10, ends 3.29 at 13.1.
- SOAP* (red), 301ms/step: about 3.70 at 5, 3.52 at 10, 3.45 at 15, 3.38 at 20, ends 3.275 at 25.6.
- Muon (purple), 142ms/step: about 3.50 at 5, 3.35 at 10, ends 3.275 at 12.

Footnote: "*SOAP is under active development. Future versions will significantly improve the wallclock overhead." Muon is lowest at every time; Adam and the orange curve cross at about time 9.

**Right chart:** "NanoGPT speedrun scaled up to 1.5B parameters". x "Training tokens", linear, 0.0 to 1.0 (times 1e10); y "FineWeb val loss", linear, 2.7 to 3.5. A dashed grey horizontal line at about 2.77. Four series:

- llm.c baseline (grey): about 3.29 at 0.2, 3.09 at 0.4, 2.97 at 0.6, 2.89 at 0.8, ends 2.85 at 0.99.
- +Speedrun tweaks w/ tuned AdamW (blue): about 3.16 at 0.2, 3.00 at 0.4, 2.93 at 0.6, 2.86 at 0.8, ends 2.77 at 1.0.
- +Speedrun tweaks w/ Muon (orange): follows the green curve up to about 0.54, then 2.88 at 0.6, 2.81 at 0.8, ends 2.73 at 1.0.
- +Speedrun tweaks w/ Muon, 25% fewer tokens (green): about 3.08 at 0.2, 2.95 at 0.4, 2.85 at 0.6, ends 2.77 at 0.75.

"Experiments sponsored by Hyperbolic".

In a pale blue box: Original Jordan keller blog: clear wins on nanoGPT + scale up experiments

## Slide 43 — Muon in the wild

![Slide 43 — Muon in the wild](../images/05-mup-muon-scaling-optimizers/slide-43.jpg)

Paper header reproduced at top right: "Muon is Scalable for LLM Training", Technical Report, by Jingyuan Liu, Jianlin Su, Xingcheng Yao, Zhejun Jiang, Guokun Lai, Yulun Du, Yidao Qin, Weixin Xu, Enzhe Lu, Junjie Yan, Yanru Chen, Huabin Zheng, Yibo Liu, Shaowei Liu, Bohong Yin, Weiran He, Han Zhu, Yuzhi Wang, Jianzhou Wang, Mengnan Dong, Zheng Zhang, Yongsheng Kang, Hao Zhang, Xinran Xu, Yutao Zhang, Yuxin Wu, Xinyu Zhou, Zhilin Yang (Moonshot AI; UCLA).

**Left chart:** x "PFLOP/s-days", logarithmic, $10^{-1}$ to $10^1$; y "LM loss", ticks 2.2 to 3.0, logarithmic (the tick spacing narrows upward). Two series of stars with dashed fit lines: Muon (blue) and AdamW (red), parallel straight lines with Muon lower. Approximate points at x = 0.21, 0.53, 1.18, 2.2, 4.0: Muon 2.725, 2.575, 2.49, 2.41, 2.335; AdamW 2.85, 2.68, 2.59, 2.50, 2.42. A black arrow from the AdamW line (near x = 8) to the last Muon star is labelled "0.519x FLOPs".

**Right chart:** x "Training FLOPs", logarithmic, ticks 2e22, 5e22, 1e23, 2e23, 5e23, 1e24; y "MMLU Score", linear, 50 to 80. Legend: "MMLU Performance Frontier" (blue dashed line, with the region above shaded). Two red stars on the frontier: Moonlight-2.4B-1.2T (about $1.7 \times 10^{22}$, 60.6) and Moonlight-2.4B-5.7T (about $8 \times 10^{22}$, 70). The frontier continues to Qwen-2.5-14B (about $1.6 \times 10^{24}$, 79.3). Orange dots below it, with approximate MMLU scores: DeepSeek-V3-Small-2.4B 53.3, DeepSeek-V2-Lite-2.4B 58.2, DCLM-7B 64.4, OLMo-0424-7B 54.3, Llama-2-13B 55.7, MAP-Neo-7B 58.0, OLMo-2-7B 63.7, StableLM-2-12B 62.4, Qwen-2.5-3B 65.6, Gemma-2-9B 70.6, OLMo-2-13B 67.5, Llama-3.1-8B 66.9, Qwen-2.5-7B 74.4.

Muon works at scale

## Slide 44 — Stability patches for muon (kimi)

![Slide 44 — Stability patches for muon (kimi)](../images/05-mup-muon-scaling-optimizers/slide-44.jpg)

The "Muon is Scalable for LLM Training" header (slide 43) is reproduced at top right.

**Kimi’s muon implementation has a few practical patches**

1. **Weight decay** (adding the usual AdamW decay into the muon update)
2. **Consistent RMS updates** (scale by $\sqrt{\max(A, B)}$ for rectangular matrices)

…and make it match AdamW’s average step size (x0.2) (in grey)

**Table 1: Controlling Muon’s Update RMS Across Different Model Params**

| Methods | Training loss | Validation loss | query weight RMS | MLP weight RMS |
| ------- | ------------- | --------------- | ---------------- | -------------- |
| Baseline | 2.734 | 2.812 | 3.586e-2 | 2.52e-2 |
| Update Norm | **2.72** | **2.789** | 4.918e-2 | 5.01e-2 |
| Adjusted LR | 2.721 | **2.789** | 3.496e-2 | 4.89e-2 |

**Figure:** x "Training Iterations", linear, 0 to about 66000; y "Validation Loss", ticks 2.25 to 2.55. Three series with dot markers every 3000 iterations: AdamW (green), Muon w/o weight decay (red), Muon w/ weight decay (blue). Approximate values at 9000, 21000, 39000, 51000, 66000: AdamW 2.54, 2.43, 2.33, 2.30, 2.26; Muon w/o 2.48, 2.37, 2.29, 2.28, 2.26; Muon w/ 2.49, 2.39, 2.31, 2.28, 2.24. Red is below blue until they cross at about 48000 to 51000; after that blue is lowest. AdamW is highest throughout.

**Inset:** y "Difference in Val Loss (Vanilla Muon - Muon w/ weight decay)", -0.025 to 0.02; x "Training Iterations". One curve from about -0.005 at 3000 down to -0.023 at 24000, crossing zero near 50000 and reaching 0.017 at 66000. Annotations (typos as printed): "Vanilla Moun wins 0.023 at iteration 24000" and "Moun w/ weight decay wins 0.017 at iteration 66000".

Caption: "Figure 2: Validation loss curves for AdamW (green), Muon without weight decay (red), and Muon with weight decay (blue)."

(And QK-clip, in the actual K2 report)

## Slide 45 — Why does muon work

A screenshot of a blog post:

> **Why is it good to orthogonalize the update?**
>
> We would first like to observe that one valid answer would be: It just is OK? (Shazeer 2020)

An inset excerpt from a paper follows. Its first line is struck through by hand (the struck words read approximately "to implement, and have no apparent computational drawbacks"); the rest reads: "We offer no explanation as to why these architectures seem to work; we attribute their success, as all else, to divine benevolence."

> But, for a theoretically-flavored motivation descending from Bernstein & Newhouse (2024)’s analysis of Shampoo (Gupta et al. 2018), see the relationship to Shampoo section.
>
> And for an empirically-flavored motivation, we observe that based on manual inspection, the updates produced by both SGD-momentum and Adam for the 2D parameters in transformer-based neural networks typically have very high condition number. That is, they are almost low-rank matrices, with the updates for all neurons being dominated by just a few directions. We speculate that orthogonalization effectively increases the scale of other “rare directions” which have small magnitude in the update but are nevertheless important for learning.

("relationship to Shampoo" is underlined as a link.)

In a pale blue box: Our muP argument is one (this is the Bernstein and Newhouse argument), but also there’s some empirical tests you can do about the ‘update rank’

## Slide 46 — Impact of netwon schultz

![Slide 46 — Impact of netwon schultz](../images/05-mup-muon-scaling-optimizers/slide-46.jpg)

**Some interesting facts about muon..**

**Left chart:** "One-step singular-value maps". x "input singular value", linear, 0.0 to 1.2; y "output singular value after one step", linear, 0.0 to 1.2. Four curves:

- identity (blue): the diagonal.
- exact polar target (orange): horizontal at 1.0.
- classical NS (green): rises to 1.0 at input 1.0, then falls to 0.94 at 1.2.
- Muon quintic (red): rises steeply to 1.2 at about 0.56, falls to a minimum of about 0.68 at 1.05, then rises to 0.94 at 1.2.

The red curve crosses 1.0 at about 0.34 and 0.79, and crosses the identity at about 0.87.

Caption: The ‘coefficients’ do not have the right fixed point

**Right chart:** "Muon quintic vs classical Newton–Schulz". x "iteration", 0 to 5; y "singular value", linear, 0.0 to 1.2. Eleven legend entries: Muon (solid, dots) and classic (dashed, crosses) for each starting value σ0, plus "exact polar" (dotted blue line at 1.0, a reference). Approximate values at iterations 0 to 5:

| Series (colour) | 0 | 1 | 2 | 3 | 4 | 5 |
| --------------- | - | - | - | - | - | - |
| Muon, σ0=0.01 (blue) | 0.01 | 0.04 | 0.12 | 0.40 | 1.09 | 0.70 |
| classic, σ0=0.01 (orange) | 0.01 | 0.02 | 0.02 | 0.03 | 0.05 | 0.08 |
| Muon, σ0=0.05 (green) | 0.05 | 0.17 | 0.57 | 1.20 | 0.94 | 0.76 |
| classic, σ0=0.05 (red) | 0.05 | 0.07 | 0.11 | 0.17 | 0.25 | 0.37 |
| Muon, σ0=0.1 (purple) | 0.10 | 0.34 | 0.99 | 0.71 | 1.11 | 0.71 |
| classic, σ0=0.1 (brown) | 0.10 | 0.15 | 0.22 | 0.33 | 0.47 | 0.66 |
| Muon, σ0=0.3 (pink) | 0.30 | 0.91 | 0.80 | 0.97 | 0.73 | 1.08 |
| classic, σ0=0.3 (grey) | 0.30 | 0.44 | 0.61 | 0.80 | 0.95 | 1.00 |
| Muon, σ0=0.6 (olive) | 0.60 | 1.19 | 0.91 | 0.80 | 0.97 | 0.72 |
| classic, σ0=0.6 (cyan) | 0.60 | 0.79 | 0.94 | 0.99 | 1.00 | 1.00 |

Caption: But it’s fine – fast approx. in 5 steps

## Slide 47 — Questioning muon

![Slide 47 — Questioning muon](../images/05-mup-muon-scaling-optimizers/slide-47.jpg)

**Left paper:** "Delving into Muon and Beyond: Deep Analysis and Extensions", by Xianbiao Qi, Marco Chen, Jiaquan Ye, Yelin He, Rong Xiao.

**Its figure:** x "Iteration", linear, 0 to 200000; y "Val loss", linear, ticks 2.86, 2.97, 3.08, 3.19, 3.30. Eight series: adamw-p=0 (red), p=1/2 (black), p=1/4 (blue), p=1 (dark slate), all solid; sgdw-p=0, 1/2, 1/4, 1 in the same colours, dashed. The four adamw curves and sgdw-p=1/4 lie almost on top of each other, ending near 2.88; sgdw-p=0 and then sgdw-p=1/2 are slightly above; sgdw-p=1 is far higher, still about 3.11 at the end, with spikes. Below the chart:

- adamw-p=0: loss = 2.879
- **adamw-p=1/2: loss = 2.870** (bold)
- adamw-p=1/4: loss = 2.872
- adamw-p=1: loss = 2.871
- sgdw-p=0: loss = 2.887
- sgdw-p=1/2: loss = 2.895
- sgdw-p=1/4: loss = 2.876
- sgdw-p=1: loss = 3.092

Caption: "Figure 4. Comparison of four spectral exponents $p \in \lbrace 0, \frac{1}{4}, \frac{1}{2}, 1 \rbrace$ applied to either the first-moment momentum $M_t$ or the RMS-normalized update $M_t \oslash \sqrt{V_t}$, each shown at its tuned learning rate. Dashed curves correspond to momentum-input variants, while solid curves correspond to RMS-normalized-input variants."

**Right paper:** "Muon is Not That Special: Random or Inverted Spectra Work Just as Well", by Zakhar Shumaylov, Nathaël Da Costa, Peter Zaika, Bálint Mucsányi, Alex Massucco, Yoav Gelberg, Carola-Bibiane Schönlieb, Yarin Gal, Philipp Hennig (University of Cambridge, University of Tübingen, University of Oxford).

**Its figures:** three small panels, "Muon", "Kaon" and "Freon", plotting values against "Index" (linear, 0 to about 768) on a logarithmic y axis with no printed tick labels. Muon is a flat red line. Kaon is a scatter of green dots spread at and below that level. Freon has three solid curves labelled 1/3 (purple, falling), 2/3 (orange, rising) and 1/1 (yellow, rising more steeply), with grey dashed references "Muon (1/2)" (flat) and "SGD (0)" (falling steeply).

Below, a chart with x "Optimizer step", linear, 0 to 2000, and y "Validation loss", logarithmic, labelled $4 \times 10^0$, $5 \times 10^0$, $6 \times 10^0$. Four series: Muon (red), Kaon (green), Freon c=2/3 (orange), Freon c=3/4 (light orange). They nearly coincide, falling from above 6 to about 3.4 by step 1900; Freon c=3/4 is very slightly higher early on.

**More evidence that the precise spectrum is not important (and uniform isn’t optimal)**

## Slide 48 — Recap: Muon

Three pale blue boxes:

- MuP’s “update constraints” give natural ideas for a new type of optimizer update
- Polar decompositions can be practical (and effective) with newton-schultz
- But maybe the ‘unit singular value’ story isn’t quite 100% right

## Slide 49 — Recap: Optimizers 1

**Optimization is complex!** A complicated interplay of (light) theory and empirics

Four small figures repeated from earlier material:

1. "Target Accuracy: 0.990", steps to target against batch size, both axes log base 2 (the noisy quadratic model lecture).
2. The weight-norm diagram: a dashed circle ("Equilibrium Weight Norm"), a weight vector, its gradient and weight-decay components and the "Combined Update", with the "Effective Step".
3. The "Our Work" panel of the learning-rate transfer chart (slide 31), with "optimum stable".
4. "Muon quintic vs classical Newton–Schulz" (slide 46).

**Some lessons..**

In a pale blue box:

1. What are the ‘core phenomena’? (norms, feature update, singular values)
2. What’s the right model? (NQM, norm-invariant loss, scaling limits)
3. What’s the limits of the theory? (e.g., NQM vs Muon)
