# Licence and copyright

This repository is a **study aid compiled from Stanford CS312 course material**. Three layers of authorship sit
here, with different copyright positions.

## Layer 1 — the compilation's own editorial work

Copyright (c) 2026 chaimantec, under the terms in [`LICENSE`](LICENSE) (MITNC-1.0). This covers only what is
original to the compilation: `INDEX.md`, `AGENTS.md`, `BUILD_LOG.md`, `TODO.md`, `SEE_ALSO.md`, `kb.json`,
`sources.md`, this file, and the explanatory prose in `wiki/`. It does not cover the lecture content those pages
describe, or passages that quote a lecturer or a slide.

`raw/transcripts/` and `raw/slides/` are derivative works. The copy-editing, the `[Ed: …]` notes and the figure
descriptions are the compilation's; the lecture and slides beneath them are not, and `LICENSE` does not
relicense them. The verbatim captions are deliberately not published here. They can be fetched again from the public
video, whose link is in each transcript's header.

## Layer 2 — Stanford CS312 course material

**No licence exists, and none is granted here.** The lectures and decks are the work of Tatsunori Hashimoto, Suhas
Kotha and the CS312 course staff (Stanford University, Fall 2026), published at
<https://deep-learning-alchemy.github.io/> and on YouTube. That includes the quiz papers and answer slides. The site says that "All recordings and class materials
will be made public". As checked on 2026-12-26, neither the site nor the decks of Lectures 1, 2 and 3 state a licence (nor do the decks of Lectures 4, 5, 6, 7, 8 and 9 and the papers and answer slides of Quizzes 1 and 2, the paper, solutions and answer slides of Quiz 3, and the paper, answer slides and interactive quiz page of Quiz 4, checked on 2026-12-27, and of Quizzes 5 and 6 and the decks of Lectures 10 and 11, checked on 2026-12-28), and publicly
available is not the same as licensed.

The images in `raw/images/` and the material described in `raw/slides/` are reproduced for study and commentary,
relying on fair use (17 U.S.C. § 107) and not on any permission. Only slides that carry a figure are rendered.

**Takedown.** If an instructor or any rights holder asks for an image or a transcription to be removed, it will be
deleted along with every link to it.

## Layer 3 — third-party images reproduced inside the decks

These belong to their owners. Attributions are taken from what is visible on the slides or said in the lecture.

### Lecture 1 — Deep Learning by Prediction: Intro

Deck: [lecture_01.pdf](https://deep-learning-alchemy.github.io/assets/slides/lecture_01.pdf). Rendered: 22 slides, in
`raw/images/01-intro-deep-learning-by-prediction/`.

| Slide | Third-party content (as identifiable from the slide) |
| --- | --- |
| 3 | A GPT-2 diagram, a photograph of Waymo vehicles, an AlphaFold graphic, and a photograph of the AlphaGo–Lee Sedol match. Not credited. |
| 4 | A bias-variance chart and a double-descent chart. Not credited. |
| 5 | A "Regularized parameter scaling" chart. Not credited. |
| 6 | Learning-rate panels with a "Scaler Topics" logo; a river-valley picture and a "Gradient Descent Dynamics" plot, not credited on the slide (the lecturer credits the figure to Kaiyue's paper). |
| 7 | A video still labelled "Ali Rahimi - NIPS 2017 Test-of-Time Award presentation"; excerpts of Noam Shazeer, "GLU Variants Improve Transformer" (2020). |
| 11 | A portrait of Johannes Kepler and an illustration of the 1919 eclipse observation. Not credited. |
| 12 | An ImageNet leaderboard, credited to "@PapersWithCode", and a next-word prediction illustration, not credited. |
| 13 | A black cube, a multimeter icon and a "model loss" plot. Not credited. |
| 35 | An in-context-learning figure, a "Mean Zero-Shot Accuracy" chart and a "20M − Pass@1" chart. The slide's captions refer to GPT-3, Anthropic and chess models, without citations. |
| 47 | Figure 4 of the DCLM paper, identified by its own caption. |
| 20, 32, 42, 45, 46, 49, 51, 52, 54, 60, 61, 63 | No third-party content identified: the course's own charts and diagrams. |

### Lecture 2 — Hyperparameter Tuning, Scaling Laws & Debugging

Deck: [lecture_02.pdf](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf). Rendered: 38 slides, in
`raw/images/02-hyperparameter-tuning-scaling-laws-debugging/`. **Slide 9 is altered from the PDF page**: two white rectangles that cover part of
the embedded heatmap were removed, so the image shows the whole figure.

| Slide | Third-party content (as identifiable from the slide or the lecture) |
| --- | --- |
| 4 | A researcher icon, a code screenshot and a test-loss chart (Baseline / SBP / Oracle). Not credited. |
| 5, 16 | A contour plot from the Step Law paper (StepFun); slide 5 also has the Kaplan et al. chart of slide 25 and a random-walk plot, not credited. |
| 7 | Learning-rate panels, not credited; the learning-curve chart of slide 27. |
| 9 | A heatmap from the instructors' work on differentially private language models. Not credited on the slide. |
| 10, 11 | Charts from a paper by Suhas Kotha (as said in the lecture). |
| 12 | Kaiyue Wen et al., "Fantastic Pretraining Optimizers and Where to Find Them". |
| 15, 17 | Houyi Li et al., "Predictable Scale: Part I, Step Law". |
| 19 | A kernel-launch timeline and a vmap diagram. Not credited. |
| 23 | A training-cost chart, attributed in the lecture to Epoch AI. |
| 24 | A drug-discovery pipeline and a model-systems figure. Not credited. |
| 25 | Kaplan et al. (2020), as said in the lecture. |
| 26 | Cortes, Jackel, Solla, Vapnik and Denker, "Learning Curves: Asymptotic Values and Rate of Convergence". |
| 27 | Kolachina et al. (2012). |
| 28 | Hestness et al. (2017), Figure 1 and an accompanying schematic. |
| 29 | Kaplan et al. (2020) and Rosenfeld et al. (2020). |
| 30 | The Marin scaling blog, <https://openathena.ai/blog/delphi/>. |
| 31 | Scaling curves from the DeepSeek paper, as said in the lecture; a Kaplan–Chinchilla reconciliation diagram, not credited. |
| 35 | A gradient-descent paths diagram. Not credited; reused on slide 39 with the random-walk plot and an attractor image. |
| 38 | Keller Jordan, "On the Variance of Neural Network Training with respect to Test Sets and Distributions" (ICLR 2024). |
| 40 | A chaotic-trajectory plot and a double-pendulum image. Not credited. |
| 41 | A chart from "Edge of Stability" by Jeremy Cohen and others, as said in the lecture. |
| 43 | Cartoons from the Minitab blog linked on the slide. |
| 47 | A convolutional-network diagram. Not credited. |
| 48 | A training-dashboard screenshot from the instructors' lab, as said in the lecture. |
| 49 | Charts of learning-rate schedules from two papers, not credited on the slide; the lecturer attributes one to "Martin Jaggi and friends". |
| 50 | Glorot and Bengio, "Understanding the difficulty of training deep feedforward neural networks". |
| 51 | Xiong et al., "On Layer Normalization in the Transformer Architecture". |
| 52 | Dehghani et al., "Scaling Vision Transformers to 22 Billion Parameters". |
| 54, 55 | Dashboards and analysis charts from the Marin project. |
| 6, 8, 34, 45 | No third-party content identified, apart from icons: the course's own charts and diagrams. |

### Lecture 3 — The Noisy Quadratic Model, Momentum & Weight Decay

Deck: [lecture_03.pdf](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pdf) and
[lecture_03.pptx](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pptx). Rendered: 30 slides, in
`raw/images/04-noisy-quadratic-model-momentum-weight-decay/`. **Slides 5–8, 12, 19, 20, 23, 24, 36 and 38 are composites**: the PDF page, with the first
frame of its animation replaced by a finished or late frame of the same animation from the `.pptx`.

| Slide | Third-party content (as identifiable from the slide or the lecture) |
| --- | --- |
| 3 | An SGD-against-Adam learning-curve chart and a Muon-against-AdamW chart. Not credited. |
| 13 | Loss surfaces with and without skip connections, and Hessian and preconditioner diagrams, not credited; title block of Ba, Kiros and Hinton, "Layer Normalization"; a weight-norm diagram in the style of slide 35. |
| 17, 26 | Zhang et al. (2019), "Which Algorithmic Choices Matter at Which Batch Sizes?". |
| 27 | Marek et al., "Small Batch Size Training for Language Models". |
| 30 | Charts from an extension of the noisy quadratic model to scaling laws, credited to "li et al". |
| 31 | The chart of Lecture 2, slide 41. |
| 34 | "Figure from Xiong 2020". |
| 35 | Weight-norm diagram from <https://whenwen.github.io/wd_blog/public/weight-decay-part-2.html>. |
| 37 | An equation from "Guodong et al", <https://openreview.net/pdf?id=B1lz-3Rct7>; the charts are the course's own. |
| 39 | Defazio (2025); the diagram of slide 35. |
| 40 | van Laarhoven (2017), "Guodong et al 2019", D'Angelo et al. (2024). |
| 42 | Transformer diagrams. Not credited. |
| 45, 46 | Wen et al., "Fantastic Pretraining Optimizers and Where to Find Them II: Hyperball Optimization". |
| 47 | Hägele et al., "Improving Neural Network Training by Decoupling the Magnitude and Direction of Weight Vectors". |
| 48 | The effective-learning-rate chart of slide 40 and the diagram of slide 35. |
| 5–8, 12, 19, 20, 22–24, 33, 36, 38 | No third-party content identified: the course's own charts and animations. Slide 12 cites Bock and Weiss, and Reddi et al. |

### Lecture 4 — µP & Muon: Scaling Optimizers to Infinite Width

Deck: [lecture_04.pdf](https://deep-learning-alchemy.github.io/assets/slides/lecture_04.pdf). Rendered: 16 slides, in
`raw/images/05-mup-muon-scaling-optimizers/`.

| Slide | Third-party content (as identifiable from the slide or the lecture) |
| --- | --- |
| 7 | An "Open frontier model size over time" chart, not credited; a training-cost chart like that of Lecture 2, slide 23; a screenshot of a SemiAnalysis article. |
| 8 | An infinite-width network diagram, and a Bregman / Riemannian / non-Euclidean figure. Not credited. |
| 9 | The scaling curves of Lecture 2, slide 31, and the learning-rate chart of Lecture 3, slide 46 (Wen et al.). |
| 13 | A shallow-network diagram. Not credited. |
| 14 | Figure 1 and Table 3 of a paper by Greg Yang and others, as said in the lecture. |
| 19 | Figure 6 of Glorot and Bengio, shown in Lecture 2, slide 50. |
| 31 | Yang et al., "Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer". |
| 32, 33 | Everett et al., "Scaling Exponents Across Parameterizations and Optimizers". |
| 36 | A gradient-step diagram. Not credited. |
| 42 | Charts from Keller Jordan's Muon blog post. |
| 43, 44 | Liu et al. (Moonshot AI), "Muon is Scalable for LLM Training". |
| 47 | Qi et al., "Delving into Muon and Beyond"; Shumaylov et al., "Muon is Not That Special". |
| 2, 46 | No third-party content identified: the course's own charts. |

### Lecture 5 — Loss Landscapes: Basins, River Valleys & Saddle Points

Deck: [lecture_05.pdf](https://deep-learning-alchemy.github.io/assets/slides/lecture_05.pdf). Rendered: 38 slides, in
`raw/images/07-loss-landscapes-basins-river-valleys-saddle-points/`.

| Slide | Third-party content (as identifiable from the slide or the lecture) |
| --- | --- |
| 4 | Li et al. (2018), "Visualizing the Loss Landscape of Neural Nets". |
| 5 | Skorokhodov and Burtsev, "Loss Patterns of Neural Networks". |
| 9 | A saddle-surface plot. Not credited. |
| 14, 15, 47 | Wortsman, Ilharco et al. (2021), "Robust fine-tuning of zero-shot models". |
| 16 | Dang et al. (2025), "Weight Ensembling Improves Reasoning in Language Models". |
| 17–21 | Wortsman et al. (2022), "Model soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time". |
| 22 | Ilharco et al. (2022), "Editing Models with Task Arithmetic". |
| 25, 26 | Ainsworth et al. (2022), "Git Re-Basin: Merging Models modulo Permutation Symmetries"; slide 25's neuron-permutation diagram is not separately credited. |
| 27 | Lucas et al. (2021), "Analyzing Monotonic Linear Interpolation in Neural Network Loss Landscapes". |
| 28 | Fort et al. (2020), "Deep learning versus kernel learning: an empirical study of loss landscape geometry and the time evolution of the Neural Tangent Kernel". |
| 32 | Four surface plots. Not credited. |
| 36 | Meterez et al. (2026), "A Defense of the Quadratic Model". |
| 37 | Abreu et al. (2025), "The Potential of Second-Order Optimization for LLMs: A Study with Full Gauss-Newton". |
| 41 | Formulas and an oscillation diagram. Not credited beyond the links to Polyak (1963, 1990). |
| 43 | Xing et al. (2018), "A Walk with SGD". |
| 44 | Hägele et al. (2024), "Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations". |
| 45 | Wen et al. (2024), "Understanding Warmup-Stable-Decay Learning Rates: A River Valley Loss Landscape Perspective". |
| 46 | The river-valley picture of the Quiz 1 review, slide 23 (Wen et al. 2024), with an averaging diagram added; the aerial photograph is not credited. |
| 49 | Hu et al. (2024), "MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies". |
| 50 | "WSqD: A Horizon-Free Learning Rate Schedule for Large Model Training". |
| 54 | A video still signed "Andrew Ng", credited to "Hyperparameter Tuning, Regularization and Optimization, Coursera". |
| 58 | A semicircle-law histogram. Not separately credited; the slide cites Bray and Dean (2006). |
| 59 | Dauphin et al. (2014), "Identifying and attacking the saddle point problem in high-dimensional non-convex optimization". |
| 60 | Baldi and Hornik (1989), "Neural Networks and Principal Component Analysis: Learning from Examples Without Local Minima", Figure 2. |
| 61 | Jin et al. (2017), "How to Escape Saddle Points Efficiently". |
| 63 | "Saddle-to-Saddle Dynamics in Deep Linear Networks: Small Initialization Training, Symmetry, and Sparsity", Figure 1. |
| 2, 3, 7, 8, 12 | No third-party content identified: the course's own charts and diagrams. |

### Lecture 6 — Sharpness, Edge of Stability & Flat Minima

Deck: [lecture_06.pdf](https://deep-learning-alchemy.github.io/assets/slides/lecture_06.pdf). Rendered: 37 slides, in
`raw/images/08-sharpness-edge-of-stability-flat-minima/`. For the 24 slides with animations, the last frame comes from the course's
[.pptx](https://deep-learning-alchemy.github.io/assets/slides/lecture_06.pptx).

| Slide | Third-party content (as identifiable from the slide or the lecture) |
| --- | --- |
| 4–12, 16 | Credited in the footer to "Gradient Descent on Neural Networks Typically Occurs at the Edge of Stability"; the lecture says it closely follows the tutorial by Jeremy Cohen and Alex Damian at <https://centralflows.github.io>. |
| 18, 19, 23–27, 36–40, 42, 45, 48–50, 54 | "Understanding Optimization in Deep Learning with Central Flows", and the same tutorial. |
| 28 | Loss curves on six architectures. Not credited on the slide; same style as the central-flow figures. |
| 33 | "Momentum Further Constrains Sharpness at the Edge of Stochastic Stability", Figure 1 (Andreyev et al. 2026). |
| 59 | "Scaling Repeated-Data Pretraining: Batch Size, Regularization, and GPU-Time Tradeoffs". |
| 60 | "On Large-Batch Training for Deep Learning: Generalization Gap and Sharp Minima", Figure 1. |
| 62 | Andriushchenko et al. (2023), "A Modern Look at the Relationship between Sharpness and Generalization". |
| 63 | Dinh et al. (2017), "Sharp Minima Can Generalize For Deep Nets". |
| 64, 67 | Foret et al. (2020), "Sharpness-Aware Minimization for Efficiently Improving Generalization"; slide 67's boxed formula is not separately credited. |
| 68 | "Sharpness-Aware Pretraining Mitigates Catastrophic Forgetting". |

### Lecture 7 — Signal Propagation & Residual Connections

Deck: [lecture_07.pdf](https://deep-learning-alchemy.github.io/assets/slides/lecture_07.pdf). Rendered: 37 slides, in
`raw/images/10-signal-propagation-residual-connections/`.

| Slide | Third-party content (as identifiable from the slide or the lecture) |
| --- | --- |
| 4 | "Glorot & Bengio 2010". |
| 5 | Hinton, Osindero and Teh, as named on the slide. |
| 6, 38 | Activation histograms credited on the slide to "glorot"; the three-row orthogonal-initialization figure is not credited on the slide (the lecture names Andrew Saxe, Surya Ganguli and Jay McClelland). |
| 7, 8, 14 | Training curves and layer-response charts, not credited on the slide; the lecture attributes slide 7 to Kaiming He's ResNet paper and slide 14 to Kaiming He's work. |
| 10, 11, 13 | He, Zhang, Ren and Sun (2016), "Identity Mappings in Deep Residual Networks". |
| 15, 16 | Veit, Wilber and Belongie, "Residual Networks Behave Like Ensembles of Relatively Shallow Networks". |
| 17, 30 | Sun et al. (2025), "The Curse of Depth in Large Language Models", Figures 2 and 3. |
| 23, 24 | Phase-diagram and trainable-depth figures, not credited on the slides; slide 20 introduces this part with Schoenholz et al. (2017), "Deep Information Propagation". |
| 26 | De and Smith, "Batch Normalization Biases Residual Blocks Towards the Identity Function in Deep Networks". |
| 28, 29 | Transformer diagrams, not credited; gradient charts from "Xiong et al". Slide 28's line chart appears to be the course's own. |
| 31 | Kim et al., "Peri-LN: Revisiting Normalization Layer in the Transformer Architecture". |
| 32 | A Fixup chart and, as said in the lecture, histograms from the ReZero paper. |
| 37 | Figure 7 of a paper not credited on the slide (Andrew Saxe's, as said in the lecture). |
| 39 | Pennington, Schoenholz and Ganguli, "The Emergence of Spectral Universality in Deep Networks". |
| 41 | Figure 2 and accuracy charts, not credited there; slide 36 introduces Xiao et al., "Dynamical Isometry and a Mean Field Theory of CNNs: How to Train 10,000-Layer Vanilla Convolutional Neural Networks". |
| 43 | Dong, Cordonnier and Loukas, "Attention is not all you need: pure attention loses rank doubly exponentially with depth". |
| 45–47 | Not credited there; slide 36 introduces He et al. (2023), "Deep Transformers without Shortcuts: Modifying Self-attention for Faithful Signal Propagation". |
| 50, 52 | Zhu et al. (2025), "Hyper-Connections". |
| 53, 55 | Xie et al. (DeepSeek-AI), "mHC: Manifold-Constrained Hyper-Connections". |
| 56 | Scaling charts of the mHC paper, as the slide says, and a passage from the DeepSeek-V4 report. |
| 57, 58 | Kimi Team, "Attention Residuals". |
| 22, 25 | No third-party content identified: apparently the course's own charts. |

### Lecture 8 — Time Mixing: LSTMs, Attention & SSMs

Deck: [lecture_08.pdf](https://deep-learning-alchemy.github.io/assets/slides/lecture_08.pdf). Rendered: 30 slides, in
`raw/images/11-time-mixing-lstms-attention-ssms/`.

| Slide | Third-party content (as credited on the slide unless noted) |
| --- | --- |
| 11, 12 | Pascanu, Mikolov and Bengio (2013), "On the difficulty of training Recurrent Neural Networks". |
| 13, 14 | LSTM cell figure from Graves (2013). Slide 14 also repeats the transformer diagrams and the line chart of Lecture 7, slide 28. |
| 15 | Graves (2013); Gu and Dao (2023), the Mamba paper. |
| 17 | Graves (2013); Karpathy, Johnson and Fei-Fei (2015). |
| 18 | Cho et al. (2014); Chung et al. (2014). |
| 19 | Greff et al. (2015/17). |
| 21 | Khandelwal et al. (2018); the slide also cites Miller and Hardt (2019). |
| 22 | Bahdanau, Cho and Bengio, "Neural Machine Translation by Jointly Learning to Align and Translate". |
| 23 | Kaplan et al. (2020). |
| 28 | Clark, Khandelwal, Levy and Manning (2019). |
| 29 | Voita et al. (2019). |
| 30 | Olsson et al. (2022). |
| 31, 32 | Xiao, Tian, Chen, Han and Lewis (2023), the StreamingLLM paper. |
| 33 | Sun, Chen, Kolter and Liu (2024). |
| 38 | Mamba-2 block diagrams, not credited on the slide, which refers to "the mamba 2 paper". |
| 46 | Jelassi, Brandfonbrener, Kakade and Malach (2024). |
| 48 | Collins, Sohl-Dickstein and Sussillo (2017). |
| 51 | Arora et al. (2024), Figure 2. |
| 52 | Okpekpe and Orvieto (2025), Figure 1. |
| 54 | Qwen3-Next architecture and result charts, not credited on the slide beyond its title. |
| 55 | Wang, Zhu et al., "A Systematic Analysis of Hybrid Linear Attention". |
| 5, 8, 27, 40, 47, 50 | No third-party figure identified: apparently the course's own drawings and charts. Slide 50 takes its setup from a blog post by Wang (2026), and slide 40 cites the papers of the models it compares. |

### Lecture 9 — Depth vs. Width & Transformer Bottlenecks

Deck: [lecture_09.pdf](https://deep-learning-alchemy.github.io/assets/slides/lecture_09.pdf). Rendered: 32 slides, in
`raw/images/13-depth-vs-width-transformer-bottlenecks/`.

| Slide | Third-party content (as identifiable from the slide or the lecture) |
| --- | --- |
| 12 | "Figure 1: f crosses more than g", credited to Telgarsky (2016). |
| 13 | Folding and linear-region figures, credited to Montúfar, Pascanu, Cho and Bengio (2014). |
| 15 | Charts from Kaplan et al. (2020). |
| 17 | Figures 4 and 5 of Tay et al. (2022). |
| 18 | A bar chart of the MobileLLM paper, named on the slide without a citation. |
| 19, 20 | Figures of Fedus et al. (2022), the Switch Transformer. |
| 26, 29 | Figures from Hanin and Rolnick (2019). |
| 33 | The region picture of slide 29, the log-probability diagram of slide 37, and shortcut diagrams, not credited on the slide; slides 45 to 48 cite Liu et al. (2023) on that subject. |
| 34 | Transformer diagrams. Not credited. |
| 37, 38 | Godey and Artzi (2026). |
| 40 | Two charts from Bhojanapalli et al. (2020). |
| 44, 46 | Automaton and parity diagrams. Not credited on the slides; slide 45 cites Liu et al. (2023). |
| 45, 47, 48 | Liu, Ash, Goel, Krishnamurthy and Zhang (2023). |
| 5, 6, 11, 14, 16, 27, 28, 30, 35, 41, 43, 49, 50 | No third-party image identified: these look like the course's own charts and diagrams, drawn after the papers cited on them. |

Not rendered, but transcribed in the slide file: slides 4 and 9 (abstracts of Cybenko 1988 and Telgarsky 2016), 21 (equations of Dai et al. 2024) and 22 (an excerpt of Fedus et al. 2022).

### Lecture 10 — Regularization & Fine-Tuning with Limited Data

Deck: [lecture_10.pdf](https://deep-learning-alchemy.github.io/assets/slides/lecture_10.pdf). Rendered: 39 slides, in
`raw/images/15-regularization-fine-tuning-limited-data/`.

| Slide | Third-party content (as identifiable from the slide or the lecture) |
| --- | --- |
| 3 | Training-loss curves at fixed compute, cited on the slide as Kaplan et al. (2020) and Hoffman et al. (2022). |
| 4 | A chart from Sardana et al. (2025), with the Meta and Qwen logos. |
| 9 | Charts from Villalobos et al. (2024) and Sevilla and Roldán (2024), both linked to Epoch AI. |
| 11 | MNIST digits, a Penn Treebank parse tree, and two results tables of a paper whose rows read "Ours – AWD-LSTM-MoS". Not credited on the slide. |
| 20 | A bias–variance schematic. Not credited. |
| 24 | A ridge-regression chart, shown again on slide 35, which cites Nakkiran et al. (2021). |
| 27, 32, 39, 44, 48, 51, 52, 58, 67, 72, 83, 89 | Charts of *Pre-training under infinite compute* (arXiv 2509.14786), linked on slide 27, by authors who include Suhas Kotha. |
| 30 | Charts from Muennighoff et al. (2023) and, as cited on the slide, Kaplan et al. (2020) and Hoffman et al. (2022). |
| 42 | Four charts from Bahri et al. (2021). |
| 50 | A photograph of a car with labelled features, from Allen-Zhu and Li (2023). |
| 53 | The dropout diagram of Hinton et al. (2012). |
| 85 | A chart from Kim et al. (2026). |
| 93 | An in-context learning diagram. Not credited on the slide; the talk names the GPT-3 paper (≈58:05). |
| 94 | A diagram from Xie et al. (2021). |
| 99 | A chart from "Scaling Laws for Transfer", cited on the slide as Kaplan et al. (2021) and linked to arXiv 2102.01293. |
| 100 | Charts from Han et al. (2026) and Shen et al. (2026). |
| 106 | Charts from Watts et al. (2026). |
| 107 | Charts from Li et al. (2026). |
| 108 | A forgetting schematic labelled "a", on a slide citing McCloskey and Cohen (1989). Its source is not given. |
| 109, 110 | Figures from Marek et al. (2026). |
| 113 | Figures from Recht et al. (2019) and Miller et al. (2021). |
| 114 | A chart from Fang et al. (2022). |
| 22, 45, 103–105 | No third-party image identified: the course's own charts and diagrams. |

Not rendered, but transcribed in the slide file: slide 17 (a proposition and proof, not credited), slide 101 (a results table of Kim et al. 2025, with the Meta logo) and slide 7 (stock icons).

### Lecture 11 — Compression, Description Length & Generalization

Deck: [lecture_11.pdf](https://deep-learning-alchemy.github.io/assets/slides/lecture_11.pdf). Rendered: 30 slides, in
`raw/images/16-compression-description-length-generalization/`.

| Slide | Third-party content (as identifiable from the slide or the lecture) |
| --- | --- |
| 57 | Two charts from Chen et al. (2026), arXiv 2609.19107. |
| 60 | Figure 1 of Jha et al. (2026), arXiv 2609.11917. |
| 63 | Charts from a blog post by Chai (2026), linked on the slide. |
| 64 | A diagram and a bar chart from Goyal et al. (2024), arXiv 2310.02226. |
| 65 | The Quiet-STaR diagram of Zelikman et al. (2024), arXiv 2403.09629. |
| 69 | Figures 1 and 2 of Hochreiter and Schmidhuber (1997). |
| 71 | Two crops of a sketch from Keskar et al. (2016), shown whole on slide 67. |
| 72 | A quantization illustration. Not credited on the slide. |
| 76 | Figure 2 of Keskar et al. (2016), arXiv 1609.04836. |
| 77 | A chart from Marek et al. (2025), arXiv 2507.07101, and one cited as "Min, 2026" without a link. |
| 84 | Figure 2 of Goyal et al. (2025), arXiv 2404.07177, and Figure 1 of Mohri et al. (2026), arXiv 2605.19407. |
| 88 | An augmentation chart and a chart titled "Quality Self-Improvement". Neither is credited on the slide. |
| 89 | Photographs of a red panda and a koala, on a slide citing Zhang et al. (2018). Their source is not given. |
| 90 | An AutoAugment diagram and example images, on a slide citing Cubuk et al. (2018), arXiv 1805.09501. |
| 92 | Charts from Ngo et al. (2025), arXiv 2510.09768, and a message-passing diagram, not separately credited. |
| 93 | Figure 1 of Tai et al. (2019), arXiv 1901.11399. |
| 98, 101 | Equations pasted from HaoChen et al., arXiv 2106.04156. |
| 10, 26, 34, 53, 55, 58, 62, 70, 73, 75, 95, 99 | No third-party image identified: the course's own diagrams. |

Not rendered, but transcribed or described in the slide file: slide 6 (a screenshot of a Simons Institute video), slide 48 (a paragraph of Van Camp and Hinton 1993), slide 68 (values from Jiang et al. 2019) and slide 79 (two tables from the SAM paper).

### Lecture 12 — Reinforcement Learning: Deep Policy Gradients

Deck: [lecture_12.pdf](https://deep-learning-alchemy.github.io/assets/slides/lecture_12.pdf). Rendered: 29 slides, in
`raw/images/18-reinforcement-learning-deep-policy-gradients/`.

| Slide | Third-party content (as identifiable from the slide or the lecture) |
| --- | --- |
| 6 | Figure 1 of Ilyas et al. (2018), arXiv 1811.02553, and Figure 1 of Haarnoja et al. (2018), arXiv 1801.01290. |
| 7 | Charts from Yao et al. (2025), a web page linked on the slide, and Figure 16 of a Thinking Machines blog post (2025). |
| 8 | A chart from Cui et al. (2025), arXiv 2505.22617. The forward/reverse KL chart is not credited. |
| 9 | Charts from Pan et al. (2022), arXiv 2201.03544, and Gao et al. (2022), arXiv 2210.10760. |
| 15, 21, 36 | A Markov-decision-process diagram, policy-gradient sketches and a network diagram. Not credited on the slides. |
| 37 | Algorithm 1 and a chart from Cobbe et al. (2020), arXiv 2009.04416. |
| 44 | Figure 1 of a paper on overlapping RL systems. Not credited on the slide. |
| 56 | Figure 1 of the score centering paper, which the deck cites on slide 53 as Marek and Ryabinin (2026), arXiv 2609.20807. |
| 61 | An image of a maze and Figure 6, on a slide citing Schmidhuber (1991) and Burda (2018), arXiv 1808.04355. |
| 63, 64 | A diagram and Figure 5 of Pathak et al. (2017), arXiv 1705.05363. |
| 68, 69 | A diagram, Algorithm 1 and Figure 2 of the "Diversity is all you need" paper, not linked on the slides. |
| 76 | An RLHF pipeline diagram. Not credited on the slide. |
| 78 | Figure 7 of Ilyas et al. (2018), arXiv 1811.02553, and a table from the course's assignment. |
| 79 | A chart and an example from Singhal et al. (2024), arXiv 2310.03716. |
| 80 | A screenshot of a boat-racing game and two flowcharts. Not credited on the slide. |
| 82, 83 | Figures 2 and 9 and a chart from Gao et al. (2022), arXiv 2210.10760. |
| 84 | A diagram titled "Working of GANs", on a slide citing Goodfellow et al., arXiv 1406.2661. Its source is not given. |
| 3, 5, 34, 35, 38, 39, 40 | No third-party image identified: the course's own diagrams. |

Not rendered, but transcribed or described in the slide file: slide 18 (a cartoon still), slide 50 (excerpts from Yu et al. 2025, Mistral 2025, MAI 2026 and Zheng et al. 2025), slide 55 (equations from the score centering paper), slide 67 (equations from the "Diversity is all you need" paper) and slide 81 (an illustration, not credited).

### Quiz 1 review — Basic Hyperparameter Tuning and Scaling Predictions

Deck: [basics_answer_slides.pdf](https://deep-learning-alchemy.github.io/assets/quizzes/basics_answer_slides.pdf). Rendered: 29 slides, in
`raw/images/03-basic-hyperparameter-tuning-scaling-quiz/`. The quiz paper,
[basics_prediction_quiz.pdf](https://deep-learning-alchemy.github.io/assets/quizzes/basics_prediction_quiz.pdf), and the answer key of the
site's [interactive quiz page](https://deep-learning-alchemy.github.io/quiz-basics.html) are transcribed as text in `raw/quizzes/` and not rendered.

| Slide | Third-party content (as identifiable from the slide or the review) |
| --- | --- |
| 7 | Figure 11 of Keller Jordan, "On the Variance of Neural Network Training with respect to Test Sets and Distributions" (the figure of Lecture 2, slide 38). |
| 23 | A river-valley picture, credited on the slide to Wen et al. (2024); the aerial photograph is not credited. |
| 24 | Figure 5 and a validation-loss chart from Schaipp et al. (2024), credited on slide 23. |
| 30 | A chart from Wortsman et al. (2023). |
| 35 | Figure 1 of Defazio (2025), "AdamC". |
| 6, 8–11, 13, 14, 18, 20–22, 27–29, 36–39, 42, 43, 45, 48–50 | No third-party content identified: the course's own charts and diagram. |

### Quiz 2 review — Optimization Hyperparameter Invariants Predictions

Deck: [hyperparameter_scaling_answer_slides.pdf](https://deep-learning-alchemy.github.io/assets/quizzes/hyperparameter_scaling_answer_slides.pdf).
Rendered: 23 slides, in `raw/images/06-optimization-hyperparameter-invariants-quiz/`. The quiz paper,
[hyperparameter_scaling_prediction_quiz.pdf](https://deep-learning-alchemy.github.io/assets/quizzes/hyperparameter_scaling_prediction_quiz.pdf),
and the answer key of the site's [interactive quiz page](https://deep-learning-alchemy.github.io/quiz-hyperparameter-scaling.html) are transcribed as text in
`raw/quizzes/` and not rendered.

| Slide | Third-party content (as identifiable from the slide or the review) |
| --- | --- |
| 5, 6, 9, 10, 12, 13, 15–19, 21, 22, 24, 26–28, 30–32, 34–36 | No third-party content identified: the course's own charts, from its playtest of Assignment 2 and the quiz's key runs, and question text pasted from its own quiz paper. |

### Quiz 3 review — Optimization Loss Landscapes Predictions

Deck: [optimization2_answer_slides.pdf](https://deep-learning-alchemy.github.io/assets/quizzes/optimization2_answer_slides.pdf).
Rendered: 27 slides, in `raw/images/09-optimization-loss-landscapes-quiz/`. The quiz paper,
[optimization2_prediction_quiz.pdf](https://deep-learning-alchemy.github.io/assets/quizzes/optimization2_prediction_quiz.pdf), and its
[solutions](https://deep-learning-alchemy.github.io/assets/quizzes/optimization2_solutions.pdf) are transcribed as text in `raw/quizzes/`
and not rendered.

| Slide | Third-party content (as identifiable from the slide or the review) |
| --- | --- |
| 17 | Figure 10 and the title block of Hägele et al., "Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations". |
| 22 | Equation (1), its explanation and three figure panels of Tissue et al., "Scaling Law with Learning Rate Annealing" (arXiv 2408.11029). |
| 27 | Figure 31 and the title block of Cohen et al., "Gradient Descent on Neural Networks Typically Occurs at the Edge of Stability". |
| 3, 4, 6–10, 12, 13, 15, 16, 18–21, 23, 24, 26, 28, 30, 34, 36, 38, 39 | No third-party content identified: the course's own charts, from Assignment 3 and the quiz's key runs, and question text and sketches pasted from its own quiz paper. |

Not rendered, but transcribed or quoted in the slide file: slide 5 (the abstract and Table 2 of Altıntaş et al., "Disentangling Linear
Mode Connectivity", arXiv 2312.09832), slide 11 (equation (18) of arXiv 2305.17212, credited on the slide to "Konsson et al") and slide 31
(a paragraph of appendix D of Cohen et al.).

### Quiz 4 review — Architecture Stability Across Depth/Time Predictions

Deck: [stability_answer_slides.pdf](https://deep-learning-alchemy.github.io/assets/quizzes/stability_answer_slides.pdf).
Rendered: 26 slides, in `raw/images/12-architecture-stability-depth-time-quiz/`. The quiz paper,
[stability_prediction_quiz.pdf](https://deep-learning-alchemy.github.io/assets/quizzes/stability_prediction_quiz.pdf), and the answer
key of the site's [interactive quiz page](https://deep-learning-alchemy.github.io/quiz-stability.html) are transcribed as text in
`raw/quizzes/` and not rendered.

| Slide | Third-party content (as identifiable from the slide or the review) |
| --- | --- |
| 4 | A drawing of a three-block residual network and its "unraveled view", not credited on the slide. Lecture 7's slide 15 shows the same kind of drawing beside the heading of Veit et al., "Residual Networks Behave Like Ensembles of Relatively Shallow Networks". |
| 14 | A diagram of a recurrent network folded and unfolded in time, not credited on the slide; it does not appear to be the course's own. |
| 3, 5, 8, 9, 11, 12, 15, 17, 18, 20, 21, 23–25, 27–30, 32, 33, 35, 38–40 | No third-party content identified: the course's own charts, from Assignment 4 and the quiz's key runs, and figures from its own quiz paper. |

### Quiz 5 review — Depth vs. Width, Looped Transformers & MoE Routing Predictions

Deck: [capacity_answer_slides.pdf](https://deep-learning-alchemy.github.io/assets/quizzes/capacity_answer_slides.pdf).
Rendered: 25 slides, in `raw/images/14-depth-width-looped-transformers-moe-quiz/`. The quiz paper,
[capacity_prediction_quiz.pdf](https://deep-learning-alchemy.github.io/assets/quizzes/capacity_prediction_quiz.pdf), and the answer
key of the site's [interactive quiz page](https://deep-learning-alchemy.github.io/quiz-capacity.html) are transcribed as text in
`raw/quizzes/` and not rendered.

| Slide | Third-party content (as identifiable from the slide or the review) |
| --- | --- |
| 24 | "Figure 1: Overview of the Hash Layer", from Roller et al. (2021), linked on the slide as "Roller 2021" (arXiv 2106.04426). |
| 41 | Three charts of efficiency leverage from Tian et al. (2025), linked on the slide as "Tian et al, 2025" (arXiv 2507.17702). |
| 3–6, 9, 10, 12, 13, 19, 20, 22, 26, 27, 29, 30, 32–34, 36, 38–40, 42 | No third-party content identified: the course's own charts, from Assignment 5 and the quiz's key runs, and figures from its own quiz paper. |

Not rendered, but transcribed in the slide file: slide 23 (a results table of Fan et al. 2024, arXiv 2402.13089).

### Quiz 6 review — Dropout, Learning Rate Schedules & EMA Predictions

Deck: [generalization_answer_slides.pdf](https://deep-learning-alchemy.github.io/assets/quizzes/generalization_answer_slides.pdf).
Rendered: 24 slides, in `raw/images/17-dropout-learning-rate-schedules-ema-quiz/`. The quiz paper,
[generalization_prediction_quiz.pdf](https://deep-learning-alchemy.github.io/assets/quizzes/generalization_prediction_quiz.pdf), and the answer
key of the site's [interactive quiz page](https://deep-learning-alchemy.github.io/quiz-generalization.html) are transcribed as text in
`raw/quizzes/` and not rendered.

| Slide | Third-party content (as identifiable from the slide or the review) |
| --- | --- |
| 11 | A chart of loss against the number of networks, from Lakshminarayanan et al. (2016), linked on the slide (arXiv 1612.01474). |
| 14 | A drawing of a unit under dropout at training and test time, not credited on the slide; it does not appear to be the course's own. |
| 33 | A chart of loss against batch size for four optimizers, not credited on the slide; it resembles the chart of Marek et al. (2025) on Lecture 3's slide 27. |
| 45 | Right: the validation chart of Hägele et al. (2024), not credited on this slide but cited on Lecture 5's slide 44. Left: the course's own. |
| 4, 7, 10, 13, 16, 17, 19, 20, 22, 25, 28, 31, 32, 35–37, 40, 43, 46, 55 | No third-party content identified: the course's own charts, from Assignment 6 and the quiz's key runs, and figures from its own quiz paper. |

Not rendered, but described in the slide file: slide 5 (the left half of a figure of Jha et al. 2026, shown on Lecture 11's slide 60).
