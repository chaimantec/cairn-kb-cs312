# Stanford CS312 — Deep Learning Alchemy (Fall 2026)

A course on the empirical side of deep learning, taught at Stanford by **Tatsunori Hashimoto** and
**Suhas Kotha**, with course assistants Kaiyue Wen and Tristan Thrush. Instead of theory, it builds
intuition by having students run many experiments on a small language model and then predict the outcomes
of experiments they have not seen. Its units cover hyperparameters and scaling, optimization, architecture,
generalization, and a final unit on reinforcement learning. The course website is
<https://deep-learning-alchemy.github.io/>.

> **Coverage: all 18 recordings in the catalog.** **Lectures 1 to 12** and the **reviews of Quiz 1 ("Basics"), Quiz 2 ("Optimization 1"), Quiz 3 ("Optimization 2"), Quiz 4 ("Architecture 1"), Quiz 5 ("Architecture 2") and Quiz 6 ("Generalization")** are here,
> each with its transcript, its slides as text, slide images and a wiki page, plus the topic pages built from them. The last quiz
> ("Exotic", on reinforcement learning), which has no recording, the assignments and the LLMs 101 handout are **not** covered. [sources.md](sources.md) links to
> their official materials. If a question is about one of those, say that this knowledge base does not hold it.

> **Numbering.** The catalog counts quiz reviews as recordings, so the course's **Lectures 3, 4, 5, 6, 7, 8, 9, 10, 11 and 12 are the catalog's fourth, fifth, seventh, eighth, tenth, eleventh, thirteenth, fifteenth, sixteenth and eighteenth videos**, and
> their files start with `04-`, `05-`, `07-`, `08-`, `10-`, `11-`, `13-`, `15-`, `16-` and `18-`. The third, sixth, ninth, twelfth, fourteenth and seventeenth videos are the reviews of the six quizzes, and their files start with `03-`, `06-`, `09-`, `12-`, `14-` and `17-`.
> The ninth video's title calls its quiz "Quiz 2"; its slides, its paper and this knowledge base call it **Quiz 3** (Optimization 2).

## How to read this knowledge base

- Start with the **wiki** pages below. They cite the slide ("slide N") or the time in the video (≈M:SS) for
  their claims, and link to each other.
- The **slide file** in `raw/slides/` has the full text of every slide, with figures described in prose. Prefer
  it for exact numbers, equations and code. The decks print no slide numbers, except those of Lectures 10 and 11, which match the pages; either way slide N is PDF page N.
- For the quiz reviews, the **quiz paper** itself is in `raw/quizzes/` as text, and its answer slides are the slide file. For Quiz 3
  the course also published typeset **solutions** with tables of measured values, and for the other five the site's interactive quiz
  page gives an **answer key** with a short explanation of each answer; each is in the same quiz file, after its question. For Quiz 1 the key's
  measured values differ slightly from the answer slides', so say which source a number is from.
- The **transcript** in `raw/transcripts/` is lightly copy-edited from the video's captions. The captions do not
  label speakers, so names appear only where the words make the speaker clear.
- On topic pages, a time or slide belongs to the lecture named with it, or to the page's single source lecture.
- Loss values are specific to the model and run shown. Many results in Lectures 2 to 12 and the Quiz 1, Quiz 5 and Quiz 6 reviews come from published papers
  with other models, not from the course's small default model. The Quiz 6 review's own runs train that model on DNA, where its loss is about 1.262, not on text, where it is about 2.93. Values not printed on a
  chart were read by eye and are marked approximate.

### Images

Lectures 1 to 12 have images: 22 of 64 slides, 38 of 57, 30 of 50, 16 of 49, 38 of 65, 37 of 70, 37 of 59, 30 of 56, 32 of 51, 39 of 116, 30 of 104 and 29 of 86. So do the quiz reviews: 29 of Quiz 1's 52 answer slides, 23 of Quiz 2's 36, 27 of Quiz 3's 39, 26 of Quiz 4's 41, 25 of Quiz 5's 43 and 24 of Quiz 6's 56.
Each is shown under its `## Slide N` heading in the slide file ([1](raw/slides/01-intro-deep-learning-by-prediction.md),
[2](raw/slides/02-hyperparameter-tuning-scaling-laws-debugging.md), [Quiz 1](raw/slides/03-basic-hyperparameter-tuning-scaling-quiz.md),
[3](raw/slides/04-noisy-quadratic-model-momentum-weight-decay.md), [4](raw/slides/05-mup-muon-scaling-optimizers.md),
[Quiz 2](raw/slides/06-optimization-hyperparameter-invariants-quiz.md), [5](raw/slides/07-loss-landscapes-basins-river-valleys-saddle-points.md), [6](raw/slides/08-sharpness-edge-of-stability-flat-minima.md), [Quiz 3](raw/slides/09-optimization-loss-landscapes-quiz.md), [7](raw/slides/10-signal-propagation-residual-connections.md), [8](raw/slides/11-time-mixing-lstms-attention-ssms.md), [Quiz 4](raw/slides/12-architecture-stability-depth-time-quiz.md), [9](raw/slides/13-depth-vs-width-transformer-bottlenecks.md), [Quiz 5](raw/slides/14-depth-width-looped-transformers-moe-quiz.md), [10](raw/slides/15-regularization-fine-tuning-limited-data.md), [11](raw/slides/16-compression-description-length-generalization.md), [Quiz 6](raw/slides/17-dropout-learning-rate-schedules-ema-quiz.md), [12](raw/slides/18-reinforcement-learning-deep-policy-gradients.md)), and in wiki passages that cite it.
In Lecture 3, eleven images show a later frame of an animation (the last one, except on slide 12), where the course's PDF shows only the first frame. In Lecture 6, 24 slides are animations, and every image of them shows the last frame.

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
- [Lecture 2 — Hyperparameter Tuning, Scaling Laws & Debugging](wiki/02-hyperparameter-tuning-scaling-laws-debugging.md): the four basic skills of
  running experiments. Why untuned comparisons mislead (three case studies), how the best learning rate and batch size move with scale,
  the history and failures of scaling laws, where run-to-run randomness comes from, and what to look at when training goes wrong.
  ([transcript](raw/transcripts/02-hyperparameter-tuning-scaling-laws-debugging.md),
  [slides](raw/slides/02-hyperparameter-tuning-scaling-laws-debugging.md))
- [Quiz 1 review — Basic Hyperparameter Tuning and Scaling Predictions](wiki/03-basic-hyperparameter-tuning-scaling-quiz.md): the eight
  questions of the first prediction quiz on the course's model, each with its measured answer and the experiments behind it: run-to-run
  noise (about 0.003), train-loss jitter and batch size, skipping warmup, how long a WSD decay needs, warmup and the best learning rate,
  parameter and gradient norms, extrapolating scaling ladders, and the effect of changing one training token.
  ([transcript](raw/transcripts/03-basic-hyperparameter-tuning-scaling-quiz.md),
  [answer slides](raw/slides/03-basic-hyperparameter-tuning-scaling-quiz.md), [quiz paper and answer key](raw/quizzes/03-basics-quiz.md))
- [Lecture 3 — The Noisy Quadratic Model, Momentum & Weight Decay](wiki/04-noisy-quadratic-model-momentum-weight-decay.md): AdamW and why deep
  learning's optimizers differ from classical ones, a toy model that predicts when batch size, momentum and preconditioning help, why weight
  norms grow, how weight decay controls the effective learning rate, the Hyperball optimizer, and the class's questions.
  ([transcript](raw/transcripts/04-noisy-quadratic-model-momentum-weight-decay.md),
  [slides](raw/slides/04-noisy-quadratic-model-momentum-weight-decay.md))
- [Lecture 4 — µP & Muon: Scaling Optimizers to Infinite Width](wiki/05-mup-muon-scaling-optimizers.md): why learning rates have to change with model size.
  Derives, by counting powers of the width, which initializations and per-layer learning rates keep a network stable and still learning (the NTK, the abc
  parametrization, µP); then Muon, from idea to large-scale use, the evidence against its neat explanation, and the class's questions.
  ([transcript](raw/transcripts/05-mup-muon-scaling-optimizers.md),
  [slides](raw/slides/05-mup-muon-scaling-optimizers.md))
- [Quiz 2 review — Optimization Hyperparameter Invariants Predictions](wiki/06-optimization-hyperparameter-invariants-quiz.md): the seven questions of the
  Optimization 1 quiz ("Hyperparameter Scaling"), each with its measured answer and the reasoning behind it: a block shared across 1,000
  layers under µP, depth-µP and CompleteP; the learning-rate-times-weight-decay product and a quadratic rule for being off it; extrapolating
  Hyperball's best learning rate; momentum at batch 8 and 256; "almost-µP" and the readout; Hyperball across widths; and scaling learning rate
  or weight decay to batch 512. ([transcript](raw/transcripts/06-optimization-hyperparameter-invariants-quiz.md),
  [answer slides](raw/slides/06-optimization-hyperparameter-invariants-quiz.md), [quiz paper and answer key](raw/quizzes/06-hyperparameter-scaling-quiz.md))
- [Lecture 5 — Loss Landscapes: Basins, River Valleys & Saddle Points](wiki/07-loss-landscapes-basins-river-valleys-saddle-points.md): three mental models of the loss.
  When two models' weights can be averaged (fine-tunes yes, separate pre-training runs no), why training at a high learning rate oscillates and hides its progress until the rate
  drops, and why bad local minima and saddle points are not a practical worry. Also a tutorial on the Hessian, Newton's method and Gauss–Newton, and the class's questions.
  ([transcript](raw/transcripts/07-loss-landscapes-basins-river-valleys-saddle-points.md),
  [slides](raw/slides/07-loss-landscapes-basins-river-valleys-saddle-points.md))
- [Lecture 6 — Sharpness, Edge of Stability & Flat Minima](wiki/08-sharpness-edge-of-stability-flat-minima.md): why a network's sharpness (the largest curvature) climbs to a level set by the
  learning rate and hovers there instead of diverging, the central-flow equation that predicts training on average, what momentum, batch size and adaptive optimizers (RMSProp, Adam) do to that level,
  whether flat minima generalize better, sharpness-aware minimization (SAM), and the class's questions.
  ([transcript](raw/transcripts/08-sharpness-edge-of-stability-flat-minima.md),
  [slides](raw/slides/08-sharpness-edge-of-stability-flat-minima.md))
- [Quiz 3 review — Optimization Loss Landscapes Predictions](wiki/09-optimization-loss-landscapes-quiz.md): the seven questions of the
  Optimization 2 quiz, each with its measured answer and the reasoning behind it: when forked runs can still be weight-averaged at a higher
  learning rate or with less shared training; fixing a peak learning rate set too high or too low mid-run; an EMA of the weights at constant
  learning rate and in a cooldown; dips and rewarms and the learning-rate area they remove; full-batch training above the edge of stability
  and at different depths; weight decay as a knob on sharpness; and AdamW fed only the top Hessian directions.
  ([transcript](raw/transcripts/09-optimization-loss-landscapes-quiz.md),
  [answer slides](raw/slides/09-optimization-loss-landscapes-quiz.md), [quiz paper and solutions](raw/quizzes/09-optimization2-quiz.md))
- [Lecture 7 — Signal Propagation & Residual Connections](wiki/10-signal-propagation-residual-connections.md): why very deep networks were hard to train and how residual connections
  fixed it, what happens if you scale, gate or drop the skip, why most layers of a trained network do little, a theory that predicts trainable depth, what batch norm and layer norm do to
  the residual stream (pre-norm against post-norm), 10,000-layer networks and transformers without skips, hyper-connections, mHC and attention residuals, and the class's questions.
  ([transcript](raw/transcripts/10-signal-propagation-residual-connections.md),
  [slides](raw/slides/10-signal-propagation-residual-connections.md))
- [Lecture 8 — Time Mixing: LSTMs, Attention & SSMs](wiki/11-time-mixing-lstms-attention-ssms.md): how information travels along a sequence. Why RNNs were hard to train, the LSTM as a residual connection in time,
  the GRU, why attention replaced recurrence, attention sinks and their fixes, linear attention, Mamba-2 and the Gated DeltaNet, how much a fixed-size state can remember, hybrids such as Qwen3-Next, and the class's questions.
  ([transcript](raw/transcripts/11-time-mixing-lstms-attention-ssms.md),
  [slides](raw/slides/11-time-mixing-lstms-attention-ssms.md))
- [Quiz 4 review — Architecture Stability Across Depth/Time Predictions](wiki/12-architecture-stability-depth-time-quiz.md): the six
  questions of the Architecture 1 quiz ("Stability"), each with its measured answer and the reasoning behind it: matching no pre-norm,
  post-norm and no residual to their activation and gradient sizes, whether a tanh RNN's stream grows like a transformer's and which of
  them gains from pre-norm, post-norm and RoPE, how a transformer, a GRU and an RNN use context and how their gradients decay in time,
  freezing the stream's size mid-run, one skip per block, the learned routing of attention residuals, residuals in time, and a GRU with a
  fixed write gate. ([transcript](raw/transcripts/12-architecture-stability-depth-time-quiz.md),
  [answer slides](raw/slides/12-architecture-stability-depth-time-quiz.md), [quiz paper and answer key](raw/quizzes/12-stability-quiz.md))
- [Lecture 9 — Depth vs. Width & Transformer Bottlenecks](wiki/13-depth-vs-width-transformer-bottlenecks.md): what networks can represent, and what they do represent. Universal approximation, why depth is
  exponentially stronger than width on paper (Telgarsky's sawtooth) and why this does not show up in practice, mixture of experts, counting linear regions, low-frequency bias, the softmax and attention rank bottlenecks, what transformers and RNNs can
  compute (automata, shortcuts, complexity classes, chain of thought), and the class's questions.
  ([transcript](raw/transcripts/13-depth-vs-width-transformer-bottlenecks.md),
  [slides](raw/slides/13-depth-vs-width-transformer-bottlenecks.md))
- [Quiz 5 review — Depth vs. Width, Looped Transformers & MoE Routing Predictions](wiki/14-depth-width-looped-transformers-moe-quiz.md): the six questions of the
  Architecture 2 quiz ("Capacity"), each with its measured answer and the reasoning behind it: seven shapes of the same size, from one layer
  to 62 (much deeper costs little, much wider a lot); looped models at more passes than trained and grown into dense ones; Sigsoftmax,
  mixture of softmaxes and CPLM against the output layer's rank bottleneck; random, frozen and learned MoE routers and four balancing fixes;
  router load and confidence layer by layer; and whether to trade layers for experts at fixed memory and compute.
  ([transcript](raw/transcripts/14-depth-width-looped-transformers-moe-quiz.md),
  [answer slides](raw/slides/14-depth-width-looped-transformers-moe-quiz.md), [quiz paper and answer key](raw/quizzes/14-capacity-quiz.md))
- [Lecture 10 — Regularization & Fine-Tuning with Limited Data](wiki/15-regularization-fine-tuning-limited-data.md): the first generalization lecture. What to do when data is
  fixed and compute is not: bias, variance, double descent and ridge regression; on 200M tokens, why repeating data and adding parameters
  stall, how a weight decay of 0.8 to 3.2 restores a power law, why ensembles do better, how the recipes combine (about five times the data),
  and distilling ensembles and self-distillation. Then fine-tuning: in-context learning as inference, how much pre-training is worth, the
  learning-rate hand-over, fine-tunability, catastrophic forgetting and replay, and out-of-distribution robustness; and the class's questions.
  ([transcript](raw/transcripts/15-regularization-fine-tuning-limited-data.md),
  [slides](raw/slides/15-regularization-fine-tuning-limited-data.md))
- [Lecture 11 — Compression, Description Length & Generalization](wiki/16-compression-description-length-generalization.md): learning from limited data seen as compression.
  A crash course in codes, entropy, cross-entropy, Kolmogorov complexity, Solomonoff induction and minimum description length; then what it suggests: for
  architecture, more runtime at the same description (looping against mixture of experts, smaller vocabularies, pause tokens, chain of thought); for optimization, flat minima
  (batch size, learning rate, SAM); for data, less filtering and more augmentation, mixup, invariances and what contrastive learning learns; and the class's questions.
  ([transcript](raw/transcripts/16-compression-description-length-generalization.md),
  [slides](raw/slides/16-compression-description-length-generalization.md))
- [Quiz 6 review — Dropout, Learning Rate Schedules & EMA Predictions](wiki/17-dropout-learning-rate-schedules-ema-quiz.md): the seven questions of the Generalization quiz,
  each with its measured answer and the reasoning behind it, on the course's model trained repeatedly on 30M tokens of DNA: more experts (worse) and attention residuals (better);
  dropout, stochastic depth and ensembles, which give the same benefit; fine-tuning from related DNA, web text, noise or scratch; learning-rate schedules from 16 to 256 epochs, and
  why the decay is what overfits; batch size; Muon, SAM and AdamH; an EMA of the weights, its sharpness and its loss; and a ranking of the best of each, which pre-training wins.
  ([transcript](raw/transcripts/17-dropout-learning-rate-schedules-ema-quiz.md),
  [answer slides](raw/slides/17-dropout-learning-rate-schedules-ema-quiz.md), [quiz paper and answer key](raw/quizzes/17-generalization-quiz.md))
- [Lecture 12 — Reinforcement Learning: Deep Policy Gradients](wiki/18-reinforcement-learning-deep-policy-gradients.md): learning from rewards instead of answers. Derives the policy gradient, then takes its problems in turn:
  its noise (baselines, RLOO, value functions, GAE, discounting, reward shaping), a sampler that differs from the learner (importance sampling, clipping, PPO, score centering), policies that stop exploring (curiosity, the noisy
  TV, diversity, pre-training as exploration), and rewards that are not what we want (reward models, four kinds of reward hacking, over-optimization curves, mitigations); and the class's questions, including GRPO.
  ([transcript](raw/transcripts/18-reinforcement-learning-deep-policy-gradients.md),
  [slides](raw/slides/18-reinforcement-learning-deep-policy-gradients.md))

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

**Running good experiments**

- [Hyperparameter tuning](wiki/hyperparameter-tuning.md): why results cannot be trusted without it, what to tune first, what the loss
  surface looks like, how the optimum moves with model and data size, and how to afford the search (including `vmap`).
- [Scaling laws](wiki/scaling-laws.md): the usual shape and formulas, a short history, and four ways they go wrong.
- [Training stochasticity](wiki/training-stochasticity.md): sources of randomness, why training behaves like a chaotic system, and how to
  tell whether two results really differ (standard errors, paired comparisons).
- [Warmup and learning-rate schedules](wiki/warmup-and-schedules.md): what skipping warmup costs, the best warmup and how it moves the best
  learning rate, how long a warmup-stable-decay schedule needs to decay, why loss curves follow the schedule, rewarming and horizon-free schedules, and why decay is what overfits when data is repeated.
- [Debugging training](wiki/debugging-training.md): a procedure, how to read loss curves, which internal statistics to log, which anomalies
  matter, and the Marin attention-gate example.

**Optimization**

- [Optimizers](wiki/optimizers.md): SGD, learning rate, batch size, preconditioning and momentum in pictures; AdamW's equations; Muon in brief; why
  deep learning does not use the optimal algorithms of convex theory.
- [The noisy quadratic model](wiki/noisy-quadratic-model.md): definition, the two-term loss formula, the critical batch size, and the model's limits.
- [Momentum and preconditioning](wiki/momentum-and-preconditioning.md): effective learning rate, over- and underdamping, and why both tools pay
  off only with large batches, with the evidence, including the course model's momentum sweep.
- [Weight decay and the effective learning rate](wiki/weight-decay-and-effective-learning-rate.md): scale invariance, why norms grow, the
  equilibrium norm, weight decay as a control on the learning rate, and on the course model the learning-rate-times-weight-decay product rule
  and why to raise weight decay at large batch.
- [Hyperball](wiki/hyperball.md): the algorithm that fixes weight norms (AdamH, MuonH), which weights to leave alone, its results, and how its best
  learning rate moves with tokens and width on the course model.
- [µP and width scaling](wiki/mup-and-width-scaling.md): how to scale multipliers, initialization and per-layer learning rates with width; the constraints for Adam, a worked check
  of one table entry, the standard, NTK, µP and mean-field recipes, how well they transfer, and depth-µP, CompleteP and the readout on the course model.
- [Muon](wiki/muon.md): the algorithm, its operator-norm motivation, Newton–Schulz iteration, results, patches for large runs, and why its success is not fully explained.

**Loss landscapes**

- [Weight averaging, ensembling and basins](wiki/weight-averaging-and-basins.md): when averaging two models' weights gives a better one, a table of where it works and fails, model soups,
  task vectors, neuron matching, how much shared training is needed, measured on the course's model, and why an EMA beats every schedule when data is repeated.
- [The river valley](wiki/river-valley.md): evidence that training oscillates, hidden progress, why loss drops when the learning rate decays, rewarming, averaging iterates, estimating
  the loss at many token budgets from one run, and on the course's model the transients and lasting costs that changes of learning rate leave.
- [Edge of stability](wiki/edge-of-stability.md): progressive sharpening, why sharpness settles near 2 divided by the learning rate, self-stabilization, gradient flow against the central flow, and a table of
  where the threshold sits with momentum, small batches and RMSProp.
- [Adaptive step sizes](wiki/adaptive-step-sizes.md): what RMSProp and Adam achieve by dividing by gradient size: effective sharpness, automatic step sizes, flatter regions, what their learning rate really does, and
  how RMSProp relates to second-order methods.
- [Flat minima and SAM](wiki/flat-minima-and-sam.md): the evidence for and against flat minima generalizing better, the description-length argument, small against large batches, sharpness-aware minimization, and why flat pre-training helps fine-tuning.
- [The Hessian and curvature](wiki/hessian-and-curvature.md): what its eigenvalues mean, Newton's method, the Gauss–Newton matrix, how many steps second-order methods need, and what real spectra look like.
- [Critical points](wiki/critical-points.md): local minima and saddle points, why saddles outnumber minima in high dimensions, why gradient descent avoids them, and how far to trust the argument.

**Architecture**

- [Residual connections](wiki/residual-connections.md): removing, scaling, adding noise to and mixing the skip
  connection on the course's model, why only some of these hurt, why deep networks are far less forgiving, why many layers end up doing little, and what improves on the plain skip.
- [Signal propagation](wiki/signal-propagation.md): what must stay stable for a deep network to train, the ordered and chaotic phases, trainable depth, tracking variances by hand,
  the end-to-end Jacobian and dynamical isometry, training without residual connections, and how far to trust the theory.
- [Norm placement](wiki/normalization-placement.md): what a normalization layer does to the residual stream, pre-norm, post-norm and peri-norm compared, which layers go unused in each, and
  replacing the norm with a learnable scalar (SkipInit, ReZero, Fixup).
- [Hyper-connections and attention residuals](wiki/hyper-connections-and-attention-residuals.md): several residual streams with learned mixing, why DeepSeek constrains it (mHC), and attention over
  all earlier layers, with results.
- [Recurrent networks](wiki/recurrent-networks.md): the RNN, exploding and vanishing gradients in time, gradient clipping, the LSTM's gates and why the forget gate is essential, the GRU, and why these models were replaced.
- [Attention and attention sinks](wiki/attention-and-attention-sinks.md): what attention computes, why it cannot do nothing, why language models stare at the first token, massive activations, StreamingLLM, and the repairs (sink logits,
  sink tokens, sigmoid attention, gated attention).
- [Linear attention and state space models](wiki/linear-attention-and-state-space-models.md): attention at linear cost, its recurrent form, RetNet, Mamba-2, DeltaNet and Gated DeltaNet compared, long-context retrieval results, and hybrids.
- [Memory capacity of sequence models](wiki/sequence-memory-capacity.md): vector, matrix and KV-cache states, signal against interference, how many key–value pairs fit, copying and recall tests (MQAR), and how such tests mislead.
- [Depth versus width](wiki/depth-versus-width.md): should a network be deep or wide? The exponential advantage of depth in theory, the wide range of shapes that work equally well in language and vision models, seven shapes measured on the course's model (much deeper costs little, much wider costs a lot), the cost of looping shared layers, and practical advice.
- [Mixture of experts](wiki/mixture-of-experts.md): more parameters at the same compute: how routing works, why training the router is hard, the load-balancing loss, and what more experts gain; on the course's model, frozen against learned and random routing, four balancing fixes, load and router confidence layer by layer, and experts against shared layers at fixed memory; and why experts suffer when data is repeated.
- [Rank bottlenecks](wiki/rank-bottlenecks.md): the softmax bottleneck at the output, its effect on gradients and loss, the low rank of attention scores, and why the first matters more than the second; and three remedies for the first (Sigsoftmax, mixture of softmaxes, CPLM) measured on the course's model.

**Expressivity**

- [Realized expressivity](wiki/realized-expressivity.md): why networks are much simpler than they could be: the fragile sawtooth, counting linear regions at initialization and after training, and the bias towards learning simple, low-frequency functions first.
- [What sequence models can compute](wiki/what-sequence-models-can-compute.md): tasks that separate attention from RNNs, how transformers simulate automata in few layers and fail on longer inputs, the complexity classes of transformers, and chain of thought as a replacement for depth.

**Generalization**

- [Information theory and compression](wiki/information-theory-and-compression.md): codes and prefix-free codes, why every code is a distribution, entropy, cross-entropy
  and KL divergence, why the training loss counts bits, mutual information and the data processing inequality.
- [Kolmogorov complexity and Solomonoff induction](wiki/kolmogorov-complexity-and-solomonoff-induction.md): the shortest program as a measure of simplicity, why it compresses
  almost as well as a code built for the source, the universal distribution, and the ideal but uncomputable learner with a 1/n error rate.
- [Minimum description length](wiki/minimum-description-length.md): loss plus the length of the model's description. Weight norm, parameter count, distinct parameters and
  weight precision as stand-ins for it, runtime against description (looping, experts, vocabulary size), and why flat minima need fewer bits.
- [Data filtering and augmentation](wiki/data-filtering-and-augmentation.md): when to stop filtering, with losses by model size and filter; augmentation, mixup and AutoAugment;
  invariances in the data or in the architecture; and contrastive learning as a low-rank picture of the augmentation.
- [Pre-training with limited data](wiki/data-constrained-pretraining.md): repeating data, regularized parameter scaling and its exponent-1 law, ensembles
  (tuning for the ensemble, one seed is enough), composing recipes, how the gains scale with data, distillation and self-distillation, dropout, how looping, experts, vocabulary, batch size and filtering change when data repeats, and a table of what helps the course's model on DNA.
- [Bias, variance and double descent](wiki/bias-variance-and-double-descent.md): the statistician's view in linear regression: implicit
  regularization by gradient descent, the bias–variance U, the second descent past the interpolation threshold, and ridge removing it.
- [Fine-tuning](wiki/fine-tuning.md): why pre-train, in-context learning and fine-tuning as inference over capabilities, carrying data-efficiency
  tricks over, the learning-rate hand-over, base models that fine-tune badly, catastrophic forgetting and replay, and robustness to distribution shift; and on the course's model, which starting point and learning rate work with little data.

**Reinforcement learning**

- [The policy gradient and variance reduction](wiki/policy-gradient.md): how to get a gradient from a reward that cannot be differentiated, why it is so noisy, and a table of the tools that tame it (baseline, RLOO, value function, bootstrapping, GAE, discounting, shaping), with which to use for language models and for robots.
- [Off-policy RL](wiki/off-policy-rl.md): why the policy that samples differs from the policy being trained, what goes wrong (collapse, cloning, drifting), and importance sampling, clipping, PPO and score centering compared by bias and variance.
- [Exploration in RL](wiki/exploration-in-rl.md): forward against reverse KL and mode collapse, count and entropy bonuses, the noisy TV problem, intrinsic motivation, DIAYN, and pre-training as the most effective exploration.
- [Reward hacking](wiki/reward-hacking.md): four ways a training reward goes wrong, with examples, how the true reward peaks and falls as a proxy is optimized, and why KL penalties amount to early stopping.

**Experiments on the course's model**

- [Learning-rate sweeps](wiki/learning-rate-sweeps.md): the reference sweep, how to space a grid and when to stop, why
  every method needs its own tuning, what transfers to larger models, and why the curve is U-shaped.
- [Component ablations](wiki/component-ablations.md): what removing prenorm, residuals, the MLP, attention or RoPE costs,
  at a fixed learning rate and at each variant's best one.

## Raw materials and records

- [`raw/transcripts/`](raw/transcripts/): copy-edited transcripts with `[MM:SS]` marks that match the video.
- [`raw/slides/`](raw/slides/): slide decks as text, one heading per slide.
- [`raw/quizzes/`](raw/quizzes/): quiz papers as text, with every question, its scoring rule and its answer key or solution.
- [sources.md](sources.md): every deck, handout, assignment, quiz and reading on the course site, with its URL.
- [SEE_ALSO.md](SEE_ALSO.md): other courses' knowledge bases that cover the background this course assumes.
- [LICENSE.md](LICENSE.md): who owns what, and the source of each reproduced image.
- [kb.json](kb.json): coverage and provenance in machine-readable form. Build progress is in [TODO.md](TODO.md).
