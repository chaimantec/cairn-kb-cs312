# Sources — CS312

Every slide deck, handout, assignment and quiz that the course website
(<https://deep-learning-alchemy.github.io/>) links to, with its canonical URL, organised by the
site's schedule. The PDFs are deliberately **not** committed to this repo: it is read by an agent
that navigates markdown, so the URL is what is useful. Cite these URLs directly.

Crawled 2026-12-26 (`robots.txt` allows it; the site states no licence, see [`LICENSE.md`](LICENSE.md)).
The "In this KB" column says what has been transcribed here. **Everything marked "link only" has not
been read into this knowledge base**, so nothing here describes its content.

## Lectures

The "Video" number is the recording's position in the Cairn catalog, which counts the quiz reviews too. Each quiz but the last also has an interactive page on the site, which grades a learner's choices in the browser and then
reveals the answer key with a short explanation of each answer; only the keys of Quizzes 4 and 5 are transcribed here so far.

| Date (2026) | Session | Video | Materials | In this KB |
| --- | --- | --- | --- | --- |
| Tue 9/22 | Lecture 1: Introduction | [1](https://www.youtube.com/watch?v=JLcCYvUawsM) | [slides](https://deep-learning-alchemy.github.io/assets/slides/lecture_01.pdf) | [wiki](wiki/01-intro-deep-learning-by-prediction.md), [slide text](raw/slides/01-intro-deep-learning-by-prediction.md), [transcript](raw/transcripts/01-intro-deep-learning-by-prediction.md) |
| Wed 9/23 | LLMs 101 (supplementary) | none in the catalog | [handout](https://deep-learning-alchemy.github.io/assets/slides/llms_101_handout.pdf), [slides](https://deep-learning-alchemy.github.io/assets/slides/llms_101_slides.pdf) | link only |
| Thu 9/24 | Lecture 2: Basics (hyperparameters, scaling laws, stochasticity, debugging) | [2](https://www.youtube.com/watch?v=tc5AVfyWkVs) | [slides](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf) | [wiki](wiki/02-hyperparameter-tuning-scaling-laws-debugging.md), [slide text](raw/slides/02-hyperparameter-tuning-scaling-laws-debugging.md), [transcript](raw/transcripts/02-hyperparameter-tuning-scaling-laws-debugging.md) |
| Tue 9/29 | Quiz: Basics | [3](https://www.youtube.com/watch?v=GaUI0MqNx-Q) | [quiz](https://deep-learning-alchemy.github.io/assets/quizzes/basics_prediction_quiz.pdf), [answer slides](https://deep-learning-alchemy.github.io/assets/quizzes/basics_answer_slides.pdf), [interactive quiz](https://deep-learning-alchemy.github.io/quiz-basics.html) | [wiki](wiki/03-basic-hyperparameter-tuning-scaling-quiz.md), [answer slides](raw/slides/03-basic-hyperparameter-tuning-scaling-quiz.md), [quiz paper](raw/quizzes/03-basics-quiz.md), [transcript](raw/transcripts/03-basic-hyperparameter-tuning-scaling-quiz.md) |
| Thu 10/1 | Lecture 3: Optimization 1 (anatomy of an optimizer, noisy quadratic model, norms and weight decay) | [4](https://www.youtube.com/watch?v=wdjnAOrS7f8) | [slides](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pdf), [pptx](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pptx) | [wiki](wiki/04-noisy-quadratic-model-momentum-weight-decay.md), [slide text](raw/slides/04-noisy-quadratic-model-momentum-weight-decay.md), [transcript](raw/transcripts/04-noisy-quadratic-model-momentum-weight-decay.md) |
| Tue 10/6 | Lecture 4: Optimization 1 (scaling limits and feature learning, µP, Muon) | [5](https://www.youtube.com/watch?v=bZCbIoeY1fQ) | [slides](https://deep-learning-alchemy.github.io/assets/slides/lecture_04.pdf) | [wiki](wiki/05-mup-muon-scaling-optimizers.md), [slide text](raw/slides/05-mup-muon-scaling-optimizers.md), [transcript](raw/transcripts/05-mup-muon-scaling-optimizers.md) |
| Thu 10/8 | Quiz: Optimization 1 | [6](https://www.youtube.com/watch?v=hpkd9OYyrXU) | [quiz](https://deep-learning-alchemy.github.io/assets/quizzes/hyperparameter_scaling_prediction_quiz.pdf), [answer slides](https://deep-learning-alchemy.github.io/assets/quizzes/hyperparameter_scaling_answer_slides.pdf), [interactive quiz](https://deep-learning-alchemy.github.io/quiz-hyperparameter-scaling.html) | [wiki](wiki/06-optimization-hyperparameter-invariants-quiz.md), [answer slides](raw/slides/06-optimization-hyperparameter-invariants-quiz.md), [quiz paper](raw/quizzes/06-hyperparameter-scaling-quiz.md), [transcript](raw/transcripts/06-optimization-hyperparameter-invariants-quiz.md) |
| Tue 10/13 | Lecture 5: Optimization 2 (loss basins, river valley, saddle points) | [7](https://www.youtube.com/watch?v=yYdwC786e1A) | [slides](https://deep-learning-alchemy.github.io/assets/slides/lecture_05.pdf) | [wiki](wiki/07-loss-landscapes-basins-river-valleys-saddle-points.md), [slide text](raw/slides/07-loss-landscapes-basins-river-valleys-saddle-points.md), [transcript](raw/transcripts/07-loss-landscapes-basins-river-valleys-saddle-points.md) |
| Thu 10/15 | Lecture 6: Optimization 2 (sharpness, self-stabilization, flat minima) | [8](https://www.youtube.com/watch?v=Om_E0KNlXrE) | [slides](https://deep-learning-alchemy.github.io/assets/slides/lecture_06.pdf), [pptx](https://deep-learning-alchemy.github.io/assets/slides/lecture_06.pptx) | [wiki](wiki/08-sharpness-edge-of-stability-flat-minima.md), [slide text](raw/slides/08-sharpness-edge-of-stability-flat-minima.md), [transcript](raw/transcripts/08-sharpness-edge-of-stability-flat-minima.md) |
| Tue 10/20 | Quiz: Optimization 2 | [9](https://www.youtube.com/watch?v=EIxxGpRHZHQ) | [quiz](https://deep-learning-alchemy.github.io/assets/quizzes/optimization2_prediction_quiz.pdf), [solutions](https://deep-learning-alchemy.github.io/assets/quizzes/optimization2_solutions.pdf), [answer slides](https://deep-learning-alchemy.github.io/assets/quizzes/optimization2_answer_slides.pdf), [interactive quiz](https://deep-learning-alchemy.github.io/quiz-optimization-2.html) | [wiki](wiki/09-optimization-loss-landscapes-quiz.md), [answer slides](raw/slides/09-optimization-loss-landscapes-quiz.md), [quiz paper and solutions](raw/quizzes/09-optimization2-quiz.md), [transcript](raw/transcripts/09-optimization-loss-landscapes-quiz.md) |
| Thu 10/22 | Lecture 7: Architecture 1 (signal propagation, residual connections, mHC) | [10](https://www.youtube.com/watch?v=QLb1KU19C0Y) | [slides](https://deep-learning-alchemy.github.io/assets/slides/lecture_07.pdf) | [wiki](wiki/10-signal-propagation-residual-connections.md), [slide text](raw/slides/10-signal-propagation-residual-connections.md), [transcript](raw/transcripts/10-signal-propagation-residual-connections.md) |
| Tue 10/27 | Lecture 8: Architecture 1 (time mixing, LSTMs, attention, SSMs) | [11](https://www.youtube.com/watch?v=9lrkGaHZbJk) | [slides](https://deep-learning-alchemy.github.io/assets/slides/lecture_08.pdf) | [wiki](wiki/11-time-mixing-lstms-attention-ssms.md), [slide text](raw/slides/11-time-mixing-lstms-attention-ssms.md), [transcript](raw/transcripts/11-time-mixing-lstms-attention-ssms.md) |
| Thu 10/29 | Quiz: Architecture 1 | [12](https://www.youtube.com/watch?v=k5J1pvMsSdQ) | [quiz](https://deep-learning-alchemy.github.io/assets/quizzes/stability_prediction_quiz.pdf), [answer slides](https://deep-learning-alchemy.github.io/assets/quizzes/stability_answer_slides.pdf), [interactive quiz](https://deep-learning-alchemy.github.io/quiz-stability.html) | [wiki](wiki/12-architecture-stability-depth-time-quiz.md), [answer slides](raw/slides/12-architecture-stability-depth-time-quiz.md), [quiz paper and answer key](raw/quizzes/12-stability-quiz.md), [transcript](raw/transcripts/12-architecture-stability-depth-time-quiz.md) |
| Thu 11/5 | Lecture 9: Architecture 2 (depth vs. width, realized expressivity, transformer bottlenecks) | [13](https://www.youtube.com/watch?v=yKqgZnT3OSk) | [slides](https://deep-learning-alchemy.github.io/assets/slides/lecture_09.pdf) | [wiki](wiki/13-depth-vs-width-transformer-bottlenecks.md), [slide text](raw/slides/13-depth-vs-width-transformer-bottlenecks.md), [transcript](raw/transcripts/13-depth-vs-width-transformer-bottlenecks.md) |
| Tue 11/10 | Quiz: Architecture 2 | [14](https://www.youtube.com/watch?v=EtQ5aZvzEew) | [quiz](https://deep-learning-alchemy.github.io/assets/quizzes/capacity_prediction_quiz.pdf), [answer slides](https://deep-learning-alchemy.github.io/assets/quizzes/capacity_answer_slides.pdf), [interactive quiz](https://deep-learning-alchemy.github.io/quiz-capacity.html) | [wiki](wiki/14-depth-width-looped-transformers-moe-quiz.md), [answer slides](raw/slides/14-depth-width-looped-transformers-moe-quiz.md), [quiz paper and answer key](raw/quizzes/14-capacity-quiz.md), [transcript](raw/transcripts/14-depth-width-looped-transformers-moe-quiz.md) |
| Thu 11/12 | Lecture 10: Generalization | [15](https://www.youtube.com/watch?v=cCh44Igvlro) | [slides](https://deep-learning-alchemy.github.io/assets/slides/lecture_10.pdf) | [wiki](wiki/15-regularization-fine-tuning-limited-data.md), [slide text](raw/slides/15-regularization-fine-tuning-limited-data.md), [transcript](raw/transcripts/15-regularization-fine-tuning-limited-data.md) |
| Tue 11/17 | Lecture 11: Generalization | [16](https://www.youtube.com/watch?v=OonbF37KGXA) | [slides](https://deep-learning-alchemy.github.io/assets/slides/lecture_11.pdf) | link only |
| Thu 11/19 | Quiz: Generalization | [17](https://www.youtube.com/watch?v=PNyhoHuoVSo) | [quiz](https://deep-learning-alchemy.github.io/assets/quizzes/generalization_prediction_quiz.pdf), [answer slides](https://deep-learning-alchemy.github.io/assets/quizzes/generalization_answer_slides.pdf), [interactive quiz](https://deep-learning-alchemy.github.io/quiz-generalization.html) | link only |
| Tue 12/1 | Lecture 12: Exotic (the video's title: reinforcement learning, deep policy gradients) | [18](https://www.youtube.com/watch?v=k-8TGrhPOWY) | [slides](https://deep-learning-alchemy.github.io/assets/slides/lecture_12.pdf) | link only |
| Thu 12/3 | Quiz: Exotic | none in the catalog | [answer slides](https://deep-learning-alchemy.github.io/assets/quizzes/reinforcement_learning_answer_slides.pdf) | link only |

## Assignments

All link only.

| Assignment | Handout | Code | Due |
| --- | --- | --- | --- |
| 1 Basics: hyperparameter tuning and scaling | [pdf](https://deep-learning-alchemy.github.io/assets/assignments/a1_basics.pdf) | [a1_release](https://github.com/deep-learning-alchemy/assignments/tree/a1_release) | 09/28 |
| 2 Optimization 1: hyperparameter invariants | [pdf](https://deep-learning-alchemy.github.io/assets/assignments/a2_hyperparameter_scaling.pdf) | [a2_release](https://github.com/deep-learning-alchemy/assignments/tree/a2_release) | 10/07 |
| 3 Optimization 2: loss landscapes | [pdf](https://deep-learning-alchemy.github.io/assets/assignments/a3_optimization2.pdf) | [a3_release](https://github.com/deep-learning-alchemy/assignments/tree/a3_release) | 10/20 |
| 4 Architecture 1: stability across depth/time | [pdf](https://deep-learning-alchemy.github.io/assets/assignments/a4_architecture1.pdf) | [a4_release](https://github.com/deep-learning-alchemy/assignments/tree/a4_release) | 10/29 |
| 5 Architecture 2: extending model capacity | [pdf](https://deep-learning-alchemy.github.io/assets/assignments/a5_capacity.pdf) | [a5_release](https://github.com/deep-learning-alchemy/assignments/tree/a5_release) | 11/10 |
| 6 Generalization: data-efficient algorithms | [pdf](https://deep-learning-alchemy.github.io/assets/assignments/a6_generalization.pdf) | [a6_release](https://github.com/deep-learning-alchemy/assignments/tree/a6_release) | 11/19 |
| 7 Exotic (reinforcement learning) | [pdf](https://deep-learning-alchemy.github.io/assets/assignments/a7_exotic_rl.pdf) | [rl-alchemy](https://github.com/deep-learning-alchemy/rl-alchemy) | 12/03 |

## Readings the schedule lists

All link only, as the site gives them. Lecture 1 has none.

| Session | Readings |
| --- | --- |
| Lecture 2 | [Step Law](https://arxiv.org/abs/2503.04715), [Kaplan et al. (2020)](https://arxiv.org/abs/2001.08361), [Summers & Dinneen (2021)](https://arxiv.org/abs/2103.04514) |
| Lecture 3 | [Zhang et al. (2019)](https://arxiv.org/abs/1907.04164), [Weight decay blog](https://whenwen.github.io/wd_blog/public/weight-decay-part-2.html), [Hyperball](https://arxiv.org/abs/2606.16899) |
| Lecture 4 | [Everett et al. (2024)](https://arxiv.org/abs/2407.05872), [Tensor Programs V](https://arxiv.org/abs/2203.03466), [Muon](https://kellerjordan.github.io/posts/muon/) |
| Lecture 5 | [Mode connectivity](https://arxiv.org/abs/1802.10026), [River valley](https://arxiv.org/abs/2410.05192), [Dauphin et al. (2014)](https://arxiv.org/abs/1406.2572) |
| Lecture 6 | [Edge of Stability](https://arxiv.org/abs/2103.00065), [Central Flows](https://arxiv.org/abs/2410.24206), [SAM](https://arxiv.org/abs/2010.01412) |
| Lecture 7 | [ResNet v2](https://arxiv.org/abs/1603.05027), [Schoenholz et al. (2016)](https://arxiv.org/abs/1611.01232), [mHC](https://arxiv.org/abs/2512.24880) |
| Lecture 8 | [Pascanu et al. (2013)](https://arxiv.org/abs/1211.5063), [Attention sinks](https://arxiv.org/abs/2410.10781), [DeltaNet explained](https://sustcsonglin.github.io/blog/2024/deltanet-1/) |
| Lecture 9 | [Telgarsky (2016)](https://arxiv.org/abs/1602.04485), [Hanin & Rolnick (2019)](https://arxiv.org/abs/1901.09021), [Softmax bottleneck](https://arxiv.org/abs/1711.03953), [Shortcuts to automata](https://arxiv.org/abs/2210.10749) |
| Lecture 10 | [Surprises in high-dimensional least squares](https://arxiv.org/abs/1903.08560), [Infinite compute](https://arxiv.org/abs/2509.14786), [Scaling laws for transfer](https://arxiv.org/abs/2102.01293) |
