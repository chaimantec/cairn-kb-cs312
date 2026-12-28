# Course logistics — CS312, Fall 2026

How the course was run, from Lecture 1 (≈14:47–33:17 and its logistics slides), the logistics slides of Lectures 2 and 4 to 9, and the
[course website](https://deep-learning-alchemy.github.io/). Enrolled students should treat the website as
authoritative. Slide numbers are PDF pages.

## Staff

The instructors are Tatsunori Hashimoto and Suhas Kotha; the course assistants are Kaiyue Wen and Tristan
Thrush (Lecture 1, slide 2, and the website). This is the first offering.

## Grading

| Part | Share | Notes |
| --- | --- | --- |
| Quizzes | 85% | seven, 40 minutes each; the website allows "2 drops out of 7 quizzes" |
| Tutorials | 15% | graded fail, low pass or high pass; the website permits two absences |
| Assignments | 0% | but the only source of partial credit on quizzes |

Hashimoto says grades will be curved (≈31:45). The website says attendance at quizzes and tutorials is mandatory.

## Assignments

There are seven, and the staff expect roughly 15 hours of work a week (≈16:18). The website lists the topics as:

1. Basics: hyperparameter tuning and scaling
2. Optimization 1: hyperparameter invariants
3. Optimization 2: loss landscapes
4. Architecture 1: stability across depth/time
5. Architecture 2: extending model capacity
6. Generalization: data-efficient algorithms
7. Exotic

Slide 14 of Lecture 1 lists the two architecture units in the opposite order; the website's schedule follows the order above.
Links to every handout and code release are in [sources](../sources.md).

**Why 0% of the grade?** In an earlier assignment-heavy course, CS336, Hashimoto saw heavy use of Claude Code, and
students who did the work themselves were in effect penalized (≈17:05). Grading assignments at zero removes that
incentive and allows a permissive policy: use AI however you like, because "Claude Code is not taking the
quiz, you are" (≈17:51).

**How to use AI on them** (Lecture 6, slide 2; not discussed in the recording). Do not ask a chatbot to do the whole report: the experiments come out worse and you retain less. Plan the experiments yourself in plain language, with the hyperparameters and the plots you want, and leave implementation and job monitoring to models.
Always write down the outcome you expect before running, because "every experiment you run is now free practice".

**Why do them, then?** They are the main signal of what will be on a quiz, they are what you cite for partial
credit, and tutorials discuss them (Lecture 1, slide 15, ≈17:51–18:37).

**The bonus question.** Each assignment invites you to write your own prediction problem. There are bonus points if
yours is selected for a quiz, and more if it tricks many classmates (≈19:26).

## Quizzes

- They are closed book, with no cheat sheet (Lecture 2, slide 2).
- They come about every week and a half, on paper, at the start of a lecture slot. The staff then go through
  the answers and the phenomena behind them (≈20:13, ≈33:17).
- Every question comes with a code diff that fully specifies the run, so it has one objective answer (≈20:13–20:58).
- **Partial credit:** citing a relevant experiment from your own assignment can recover up to 75% of the points.
  You cannot bring the assignment with you, so you have to remember what you ran (≈20:58).
- **How partial credit is judged** (Lecture 4, slides 3 to 5, which are not discussed in the recording). Three criteria: *knowing the experiments you ran* ("across my 5 seeds" beats "in my
  experiments"), *knowing what they showed* (a slightly misremembered number costs less than one that is orders of magnitude off, or a vague "high"), and *relevance* to the question. After the first quiz, the answer sheet was to get
  separate fields for citation, outcome and rationale.
- **First quiz results** (Lecture 4, slide 2, out of 95). Random guessing averages 33.8. The 37 students without an assignment averaged 49.4. The 70 with one averaged 54.6 on exam marks alone and 67.5 with partial credit.
- **Difficulty:** easy questions test runs you should already know, medium ones need some extrapolation, and on hard
  ones the staff mainly expect partial credit (Lecture 1, slide 18, ≈21:44).
- LLMs help with mechanical parts of grading. Regrades are done by hand (≈20:58).
- **The first quiz itself** ("Basics": eight questions, 95 points, 40 minutes; [Quiz 1 review](03-basic-hyperparameter-tuning-scaling-quiz.md)). The paper expected strong students to
  reach maybe 80% and most to score around 50%. A neighbouring bin earns a stated share of the points on most questions. In the review, the
  staff calibrate: the instructors, without running assignment-specific experiments, scored about 70%, and so did Opus; Opus with the experiments
  and the report scored about 100% (Quiz 1 review, slide 3). Each answer comes with the experiment behind it, papers on the topic, and "potential
  mental model updates" that the slides call likely flawed (slide 4).
- **The second quiz** (Optimization 1, titled "Hyperparameter Scaling" on the paper: seven questions, 20 points each, 140 points, 40
  minutes; [Quiz 2 review](06-optimization-hyperparameter-invariants-quiz.md)). It has the new format: each question restates the assignment setting it starts from and lists every change, an
  adjacent interval earns half the points, and three rationale fields per question (problem cited, what it showed with numbers, why it
  implies the answer) "can return 75% of missed points" (quiz paper, page 1; Quiz 2 review, slide 2).
- **Second quiz results** (Lecture 5, slide 2, out of 140; not discussed in the recording). Random guessing averages 55.1. The 18 students without an assignment averaged 80.7. The 84 with one averaged 83.3 on exam marks alone and 107.6 with rationale credit.
- **The third quiz** (Optimization 2: seven questions, 130 points, 20 for each of the first six and 10 for the last;
  [Quiz 3 review](09-optimization-loss-landscapes-quiz.md)). The format adds a third part to each question: "the diff", the exact code patch to the released assignment
  starter that produced the answer key, printed in an appendix. Options may be sketches, judged on their shape. The course also published
  typeset solutions with the measured values (quiz paper, page 1). The slides call it "Quiz 3"; the video's title calls it "Quiz 2".
- **The fourth quiz** (Architecture 1, titled "Stability" on the paper: six questions, 100 points, 40 minutes;
  [Quiz 4 review](12-architecture-stability-depth-time-quiz.md)). The format is that of the third, and each question is labelled Easy,
  Medium or Hard. The course site also has an interactive version of it, as it does of the first three and the two after it, which grades the choices in the browser without sending them to the
  staff, and then reveals the answer key with a short explanation of each answer (quiz page; quiz paper, page 1).
- **The fifth quiz** (Architecture 2, titled "Capacity" on the paper: six questions, 90 points, 40 minutes;
  [Quiz 5 review](14-depth-width-looped-transformers-moe-quiz.md)). The format is that of the fourth, with "The final answer submission is now four pages instead of the usual
  two", and again an interactive version on the site with its answer key (quiz paper, page 1; quiz page).
- **The sixth quiz** (Generalization: seven questions, 100 points, 40 minutes; [Quiz 6 review](17-dropout-learning-rate-schedules-ema-quiz.md)). The format is that of the fifth, except that the last question, a ranking of the best choice from each of the others, allows no rationales. Answers are averages over several seeds, since the loss
  differences on DNA are small (quiz paper, pages 1 and 8; Quiz 6 review, slide 2).

To prepare, run a broad range of experiments, understand them well enough to cite, and come to tutorials (≈22:30).

## Tutorials

Thirty-minute discussions between four students and one staff member, starting in week three. They cover the
last assignment and quiz. Running code without understanding it earns a fail; a high pass needs some
generalization beyond the assignment (Lecture 1, slide 21, ≈25:34–27:07). At the end of the Quiz 2 review, Hashimoto announces that
tutorials are starting and asks students to fill out the survey used to assign them. The first set was on the evening of Lecture 6, October 15, and covered Assignment 2 and Quiz 2 (Lecture 6, ≈0:05). The bonus questions submitted with the homework had
not been used yet, but probably would be in tutorials, with bonus points awarded the same way (Quiz 2 review, ≈20:17).

Lecture 7's logistics slide says that the first round is done and that expectations will rise during the course: know your quiz and assignment, have thoughts on the major concepts, brush up on basics you are unsure of, and take part in the discussion. The same slide announces
Assignment 4 (transformers against RNNs) and the next quiz on October 29 (Lecture 7, slide 2; not presented in the recording).
Lecture 8 repeats those dates, with the assignment due at 1pm (Lecture 8, slide 2; not presented either). In that lecture Hashimoto says that the assignment includes a lot of RNN training, the GRU, and gated attention ([Lecture 8](11-time-mixing-lstms-attention-ssms.md), ≈7:46, ≈27:05 and ≈48:55).
Lecture 9's reminders give Assignment 5 (capacity) as due on November 10 at 1pm, with a quiz in class that day, and ask students to put their rationales and citations in each subpart of a quiz question ([Lecture 9](13-depth-vs-width-transformer-bottlenecks.md), slide 2; not presented in the recording).
The last slide of the [Quiz 5 review](14-depth-width-looped-transformers-moe-quiz.md) announces the Generalization assignment, released that night and due at the next quiz on Thursday, November 19, and after it "our (final) Exotic assignment, which is currently planned to be RL" (Quiz 5 review, slide 43; not presented in the recording).
[Lecture 10](15-regularization-fine-tuning-limited-data.md) describes that Generalization assignment: it trains the course's 30M-parameter
model on 30M tokens of DNA instead of 600M tokens of text, and asks how weight decay, learning rate and loss relate when data is repeated,
whether Hyperball works there, and how dropout compares with ensembling (Lecture 10, slides 28, 45 and 53, ≈23:15, ≈29:23, ≈36:21). [Lecture 11](16-compression-description-length-generalization.md) adds looping, mixtures of experts and learning-rate schedules, re-tested for data efficiency (Lecture 11, slides 61 and 78, ≈38:13, ≈54:23).
The [Quiz 6 review](17-dropout-learning-rate-schedules-ema-quiz.md) announces reinforcement learning on control tasks as the next topic, "a complete domain shift", with its quiz on December 3 (Quiz 6 review, slide 56, ≈24:04).
[Lecture 12](18-reinforcement-learning-deep-policy-gradients.md) opens that unit and says that the Thursday quiz is the last class, that there are no finals, and asks for course evaluations (Lecture 12, slide 2; only the new topic and the quiz format are mentioned in the recording, ≈0:05). The assignment trains a simulated humanoid to run, with a proxy reward for staying upright, GAE by default, PPO-style clipping, and rewards divided by their standard deviation (Lecture 12, slide 41, ≈37:11, ≈38:43, ≈40:20 and ≈46:33).

## Compute

Modal sponsored the compute. Credits are for coursework only: runs are monitored, and research use is referred to
OCS as an honor code violation (Lecture 1, slide 22, ≈27:07–27:53). For people following along at home, the website
suggests a single H100 on Modal for the d8 runs.

## Who it is for

The advantages listed are hands-on experiments, recent empirical findings, small tutorials, and a feeling of mastery over one very small
model. The disadvantages are that the course is new and experimental, exams are many and long, some questions will feel unfair,
and basics such as backpropagation are not taught (Lecture 1, slide 24, ≈30:12–32:31). There are no enforced
prerequisites. The website recommends familiarity with deep learning, college calculus, linear algebra and
probability.
