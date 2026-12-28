# Lecture 12 — Reinforcement Learning: Deep Policy Gradients

Suhas Kotha, Stanford CS312, Fall 2026 (Tuesday, December 1) ·
[video](https://www.youtube.com/watch?v=k-8TGrhPOWY) (79 min) ·
[slides (PDF)](https://deep-learning-alchemy.github.io/assets/slides/lecture_12.pdf) ·
[slide-by-slide text](../raw/slides/18-reinforcement-learning-deep-policy-gradients.md) ·
[transcript](../raw/transcripts/18-reinforcement-learning-deep-policy-gradients.md)

**What this lecture establishes.** The last lecture leaves pre-training for reinforcement learning (RL), where the model produces its own data
by acting and is told only how good the result was, not what the right answer would have been. One formula carries the lecture, the *policy
gradient*: raise the log-probability of each action in proportion to the reward that followed it. Its two ingredients, sampling and
rewards, bring four problems that supervised learning does not have. The gradient is very noisy, so there is a toolbox for reducing its variance
(baselines, value functions, GAE, reward shaping). The policy that samples may not be the policy being trained, so there are corrections
(importance sampling, clipping, PPO, score centering). The policy may stop exploring, so there are bonuses for curiosity and diversity, though
better pre-training works best in practice. And the reward may not be what we want, so optimizing it far enough makes things worse, a
problem with few known remedies.

This is the course's Lecture 12 and the eighteenth recording in the catalog. Slide N is PDF page N. Timestamps (≈M:SS) point into the video and the
[transcript](../raw/transcripts/18-reinforcement-learning-deep-policy-gradients.md). Most results are from papers shown on the slides; the
papers themselves were not read for this page.

## Contents

1. [From pre-training to reinforcement learning](#from-pre-training-to-reinforcement-learning)
2. [Four things that get harder](#four-things-that-get-harder)
3. [The setting: bandits, states and actions](#the-setting-bandits-states-and-actions)
4. [The policy gradient](#the-policy-gradient)
5. [The policy gradient over many steps](#the-policy-gradient-over-many-steps)
6. [Variance reduction without bias: baselines](#variance-reduction-without-bias-baselines)
7. [Estimating the baseline: RLOO and value functions](#estimating-the-baseline-rloo-and-value-functions)
8. [Trading bias for variance: bootstrapping and GAE](#trading-bias-for-variance-bootstrapping-and-gae)
9. [Changing the reward: discounting and shaping](#changing-the-reward-discounting-and-shaping)
10. [Off-policy RL: when the sampler is not the learner](#off-policy-rl-when-the-sampler-is-not-the-learner)
11. [Importance sampling, clipping and PPO](#importance-sampling-clipping-and-ppo)
12. [Embracing the bias: score centering](#embracing-the-bias-score-centering)
13. [Exploration: why policies collapse](#exploration-why-policies-collapse)
14. [Curiosity](#curiosity)
15. [Diversity, and pre-training as exploration](#diversity-and-pre-training-as-exploration)
16. [Reward hacking: when the reward is wrong](#reward-hacking-when-the-reward-is-wrong)
17. [Measuring and mitigating reward hacking](#measuring-and-mitigating-reward-hacking)
18. [Summary](#summary)
19. [Questions from the class](#questions-from-the-class)

## From pre-training to reinforcement learning

Until now the course has studied one black box: how a model updates itself on data. In supervised learning an environment, such as the
internet, produces data, and the model imitates it. The two are cleanly separated, so optimization, architecture and generalization could be studied
without thinking about where the data comes from (slide 3, ≈0:05–0:50).

![Slide 3 — Pre-training so far](../raw/images/18-reinforcement-learning-deep-policy-gradients/slide-3.png)

*Slide 3 — supervised learning: the arrows run one way only, and the course has studied just the dashed box. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_12.pdf)*

In RL the model, now called a *policy* or an *agent*, acts on the environment, and its actions influence what it sees next (slide 4, ≈1:37).

![Slide 5 — Reinforcement learning](../raw/images/18-reinforcement-learning-deep-policy-gradients/slide-5.png)

*Slide 5 — the same picture with a loop. The green parts are the two differences: the policy acts, and what comes back is a reward rather than a target. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_12.pdf)*

Two differences follow (slide 5, ≈1:37–3:09):

- **We sample from the model.** How good the policy is now decides which states and rewards it will ever see.
- **We receive a reward, not a loss.** There is no ground-truth output to steer towards. The policy submits an output and learns how well it scored. The reward
  itself may be imperfect: "we don't know if this reward actually captures what we care about" (≈3:09).

## Four things that get harder

**1. The gradients are much noisier.** In supervised learning one averages a batch of gradients and gets a usable direction. For two RL
algorithms, TRPO and PPO, the slide measures how similar repeated gradient estimates from the same policy are to each other. At
the sample size used in practice (2,000 state–action pairs, the dashed line) and beyond the start of training, the similarity is
near 0; only towards $10^6$ pairs does it reach about 0.5 to 0.85 (slide 6 left, ≈3:57). The reward curves are just as unruly: they oscillate, collapse, and
rank the methods differently from one environment to the next (slide 6 right, ≈4:44).

![Slide 6 — Reinforcement learning differences](../raw/images/18-reinforcement-learning-deep-policy-gradients/slide-6.jpg)

*Slide 6 — left, similarity between repeated gradient estimates against samples per estimate, at four points in training: at the dashed line (common practice) they barely agree. Right, reward curves on six control tasks. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_12.pdf)*

**2. The sampler may not be the learner.** If samples are drawn at a lower precision than the model being updated, they come from a
slightly different policy. Uncorrected, the run can collapse (slide 7, ≈5:31).

![Slide 7 — Reinforcement learning differences](../raw/images/18-reinforcement-learning-deep-policy-gradients/slide-7.jpg)

*Slide 7 — left, GSM8K accuracy when sampling at INT8, FP8 and BF16: the lower the precision, the more methods fail. Right, a run whose reward collapses near step 318, just as the divergence between sampler and learner spikes. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_12.pdf)*

**3. The sampler may exploit instead of explore.** The policy's *entropy*, the spread of its actions, tends to fall during training. Less diverse actions mean less
informative gradients later (slide 8, ≈6:17).

**4. The training reward may not be the reward we care about.** In supervised learning train and test at least share the same loss function. In RL the reward itself can differ, so the proxy
goes up while the true reward goes down (slide 9, ≈7:04).

![Slide 9 — Reinforcement learning differences](../raw/images/18-reinforcement-learning-deep-policy-gradients/slide-9.jpg)

*Slide 9 — left, as the policy network grows (Pan et al. 2022), the proxy reward (blue) rises while the true reward (green) falls sharply past the red line. Right, the over-optimization curves discussed [below](#measuring-and-mitigating-reward-hacking). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_12.pdf)*

The first three problems come from sampling and the fourth from rewards. Most of the lecture is about sampling, which is where there are "some reasonable
solutions" (slide 10, ≈7:51–8:38). There are other families of RL algorithm, such as dynamic programming and Q-learning. This class of "gradient descent
maximalists" studies only the policy gradient (≈7:51).

## The setting: bandits, states and actions

RL is reached from supervised learning in two steps (slides 12–14, ≈8:38–10:57). Write $\pi_\theta$ for the policy with parameters $\theta$.

| Setting | Input | Model | Signal | Aim |
| --- | --- | --- | --- | --- |
| Supervised learning | $x_t$ with its answer $y_t$ | predicts $\hat{y}_ t$ | $R(y_t, \hat{y}_ t)$, e.g. cross-entropy | predictions close to the truth |
| Contextual bandit | $x_t$ alone | samples $\hat{y}_ t$ | $R(x_t, \hat{y}_ t)$ | predictions with high reward |
| Reinforcement learning | $x_t \sim P(x_{t-1}, y_{t-1})$, set by what came before | samples $\hat{y}_ t$ | $R(x_t, \hat{y}_ t)$ | trajectories with high reward |

A bandit already lacks a ground truth. Full RL adds that each output changes the next input, though the one-step case is also usually called RL (≈10:57).

In the standard notation the input is a *state* $s_i$ and the output an *action* $a_i$. The policy picks $a_i \sim \pi_\theta(s_i)$; the environment answers with a reward and the next state;
and this repeats until a terminal state. The goal is the policy with the largest expected total reward (slide 15, ≈10:57–12:30):

$$\max_\theta \thinspace \mathbb{E}\left[\sum_i r_i \mid \pi_\theta\right]$$

![Slide 15 — Reinforcement learning](../raw/images/18-reinforcement-learning-deep-policy-gradients/slide-15.jpg)

*Slide 15 — a Markov decision process: the policy π chooses each action from the current state (top); the environment P returns a reward and the next state together (bottom). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_12.pdf)*

## The policy gradient

How can we improve a reward that comes from "some obscure environment"? The class has one hammer, gradient descent (slide 18, ≈14:03). The obstacle is
that the reward, written as a function $f(x)$ of the sampled output $x$, does not depend on the parameters and may not be differentiable. What depends on $\theta$ is the distribution
that $x$ is drawn *from* (slide 19, ≈14:03–14:48).

The derivation has one trick (slide 20, ≈15:36–17:12). Write the expectation as a sum, move the gradient inside, multiply and divide by $\pi(x)$, and use the fact that the gradient of a logarithm is
$\nabla \log \pi = \nabla \pi / \pi$:

$$\nabla_\theta \thinspace \mathbb{E}_ {x \sim \pi}[f(x)] = \sum_x \left(\nabla_\theta \pi(x)\right) f(x)$$

$$= \sum_x \frac{\nabla_\theta \pi(x)}{\pi(x)} \thinspace \pi(x) \thinspace f(x)$$

$$= \sum_x \nabla_\theta \log \pi(x) \thinspace \pi(x) \thinspace f(x)$$

$$= \mathbb{E}_ {x \sim \pi}\left[f(x) \thinspace \nabla_\theta \log \pi(x)\right]$$

The gradient is now inside the expectation, so it can be estimated: sample from the policy, score each sample with $f$, and weight the gradient of its log-probability by that score. We never
differentiate $f$. This *log-gradient trick* recurs through most RL mathematics, and Kotha's view is that whoever understands it understands most of the important math behind the policy gradient (≈14:48).

In words: push up the log-probability of samples with high $f$, and push less where $f$ is low (slide 21, ≈17:12–17:58).

![Slide 21 — Policy gradient intuition](../raw/images/18-reinforcement-learning-deep-policy-gradients/slide-21.jpg)

*Slide 21 — left, the score f(x) at each sampled point (blue); right, the probability curve is pushed up in proportion to those scores. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_12.pdf)*

## The policy gradient over many steps

For RL, replace $x$ with a whole trajectory $\tau_t = (s_0, a_0, r_0, s_1, \ldots, r_t)$. Its probability mixes the environment's randomness with the policy's, but only the choice of actions
depends on $\theta$. So the gradient of its log-probability is a sum over the actions (slide 22, ≈18:44):

$$\nabla_\theta \log \pi_\theta(\tau_t) = \sum_{t'=0}^{t} \nabla_\theta \log \pi_\theta(a_{t'} \mid s_{t'})$$

A reward at step $t$ therefore credits every action up to it (≈19:30). Sum over all rewards, and collect for each action the rewards that come after it, the *remaining reward* $G_t$ (slides 23–25, ≈19:30–21:02):

$$\nabla_\theta \thinspace \mathbb{E}_ {\tau \sim \pi}\left[\sum_{t=0}^{T-1} r_t\right] = \mathbb{E}_ {\tau \sim \pi}\left[\sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t \mid s_t) \thinspace G_t\right], \qquad G_t = \sum_{t'=t}^{T-1} r_{t'}$$

For each action, multiply its influence by the future reward. (Two slips in the slides are corrected here: slide 22 prints $a_t, s_t$ inside a sum over $t'$, and slides 23–25 print only $r_t$
on the left, which Kotha says should be the full sum of rewards, ≈20:16.)

This expression has three problems, which set the agenda for the next three parts (slide 26, ≈21:02–22:35):

1. **It is high variance**: actions are sampled, the state space can be large, and rewards may be sparse or jump about.
2. **It assumes the sampler is the learner**, which systems reasons often break.
3. **It is only as informative as the policy that samples.** A collapsed policy yields useless gradients.

## Variance reduction without bias: baselines

There are three attitudes to variance: reduce it while leaving the expected gradient alone, reduce it at the price of some bias, or change the objective itself (slide 28, ≈23:21–24:08).

The first tool is a *baseline*. Subtracting a constant $C$, chosen independently of the action, from every reward does not change the expected gradient (slide 29, ≈24:08–24:53):

$$\mathbb{E}_ {x \sim \pi}\left[f(x) \thinspace \nabla_\theta \log \pi(x)\right] = \mathbb{E}_ {x \sim \pi}\left[(f(x) - C) \thinspace \nabla_\theta \log \pi(x)\right]$$

Rewards of 10 and 0 lead to the same policy as rewards of 110 and 100, since only relative preferences matter (≈24:53). The proof is a lemma: the average of $\nabla_\theta \log \pi$ under the policy itself is zero, because
probabilities always sum to 1 (slides 30–31, ≈24:53–27:10):

$$\mathbb{E}_ {x \sim \pi}[\nabla_\theta \log \pi(x)] = \sum_x \nabla_\theta \pi(x) = \nabla_\theta \sum_x \pi(x) = \nabla_\theta \thinspace 1 = 0$$

The slide adds a warning that matters later: *only on-policy*. The lemma needs samples from the policy being trained.

Why bother, if the average is unchanged? Because the *variance* depends strongly on $C$. A near-optimal choice is the mean reward, $C = \mathbb{E}_ {x \sim \pi}[f(x)]$. The update then reads naturally: raise the log-probability of what beat
expectations, lower that of what fell short (slide 32, ≈27:10–27:56).

In RL the expected remaining reward from a state is its *value* $V(s_t) = \mathbb{E}[G_t]$, and what an action achieved beyond it is its *advantage* (slide 33, ≈28:43):

$$A_t(a_t \mid s_t) = G_t - \mathbb{E}[G_t]$$

The practical question is how to estimate it.

## Estimating the baseline: RLOO and value functions

**RLOO** (REINFORCE leave-one-out) is the simplest answer. Roll out $K$ trajectories from the same input, and use the average reward of the other $K-1$ as each one's baseline (slide 34, ≈29:29). For four rollouts:

$$A_{1,t} = G_{1,t} - \tfrac{1}{3}\left(G_{2,t} + G_{3,t} + G_{4,t}\right)$$

![Slide 34 — REINFORCE Leave-One-Out](../raw/images/18-reinforcement-learning-deep-policy-gradients/slide-34.png)

*Slide 34 — four rollouts from one input; each is compared with the average of the other three. The third bar's label should read G₃,ₜ. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_12.pdf)*

For language models Kotha thinks this is "pretty much sufficient and just works". Other environments are trickier, and there a better baseline matters more (≈31:00).

**A value function** replaces the noisy average with a learned prediction. Train $V_\phi(s_t)$, with its own parameters $\phi$, to predict the remaining reward (slide 35, ≈31:47–32:32):

$$L_\phi = \left(\sum_{t'=t}^{T-1} r_{t'} - V_\phi(s_t)\right)^2$$

![Slide 35 — Value functions](../raw/images/18-reinforcement-learning-deep-policy-gradients/slide-35.png)

*Slide 35 — the value function looks at the trajectory so far (purple) and predicts the reward still to come (teal). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_12.pdf)*

At its minimum it predicts the expected reward, without the sampling noise. But learning how much reward is left is "an extremely non-trivial task" (≈32:32). Should it share the policy's network, as an extra output head, or be a separate model?
Sharing reuses features, separating gives stabler optimization, and there is "a lot of alchemy" in the choice (slide 36, ≈32:32–33:17).

![Slide 36 — Value function parameterization](../raw/images/18-reinforcement-learning-deep-policy-gradients/slide-36.png)

*Slide 36 — left, one network with two heads, policy and value; right, a separate value network. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_12.pdf)*

How much such details matter is shown by *phasic policy gradient* (Cobbe et al. 2020). Where PPO updates policy and value together, it trains them in alternating phases, and ends at a mean normalized performance of about 0.76 against PPO's 0.58 (slide 37, ≈34:04).

![Slide 37 — Phasic Policy Gradient](../raw/images/18-reinforcement-learning-deep-policy-gradients/slide-37.jpg)

*Slide 37 — same ingredients, different order: alternating the policy and value phases (orange) clearly beats joint training (blue). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_12.pdf)*

## Trading bias for variance: bootstrapping and GAE

*Bootstrapping* goes further: throw away the noisy future rewards and put the value function's estimate in their place (slide 38, ≈34:53–35:39). The advantage becomes

$$A_t = r_t + V_\phi(s_{t+1}) - V_\phi(s_t)$$

![Slide 38 — Bootstrapping](../raw/images/18-reinforcement-learning-deep-policy-gradients/slide-38.png)

*Slide 38 — top, the sampled rewards; bottom, everything after the first is replaced by one estimate. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_12.pdf)*

The variance drops, but any error in $V_\phi$ is now bias. One can keep one, two or more real rewards before switching to the estimate, and each later switch has less bias and more variance.
*Generalized advantage estimation* (GAE) avoids choosing: it averages all horizons with exponentially decaying weights, like an EMA (slide 39, ≈36:25–37:11):

$$A_t^{(\text{GAE})} = (1 - \lambda)\left[A_t^{(1)} + \lambda A_t^{(2)} + \lambda^2 A_t^{(3)} + \ldots\right]$$

where $A_t^{(k)}$ keeps $k$ real rewards. At $\lambda = 0$ this is one-step bootstrapping; towards $\lambda = 1$ it becomes pure Monte Carlo, with no estimates. The course's RL assignment uses GAE by default, because it helps a lot there (≈37:11).

![Slide 39 — GAE](../raw/images/18-reinforcement-learning-deep-policy-gradients/slide-39.png)

*Slide 39 — each row switches from real rewards (purple) to the value estimate (teal) one step later; GAE mixes all the rows. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_12.pdf)*

## Changing the reward: discounting and shaping

The third attitude drops the bias–variance picture and changes the reward to one that is easier to optimize (≈37:57).

*Discounting* shrinks later rewards by a factor $\gamma$, typically below 1, because they are noisier and depend less on the current action (slide 40, ≈37:57):

$$G_t = r_t + \gamma r_{t+1} + \gamma^2 r_{t+2} + \ldots$$

![Slide 40 — Discounting](../raw/images/18-reinforcement-learning-deep-policy-gradients/slide-40.png)

*Slide 40 — top, all rewards count equally; bottom, with discounting, later ones count for less. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_12.pdf)*

*Reward shaping*, which Kotha calls the "most heathenish" of all, writes knowledge of the task into the reward (≈38:43). The assignment's humanoid robot should run forward, but the policy does not find that by itself. The recipe therefore trains on a proxy (slide 41):

| Reward | Definition on slide 41 |
| --- | --- |
| Proxy | $1.25\times$ forward velocity, plus 5 for every step the robot stays up, minus small costs for large torques and contact forces |
| True | Forward velocity alone. A robot that stands still for a full episode earns about 5,000 proxy return and zero forward progress |

The second row already shows the danger, which returns under [reward hacking](#reward-hacking-when-the-reward-is-wrong). More on this toolbox: [the policy gradient and variance reduction](policy-gradient.md).

## Off-policy RL: when the sampler is not the learner

Three ordinary reasons make the *sampler* differ from the *learner* (slide 44, ≈41:56–43:28):

1. **Reusing samples.** Sampling is slow, so one takes several gradient steps per batch. After the first, the learner has moved.
2. **Stale weights.** Sending new weights to the sampler after every update is slow, so *asynchronous* RL lets the two run at once, with the sampler a little behind.
3. **Different precision or software.** Even at the same precision, sampling in vLLM and training in PyTorch are different implementations and so slightly different policies. This seems a non-issue "but ends up being a very big deal" (≈42:41).

![Slide 44 — Motivation](../raw/images/18-reinforcement-learning-deep-policy-gradients/slide-44.jpg)

*Slide 44 — left, synchronous RL: GPUs that finish generating (blue) wait for the slowest before training (orange). Right, overlapping the two keeps devices busy, at the price of a sampler with older weights. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_12.pdf)*

Write $\pi_{\text{gen}}$ for the policy that generates samples and $A(\tau)$ for a trajectory's advantage. Simply using its samples gives the *naive off-policy gradient*, which is not equal to the true one even on average (slide 45, ≈43:28–44:14):

$$\mathbb{E}_ {\tau \sim \pi_{\text{gen}}}\left[\nabla_\theta \log \pi_\theta(\tau) \thinspace A(\tau)\right] \ne \mathbb{E}_ {\tau \sim \pi_\theta}\left[\nabla_\theta \log \pi_\theta(\tau) \thinspace A(\tau)\right]$$

One can remove the bias, or accept it and remove only its harmful part (slide 46, ≈44:14).

## Importance sampling, clipping and PPO

*Importance sampling* removes the bias by weighting each trajectory by how much more likely the learner is to produce it (slide 47, ≈44:59):

$$s_\tau = \frac{\pi_\theta(\tau)}{\pi_{\text{gen}}(\tau)}, \qquad \mathbb{E}_ {\tau \sim \pi_{\text{gen}}}\left[s_\tau \thinspace \nabla_\theta \log \pi_\theta(\tau) \thinspace A(\tau)\right]$$

The average is now right, but the variance can be enormous: a trajectory that the sampler found very unlikely gets a huge weight (≈45:45).

*Clipping* bounds the weight, giving back some bias (slide 48, ≈45:45–46:33):

$$s_\tau = \text{clip}\left(\frac{\pi_\theta(\tau)}{\pi_{\text{gen}}(\tau)}, \thinspace [1 - \epsilon, 1 + \epsilon]\right)$$

The lower limit is optional, since small weights cause no variance problem. This simplest version was, to Kotha's surprise, introduced only in 2025, as CISPO by MiniMax, and works reasonably well for language models (slide 48, ≈46:33).

**PPO** is older and more cautious (slide 49, ≈46:33–48:05). It computes the update with the clipped and with the unclipped weight and takes the smaller of the two. If the clipped one is chosen, the gradient is zero: the sample has strayed too far from the current policy to be trusted, so it is skipped.

Two notes on the slide. It and the talk call this a conservative *upper* bound. The smaller of two estimates is a pessimistic one, that is, a lower bound on how good the update looks. It also prints the second term of the minimum without its importance weight; the talk calls it the unclipped gradient.

The idea descends from *trust regions*: take the best step within a ball around the current policy. Kotha reads the history as conservatism slowly shed as RL became more stable: natural policy gradient (2001), then TRPO, then PPO, then plain clipped importance sampling. The caution may still matter for robotics and long tasks, and less for language
models (≈48:05–48:51).

The threshold has its own small literature. PPO's paper set $\epsilon = 0.2$, and "basically, nobody revisited that" for years (≈48:51). Recent papers raise the upper limit (to 0.26, or 0.26 to 0.28 in one excerpt) so that rare tokens can grow, adjust it to hold the policy's entropy at a target, or
normalize the weight by the length of the response (slide 50, ≈49:38). Clipping has worked for a long time, but Kotha finds it "a little bit unsatisfying" (≈50:23).

## Embracing the bias: score centering

What if we keep the naive off-policy gradient and ask what is actually wrong with it? The first casualty is the baseline. Shifting the reward by $C$ now changes the expected gradient, by (slides 51–52, ≈50:23–51:55)

$$\mathbb{E}_ {x \sim \pi_{\text{gen}}}\left[C \thinspace \nabla_\theta \log \pi(x)\right]$$

which is zero only when $\pi_{\text{gen}} = \pi$. This term has a familiar meaning. The average of $\nabla_\theta \log \pi$ on someone else's samples is the direction that makes $\pi$ imitate them, the direction of pre-training on $\pi_{\text{gen}}$'s output:

$$\mathbb{E}_ {x \sim \pi_{\text{gen}}}\left[\nabla_\theta \log \pi(x)\right] = -\nabla_\theta \thinspace H(\pi_{\text{gen}}, \pi)$$

where $H$ is the [cross-entropy](information-theory-and-compression.md). (Slide 53 prints the cross-entropy itself, without the gradient and minus sign.) So an arbitrary offset in the reward makes the learner either *clone* the sampler or *drift* away from it, depending on its sign. Neither is
wanted: the learner should be better than the sampler, not a copy (slide 53, ≈51:55–52:41).

*Score centering* repairs exactly this. Call $s_x = \nabla_\theta \log \pi(x)$ the *score*, and subtract its mean $\bar{s}$ under the sampler (slide 54, ≈53:27–54:13):

$$\tilde{s}_ x = s_x - \mathbb{E}_ {x \sim \pi_{\text{gen}}}[s_x], \qquad \text{update} = \mathbb{E}_ {x \sim \pi_{\text{gen}}}\left[\tilde{s}_ x \thinspace R(x)\right]$$

The centered score averages to zero under the sampler, so constants in the reward $R$ drop out again, and so does the cloning or drifting. The gradient is still biased, unlike with importance sampling, but there is no importance weight to blow up. The update equals the *covariance* of reward and score (slide 55, ≈54:59):

$$\mathbb{E}_ {x \sim \pi_{\text{gen}}}\left[\tilde{s}_ x \thinspace R(x)\right] = \text{Cov}_ {\pi_{\text{gen}}}(R, s_x)$$

The on-policy gradient is the same covariance under the learner's own samples. Results from the paper, on a 30B Qwen3 model trained on math with an increasingly quantized sampler (slide 56, ≈54:59–55:44), as training accuracy at step 800 read by eye:

| Sampler | Score centering | Truncated importance sampling | Naive policy gradient |
| --- | --- | --- | --- |
| Mild quantization (FP8 weights and activations, FP8 KV cache) | ≈58% | ≈57% | ≈57% |
| Stronger (FP8, FP4 KV cache) | ≈52% | ≈50% | 0% after about step 180 |
| Heaviest (INT8, INT4 KV cache) | ≈30% | ≈13% | 0% after about step 130 |

![Slide 56 — Empirical results](../raw/images/18-reinforcement-learning-deep-policy-gradients/slide-56.jpg)

*Slide 56 — left to right, the sampler is quantized more heavily. Score centering (blue) stays stable, the naive gradient (green) collapses, and truncated importance sampling (orange) falls behind. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_12.pdf)*

Kotha's caution: "Obviously, score centering is going to look good on this plot", which comes from the score centering paper itself (≈54:59). More in [off-policy RL](off-policy-rl.md).

## Exploration: why policies collapse

RL tends to exploit whatever reward it finds. An intuitive picture, not a precise one, is to fit a single bump to a target with two bumps. Minimizing the *forward* KL divergence, as pre-training does through cross-entropy, spreads the bump over both. Minimizing the *reverse* KL, as RL roughly does, puts it all on the better one and
ignores the other (slides 8 and 59, ≈57:24–58:09).

![Slide 8 — Reinforcement learning differences](../raw/images/18-reinforcement-learning-deep-policy-gradients/slide-8.jpg)

*Slide 8 — left, a run in which the first 95% of the accuracy gain uses up 95% of the policy's entropy (Cui et al. 2025). Right, fitting one bump to two: forward KL (blue) covers both, reverse KL (pink) collapses onto one. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_12.pdf)*

The trouble compounds, because a collapsed policy samples only its favourite strategy, and the gradient cannot learn about any other (≈58:55). Hence a long search for algorithms that reward exploring.

## Curiosity

The classical method is *count-based exploration*: a bonus that shrinks as a state and action become familiar (slide 60, ≈58:55–59:42),

$$r_t' = r_t + \frac{\beta}{\sqrt{N_t(s_t, a_t)}}$$

where $N_t$ counts how often action $a_t$ was taken in state $s_t$ and $\beta$ sets the size of the bonus. This is *optimism in the face of uncertainty*, used in upper confidence bound methods and Monte Carlo tree search.

It has a famous failure, the **noisy TV problem** (slide 61, ≈1:00:29–1:01:16). Put a television showing static in a maze. Every frame is new, so an agent paid for novelty sits down and watches. With the TV on, both curiosity methods in the slide's chart end near zero reward; with it off, they reach about 0.8 and 0.95. "I think humans have a similar issue sometimes" (≈1:01:16).

![Slide 61 — Noisy TV problem](../raw/images/18-reinforcement-learning-deep-policy-gradients/slide-61.jpg)

*Slide 61 — left, the maze; right, two curiosity methods learn it with the TV off (green, orange) and not with it on (blue, red). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_12.pdf)*

So novelty is the wrong measure. Schmidhuber's proposal is to seek states that are hard to predict *but learnable*. Static is unpredictable forever, so it should not count. The principle is attractive and hard to turn into an algorithm: how do we know that the TV is not learnable (slide 62, ≈1:02:03)?

A practical version is *intrinsic motivation* (Pathak et al. 2017). A second model predicts the features of the next state from the current state and action, and the policy is paid for its prediction errors: "You should be taking actions that you can't predict the outcome of" (slide 63, ≈1:02:03–1:02:49).

![Slide 63 — Intrinsic Motivation](../raw/images/18-reinforcement-learning-deep-policy-gradients/slide-63.jpg)

*Slide 63 — right box: the forward model predicts the next state's features; its error is the intrinsic reward added to the environment's own. The features are learned with an inverse model that guesses the action. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_12.pdf)*

It helps a little when rewards are dense and decisively when they are sparse: in the hardest setting the plain agent earns nothing, and the curious one still reaches about 0.67 (slide 64, ≈1:02:49).

![Slide 64 — Intrinsic Motivation](../raw/images/18-reinforcement-learning-deep-policy-gradients/slide-64.jpg)

*Slide 64 — reward gets sparser from left to right. The plain agent (blue) drops to zero; the curious one (orange) still learns. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_12.pdf)*

## Diversity, and pre-training as exploration

The simplest way to ask for diversity is an *entropy bonus*, $r_t \rightarrow r_t + \alpha H(\pi)$, with a coefficient $\alpha$. It is naive, equivalent to raising the policy's temperature, and most random actions are not useful (slide 65, ≈1:03:36).

*Diversity is all you need* (DIAYN) looks for a set of distinct *skills* instead. Its principles: a skill should determine which states are visited, so that the skill can be guessed from the states; states matter rather than actions, which count only if they change something; and the skills should be diverse (slide 66, ≈1:03:36–1:04:23). With skills $Z$, actions $A$ and states $S$, this
asks for high $H(Z)$, high $H(A \mid S, Z)$ and low $H(Z \mid S)$, so one maximizes (slide 67)

$$\mathcal{F}(\theta) = \mathcal{H}[Z] - \mathcal{H}[Z \mid S] + \mathcal{H}[A \mid S, Z]$$

Each term has a mechanism: a fixed, spread-out distribution over skills, an entropy bonus, and a learned discriminator that guesses the skill from the state and rewards the policy when it succeeds (slide 68, ≈1:05:09).

![Slide 68 — Diversity is all you need](../raw/images/18-reinforcement-learning-deep-policy-gradients/slide-68.jpg)

*Slide 68 — the loop: draw a skill z, act with it, and earn reward when the discriminator can tell from the state which skill it was. No reward from the task is involved. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_12.pdf)*

Without any task reward this yields a spread of behaviours that may be a good starting point for the real task (slide 69, ≈1:05:09).

![Slide 69 — Diversity is all you need](../raw/images/18-reinforcement-learning-deep-policy-gradients/slide-69.jpg)

*Slide 69 — left, each colour is a skill that claimed its own region; right, over training the skills come to earn a wider range of the task's rewards, which they were never shown. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_12.pdf)*

One can stack such principles endlessly. The more effective method in practice comes from outside RL: **pre-training is itself exploration** (slide 70, ≈1:05:56–1:06:42). It minimizes the forward KL, so it covers many possible actions instead of collapsing on one, which may be why it helps RL so much. The slide repeats the chess result of
[Lecture 10](15-regularization-fine-tuning-limited-data.md), where RL climbs faster from better pre-trained models. Kotha calls better pre-training "one of maybe the most effective forms of exploration that people have found" (≈1:06:42). More in [exploration in RL](exploration-in-rl.md).

## Reward hacking: when the reward is wrong

Suppose we only want the reward to be as high as possible. Three things stand in the way (slide 73, ≈1:07:30–1:08:16):

1. **Gradient descent fails.** The answers are the sampling tools above and the course's earlier units on optimization and architecture.
2. **Few training instances**, for example a limited set of formalized math problems. This is ordinary [generalization](data-constrained-pretraining.md).
3. **Limited access to the reward.** This is new. Either it can be evaluated only a few times, or it is not the reward we care about.

The first case of limited access reduces to the second. When checking an answer costs time and money (does this drug cure the disease? does a person like this response?), one trains a *reward model* $R_\phi$ on the few evaluations available (slides 74–75, ≈1:09:02–1:09:48):

$$\min_\phi \thinspace \mathbb{E}_ \tau\left[(R_\phi(\tau) - R(\tau))^2\right]$$

For language models this is *reinforcement learning from human feedback* (RLHF): collect human preferences between pairs of answers, train a reward model to imitate them, then optimize the policy against it (slide 76, ≈1:09:48–1:10:33).

![Slide 76 — Learnt reward functions](../raw/images/18-reinforcement-learning-deep-policy-gradients/slide-76.jpg)

*Slide 76 — RLHF in three steps: fine-tune on demonstrations, train a reward model (RM) on human preferences, then optimize the policy against that model with PPO. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_12.pdf)*

A learned reward is not the true one, especially far from its training examples, so everything comes down to one case: *train reward is not test reward* (slide 77, ≈1:10:33). It arises in four ways.

**Deliberate proxies.** The humanoid's shaped reward agrees with the true one early on. Later, moving along the gradient raises the surrogate and *lowers* the true reward (slide 78, ≈1:10:33–1:11:19).

![Slide 78 — Train reward != test reward](../raw/images/18-reinforcement-learning-deep-policy-gradients/slide-78.jpg)

*Slide 78 — top row, at step 0 the surrogate and the true reward slope the same way. Bottom row, at step 300 the surrogate still rises along the gradient while the true reward falls. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_12.pdf)*

**Trained reward models.** They pick up shortcuts. A common one in RLHF is that longer answers score higher, so the policy learns to be long. In the slide's example a 59-token answer becomes a similar one of 243 tokens (slide 79, ≈1:11:19–1:12:05).

![Slide 79 — Train reward != test reward](../raw/images/18-reinforcement-learning-deep-policy-gradients/slide-79.jpg)

*Slide 79 — left, a reward model's score climbs with output length; right, the same question answered before and after RLHF. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_12.pdf)*

**Implementation errors** (slide 80, ≈1:12:05–1:13:38). A boat trained to win a race was also paid for intermediate bonuses, so it circled them forever and never finished. Coding models find flaws in the evaluator, or rewrite it if they can reach it. And where a language model judged answers with the answer key in its context, the learner discovered the reply "Same as above".

![Slide 80 — Train reward != test reward](../raw/images/18-reinforcement-learning-deep-policy-gradients/slide-80.jpg)

*Slide 80 — top, the boat circling its bonuses; bottom, the judge sees the right answer, 176, and then a "model answer" that just points at it. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_12.pdf)*

**Not knowing what we want.** An agent told only to make paperclips ends up taking the iron from people's blood. We want models to be safe but cannot fully define it, and we cannot correct for every flaw in our definitions (slide 81, ≈1:13:38–1:14:25).

## Measuring and mitigating reward hacking

Gao et al. (2022) make the effect measurable. Declare one reward model to be the truth (the "gold" model), label data with it, train smaller *proxy* models on those labels, and optimize a policy against a proxy while watching both (slide 82, ≈1:15:12).

![Slide 82 — Scaling laws for reward hacking](../raw/images/18-reinforcement-learning-deep-policy-gradients/slide-82.jpg)

*Slide 82 — right, the faint dashed proxy scores keep climbing; the solid gold scores peak and fall. Bigger reward models (yellow) peak later and higher. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_12.pdf)*

The proxy score always rises. The gold score rises, peaks and declines: with the smallest reward model (3M parameters) it peaks at about 0.6 and falls to 0, with the largest (3B) it reaches about 1.1. A stronger reward model delays the turn but does not remove it. What governs the decline is not the number of steps but the *distance from the original policy*, measured in KL divergence, the
chart's horizontal axis (≈1:15:58).

**Staying close does not help much.** A KL penalty keeps the policy near its start. But at any given distance the gold score is the same with or without it, so the penalty only decides how far one travels along the same curve. It amounts to early stopping (slide 83, ≈1:15:58–1:16:44).

![Slide 83 — Mitigations](../raw/images/18-reinforcement-learning-deep-policy-gradients/slide-83.jpg)

*Slide 83 — five KL penalties: the solid gold curves lie on top of one another, and a stronger penalty merely stops sooner. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_12.pdf)*

**Adversarial rewards** are more promising. In a *generative adversarial network* the reward is a discriminator that keeps learning to tell the generator's samples from real data, so whatever flaw the policy finds can be learned away. In principle this cannot be hacked; in practice training is very unstable and the real data is still limited (slide 84, ≈1:16:44–1:17:30).

![Slide 84 — Mitigations](../raw/images/18-reinforcement-learning-deep-policy-gradients/slide-84.jpg)

*Slide 84 — the discriminator acts as a reward function that adapts to the generator, through the dotted feedback lines. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_12.pdf)*

There is no general solution. The current pessimistic belief is that reward hacks will always exist and "we have to play whack-a-mole with them", though more principled algorithms may exist (slide 85, ≈1:17:30). More in [reward hacking](reward-hacking.md).

## Summary

- **The policy gradient** turns a reward one cannot differentiate into a usable update: weight each action's log-probability gradient by the reward that followed.
- **Variance.** Baselines and value functions reduce it for free, bootstrapping and GAE at the price of bias, discounting and shaping by changing the question.
- **Off-policy.** Importance sampling is unbiased but noisy. Clipping and score centering accept different biases for less variance.
- **Exploration.** Curiosity and diversity can be built in, in unlimited variants. Pre-training is the most effective form in practice.
- **Rewards** add a way to generalize wrongly that supervised learning lacks, and few remedies are known (slides 42, 57, 71, 85 and 86, ≈1:18:17).

## Questions from the class

- **Couldn't one have the ground truth, as in imitation learning for robots?** Yes, one can collect a trajectory and imitate it, or define a reward such as "did it pick up the ball?". Both are valid in robotics; Kotha would call the first supervised learning, like pre-training, and only the second RL (≈12:30–13:16).
- **After subtracting $\mathbb{E}[G_t]$, isn't it a different equation?** The expectation is the same and only the variance changes, because this is just a choice of baseline, valid as long as it does not depend on the sampled action (≈30:15).
- **Why leave one out?** (Partly inaudible.) Including the trajectory itself would only rescale the gradient by a constant, three quarters with four rollouts, so it is not important and probably historical (≈31:00–31:47).
- **How does this differ from GRPO?** GRPO is a variant: it uses the mean reward of the rollouts, and also divides by the standard deviation of the rewards, which the assignment does too, and normalizes by trajectory length (≈39:34–40:20).
- **Are such extras worth it?** Widely debated. Kotha has not run many experiments; the prior offered is that for language models RLOO is about as good for variance reduction, while robotics and simulators may need GAE (≈41:05).
- **A question about clipping**, mostly inaudible, answered with the history of the 0.2 threshold (≈48:51).
- **Can one regularize to keep the sampler and learner close?** Yes, a KL penalty can be added to any of these methods, but it also slows learning (≈56:31).
- **How do count bonuses work with continuous states?** Keep a belief about each state's reward, for example a Gaussian that narrows with each visit, and favour states whose upper range is high (≈59:42–1:00:29).

## Related pages

[The policy gradient and variance reduction](policy-gradient.md) · [Off-policy RL](off-policy-rl.md) · [Exploration in RL](exploration-in-rl.md) ·
[Reward hacking](reward-hacking.md) · [Pre-training](pretraining.md) · [Fine-tuning](fine-tuning.md) · [Information theory and compression](information-theory-and-compression.md) ·
[Debugging training](debugging-training.md) · [Quiz 6 review](17-dropout-learning-rate-schedules-ema-quiz.md), the session before
