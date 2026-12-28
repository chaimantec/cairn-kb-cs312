# The policy gradient and variance reduction

How do you train a model when nobody can tell it the right answer, only how good its answer was? The *policy gradient* turns such a reward into a gradient-descent update, and most of the
work in using it goes into taming its noise. Source: [Lecture 12](18-reinforcement-learning-deep-policy-gradients.md); slide N is its PDF page N, and times are its video's. It is the only family of reinforcement learning (RL) algorithm the course covers.

## The problem

A policy $\pi_\theta$ picks an action $a_t$ in state $s_t$. The environment returns a reward $r_t$ and the next state, and so on until step $T$. We want parameters $\theta$ that maximize the expected total reward (slide 15, ≈10:57–12:30).

![Lecture 12, slide 15 — Reinforcement learning](../raw/images/18-reinforcement-learning-deep-policy-gradients/slide-15.jpg)

*Lecture 12, slide 15 — the loop as a Markov decision process: actions come from the policy π, rewards and next states from the environment P. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_12.pdf)*

The reward is a black box: it does not contain $\theta$ and may not be differentiable. What depends on $\theta$ is which samples we draw.

## The formula

For a single sampled output $x$ with score $f(x)$ (slide 20, ≈15:36–17:12):

$$\nabla_\theta \thinspace \mathbb{E}_ {x \sim \pi}[f(x)] = \mathbb{E}_ {x \sim \pi}\left[f(x) \thinspace \nabla_\theta \log \pi(x)\right]$$

It follows from one identity, $\nabla_\theta \pi = \pi \thinspace \nabla_\theta \log \pi$, which turns the gradient of an expectation back into an expectation that can be sampled. In words: make outputs with a high score more likely.

![Lecture 12, slide 21 — Policy gradient intuition](../raw/images/18-reinforcement-learning-deep-policy-gradients/slide-21.jpg)

*Lecture 12, slide 21 — the scores f(x) of the sampled points (left) become upward pushes on the probability curve (right). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_12.pdf)*

Over many steps, each action is credited with the reward that comes after it, $G_t = \sum_{t'=t}^{T-1} r_{t'}$ (slides 22–25, ≈18:44–21:02):

$$\mathbb{E}_ {\tau \sim \pi}\left[\sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t \mid s_t) \thinspace G_t\right]$$

where $\tau$ is a sampled trajectory. The step-by-step derivation is on the [lecture page](18-reinforcement-learning-deep-policy-gradients.md#the-policy-gradient).

**Compared with supervised learning.** The cross-entropy gradient also raises a log-probability, that of the correct answer. The policy gradient raises the log-probability of the model's *own* samples, weighted by reward.

## Why it is so noisy

Actions are sampled, the number of possible states is large, and rewards may be sparse or erratic (slide 26, ≈21:48). For TRPO and PPO on a simulated humanoid, repeated gradient estimates at the usual 2,000 state–action pairs barely agree once training is under way. They need closer to a million pairs (slide 6, ≈3:57). It also means that healthy reward curves oscillate and
collapse, which matters when [debugging](debugging-training.md) (≈4:44).

## The toolbox

| Tool | What it does | Expected gradient | Where |
| --- | --- | --- | --- |
| Baseline | subtract a constant from every reward | unchanged | slides 29–32, ≈24:08–27:56 |
| RLOO | baseline = mean reward of the other rollouts from the same input | unchanged | slide 34, ≈29:29 |
| Value function | baseline = a learned prediction $V_\phi(s_t)$ of the remaining reward | unchanged | slides 35–37, ≈31:47–34:04 |
| Bootstrapping | replace later rewards by $V_\phi(s_{t+1})$ | biased if $V_\phi$ is wrong | slide 38, ≈34:53–35:39 |
| GAE | average bootstrapping over all horizons, with weight $\lambda$ | biased, tunable | slide 39, ≈36:25–37:11 |
| Discounting | multiply later rewards by $\gamma, \gamma^2, \ldots$ | a different objective | slide 40, ≈37:57 |
| Reward shaping | add terms from knowledge of the task | a different objective | slide 41, ≈38:43 |

**Why a baseline is free.** Under the policy's own samples $\nabla_\theta \log \pi$ averages to zero, so a constant times it adds nothing (slide 30, ≈24:53–26:25). The mean reward is a near-optimal constant. The update then depends on the *advantage*, how much better than expected an action did: $A_t = G_t - V(s_t)$ (slide 33, ≈28:43). This argument
fails when the samples come from another policy; see [off-policy RL](off-policy-rl.md).

**GAE in one line.** With $A_t^{(k)}$ the advantage that uses $k$ real rewards and then the value estimate,

$$A_t^{(\text{GAE})} = (1 - \lambda)\left[A_t^{(1)} + \lambda A_t^{(2)} + \lambda^2 A_t^{(3)} + \ldots\right]$$

so $\lambda = 0$ trusts the value function after one step, and $\lambda$ near 1 trusts only sampled rewards.

![Lecture 12, slide 39 — GAE](../raw/images/18-reinforcement-learning-deep-policy-gradients/slide-39.png)

*Lecture 12, slide 39 — each row uses one more real reward (purple) before the value estimate (teal). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_12.pdf)*

## What to use

- **Language models:** RLOO is, in Kotha's words, "pretty much sufficient and just works" (≈31:00). GRPO is a variant that also divides by the standard deviation of the rewards and normalizes by trajectory length (≈40:20). Whether it, RLOO or PPO is better is "a very widely debated topic" (≈41:05).
- **Robotics and simulators:** a good value function and GAE may be needed (≈41:05). The course's RL assignment uses GAE by default (≈37:11).
- **Details of value training matter.** Whether to share the policy's network, and in what order to train, is alchemy: phasic policy gradient ends well above PPO by alternating the two (slides 36–37, ≈32:32–34:04).
- **Shaped rewards** are the riskiest tool, because the policy optimizes the shaping; see [reward hacking](reward-hacking.md).

## Related pages

[Lecture 12](18-reinforcement-learning-deep-policy-gradients.md) · [Off-policy RL](off-policy-rl.md) · [Exploration in RL](exploration-in-rl.md) · [Reward hacking](reward-hacking.md) · [Pre-training](pretraining.md) · [Optimizers](optimizers.md)
