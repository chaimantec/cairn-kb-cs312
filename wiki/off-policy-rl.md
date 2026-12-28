# Off-policy RL

The [policy gradient](policy-gradient.md) assumes that samples come from the very policy being updated. In practice the *sampler* (or generator, $\pi_{\text{gen}}$) and the *learner* ($\pi_\theta$) drift apart, and ignoring it can collapse a run. This page collects why it happens and the repairs. Source: [Lecture 12](18-reinforcement-learning-deep-policy-gradients.md); slide N is its PDF page N, and times are its video's.

## Where the mismatch comes from

- **Several updates per batch of samples**, because sampling is slow.
- **Stale weights** in asynchronous systems, which keep the devices busy.
- **Numerical differences**: lower precision when sampling, or two implementations of the same model, such as vLLM and PyTorch (slide 44, ≈41:56–43:28).

![Lecture 12, slide 7 — Reinforcement learning differences](../raw/images/18-reinforcement-learning-deep-policy-gradients/slide-7.jpg)

*Lecture 12, slide 7 — left, the lower the sampler's precision, the more correction methods fail; right, without importance weighting the reward collapses as the sampler–learner divergence spikes. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_12.pdf)*

## What goes wrong

The naive gradient, which uses the sampler's trajectories as if they were the learner's, is wrong on average (slide 45, ≈43:28–44:14). One symptom: a [baseline](policy-gradient.md#the-toolbox) is no longer free. Shifting all rewards by a constant $C$ adds the term (slides 52–53, ≈51:09–52:41)

$$C \thinspace \mathbb{E}_ {x \sim \pi_{\text{gen}}}\left[\nabla_\theta \log \pi(x)\right] = -C \thinspace \nabla_\theta \thinspace H(\pi_{\text{gen}}, \pi)$$

where $H$ is the cross-entropy. For positive $C$ this pre-trains the learner on the sampler's output (*cloning*); for negative $C$ it pushes the learner away from it (*drifting*). Neither has anything to do with the task. (Slide 53 omits the gradient and the minus sign; the form here is the corrected one.)

## The repairs

| Method | Idea | Bias | Variance |
| --- | --- | --- | --- |
| Importance sampling | weight each trajectory by $\pi_\theta(\tau) / \pi_{\text{gen}}(\tau)$ | none | can be enormous (slide 47, ≈44:59–45:45) |
| Clipped importance sampling (CISPO) | clip that weight to $[1-\epsilon, 1+\epsilon]$; the lower limit is optional | some | bounded (slide 48, ≈45:45–46:33) |
| PPO | take the smaller of the clipped and unclipped terms; zero gradient where the clipped one is chosen | some, cautious | bounded (slide 49, ≈46:33–48:05) |
| Score centering | no weights; subtract the mean of $\nabla_\theta \log \pi$ under the sampler | some, but no cloning or drifting | low (slide 54, ≈53:27–54:13) |

**How cautious to be.** The older methods refuse updates far from the current policy, an idea from trust-region optimization. From natural policy gradient (2001) through TRPO and PPO to plain clipping, the caution has been relaxed step by step. It may still matter in robotics and long tasks (≈48:05–48:51).

**The threshold.** PPO's $\epsilon = 0.2$ long went unquestioned. Newer work raises the upper limit slightly ("Clip-Higher"), adjusts it to hold the policy's entropy at a target, or normalizes the weight by response length (slide 50, ≈48:51–49:38).

**Why score centering makes sense.** Its update equals the covariance of reward and score, $\text{Cov}(R, \nabla_\theta \log \pi)$, taken over the sampler's outputs. The on-policy gradient is the same quantity over the learner's outputs (slide 55, ≈54:59).

![Lecture 12, slide 56 — Empirical results](../raw/images/18-reinforcement-learning-deep-policy-gradients/slide-56.jpg)

*Lecture 12, slide 56 — a sampler quantized more heavily from left to right. All good methods tie on the left; on the right score centering (blue) reaches about 30% and truncated importance sampling (orange) about 13%. The chart is from the score centering paper itself. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_12.pdf)*

A KL penalty that keeps the learner near the sampler can be added to any of these, at the cost of slower learning (≈56:31).

## Related pages

[Lecture 12](18-reinforcement-learning-deep-policy-gradients.md) · [The policy gradient and variance reduction](policy-gradient.md) · [Exploration in RL](exploration-in-rl.md) · [Reward hacking](reward-hacking.md) · [Information theory and compression](information-theory-and-compression.md)
