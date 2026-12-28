# Exploration in RL

A policy learns only from what it tries. If it settles early on one strategy, its samples stop carrying information about any other, and it is stuck in a local optimum of its own making (≈58:09–58:55). This page collects the course's account of why that happens and what has been tried. Source: [Lecture 12](18-reinforcement-learning-deep-policy-gradients.md); slide N is its PDF page N, and times are its video's.

## Why policies collapse

The intuition is about which KL divergence is minimized. Fit one bump to a target with two (slides 8 and 59, ≈57:24–58:09):

- **Forward KL**, $KL(p \thinspace \Vert \thinspace q)$, with target $p$ and model $q$, is what [cross-entropy training](information-theory-and-compression.md) minimizes. It punishes missing any part of the target, so the bump spreads over both.
- **Reverse KL**, $KL(q \thinspace \Vert \thinspace p)$, is roughly what RL minimizes. It punishes putting mass where the target has little, so the bump sits on one mode and ignores the other.

![Lecture 12, slide 8 — Reinforcement learning differences](../raw/images/18-reinforcement-learning-deep-policy-gradients/slide-8.jpg)

*Lecture 12, slide 8 — right, the two fits; left, a real run in which entropy (purple) is nearly used up by the time accuracy (teal) stops rising. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_12.pdf)*

Kotha stresses that this is a picture rather than a precise statement about RL (≈57:24, ≈58:09).

## Paying for exploration

| Approach | Bonus for | Weakness |
| --- | --- | --- |
| Count-based (slide 60, ≈58:55–59:42) | rarely taken actions in a state: $\beta / \sqrt{N_t(s_t, a_t)}$ | the noisy TV; needs a belief about uncertainty for continuous states (≈1:00:29) |
| Entropy bonus (slide 65, ≈1:03:36) | a spread-out policy: $\alpha H(\pi)$ | naive, like raising the temperature; many actions are useless |
| Intrinsic motivation (slides 63–64, ≈1:02:03–1:02:49) | actions whose outcome a learned model predicts badly | measures prediction error, not whether the outcome can be learned (slide 62) |
| Diversity is all you need (slides 66–69, ≈1:03:36–1:05:09) | skills that a discriminator can tell apart from the states they visit | one of endlessly many possible principles (≈1:05:56) |

**The noisy TV.** An agent paid for novelty will sit in front of a television showing static, since every frame is new. Two published curiosity methods learn a maze with the TV off and learn nothing with it on (slide 61, ≈1:00:29–1:01:16). The lesson is to seek what is hard to predict *but learnable*. Nobody has a clean way to measure learnability
(slide 62, ≈1:02:03).

![Lecture 12, slide 61 — Noisy TV problem](../raw/images/18-reinforcement-learning-deep-policy-gradients/slide-61.jpg)

*Lecture 12, slide 61 — the maze, and the reward earned with the TV off (green, orange) and on (blue, red). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_12.pdf)*

**When rewards are sparse, curiosity can decide everything.** In the "very sparse" maze the plain agent never scores, and the curious one still reaches about 0.67 (slide 64, ≈1:02:49).

![Lecture 12, slide 64 — Intrinsic Motivation](../raw/images/18-reinforcement-learning-deep-policy-gradients/slide-64.jpg)

*Lecture 12, slide 64 — dense to very sparse rewards, left to right: only curiosity about learned features (orange) works in all three. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_12.pdf)*

## Pre-training as exploration

The most effective method in practice is not an RL method. Pre-training minimizes the forward KL on a broad data distribution, so the model covers many of the actions and states that RL might need (slide 70, ≈1:05:56–1:06:42). This is offered as a likely reason why better [pre-trained](pretraining.md) models also learn faster from RL,
as in the chess result of [Lecture 10](15-regularization-fine-tuning-limited-data.md) (Lecture 10, slide 100).

## Related pages

[Lecture 12](18-reinforcement-learning-deep-policy-gradients.md) · [The policy gradient and variance reduction](policy-gradient.md) · [Off-policy RL](off-policy-rl.md) · [Reward hacking](reward-hacking.md) · [Pre-training](pretraining.md) · [Fine-tuning](fine-tuning.md)
