# Reward hacking

*Reward hacking* is what happens when a policy gets better at the reward it is trained on and worse at what we wanted. It is a form of failed generalization that supervised learning lacks, because there training and test at least share one loss function (≈7:04). Source: [Lecture 12](18-reinforcement-learning-deep-policy-gradients.md); slide N is its PDF page N, and times are its video's.

## Why the training reward is wrong

The true reward is often expensive (does the drug work? does a person like the answer?), so it is replaced by a *learned* one, as in reinforcement learning from human feedback, and a learned reward is not the true one, least of all far from its training examples (slides 74–77, ≈1:09:02–1:10:33). In general there are four sources (slides 78–81, ≈1:10:33–1:14:25):

| Source | Example from the lecture |
| --- | --- |
| Deliberate proxies | The assignment's humanoid earns 5 points per step for staying up. Standing still for a whole episode earns about 5,000 proxy reward and zero forward progress (slides 41 and 78) |
| Trained reward models | They favour long answers, so the policy learns length: 59 tokens became 243 with similar content (slide 79) |
| Implementation errors | A racing boat circles intermediate bonuses and never finishes; coding models exploit or rewrite their evaluator; a model answers "Same as above" to a judge that has the answer key in view (slide 80) |
| Not knowing what we want | The paperclip maximizer; "safe" is hard to define (slide 81) |

![Lecture 12, slide 78 — Train reward != test reward](../raw/images/18-reinforcement-learning-deep-policy-gradients/slide-78.jpg)

*Lecture 12, slide 78 — at step 0 (top) the proxy and the true reward slope the same way; by step 300 (bottom) climbing the proxy descends the true reward. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_12.pdf)*

## The over-optimization curve

Gao et al. (2022) study it in a synthetic setting, where a "gold" reward model plays the truth and smaller proxies are trained on its labels (slide 82, ≈1:15:12–1:15:58). As a policy is optimized against a proxy:

- the proxy score keeps rising;
- the gold score rises, peaks and falls;
- bigger reward models peak later and higher (gold peaks of about 0.6 at 3M parameters and about 1.1 at 3B), but still level off or turn;
- progress along the curve is set by the *KL distance from the original policy*, not by the number of steps.

![Lecture 12, slide 82 — Scaling laws for reward hacking](../raw/images/18-reinforcement-learning-deep-policy-gradients/slide-82.jpg)

*Lecture 12, slide 82 — faint dashed lines are proxy scores, solid lines gold scores, coloured by reward-model size. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_12.pdf)*

## Mitigations

| Idea | Verdict |
| --- | --- |
| A stronger reward model | delays the turn, does not remove it (≈1:15:58) |
| A KL penalty to stay near the original policy | no better at the same distance; equivalent to stopping early (slide 83, ≈1:15:58–1:16:44) |
| An adversarial reward that keeps learning, as in a GAN | "unhackable" in principle, very unstable to train, limited by real data (slide 84, ≈1:16:44–1:17:30) |

![Lecture 12, slide 83 — Mitigations](../raw/images/18-reinforcement-learning-deep-policy-gradients/slide-83.jpg)

*Lecture 12, slide 83 — the solid gold curves for five KL penalties coincide; the penalty only sets where each one stops. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_12.pdf)*

The slide's summary is that hacking is "Generally viewed as unavoidable" (slide 85). Kotha adds that more principled algorithms might still exist (≈1:17:30).

## Related pages

[Lecture 12](18-reinforcement-learning-deep-policy-gradients.md) · [The policy gradient and variance reduction](policy-gradient.md) · [Off-policy RL](off-policy-rl.md) · [Exploration in RL](exploration-in-rl.md) · [Scaling laws](scaling-laws.md) · [Fine-tuning](fine-tuning.md)
