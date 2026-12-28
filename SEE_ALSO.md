# See also — related knowledge bases

Other Cairn knowledge bases that bear on CS312. Each entry gives the repo URL to pass as `kb` to `kb_read` /
`kb_list`, and says what it is good for. This file is the only place the chat learns that they exist.

- **CS336 — Language Modeling from Scratch** (Stanford, Percy Liang and Tatsunori Hashimoto, Spring 2026).
  KB: `https://github.com/chaimantec/cairn-kb-cs336` — pass this as `kb` to `kb_read` / `kb_list`.
  Shares an instructor, and is the assignment-heavy course Hashimoto mentions in Lecture 1. It explains the
  parts CS312 takes as given: transformer architecture choices, pre-norm, RMS norm and RoPE, and scaling laws and
  learning-rate scaling. It also has its own derivation of µP, from a different paper, a page on Muon at scale, pages on GRPO, PPO, RLHF and reward hacking in language models, and pages on linear attention, state space models and attention variants, close to Lecture 8's subject. Hashimoto points there for a fuller treatment of mixture of experts than Lecture 9 gives (≈24:54). All 18 of its lectures are covered. Start at
  [INDEX](https://raw.githubusercontent.com/chaimantec/cairn-kb-cs336/main/INDEX.md).
- **MIT 6.7960 — Deep Learning** (Phillip Isola, Sara Beery and Jeremy Bernstein, Fall 2024).
  KB: `https://github.com/chaimantec/cairn-kb-mit-6-7960` — pass this as `kb` to `kb_read` / `kb_list`.
  A more theoretical treatment of the same questions, including a lecture on scaling rules for optimization, close to Lecture 4's subject, and
  a topic page on normalization layers, a subject of Lecture 7, and
  a fuller treatment of contrastive learning and of augmentation against invariant architectures, which Lecture 11 covers briefly. All 24 of its lectures are covered. Start at
  [INDEX](https://raw.githubusercontent.com/chaimantec/cairn-kb-mit-6-7960/main/INDEX.md).
- **CS224N — Natural Language Processing with Deep Learning** (Stanford, Christopher Manning, Spring 2024).
  KB: `https://github.com/chaimantec/cairn-kb-cs224n` — pass this as `kb` to `kb_read` / `kb_list`.
  The slower introduction to what Lecture 8 reviews quickly: recurrent networks, the LSTM and attention, each with its own page. All 23 of its lectures are covered. Start at
  [INDEX](https://raw.githubusercontent.com/chaimantec/cairn-kb-cs224n/main/INDEX.md).
- **CS224R — Deep Reinforcement Learning** (Stanford, Chelsea Finn, Spring 2025).
  KB: `https://github.com/chaimantec/cairn-kb-cs224r` — pass this as `kb` to `kb_read` / `kb_list`.
  A whole course on the subject of Lecture 12, and the place to go for what that lecture skips: actor-critic methods, Q-learning, offline and model-based RL, and slower treatments of policy gradients, PPO, importance sampling, exploration and
  RL for language models. All 19 of its recordings are covered. Start at
  [INDEX](https://raw.githubusercontent.com/chaimantec/cairn-kb-cs224r/main/INDEX.md).

Results in those courses come from other models and settings, so do not mix their numbers with CS312's.
