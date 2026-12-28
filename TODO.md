# KB build — CS312 (Deep Learning Alchemy)

Open work only. Every run reads this file in full before doing anything and does
only unchecked work. Tick a box the moment its artifact is written, and commit
this file with it. When a run is committed and pushed, move its section verbatim
to [`BUILD_LOG.md`](BUILD_LOG.md): nothing ticked stays here.

## Not started

Lecture 12 (catalog position 18) is not built. Start a new section here when a run begins; `sources.md` has each session's materials.

- [ ] Quiz files 03, 06 and 09: add the answer key and explanations from the site's interactive quiz pages (`quiz-basics.js`,
  `quiz-hyperparameter-scaling.js`, `quiz-optimization-2.js`), found in run 11. Those runs read only the PDFs.

## Run 16 — Quiz 6 (Generalization) review (catalog position 17, started 2026-12-28)

Same settings as runs 1-15 (public repo, `chaimantec <nantapon@chaimantec.com>`, PDFs linked, figure slides rendered). Files are
`17-dropout-learning-rate-schedules-ema-quiz`, plus `raw/quizzes/17-generalization-quiz.md`.

- [x] raw/slides/17 — answer slides transcribed from page images, headings verified
- [x] raw/quizzes/17 — quiz paper from its text layer, and the answer key from the site's interactive quiz page
- [x] raw/transcripts/17 — edited, checked against `original/`
- [x] raw/images/17 — rendered, embedded
- [x] wiki/17 page
- [x] Topic pages updated
- [x] sources.md, INDEX.md, AGENTS.md, LICENSE.md, kb.json
- [x] verify_kb.py clean, review section read
- [ ] Commit and push

### Record

- **Model.** Claude Opus 5.6 for the whole run, without subagents. No safeguard flag or model change.
- **Naming.** The schedule says "Quiz: Generalization", the paper and the quiz page "Outcome Prediction Quiz: Generalization", the slides "Quiz 6 - Generalization" and the video's title "Quiz 6 Review with
  Suhas Kotha"; all agree that it is the sixth quiz.
- **Deck.** `generalization_answer_slides.pdf`, 56 pages, 16:9; no `.pptx` and no solutions PDF on the site (404). No printed slide numbers, so slide N = PDF page N; `--verify` passes. No licence notice.
  Third-party figures on slides 5, 11, 14, 33 and 45, in LICENSE.md. Slides 36, 37 and 55 crop off the heading and footnote of the embedded figure; both are quoted in the slide file from the embedded image.
- **Transcription.** By Opus 5.6 from the 40 distinct embedded figures at native resolution and contact sheets of all pages. Unprinted values were measured by a script from marker positions; where markers overlap they were read by eye.
  Checks: seven points of slide 28 against the answer key and slide 43 (1.261187, 1.261247, 1.263203, 1.262741, 1.260802, 1.256530, and 1.379972 on slide 25), all within 0.0001; slides 10 and 17 against their printed fits and gains; slide 36's
  97.4% against its three printed bars. No separate audit pass.
- **Quiz paper and answer key.** `generalization_prediction_quiz.pdf`, 14 pages (10 and S1-S4), clean text layer. The key, half-credit options and explanations are from `quiz-generalization.js`; the appendix diffs are reduced to what they do.
- **Transcript.** Captions arrived punctuated, 32 paragraphs. Edited by a script of 40 anchored replacements: 32 of 32 timestamps match; no number is lost, and the 12 gained are all in `[Ed: …]` notes; three paragraphs are outside the ratio band, 3:56 (1.12), 17:54
  (1.23) and 23:18 (1.24), each only from inserted marks; overall 1.023. Restorations are listed in the file's header.
- **Speakers.** Suhas Kotha throughout (video title). Student questions marked at 2:24, 3:11, 10:09, 15:36 and 17:54.
- **Printed slips.** 5 "MoE’s" as a plural; 12 "1aiii" for 2(a)(iii); 37's embedded text "in3/3".
- **Talk and slide disagree.** 23:18 calls a constant rate at 256 epochs "pretty close" to 5% WSD at 128, where slide 28 has 1.2627 against 1.2565; 17:54 names the EMA recipe twice; 3:56 places dropout and ensembling in "lecture 2", where this KB has them in Lecture 10.
  Each has an `[Ed: …]` note. At 6:19 the two ensemble curves "converge to the same value"; slide 17's fitted limits differ by 0.0005, within the tie rule.
- **Our additions, marked as ours:** the gain column of the Q7 table, the comparison of the single EMA run with ten-model ensembles, and the contrast with Quiz 3's result that decay beats an EMA.
- **Images.** 24 rendered (2.1 MB, all JPEG), all on the wiki page with hand-written captions; slides 10, 19, 28, 40, 46 and 55 also on topic pages. The slide file's `images:` header says why each other slide is not rendered.
- **Topic pages updated:** warmup and schedules, pre-training with limited data and fine-tuning (a section each on the course's model), weight averaging, flat minima and SAM, the river valley, edge of stability, mixture of experts, attention residuals, Hyperball, Muon,
  training stochasticity, learning-rate sweeps, the d8 model, course logistics. No new topic page.
- **Corrected in passing:** `kb.json` counted 12 audited decks where its own note describes 13 (Lectures 1-11 and Quizzes 4 and 5).
- **Quotes and links.** `check_quotes.py`: every quotation and citation on the new page matches; on eleven updated topic pages two old quotations do not, "Quiz 1 review, slide N" (a naming convention) and the "2 drops out of 7 quizzes" noted in run 13. `check_links.py`: 2,787 relative links,
  none broken. The live GitHub math check covers every file, in four parallel shards.
- **Lesson.** Measuring marker positions by script was quicker and closer than reading charts by eye. Added to `AGENTS.md`.
