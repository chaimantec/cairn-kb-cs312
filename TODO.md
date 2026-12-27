# KB build — CS312 (Deep Learning Alchemy)

Open work only. Every run reads this file in full before doing anything and does
only unchecked work. Tick a box the moment its artifact is written, and commit
this file with it. When a run is committed and pushed, move its section verbatim
to [`BUILD_LOG.md`](BUILD_LOG.md): nothing ticked stays here.

## Run 8 — Quiz 3 (Optimization 2) review (catalog position 9, started 2026-12-27)

Same settings as runs 1-7 (public repo, `chaimantec <nantapon@chaimantec.com>`, PDFs linked, figure slides rendered). Files are
`09-optimization-loss-landscapes-quiz`, plus `raw/quizzes/09-optimization2-quiz.md`.

**Safeguard flag (2026-12-27).** Partway through this run the session's model changed from Claude Opus 5.6 to Claude Opus 5.5; the
user confirmed that Opus 5.6's safeguards had flagged it with the category `[frontier_llm]`, as in runs 4 and 5, and asked for it to be
marked. Opus 5.6 checked the repo and the catalog, downloaded the answer slides, quiz paper and solutions, fetched the captions,
rendered all 39 answer-slide pages at 1400px and viewed every one, viewed four embedded charts at full resolution (slides 3, 15, 26,
38), extracted the paper's and the solutions' text layers and read the topic pages. Opus 5.5 writes everything from here on.

- [x] raw/slides/09 — answer slides transcribed from page images, headings verified
- [x] raw/quizzes/09 — quiz paper and the official solutions, from their text layers
- [x] raw/transcripts/09 — edited, checked against `original/`
- [x] raw/images/09 — rendered, embedded
- [x] wiki/09 page
- [x] Topic pages updated
- [x] sources.md, INDEX.md, AGENTS.md, LICENSE.md, kb.json
- [x] verify_kb.py clean, review section read
- [x] Commit and push

### Record

- **Naming.** The slides say "Quiz 3 solutions", the paper's code comments "Quiz 3", the site "Quiz: Optimization 2"; the video's title says
  "Quiz 2 Review". Files and pages call it Quiz 3 and say so.
- **Deck.** `optimization2_answer_slides.pdf`, 39 pages, 16:9; no `.pptx` on the site (404). No printed slide numbers, so slide N = PDF page N;
  `slide_number_map.py --verify` passes. No licence notice. Third-party pages: 5, 11, 17, 22, 27, 31 (LICENSE.md). Slide 6 pastes an earlier
  wording of Q1(b) than the final paper.
- **Quiz paper and solutions.** `optimization2_prediction_quiz.pdf` (16 pages) and `optimization2_solutions.pdf` (24 pages, the same
  questions with a typeset solution after each and a marked answer sheet), both with clean text layers. Transcribed together into
  `raw/quizzes/09-optimization2-quiz.md`; the appendix diffs are reduced to the runs they launch.
- **Transcription.** Written by Claude Opus 5.5 from the 1400px renders and the four full-resolution charts Claude Opus 5.6 viewed; exact
  values are taken from the solutions where they print them. No separate audit. The rendered JPEGs are those same renders, so they were
  not reopened.
- **Transcript.** Captions arrived punctuated and clean, 30 paragraphs. Edited by a script of 21 anchored replacements: 30 of 30 timestamps
  match; no number lost, 7 gained, all inside `[Ed: …]` notes; three paragraphs above the band, 4:49 (1.12), 5:34 (1.11) and 17:15 (1.14),
  all from notes and a speaker label. Speaker: Tatsunori Hashimoto (video title, slide 1); a student question at 17:15 whose answer the
  captions do not attribute, and a student's intuition at 22:43.
- **Printed slips.** Slide 11 credits "Konsson et al" (kept as printed); slides 19 and 21 say "A2" for results of Assignment 3; slide 21
  "the area way key"; slide 34 "trival".
- **Talk and paper disagree.** 0:06 "0.01 instead of 0.03" (paper: .003); 7:10 "0.015 and 0.006" (paper: .0015). `[Ed: …]` notes.
- **Observed, not stated.** Slide 34's grey bars are the paired default runs (about 6.2 at seed 42), not the solutions table's 5.97. On
  slide 38 the top-only SGDM run at the base rate gets about 0.1 worse rather than staying level. Recorded as observations.
- **Images.** 27 rendered (2.8 MB): 3, 4, 6-10, 12, 13, 15-24, 26-28, 30, 34 (PNG), 36, 38, 39. Not rendered: 1 (title); 2, 14, 25, 29,
  32, 35, 37 (pasted question text, transcribed); 5 (abstract and table), 11 (table and equation), 33 (table), all transcribed; 31 (a
  paragraph of a paper, quoted). All 27 are on the wiki page with hand-written captions; `embed_slide_images.py` confirms nothing missing.
- **Quotes.** 69 quotations and 33 citations on the wiki page match (`check_quotes.py`).
- **Topic pages updated:** weight averaging and basins, river valley, warmup and schedules, edge of stability, weight decay and the
  effective learning rate, flat minima and SAM, adaptive step sizes, Hessian and curvature, course logistics. No new topic page.

## Not started

Lectures 7-12 and the three remaining quiz reviews (catalog positions 10-18) are not built. Start a new
section here when a run begins; `sources.md` has each session's materials.
