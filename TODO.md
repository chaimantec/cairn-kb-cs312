# KB build — CS312 (Deep Learning Alchemy)

Open work only. Every run reads this file in full before doing anything and does
only unchecked work. Tick a box the moment its artifact is written, and commit
this file with it. When a run is committed and pushed, move its section verbatim
to [`BUILD_LOG.md`](BUILD_LOG.md): nothing ticked stays here.

## Run 5 — Quiz 2 (Optimization 1) review (catalog position 6, started 2026-12-27)

Same settings as runs 1-4 (public repo, `chaimantec <nantapon@chaimantec.com>`, PDFs linked, figure slides rendered). Files are
`06-optimization-hyperparameter-invariants-quiz`, plus `raw/quizzes/06-hyperparameter-scaling-quiz.md`.

- [x] raw/slides/06 — answer slides transcribed from page images, headings verified
- [x] raw/quizzes/06 — quiz paper from its text layer
- [x] raw/transcripts/06 — edited, checked against `original/`
- [x] raw/images/06 — rendered, embedded
- [x] wiki/06 page
- [x] Topic pages: mup-and-width-scaling, hyperball, weight-decay, momentum-and-preconditioning, hyperparameter-tuning, course-logistics updated
- [x] sources.md, INDEX.md, AGENTS.md, LICENSE.md, kb.json, BUILD_LOG.md
- [x] verify_kb.py clean, review section read
- [x] Commit and push

### Record

- **Safeguard flag.** On 2026-12-27, partway through this run, the session's model changed from Claude Opus 5.6 to Claude Opus 5.5;
  the user confirmed that Opus 5.6's safeguards had flagged it with the category `[frontier_llm]`, as in run 4, and asked for it to be
  marked. Division of work: **Claude Opus 5.6** checked the catalog entry (creator confirmed, kbUrl already set), downloaded the quiz paper
  and answer slides, fetched the captions, rendered all 36 answer-slide pages at 1400px, extracted the embedded images and viewed every
  page and most charts at full resolution. **Claude Opus 5.5** viewed the remaining three charts (slides 12, 26, 27) and wrote everything
  else: the slide file, the quiz file, the transcript edit script, the wiki page, the six topic-page edits and the records. Recorded in the
  wiki page's provenance flag, the slide, quiz and transcript headers, `kb.json` (`builtBy`, a caveat) and here.
- **Deck.** `hyperparameter_scaling_answer_slides.pdf`, 36 pages, 16:9; no `.pptx` on the site (404). No printed slide numbers, so slide N
  = PDF page N; `slide_number_map.py --verify` passes. No licence notice. Slide 3 is blank. Shared images: slide 12 shows only the heatmap
  panel of the image slide 13 shows whole; slide 15 shows only the left panel of image 280, slide 16 only the right panel of image 294 (a
  copy of the same figure); slide 24's left chart is the top of slide 21's image 365, whose caption and table fall below the page. Slide 10
  uses different colours for the prescriptions (B orange, C green) from slides 5 and 9 (CompleteP orange).
- **Transcription.** Read from the page renders and full-resolution embedded images. No separate audit. Tables of slides 7, 21, 28, 30 and
  34 transcribed exactly; chart values read by eye.
- **Quiz paper.** `hyperparameter_scaling_prediction_quiz.pdf`, 14 pages (8 question pages, appendix 9-12, answer sheet S1-S2), clean text
  layer with a "DO NOT ANSWER HERE" watermark; the Q3 chart described, the appendix code reduced to its runs.
- **Transcript.** Captions arrived punctuated and clean, 27 paragraphs. Edited by a script of 23 anchored replacements: 27 of 27 timestamps
  match; no number lost, 18 gained, all inside `[Ed: …]` notes; two paragraphs outside the band, 4:44 (1.24, speaker marks and a note) and
  15:39 (1.11, a note). Speaker: Tatsunori Hashimoto (video title, slide 1); one student exchange at 4:44, partly unclear.
- **Printed slips.** Slide 6 "dept muP"; slide 12 "keep the WD*LR sum" for the product; slide 16 "option 4 (>=0.25)" for .025, with a
  placeholder glyph on the page; slide 36 `log_2(8)^2 * 0.01 \approx. 0.082` (raw LaTeX; 9 × 0.01 is 0.09).
- **Talk and slide disagree.** 15:39 "0.38 to 0.55" against slide 31's −0.374 to −0.561; 16:26 "0.12" against slide 32's 0.127. `[Ed: …]` notes.
- **Observed, not stated.** Slide 16's top dashed line is at 0.030, not the option edge .025. Q4's batch-256 weight decay, 1.944, is slide
  34's predicted value, and slide 21's batch-256 loss at 0.9 equals slide 34's measured loss there. Slide 26's blue star (about .0026) is not
  slide 28's µP grid best (.003). Recorded on the slide file and wiki page as observations.
- **Images.** 23 rendered (2.2 MB): 5, 6, 9, 10, 12, 13, 15-19, 21, 22, 24, 26-28, 30-32, 34-36. Not rendered: 1-3 (title, instructions,
  blank), 4, 8, 11, 14, 20, 23, 25, 29, 33 (pasted question text, transcribed), 7 (table). All 23 placed in the wiki page by
  `embed_slide_images.py`; slide 34's image moved by hand from Q4 to Q7, where its argument is; captions hand-written.
- **Quotes.** 46 quotations and 37 citations on the wiki page match (`check_quotes.py`).

## Not started

Lectures 5-12 and the four remaining quiz reviews (catalog positions 7-18) are not built. Start a new
section here when a run begins; `sources.md` has each session's materials.
