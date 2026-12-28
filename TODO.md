# KB build — CS312 (Deep Learning Alchemy)

Open work only. Every run reads this file in full before doing anything and does
only unchecked work. Tick a box the moment its artifact is written, and commit
this file with it. When a run is committed and pushed, move its section verbatim
to [`BUILD_LOG.md`](BUILD_LOG.md): nothing ticked stays here.

## Not started

- [ ] Quiz files 03, 06 and 09: add the answer key and explanations from the site's interactive quiz pages (`quiz-basics.js`,
  `quiz-hyperparameter-scaling.js`, `quiz-optimization-2.js`), found in run 11. Those runs read only the PDFs.

## Run 17 — lecture 12 (catalog position 18, started 2026-12-28)

Same settings as runs 1-16 (public repo, `chaimantec <nantapon@chaimantec.com>`, PDFs linked, figure slides rendered). Files are
`18-reinforcement-learning-deep-policy-gradients`.

- [x] raw/slides/18 — transcribed from page images, headings verified
- [x] Figure audit, all chart and table pages
- [x] raw/transcripts/18 — edited, checked against `original/`
- [x] raw/images/18 — rendered, embedded
- [x] wiki/18 lecture page
- [x] Topic pages: new ones, and existing ones updated
- [x] sources.md, INDEX.md, AGENTS.md, LICENSE.md, kb.json
- [x] verify_kb.py clean, review section read
- [ ] Commit and push

### Record

- **Model.** Claude Opus 5.6 for the whole run, with Claude Sonnet 5.6 agents for the slides and the audit. No safeguard flag or model change.
- **Deck.** `lecture_12.pdf`, 86 pages, 16:9; no `.pptx` on the site (404). No page prints a number, so slide N = PDF page N; checked on contact sheets of every page. No licence notice. The schedule lists no readings for it.
  The last quiz (Exotic) has only answer slides on the site and no recording in the catalog.
- **Transcription.** Claude Sonnet 5.6, two agents (slides 1-43 and 44-86), from 1400px renders and zoomed crops. Claude Opus 5.6 viewed contact sheets of all 86 pages and read both files against them. It dropped one note, which called "equality" on slide 86
  a slip for "quality" (the word stands for sampler = learner, one of the lecture's three sampling topics), and added one on slide 49. A Claude Sonnet 5.6 audit compared slides 6, 7, 8, 9, 37, 44, 56, 61, 64, 69, 78, 82 and 83 with 600 dpi crops: ten clean; on slide 56 a grey curve had
  another's value at step 400 and a dip was counted as an extra curve; slides 6 and 7 got minor additions.
- **Transcript.** Captions arrived punctuated, 102 paragraphs. Edited by a script of 185 anchored replacements: timestamps identical; no number lost; the 2 gained are slide numbers inside `[Ed: …]` notes; one paragraph outside the ratio band (28:43, 1.14), because of such a note;
  overall 0.992. Restorations are listed in the file's header.
- **Speakers.** Suhas Kotha throughout (video title). Student questions marked at 12:30, 30:15, 31:00, 39:34, 41:05, 48:51, 56:31 and 59:42.
- **Printed slips** (listed in the slide file): 7, 22, 23-25, 28, 34, 40, 47, 49, 53, 66, 69. Kotha corrects 23 aloud (20:16). The wiki uses the corrected forms and says so for 22-25, 34, 49 and 53.
- **Our additions, marked or plain arithmetic:** that the smaller of two estimates is a lower bound (slide 49 and the talk say "upper"); which sign of the constant clones and which drifts, worked out from the corrected form of slide 53.
- **Images.** 29 rendered (2.7 MB). The slide file's `images:` header says why each other slide is not rendered. All 29 are on the lecture page, placed by hand.
- **Quotes and links.** `check_quotes.py`: 151 citations and 23 quotations on the five new pages match. `check_links.py`: 2,810 relative links, none broken. `check_math.mjs --github` on the changed files, four shards: no errors.
- **New topic pages:** the policy gradient and variance reduction; off-policy RL; exploration in RL; reward hacking. Passages added to pre-training, debugging training, fine-tuning, information theory, scaling laws, course logistics and the Quiz 6 page. `SEE_ALSO.md` gained CS224R.
- **Lesson.** None new in general form.
