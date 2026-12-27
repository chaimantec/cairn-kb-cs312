# KB build — CS312 (Deep Learning Alchemy)

Open work only. Every run reads this file in full before doing anything and does
only unchecked work. Tick a box the moment its artifact is written, and commit
this file with it. When a run is committed and pushed, move its section verbatim
to [`BUILD_LOG.md`](BUILD_LOG.md): nothing ticked stays here.

## Run 14 — lecture 10 (catalog position 15, started 2026-12-28)

Same settings as runs 1-13 (public repo, `chaimantec <nantapon@chaimantec.com>`, PDFs linked, figure slides rendered). Files are
`15-regularization-fine-tuning-limited-data`.

- [x] raw/slides/15 — transcribed from page images, headings verified
- [x] Figure audit, all chart and table pages
- [x] raw/transcripts/15 — edited, checked against `original/`
- [x] raw/images/15 — rendered, embedded
- [x] wiki/15 lecture page
- [x] Topic pages: new ones, and existing ones updated
- [x] sources.md, INDEX.md, AGENTS.md, LICENSE.md, kb.json
- [x] verify_kb.py clean, review section read
- [ ] Commit and push

**Handoff (2026-12-28).** The session's model changed from Claude Opus 5.6 to Claude Opus 5.5 partway through this run. No
notice text was shown in the session; the change appears only in the model identity the session reports. Before it, Opus 5.6
checked the catalog, downloaded `lecture_10.pdf` (116 pages, printed numbers 1:1 with pages; no `.pptx`, 404), rendered every
page at 1400px, viewed contact sheets of 60 chart and diagram pages, saved the verbatim captions, wrote the transcript edit (99
anchored replacements and the header) and its checks, rendered 41 slide images, and started two Claude Sonnet 5.6 agents on
slides 1-60 and 61-116. Opus 5.5 checks their output and writes the slide file, the wiki page, the topic pages and the records.

### Record

- **Deck.** `lecture_10.pdf`, 116 pages, 16:9; no `.pptx` on the site (404). Every page prints its number, in the bottom right, and it
  equals the PDF page (`slide_number_map.py`: 1:1), so slide N = PDF page N; `--verify` passes. No licence notice. The deck is titled
  "Generalization Lecture 1 — Regularization and fine-tuning"; the catalog calls the video "Regularization & Fine-Tuning with Limited
  Data … Lecture 10 with Suhas Kotha". Builds: white boxes cover parts of the embedded figures on slides 31, 37-38, 63-66 and 79-80, and
  slide 60 hides the "Data efficiency" axis of slide 27's chart; each is described from the embedded image and shown whole on a later slide.
- **Transcription.** Claude Sonnet 5.6, two agents (slides 1-60 and 61-116), from 1400px renders and native-resolution crops. Checks:
  Claude Opus 5.6 viewed contact sheets of 60 chart and diagram pages before the agents finished; Claude Opus 5.5 read both agents' output
  against those contact sheets, checked the eye-read endpoints of slide 72 against its three printed
  fits (all within 0.01), slide 85's against its five fits, slide 51's curves against its heatmaps (3.587, 3.271) and slide 57's against
  its fits; the "~5 times" of slide 74 follows from the fits (the standard recipe reaches 3.17 at about 1.07B tokens, 5.1 times 209M).
  A Claude Sonnet 5.6 audit compared slides 3, 8, 9, 30, 44, 45, 89, 99, 100, 101, 106, 107, 109, 110 and 114 with 600 dpi crops: clean on
  ten; every cell of slide 101 exact; five descriptions corrected (45: the x axis has only two ticks, so its scale is inferred, and no
  contour is closed; 100: several side branches rise gradually; 106: one triangle at 2.81 is the panel's highest point; 110: end points at
  Spanish loss 3.2 to 3.75, and a row of grey frontier dots; 114: two YFCC SimCLR points lie above both fits).
- **Transcript.** Captions arrived punctuated, 100 paragraphs, with `[INAUDIBLE]`, `[AUDIO OUT]`, `[LAUGHTER]` and one `[? is run ?]`.
  Edited by a script of 99 anchored replacements: 100 of 100 timestamps match. Numbers: the two "1"s lost are "the minimum norm 1",
  restored as "one"; of the 18 gained, "5" is "find x larger" restored as "5x larger" (as said at 30:55), the two "8"s are "DA" restored
  as "d8", and the other 15 are inside `[Ed: …]` notes. Three paragraphs are outside the ratio band, 31:40 (1.14), 55:00 (1.13) and
  1:06:30 (1.14), each only from inserted speaker and `[Ed: …]` marks; overall 1.013. Restorations are listed in the file's header.
- **Speakers.** Suhas Kotha throughout (video title). He says of *Pre-training under infinite compute* "I wrote this paper" (28:37);
  the wiki calls him "an author". Student questions marked at 7:04, 7:51, 30:55, 31:40, 45:47, 47:18, 48:51, 49:38 (three), 50:24,
  54:13, 55:00, 1:08:02, 1:08:50 and 1:14:59.
- **Not presented in the recording:** slide 44 (sensitivity analysis), and slides 63-71 are skipped over at 39:35.
- **Printed slips** (listed in the slide file): 7, 13, 17, 24, 28, 58-59, 64-71, 95, 99, 101 (17.5x where 73/4 = 18.25, and four printed
  averages that are not the row means: 24.25 against 23.40, 35.82 against 35.46, 38.79 against 38.75, 40.35 against 40.30), 110.
- **Citations.** Slide 99's "Kaplan et al, 2021" links to arXiv 2102.01293, the schedule's "Scaling laws for transfer"; slide 101's
  "Kim et al, 2025" links to the same paper as slide 27. The slide file has a table of every link printed in the deck.
- **Talk and slide disagree.** 30:09 "average their weights" (slide 47: logits); 1:13:24 forgetting "doesn't happen for capacity
  reasons as much as … optimization reasons" (slide 110: "mostly induced by capacity"); 28:37 "3.76" (charts ≈3.75); 1:06:30 "70
  billion tokens" (slide 101: 73B). Each has an `[Ed: …]` note; the wiki follows the slides.
- **Our additions, marked as ours:** none beyond arithmetic on printed numbers (the 5.1-times check, the row means of slide 101).
- **Images.** 39 rendered (4.3 MB): 3, 4, 9, 11, 20, 22, 24, 27, 30, 32, 39, 42, 44, 45, 48, 50-53, 58, 67, 72, 83, 85, 89, 93, 94, 99,
  100, 103-110, 113, 114. Opus 5.6 rendered 41; 71 and 75 were dropped as build steps of 72, and 60 and 88 as repeats of 27 and 113. The
  slide file's `images:` header says why each other slide is not rendered. All 39 are on the wiki page with hand-written captions; slides
  20, 22, 24, 27, 39, 72, 99, 105 and 109 also on the new topic pages.
- **Quotes and links.** `check_quotes.py`: 116 citations and 34 quotations on the lecture page match after three fixes (two quotations
  reworded to the slide's or transcript's exact words, one turned into a paraphrase); the new topic pages' quotations match. `check_links.py`:
  2,415 relative links, none broken. `verify_kb.py` exit 0. `check_math.mjs --github` on the 23 changed files, four shards: 0 errors, after
  fixing 28 formulas after "≈" and 8 after a straight double quote in the slide file.
- **New topic pages:** pre-training with limited data, bias, variance and double descent, fine-tuning. Passages added to scaling laws,
  weight decay, training stochasticity, warmup and schedules, flat minima and SAM, Muon, pre-training, weight averaging, course logistics,
  the d8 model organism and hyperparameter tuning; the Quiz 5 review links the lecture.
- **Lesson.** None new in general form. The two-agent split of a 116-page deck worked without a numbering problem because the deck prints
  its numbers on every page.

## Not started

Lectures 11 and 12 and the last quiz review (catalog positions 16-18) are not built. Start a new
section here when a run begins; `sources.md` has each session's materials.

- [ ] Quiz files 03, 06 and 09: add the answer key and explanations from the site's interactive quiz pages (`quiz-basics.js`,
  `quiz-hyperparameter-scaling.js`, `quiz-optimization-2.js`), found in run 11. Those runs read only the PDFs.
