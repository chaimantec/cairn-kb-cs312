# KB build — CS312 (Deep Learning Alchemy)

Open work only. Every run reads this file in full before doing anything and does
only unchecked work. Tick a box the moment its artifact is written, and commit
this file with it. When a run is committed and pushed, move its section verbatim
to [`BUILD_LOG.md`](BUILD_LOG.md): nothing ticked stays here.

## Not started

Lectures 9-12 and the last two quiz reviews (catalog positions 13-18) are not built. Start a new
section here when a run begins; `sources.md` has each session's materials.

- [ ] Quiz files 03, 06 and 09: add the answer key and explanations from the site's interactive quiz pages (`quiz-basics.js`,
  `quiz-hyperparameter-scaling.js`, `quiz-optimization-2.js`), found in run 11. Those runs read only the PDFs.

## Run 11 — Quiz 4 (Architecture 1) review (catalog position 12, started 2026-12-27)

Same settings as runs 1-10 (public repo, `chaimantec <nantapon@chaimantec.com>`, PDFs linked, figure slides rendered). Files are
`12-architecture-stability-depth-time-quiz`, plus `raw/quizzes/12-stability-quiz.md`.

- [x] raw/slides/12 — answer slides transcribed from page images, headings verified
- [x] raw/quizzes/12 — quiz paper from its text layer, and the answer key from the site's interactive quiz page
- [x] raw/transcripts/12 — edited, checked against `original/`
- [x] raw/images/12 — rendered, embedded
- [x] wiki/12 page
- [x] Topic pages updated
- [x] sources.md, INDEX.md, AGENTS.md, LICENSE.md, kb.json
- [x] verify_kb.py clean, review section read
- [x] Commit and push

**Handoff (2026-12-27).** A safety classifier stopped Claude Opus 5.6 as it began writing this run's pages; it gave no category. The user
asked for the run to be redone with Claude Opus 5.5. Before the stop, Opus 5.6 had checked the catalog, downloaded the answer slides
(41 pages) and quiz paper (12 pages) to `raw/pdfs/`, saved the verbatim captions to `raw/transcripts/original/`, viewed all 41 slides and
read the paper's text layer. The site has no solutions PDF under the names tried. No page of this run was written by Opus 5.6. Record the
model that writes each file in its header, in `kb.json` and in this run's section.

**Resumed (2026-12-27) by Claude Opus 5.5**, which writes every file of this run. Claude Sonnet 5.6 transcribed the answer slides and
described the paper's five figures; Claude Opus 5.5 checked them against contact sheets of the renders and summed every heatmap row.

### Record

- **Naming.** The site's schedule says "Quiz: Architecture 1", the paper and the quiz page "Outcome Prediction Quiz: Stability", the slides
  "Quiz 4 - Stability" and the video's title "Quiz 4 Review with Suhas Kotha"; all agree that it is the fourth quiz. Files and pages call it
  Quiz 4 and give the other names.
- **Handoff.** The text of the safety classifier's notice was not recorded; the handoff note above says it gave no category. Recorded in the
  slide, quiz and transcript headers, the wiki page's provenance flag, `kb.json` (`builtBy`, a caveat) and here.
- **Deck.** `stability_answer_slides.pdf`, 41 pages, 16:9; no `.pptx` on the site (404). No printed slide numbers (`slide_number_map.py`
  finds none, and none is visible), so slide N = PDF page N; `--verify` passes. No licence notice. Third-party pages: 4 and 14 (LICENSE.md).
  Many pages place a larger figure partly off the page: 3 and 5 show the halves of slide 2's figure with answer labels added; 8 and 11, 24
  and 25, 27 and 29, 32 and 38, and 39 and 40 show different parts of one figure; 33 to 36 show parts of one three-by-three figure. Never
  on any page: the second row of slide 12's figure ("RMS of a token's tanh vector"), the upper panel of slide 18's ("(a) Matched
  context-removal curves"), the bottom-right panel of the figure of slides 19 to 21, and the top-right panel and the middle row ("State
  gradient RMS") of the figure of slides 33 to 36.
- **Quiz paper and answer key.** `stability_prediction_quiz.pdf`, 12 pages, a clean text layer; no solutions PDF under four names tried
  (404). The site's interactive page `quiz-stability.html` holds in its script the answer key, the half-credit options and an explanation
  per question, with measured values for Q4 and Q6. Both are in `raw/quizzes/12-stability-quiz.md`; the appendix diffs are reduced to what
  they launch. The interactive pages of Quizzes 1 to 3 have keys too, which their runs did not read: an open line above.
- **Transcription.** Claude Sonnet 5.6 from 1400px page renders and the embedded rasters at native resolution; it also described the
  paper's five figures. Claude Opus 5.5 compared every chart, heatmap and diagram page with contact sheets of the renders at half width,
  and summed every row of the heatmaps of slides 28 to 30 (each 100% within rounding). Nothing needed correcting. No higher-zoom pass.
- **Transcript.** Captions arrived punctuated and clean, 39 paragraphs, with `[INAUDIBLE]` tags. Edited by a script of 61 anchored
  replacements: 39 of 39 timestamps match, the number inventory is identical, and every paragraph ratio is in the band (overall 1.010).
  Restorations are listed in the file's header.
- **Speakers.** Suhas Kotha presents throughout (video title). Student questions are marked at 8:37 (its start inaudible), 10:10, 14:00,
  16:20 (two), 21:49, 22:36 (two), 23:23 and 24:54 (inaudible). At 8:37 and 10:10 the question is inferred from the reply.
- **Printed slips.** 6 "its natural"; 8 "the phenomena"; 10 "Does the intervention helps"; 14 "These are for more important", and in the
  diagram "t-0" where t−1 is meant, with all three losses labelled `L_t-0`; 16 the last sentence breaks off at "GRU slightly"; 40 an
  unmatched closing parenthesis. The answer sheet (paper, page S1) names Q2(b)(ii) "No post-norm → post-norm", where the question has
  pre-norm → post-norm.
- **Talk and slide disagree.** At 11:42 the last-token loss is said to give the flat curve, where the full-sequence loss is meant (slide
  18, answer key); at 3:11 "the first layer's gradient" has no shrink factor, meaning the first reached by the backward pass. Both have
  `[Ed: …]` notes, and the wiki follows the slides.
- **Our additions, marked as ours:** the difference column of the Q2(b) table on the wiki page, computed from slide 11, and the note that
  Lecture 8 calls the quiz's write gate the update gate.
- **Images.** 26 rendered (2.7 MB, all JPEG): 3-5, 8, 9, 11, 12, 14, 15, 17, 18, 20, 21, 23-25, 27-30, 32, 33, 35, 38-40. Not rendered: 1
  (title); 2 (its figure is shown larger, labelled, on 3 and 5); 6 and 41 (text); 7, 10, 22, 26, 31 and 37 (pasted question text, a table
  or equations); 13, 16 and 36 (repeats); 19 (slide 20 without its ellipses); 34 (two of slide 35's three panels). All 26 are on the wiki
  page with hand-written captions; slides 30 and 32 also on topic pages.
- **Quotes.** 100 quotations and 54 citations on the wiki page match (`check_quotes.py`), and 15 quotations on the topic pages edited.
- **Math.** The changed files pass `check_math.mjs --github`, run in four shards; `verify_kb.py` ran without the live pass. The live check
  caught one inline formula in parentheses that GitHub would show as raw text, and "1.95×" written as plain text.
- **Topic pages updated:** residual connections, norm placement, signal propagation, recurrent networks, hyper-connections and attention
  residuals, attention and attention sinks, course logistics; the Lecture 7 and 8 pages link the review. No new topic page.
- **Lesson.** A quiz's interactive page on the site carries its answer key in its script. Added to `AGENTS.md`.
