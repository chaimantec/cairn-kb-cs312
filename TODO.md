# KB build — CS312 (Deep Learning Alchemy)

Open work only. Every run reads this file in full before doing anything and does
only unchecked work. Tick a box the moment its artifact is written, and commit
this file with it. When a run is committed and pushed, move its section verbatim
to [`BUILD_LOG.md`](BUILD_LOG.md): nothing ticked stays here.

## Not started

Lectures 10-12 and the last quiz review (catalog positions 15-18) are not built. Start a new
section here when a run begins; `sources.md` has each session's materials.

- [ ] Quiz files 03, 06 and 09: add the answer key and explanations from the site's interactive quiz pages (`quiz-basics.js`,
  `quiz-hyperparameter-scaling.js`, `quiz-optimization-2.js`), found in run 11. Those runs read only the PDFs.

## Run 13 — Quiz 5 (Architecture 2) review (catalog position 14, started 2026-12-28)

Same settings as runs 1-12 (public repo, `chaimantec <nantapon@chaimantec.com>`, PDFs linked, figure slides rendered). Files are
`14-depth-width-looped-transformers-moe-quiz`, plus `raw/quizzes/14-capacity-quiz.md`.

- [x] raw/slides/14 — answer slides transcribed from page images, headings verified
- [x] raw/quizzes/14 — quiz paper from its text layer, and the answer key from the site's interactive quiz page
- [x] raw/transcripts/14 — edited, checked against `original/`
- [x] raw/images/14 — rendered, embedded
- [x] wiki/14 page
- [x] Topic pages updated
- [x] sources.md, INDEX.md, AGENTS.md, LICENSE.md, kb.json
- [x] verify_kb.py clean, review section read
- [ ] Commit and push

**Handoff (2026-12-28).** A safety classifier stopped Claude Opus 5.6 before it wrote any page of this run; the notice gave no category.
Before the stop, Opus 5.6 had checked the catalog, downloaded the answer slides (43 pages, no printed slide numbers found) and quiz paper to
`raw/pdfs/capacity_*.pdf`, saved the verbatim captions to `raw/transcripts/original/`, and read the captions, the paper's text layer, its four
figures and the answer key in the site's `quiz-capacity.js`. No solutions PDF and no `.pptx` (404). Before the stop it had also started a
Claude Sonnet 5.6 agent on the answer slides, which writes `raw/slides/14-…` without front matter or contents; its output is unchecked.
Record the model that writes each file in its header, in `kb.json` and in this run's section.

**Resumed (2026-12-28) by Claude Opus 5.5**, after the user switched models with `/model` and asked for a retry. Opus 5.5 writes every
file of this run except the slide blocks, which Claude Sonnet 5.6 transcribed and Opus 5.5 checks against the renders.

### Record

- **Naming.** The site's schedule says "Quiz: Architecture 2", the paper and the quiz page "Outcome Prediction Quiz: Capacity", the slides
  "Quiz 5 - Capacity" and the video's title "Quiz 5 Review with Suhas Kotha"; all agree that it is the fifth quiz. Files and pages call it
  Quiz 5 and give the other names.
- **Handoff.** The text of the safety classifier's notice was not recorded beyond "stopped by a safety classifier"; it gave no category.
  Recorded in the slide, quiz and transcript headers, the wiki page's provenance flag, `kb.json` (a caveat) and here. `kb.json`'s
  `builtBy` already lists all three models.
- **Deck.** `capacity_answer_slides.pdf`, 43 pages, 16:9; no `.pptx` on the site (404). No printed slide numbers (`slide_number_map.py`
  finds none, and none is visible), so slide N = PDF page N; `--verify` passes. No licence notice. Third-party pages: 23 (a table of Fan
  et al. 2024, transcribed), 24 (Roller et al. 2021) and 41 (Tian et al. 2025), in LICENSE.md. Slides 9 and 10 show the two panels of one
  figure; the right panel of the assignment chart on slides 13-17 and 20 never appears on any page; the two-line footnote of slide 12's
  figure is cropped off the page and is quoted in the slide file from the embedded image.
- **Quiz paper and answer key.** `capacity_prediction_quiz.pdf`, 18 pages (14 and S1-S4), a clean text layer; no solutions PDF
  (`capacity_solutions.pdf` is 404). The site's `quiz-capacity.js` holds the answer key, the Q4(b) partial credits, an explanation per
  question and measured values for every question. All are in `raw/quizzes/14-capacity-quiz.md`; the appendix diffs are reduced to what
  they launch. The paper's four figures are described from the quiz page's full-size images.
- **Transcription.** Claude Sonnet 5.6 from 1400px page renders and the embedded rasters at native resolution. Claude Opus 5.5 checked:
  every printed value on slides 3, 5 (Option A), 9, 12, 18, 22, 26, 30, 34 and 38 against the answer key's measured values; the eye-read
  curves of slides 32 and 36 against the means and maxima in slide 31's table (all within 0.003); slide 39's parameter counts against the
  d8 block size; contact sheets at half width of slides 3, 9, 10, 12, 13, 19, 20, 23, 24, 27, 31, 32, 36, 38, 40 and 42, and slides 4, 39
  and 41 at full width; and the option panels of slides 5, 29 and 33 against the quiz page's full-size figures. Nothing needed correcting.
- **Transcript.** Captions arrived punctuated and clean, 29 paragraphs, with `[INAUDIBLE]`, `[INTERPOSING VOICES]` and one `[? DHA. ?]`.
  Edited by a script of 50 anchored replacements: 29 of 29 timestamps match; no number is lost, and the seven gained are all in `[Ed: …]`
  notes (slide 39's three bar values, two slide numbers, a year and the "8" of "d8"); three paragraphs are outside the ratio band, 3:10
  (1.28), 15:29 (1.19) and 21:37 (1.21), each only because of inserted speaker and `[Ed: …]` markers (overall 1.024). Restorations are
  listed in the file's header; "context length" is confirmed by slide 7, "each of the experts" by slide 23. The paper title spoken at
  19:21, *Towards Greater Leverage*, is not printed on slide 41, which cites "Tian et al, 2025"; only the spoken words are used.
- **Speakers.** Suhas Kotha presents throughout (video title). Student questions are marked at 2:22, 3:10 (two), 13:51, 14:42 and 21:37;
  the recording ends during the last.
- **Printed slips.** 17 "the algorithms is alleviating"; 23 "can not" and "et al" without a period; 28 "a the loss detriment"; 31 "quite
  worse"; 40 and 42 "MoE's" as a plural; 41 "et al" without a period. None found in the paper.
- **Talk and slide disagree.** At 17:48 the loop penalties are spoken as 0.04, 0.06 and 0.12, where slide 39's bars are about 0.040, 0.066
  and 0.130; at 10:47 "the correct router" means the correct expert; at 15:29 "I have an explanation for the last layer" is followed by
  words implying the opposite. Each has an `[Ed: …]` note, and the wiki follows the slides.
- **Our additions, marked as ours:** the "Against d8" column of the table on the depth-versus-width page, and the estimate for six experts
  in Q6 on the wiki page (from slide 40's rule of thumb).
- **Images.** 25 rendered (2.1 MB, all JPEG): 3-6, 9, 10, 12, 13, 19, 20, 22, 24, 26, 27, 29, 30, 32-34, 36, 38-42. Not rendered: 1
  (title); 2, 8, 11, 21, 25 and 37 (pasted question text or tables); 7, 28, 35 and 43 (text); 14-17 (repeat 13); 18 (19 without the
  answer's additions); 23 and 31 (tables, transcribed). All 25 are on the wiki page with hand-written captions; slides 4, 20 and 32 also
  on topic pages.
- **Quotes.** 79 quotations and 45 citations on the wiki page match (`check_quotes.py`), and every new quotation on the topic pages. One
  quotation in course-logistics ("2 drops out of 7 quizzes") was already unmatched before this run and is left alone.
- **Links and math.** `check_links.py`: 2,109 relative links, none broken. `verify_kb.py` ran clean with the live GitHub math pass.
- **Topic pages updated:** depth versus width (a section on the course's model, image of slide 4), mixture of experts (a section on the
  course's model, image of slide 32), rank bottlenecks (remedies measured, image of slide 20), learning-rate sweeps, course logistics; the
  Lecture 9 and Quiz 4 pages link the review. No new topic page; looped models are covered on the review page and the depth-versus-width
  page.
- **Lesson.** Before spending a render audit on eye-read chart values, look for printed numbers that constrain them: the answer key's
  measured values, and any table of the same runs' means or maxima. Added to `AGENTS.md`.

