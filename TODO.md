# KB build — CS312 (Deep Learning Alchemy)

Open work only. Every run reads this file in full before doing anything and does
only unchecked work. Tick a box the moment its artifact is written, and commit
this file with it. When a run is committed and pushed, move its section verbatim
to [`BUILD_LOG.md`](BUILD_LOG.md): nothing ticked stays here.

## Recheck of run 2 — lectures 2 and 3 (requested 2026-12-26, not started)

Why: the session that built run 2 was compacted once, partway through. The wiki pages were written afterwards from freshly
re-read sources. The figure audit of Lecture 2 was not fully direct: most of its slides were viewed before the compaction and
compared with the slide text afterwards from notes. No error is known. The aim is to compare text with **image**, slide by slide.

How: read each slide's section in `raw/slides/` beside its image in `raw/images/` (1400px). Slides 3, 13, 32, 36 and 42 of Lecture 2 have no
image, so render them from `raw/pdfs/lecture_02.pdf`. Check in this order: number of series, colour of each, legend order, axis labels and scale, printed
values, then values read by eye. Look for anything described that is not on the slide. (Slide 11 of Lecture 2 reuses Lecture 1's slide 5 chart: its
x axis is logarithmic, which the text does not say. Check the parameter-count axis of slide 10 too.) Lecture 3's files start with `04-`.

- [ ] **Lecture 2, slides compared from notes:** 3, 10, 11, 12, 15, 16, 17, 19, 27, 28, 29, 30, 32, 38, 41, 42, 48, 49, 51, 52, 54, 55
- [ ] **Lecture 2, slides seen only at reduced size:** 31, 36, 45, 50 (small labels and values)
- [ ] **Lecture 2, slide 9:** check the 10 by 6 heatmap table cell by cell (read once, from the image embedded in the PDF)
- [ ] **Lecture 2, figure and table slides never audited:** 4, 5, 6, 7, 8, 13, 23, 24, 25, 26, 34, 35, 39, 40, 43, 47
- [ ] **Lecture 3, "Full animation" paragraphs:** slides 5, 6, 7, 8, 12, 19, 20, 23, 24, 36, 38. Written from notes, with values read by eye. Compare with the
      images, and with the GIF frames in `raw/pdfs/lecture_03.pptx` (`ppt/media/`) where a paragraph describes an earlier moment (20, 23)
- [ ] **Lecture 3, composite images never looked at:** 5, 7, 8, 19, 23, 24, 38. The animation must sit exactly over the original first frame, not stretched or cropped
- [ ] **Lecture 3, other figure slides never audited:** 3, 13, 30, 31, 33, 34, 35, 48
- [ ] **Wiki numbers read off charts:** follow every correction into `wiki/`, and check these directly: `hyperball.md` (slide 45 table; 46, 47),
      `momentum-and-preconditioning.md` (23, 26, 27), `noisy-quadratic-model.md` (17, 19, 20), `weight-decay-and-effective-learning-rate.md` (36, 38, 40),
      `training-stochasticity.md` (38, 42), `hyperparameter-tuning.md` (9, 11, 12), and both lecture pages
- [ ] **Notes that say the talk or a heading conflicts with a slide:** confirm each against image and transcript, since they contradict the lecturer.
      Lecture 2: slide 52 (which run's parameter norm keeps growing). Lecture 3: slides 22 (which direction is slow), 28 (whose noise is
      amplified), 35 against 37 (two effective-learning-rate formulas; the explanation offered is ours, not the lecture's), 40 (does weight decay lower the loss)
- [ ] **Correct the audit claims.** Until this is done they overstate Lecture 2's audit: `figure_audit:` in `raw/slides/02-*.md`, `figureAudit` in `kb.json`, and
      "Transcription" in run 2's record in `BUILD_LOG.md`. State what was really compared, and any errors found
- [ ] Cosmetic: slide 31's Chinchilla formula in `raw/slides/02-*.md` (about line 670) shows inline on github.com, not on its own line
- [ ] `verify_kb.py`, `slide_number_map.py --verify` on both decks, `check_quotes.py`; commit, push, move this section to `BUILD_LOG.md`

Not in question: the transcripts (checked by script, unchanged since) and the slide numbering.

## Not started

Lectures 4-12 and the six quiz reviews (catalog positions 3 and 5-18) are not built. Start a new
section here when a run begins; `sources.md` has each session's materials.
