# KB build — CS312 (Deep Learning Alchemy)

Open work only. Every run reads this file in full before doing anything and does
only unchecked work. Tick a box the moment its artifact is written, and commit
this file with it. When a run is committed and pushed, move its section verbatim
to [`BUILD_LOG.md`](BUILD_LOG.md): nothing ticked stays here.

## Recheck of run 2 — lecture 3 (requested 2026-12-26, not started)

Why: the session that built run 2 was compacted once, partway through. No error in Lecture 3 is known, but the same recheck of Lecture 2 corrected
13 slide descriptions and several wiki sentences (see `BUILD_LOG.md`). The aim is to compare text with **image**, slide by slide.

How: read each slide's section in `raw/slides/04-*.md` beside its image in `raw/images/` (1400px), and crop dense charts from a 4200px render. Check in
this order: number of series, colour of each, legend order, axis labels and scale (log or linear), printed values, then values read by eye. Look for anything
described that is not on the slide, and for wiki captions that say "left" where the slide says "top", or "long before" where the chart shows a small gap.

- [ ] **"Full animation" paragraphs:** slides 5, 6, 7, 8, 12, 19, 20, 23, 24, 36, 38. Written from notes, with values read by eye. Compare with the
      images, and with the GIF frames in `raw/pdfs/lecture_03.pptx` (`ppt/media/`) where a paragraph describes an earlier moment (20, 23)
- [ ] **Composite images never looked at:** 5, 7, 8, 19, 23, 24, 38. The animation must sit exactly over the original first frame, not stretched or cropped
- [ ] **Other figure slides never audited:** 3, 13, 30, 31, 33, 34, 35, 48
- [ ] **Wiki numbers read off charts:** follow every correction into `wiki/`, and check these directly: `hyperball.md` (slide 45 table; 46, 47),
      `momentum-and-preconditioning.md` (23, 26, 27), `noisy-quadratic-model.md` (17, 19, 20), `weight-decay-and-effective-learning-rate.md` (36, 38, 40),
      and the Lecture 3 page
- [ ] **Notes that say the talk or a heading conflicts with a slide:** confirm each against image and transcript, since they contradict the lecturer:
      slides 22 (which direction is slow), 28 (whose noise is amplified), 35 against 37 (two effective-learning-rate formulas; the explanation
      offered is ours, not the lecture's), 40 (does weight decay lower the loss)
- [ ] **Correct the audit claims:** `figure_audit:` in `raw/slides/04-*.md`, `figureAudit` in `kb.json`, and "Transcription" in run 2's record in
      `BUILD_LOG.md`. State what was really compared, and any errors found
- [ ] `verify_kb.py`, `slide_number_map.py --verify`, `check_quotes.py`; commit, push, move this section to `BUILD_LOG.md`

Not in question: the transcripts (checked by script, unchanged since) and the slide numbering.

## Not started

Lectures 4-12 and the six quiz reviews (catalog positions 3 and 5-18) are not built. Start a new
section here when a run begins; `sources.md` has each session's materials.
