# Build log — CS312 knowledge base

The record of how this knowledge base was built and checked, one section per
finished run, in order: each deck's licence notices and lecture pointers, each
transcript's edit and checks, what each figure audit found, each deck's printed
slips, and which slides were rendered as images and why the others were not.
A run's section is its `TODO.md` checklist, moved here verbatim once the run
was committed and pushed. It holds no unchecked box: open work lives only in
`TODO.md`.

It is a build record, **not needed to answer questions**: every fact a learner
needs is on the wiki page, slide file or transcript it concerns. The rules
every build follows, and each lesson in general form, are in
[`AGENTS.md`](AGENTS.md).

## Index

| Lecture | Runs |
| --- | --- |
| 1 Deep Learning by Prediction: Intro | Run 1 (2026-12-26), recheck of run 1 (2026-12-27) |
| 2 Hyperparameter Tuning, Scaling Laws & Debugging | Run 2 (2026-12-26), recheck of run 2 (2026-12-27) |
| 3 The Noisy Quadratic Model, Momentum & Weight Decay (catalog position 4) | Run 2 (2026-12-26) |
| 4 µP & Muon: Scaling Optimizers to Infinite Width (catalog position 5) | Run 3 (2026-12-27) |
| 5 Loss Landscapes: Basins, River Valleys & Saddle Points (catalog position 7) | Run 6 (2026-12-27) |
| 6 Sharpness, Edge of Stability & Flat Minima (catalog position 8) | Run 7 (2026-12-27) |
| 7 Signal Propagation & Residual Connections (catalog position 10) | Run 9 (2026-12-27) |
| 8 Time Mixing: LSTMs, Attention & SSMs (catalog position 11) | Run 10 (2026-12-27) |
| 9 Depth vs. Width & Transformer Bottlenecks (catalog position 13) | Run 12 (2026-12-27) |
| 10 Regularization & Fine-Tuning with Limited Data (catalog position 15) | Run 14 (2026-12-28; model changed from Opus 5.6 to Opus 5.5 partway, no notice shown) |
| 11 Compression, Description Length & Generalization (catalog position 16) | Run 15 (2026-12-28) |
| 12 Reinforcement Learning: Deep Policy Gradients (catalog position 18) | Run 17 (2026-12-28) |
| Quiz 1 (Basics) review (catalog position 3) | Run 4 (2026-12-27; Opus 5.6 safeguard flag, `[frontier_llm]`), run 18 (2026-12-28; answer key) |
| Quiz 2 (Optimization 1) review (catalog position 6) | Run 5 (2026-12-27; Opus 5.6 safeguard flag, `[frontier_llm]`), run 18 (2026-12-28; answer key) |
| Quiz 3 (Optimization 2) review (catalog position 9) | Run 8 (2026-12-27; Opus 5.6 safeguard flag, `[frontier_llm]`), run 18 (2026-12-28; answer key) |
| Quiz 4 (Architecture 1) review (catalog position 12) | Run 11 (2026-12-27; Opus 5.6 stopped by a safety classifier, redone by Opus 5.5) |
| Quiz 5 (Architecture 2) review (catalog position 14) | Run 13 (2026-12-28; Opus 5.6 stopped by a safety classifier, finished by Opus 5.5) |
| Quiz 6 (Generalization) review (catalog position 17) | Run 16 (2026-12-28) |

## Runs

## Run 1 — lecture 1 (started 2026-12-26)

Agreed with the user: public repo `chaimantec/cairn-kb-cs312`, lecture 1 only, commit as
`chaimantec <nantapon@chaimantec.com>`, PDFs linked not committed, figure slides rendered,
the sibling repos' `LICENSE` (MITNC-1.0) added. Exemplar: `cs224r`.

- [x] Crawl <https://deep-learning-alchemy.github.io/>
- [x] raw/slides/01 — transcribed from page images, headings verified
- [x] Figure audit
- [x] raw/transcripts/01 — edited, checked against `original/`
- [x] raw/images/01 — rendered, embedded
- [x] wiki/01 lecture page
- [x] Topic pages
- [x] sources.md, INDEX.md, AGENTS.md, SEE_ALSO.md, LICENSE.md, kb.json
- [x] verify_kb.py clean, review section read
- [x] Commit, push, PATCH kbUrl

### Record

- **Deck.** `lecture_01.pdf`, 64 pages, exported from Google Slides. No printed slide numbers, so slide N = PDF page N;
  `slide_number_map.py --verify` passes. No licence notice on the deck or the site.
- **Transcription.** Claude Sonnet 5.6 from 1400px page renders. Claude Opus 5.6 checked slides 5, 6, 10, 13, 20, 35, 43,
  45, 46, 47, 49, 51, 54, 60, 61, 62 and 63 against the same renders, and found no errors. A recheck of all 64 slides on 2026-12-27
  found two that this check had missed, on slides 5 and 49; see "Recheck of run 1".
- **Transcript.** The captions arrived punctuated, so the edit was a script of anchored replacements. 89 of 89 timestamps
  match, every paragraph's word ratio is within 0.72-1.10, and every number difference was adjudicated: one lost ("2 wonderful
  advisors" spelled out), the rest from "101" restorations, editor's notes, "3 times 10" and "CS336".
- **Restored on context, flagged in the text:** "make sure it doesn't work for this hospital" (34:48), "it can tolerate as high a
  learning rate" (1:05:33, probably "can't"), "these kinds of things that need to be said" (27:53, probably "didn't need").
- **Printed slips.** Slide 61 says "prenorm doesn't train" where the chart shows *no* prenorm. Slide 14 lists the two
  architecture units in the opposite order to the site. Slide 43 prints ~35M parameters and a cost of 0.50 dollars; Kotha says
  30 million, and corrects the cost to about 1 dollar.
- **Numbers that differ between slides.** The sweep on slides 20 and 49 gives 2.928 and 2.951 at 3e-3 and 1e-2; the default
  column on slide 62 gives 2.9267 and 2.9611. Treated as different runs.
- **Images.** 22 rendered: 3-7, 11-13, 20, 32, 35, 42, 45-47, 49, 51, 52, 54, 60, 61, 63. The slide file's `images:` header says
  why each other slide was not.
- **Quotes.** The one quotation the checker cannot match, "2 drops out of 7 quizzes", is from the course website.
- **Licence.** `LICENSE.md` points its editorial layer at `LICENSE` (MITNC-1.0), where the sibling repos' older `LICENSE.md`
  files still say CC BY 4.0.

## Run 2 — lectures 2 and 3 (started 2026-12-26)

Same settings as run 1 (public repo, `chaimantec <nantapon@chaimantec.com>`, PDFs linked, figure slides
rendered). Lecture 3 is catalog position 4, so its files are `04-…`.

- [x] raw/slides/02 — transcribed from page images, headings verified
- [x] raw/slides/04 — transcribed from page images, headings verified
- [x] Figure audit, both decks
- [x] raw/transcripts/02 — edited, checked against `original/`
- [x] raw/transcripts/04 — edited, checked against `original/`
- [x] raw/images/02 and 04 — rendered, embedded
- [x] wiki/02 lecture page
- [x] wiki/04 lecture page
- [x] Topic pages: new ones, and lecture 1's updated
- [x] sources.md, INDEX.md, AGENTS.md, LICENSE.md, kb.json
- [x] verify_kb.py clean, review section read
- [x] Commit and push

### Record

- **Decks.** `lecture_02.pdf`, 57 pages; `lecture_03.pdf`, 50 pages, and its `.pptx`. No printed slide numbers in either, so slide N = PDF page N;
  `slide_number_map.py --verify` passes for both. No licence notice on either deck.
- **Transcription.** Claude Sonnet 5.6 from 1400px page renders. Claude Opus 5.6 checked 27 slides of Lecture 2 and 24 of Lecture 3, and
  found no errors. Part of that check, including most of Lecture 2, was made from notes after a compaction. A recheck of all 57 of its slides on 2026-12-27 corrected 13
  descriptions; see "Recheck of run 2, lecture 2". A recheck of all 50
  slides of Lecture 3 the same day corrected 10; see "Recheck of run 2, lecture 3".
- **Hidden figures.** Eleven slides of Lecture 3 are animations whose PDF export holds only the first frame. The finished frames come from GIFs in the `.pptx`,
  overlaid on the PDF page before rendering; slide 12's GIF is cropped in the deck and was cropped the same way. Slide 9 of Lecture 2 has two white rectangles over
  its heatmap; they were removed from a copy of the PDF, and the full 10 by 6 grid was transcribed.
- **Transcripts.** Edited by scripts of anchored replacements, 94 in Lecture 2 and 95 in Lecture 3. Timestamps match, 101 of 101 and 102 of 102. The one number added in
  Lecture 2 is the slide number in an `[Ed: …]` note; none changed in Lecture 3. One paragraph ratio is outside the usual band, Lecture 3 at
  1:04:24 (1.10), all of it added speaker labels.
- **Printed slips, Lecture 2.** Slide 6 "baad"; 20 "experiements"; 24 "Vetricular"; 53 "nonmontone", "spikey". Slide 36 labels as He
  initialization a formula with the $D_{in} + D_{out}$ denominator it also gives for Glorot; the wiki does not quote it.
- **Printed slips, Lecture 3.** Slide 3 "A general purpose, robust improvements"; 4 "a probability distributions"; 10 no square root in the AdamW step, and $\beta_1$ for
  $\beta_2$ in the bias correction; 13 "find easy to optimize"; 18 "eigvenvalues", and a dropped factor of one half; 21 and 25 an extra
  parenthesis; 49 "suprising". The wiki pages give corrected formulas and say so.
- **Talk and slide disagree.** Lecture 2: slide 28 captions both charts as translation, where Hashimoto says speech and language modeling; on slide 52 the
  growing parameter norm is the QK-norm run's, not the failing one's. Lecture 3: slide 22's heading blames high curvature where its plots show the flat direction is slow; slide
  40's heading says weight decay improves loss, which its chart shows only marginally at the very end. (The recheck of 2026-12-27 added slide 47.) Slides 35 and 37 give different
  effective-learning-rate formulas. Each is noted on the wiki page concerned, except the caption mismatch, which is noted in the transcript.
- **Images.** 38 for Lecture 2 and 30 for Lecture 3. Each slide file's `images:` header says why the others were not rendered.
- **Quotes.** 394 citations match. Four quotations do not, and are not meant to: three are rhetorical phrases, and one is from the course website.
- **A mistake to avoid.** A caption-replacing regex run over the slide files overwrote 12 bold first lines of slide text. They were restored
  from the transcribers' logs, each with one unambiguous original. The rule is now in `AGENTS.md`.

## Recheck of run 1 — lecture 1 (2026-12-27)

Same method as the recheck of run 2 planned in `TODO.md`: slide text against image, then the wiki pages.

- [x] **Figure slides never audited in run 1:** 3, 4, 7, 11, 12, 32, 42, 52. No errors
- [x] **The 17 slides audited in run 1**, small charts at 4200px. Two corrections. Slide 5's x axis is logarithmic, not evenly spaced.
      Slide 49: at step 1k, 1e-3 is about 3.55 (was 3.6) and 1e-2 about 3.6 (was 3.65); starting values of 3e-3 and 1e-2 adjusted by 0.02 and 0.05
- [x] **The other 39 slides** (text, code, builds), against renders and the PDF's text layer. No errors
- [x] **Published images:** all 22 show the right page
- [x] **Wiki:** every number taken from a Lecture 1 slide, and the claims cited to its transcript, on the lecture page and the seven topic pages built from it.
      Two wordings fixed: `residual-connections.md` said the loss without residuals stays near 6.87, but it is about 8.3 at 0.01 (slide 61);
      the lecture page called slide 46's two-minimum curve a bowl
- [x] **Audit claims** corrected in the slide file's header, `kb.json` and run 1's record
- [x] `verify_kb.py`, `slide_number_map.py --verify`, `check_quotes.py`, `check_links.py`
- [x] Commit, push, move this section to `BUILD_LOG.md`

## Recheck of run 2, lecture 2 (2026-12-27)

The Lecture 2 half of the recheck requested on 2026-12-26; the Lecture 3 half stays in `TODO.md`. Slide text against image, dense charts cropped from
4200px renders, then the wiki pages and the transcript.

- [x] **Slides compared from notes in run 2, or seen only at reduced size:** 3, 10, 11, 12, 15, 16, 17, 19, 27-32, 36, 38, 41, 42, 45, 48-52, 54, 55
- [x] **Slide 9:** all 60 heatmap cells match the image embedded in the PDF
- [x] **Figure and table slides never audited:** 4-8, 13, 23-26, 34, 35, 39, 40, 43, 47
- [x] **The other 14 slides** (text, recaps, repeated figures). No errors
- [x] **Published images:** all 38 show the right page
- [x] **Corrections to slide descriptions.** Printed text and tables had no errors.
      - Wrong: slide 24's drug pipeline gave the wrong box for each stage; slide 40 said the two trajectories part at the perturbation (t = 20), but they coincide until about
        t = 33; slide 12 gave AdamW's end dot to Mars; slide 16 put the Step Law star inside the innermost contour, and it is on its edge
      - Scale or shape: slides 4, 10 and 11 have a logarithmic axis the text did not mention; slide 5's outer contours are not closed
      - Values read by eye: slides 4, 7, 27, 28, 45 and 52, all small
- [x] **Wiki.** Lecture page, `hyperparameter-tuning.md`, `scaling-laws.md`, `training-stochasticity.md`, `debugging-training.md`, and the places other pages cite this lecture.
      - Slide 52: the pages said attention saturates "long before" the loss turns. Hashimoto says "way before", but the chart shows 1.0 reached at about steps 1,700 to
        2,200 and the loss turning at about 2,200. Both are now stated
      - Slide 12: that Lion wins at high weight decay is spoken only. The slide plots AdamW up to 0.2, where it is ahead
      - Slide 9: the spoken "typical" setting (batch 32, 1e-3) is not the one the slide's arrow marks (1e-3/2^8). Added
      - Captions of slides 40, 43 and 47 reworded; 47 said left and right for top and bottom
- [x] **Talk against slide, confirmed:** slide 52 (the QK-norm run's parameter norm is the one that keeps growing; the two rise together until about step 2,600) and
      slide 28 (both charts are captioned as translation)
- [x] **Audit claims** corrected in the slide file's header, `kb.json` and run 2's record
- [x] Slide 31's Chinchilla formula moved out of the numbered list, so that it displays on its own line on github.com
- [x] `verify_kb.py`, `slide_number_map.py --verify`, `check_quotes.py`, `check_links.py`
- [x] Commit, push, move this section to `BUILD_LOG.md`

## Recheck of run 2, lecture 3 (requested 2026-12-26, done 2026-12-27)

The Lecture 3 half of the recheck. Slide text against image, dense charts cropped from 4200px renders, animations against the frames of the GIFs in
`lecture_03.pptx`, then the wiki pages and the transcript.

- [x] **"Full animation" paragraphs:** slides 5, 6, 7, 8, 12, 19, 20, 23, 24, 36, 38. Five corrected (12, 19, 23, 36, 38), and the file header, which called slide 12's image a finished frame
      (that animation loops, and the image is a frame from partway through)
- [x] **Composite images:** all eleven looked at, and their position measured against the `.pptx` geometry. Every one is within about a pixel, except that slide 12 cannot be
      compared with its last frame (it has restarted by then) and was judged by eye. All 30 images show the right page
- [x] **Other figure slides never audited:** 3, 13, 30, 31, 33, 34, 35, 48. Two corrected: slide 3's right chart has a logarithmic y axis; slide 30's panels (a), (c) and (d)
- [x] **Figure and table slides audited in run 2:** 17, 22, 26, 27, 37, 39, 40, 42, 45, 46, 47. One corrected (40: values at iterations 10,000 and 20,000, where the curves cross, and the heatmap's top row)
- [x] **The other 20 slides** (text, equations, repeated figures). Two corrected: 41 (extent of the highlight) and 44 (the graphic shows cubes, not spheres). Printed text and equations had no errors
- [x] **Wiki numbers read off charts.** The tables from slides 26, 27, 45 and 46 stand. Changed:
      - Slide 23: SGD overtakes momentum soon after the damping transition (rates cross at beta of about 0.80, transition at 0.74), not "well into" the underdamped range. Its rate peaks at 1/h and
        collapses towards 2/h, where the caption said it keeps improving up to the limit
      - Slide 40: the run without decay is lowest until about iteration 36,000 and highest after about 46,000; the full-precision copies agree within about 0.03, not exactly; the effective rate recovers
        after the first two drops, not all three
      - Captions of slides 23, 26, 33 and 46. The slide 26 caption said all optimizers agree at small batches, and the lecture page that K-FAC pulls away only
        at larger ones; on CIFAR-10 K-FAC is ahead throughout
      - `hyperball.md`: slide 45's norm is that of the value projections, not of all weights
- [x] **Notes that contradict the lecturer:**
      - Slide 22: confirmed by slides 22 and 24 and the talk at 39:38. The answer at 38:04 makes the same slip, now noted
      - Slide 28: **the note was too strong.** It had added "of the bowl" to the quotation. "Skinny" can as well describe H, and then the talk agrees with the formula. Reworded
      - Slides 35 and 37: both formulas are as printed. The explanation is now marked as ours. Checked by balancing growth against decay: a gradient that shrinks as 1/r gives the fourth
        root, a step of fixed size gives the square root
      - Slide 40: the heading holds, marginally, at the end of the chart. The notes now say so
      - New, slide 47 (1:15:11): the curves pointed to as "on the sphere" are the EPFL group's own variants by the legend. Noted on `hyperball.md`
- [x] **Audit claims** corrected in the slide file's header, `kb.json` and run 2's record
- [x] `verify_kb.py`, `slide_number_map.py --verify`, `check_quotes.py`, `check_links.py`
- [x] Commit, push, move this section to `BUILD_LOG.md`

## Run 3 — lecture 4 (catalog position 5, started 2026-12-27)

Same settings as runs 1 and 2 (public repo, `chaimantec <nantapon@chaimantec.com>`, PDFs linked, figure slides
rendered). Files are `05-mup-muon-scaling-optimizers`.

- [x] raw/slides/05 — transcribed from page images, headings verified
- [x] Figure audit, all 49 slides
- [x] raw/transcripts/05 — edited, checked against `original/`
- [x] raw/images/05 — rendered, embedded
- [x] wiki/05 lecture page
- [x] Topic pages: new ones, and existing ones updated
- [x] sources.md, INDEX.md, AGENTS.md, LICENSE.md, kb.json
- [x] verify_kb.py clean, review section read
- [x] Commit and push

### Record

- **Deck.** `lecture_04.pdf`, 49 pages, no `.pptx` on the site (404). No printed slide numbers, so slide N = PDF page N; `slide_number_map.py --verify` passes. No licence notice.
- **Transcription.** Claude Sonnet 5.6 from 1400px page renders. Claude Opus 5.6 compared all 49 slides with the renders, and the dense charts of slides 2, 7, 9, 31-33, 44 and 47 with
  higher-zoom crops. The printed text, equations and tables, including the constraint table (29) and the parametrization table (30), had no errors. Two corrections: slide 7's MiniMax line starts at the M2 point, not at the left edge;
  two fifth-iteration values on slide 46 were 0.01 low, checked by running the classical iteration.
- **Transcript.** Edited by a script of 119 anchored replacements. 89 of 89 timestamps match; no number lost, 12 gained (spoken "one 1/2" and restorations, speaker changes, slide numbers in `[Ed: …]` notes). Five paragraph ratios
  are above the band (1.12-1.17), all from added speaker labels and notes. The recording starts after the logistics.
- **Printed slips.** Slide 4 labels two examples "Ex C"; 15 "about or limit"; 16 $n_l$ for $\eta_l$; 17 "We a vector-vector product" and missing minus signs in the exponents; 18 "layer L readouts"; 20 and 28 $z^t$ for $\Delta z$; 21 the
  loss assumption on $W_{L+1}$ instead of $z_{L+1}$, and a sum without an upper limit; 23 a stray dot; 34 "go the right"; 38 $z_l$ for $z_{l-1}$; 39 $-\eta G$ under a norm constraint; 42 "Jordan keller"; 46 "netwon"; "Schultz" throughout for Schulz.
- **Talk and slide disagree.** Aligned products are said to give "1 over n" where exponent 1 means n (37:07); "al equals 1" is the multiplier, the exponent is 0 (21:46); the fixed point of the iteration is said to be the whole product, but is
  the inverse square root (57:15); the low singular values are said to be thrown away, where they are raised (1:02:45). Each has an `[Ed: …]` note. Word embeddings are said to vary with width; slide 31 shows them flat in both rows. Alignment is said to go "up and up",
  but most curves on slide 32 fall back after warmup. On slide 47, p = 1/2 is best only for AdamW-normalized updates.
- **Images.** 16 rendered (1.8 MB): 2, 7-9, 13, 14, 19, 31-33, 36, 42-44, 46, 47. The slide file's `images:` header says why the others were not.
- **Quotes.** 91 citations match. The one unmatched quotation, "maximal update parametrization", is marked on its page as not from the lecture.

## Run 4 — Quiz 1 (Basics) review (catalog position 3, started 2026-12-27)

Same settings as runs 1-3 (public repo, `chaimantec <nantapon@chaimantec.com>`, PDFs linked, figure slides rendered). Files are
`03-basic-hyperparameter-tuning-scaling-quiz`, plus `raw/quizzes/03-basics-quiz.md`.

- [x] raw/slides/03 — answer slides transcribed from page images, headings verified
- [x] raw/quizzes/03 — quiz paper from its text layer
- [x] raw/transcripts/03 — edited, checked against `original/`
- [x] raw/images/03 — rendered, embedded
- [x] wiki/03 page
- [x] Topic pages: warmup-and-schedules (new); training-stochasticity, weight-decay, scaling-laws, hyperparameter-tuning, d8, debugging, course-logistics updated
- [x] sources.md, INDEX.md, AGENTS.md, LICENSE.md, kb.json
- [x] verify_kb.py clean, review section read
- [x] Commit and push

### Record

- **Safeguard flag.** On 2026-12-27, partway through this run, Claude Code showed: "Opus 5.6's safeguards flagged this session. You may be
  seeing this for the first time on an Opus model: Opus 5.6 is more capable and has stronger safeguards as a result. We're improving these
  safeguards to reduce the amount of incorrectly flagged messages. Opus 5.5 is answering instead, or you can edit and retry with Opus 5.6."
  Details: `[frontier_llm]`. The user asked for it to be recorded in the KB. Division of work: **Claude Opus 5.6** checked the catalog entry
  (creator confirmed, kbUrl already set), downloaded both PDFs, fetched the captions, rendered all 52 answer-slide pages at 1400px and
  extracted their embedded images, and viewed them, along with the quiz paper's text layer. **Claude Opus 5.5** then continued the same
  session, with those page images in its context, and wrote everything in this run: the slide file, the quiz file, the transcript edit
  script, the wiki page, the new topic page, the edits to seven other pages, and the records. Recorded in the wiki page's provenance flag,
  the slide file and transcript headers, `kb.json` (`builtBy`, a caveat) and here.
- **Deck.** `basics_answer_slides.pdf`, 52 pages, 16:9; no `.pptx` on the site (404). No printed slide numbers, so slide N = PDF page N;
  `slide_number_map.py --verify` passes. No licence notice. Several wide figures are placed on more than one slide, each slide showing a
  different part: images 38 (slides 6, 8), 68 (10, whose left panel is entirely off the page), 91 (13, 14), 113 (17, 18), 132 (20-22),
  177 (27, 28), 212 (32-34, 36) and 320 (48-50). Slide 28 also carries a hidden six-warmup version of its chart (image 184) under the
  visible one.
- **Transcription.** Read from the page renders and, for every chart, the full-resolution embedded image (2048px wide). No separate
  audit. The tables of slides 26, 41, 44, 47 and 51 are transcribed exactly; chart values are read by eye.
- **Quiz paper.** `basics_prediction_quiz.pdf`, 16 pages, clean text layer; transcribed with diffs reduced to their runs, the scoring
  helpers `closest` and `late_jitter` kept as code.
- **Transcript.** Captions arrived punctuated, 40 paragraphs. Edited by a script of 61 anchored replacements: 40 of 40 timestamps match; no
  number lost, 19 gained, all inside `[Ed: …]` notes; no paragraph outside the 0.72-1.10 ratio band (overall 1.019). Speaker: the video's
  title names Suhas Kotha; student questions marked where the words make a change of speaker clear.
- **Printed slips.** Slide 13 and later "micostructure"; 17 "0.05-0.15 bucket" (the quiz's bin is 0.04 to 0.15); 32 "Parameter is norm";
  36 "activation norm adversely affected by warmup" (the charts show the spike without warmup); 49 "standard deviation of final loss" for
  the mean final gap; 51 "initial parameter bit initial parameter"; 52 "Sneak peak"; "Dineen" for Dinneen on 7 and 51 (kept as printed).
- **Talk and slide disagree.** At 7:45 "Larger batch sizes have more jitter" (slide 13: smaller ones do); at 27:49 QKNorm makes you
  "sensitive to higher learning rates" (slide 45: it improves stability); at 26:16 the full fit is "d14 to d16" (slide 43: d4-d16). Each has
  an `[Ed: …]` note.
- **Observed, not stated.** The two constant runs of slide 36 match the no-warmup runs of slide 37 (start near 6.3, activation spikes),
  though the quiz's Q6 diff sets only `lr_schedule="constant"`. Recorded on the slide file and wiki page as an observation.
- **Images.** 29 rendered (3.2 MB): 6-11, 13, 14, 18, 20-24, 27-30, 35-39, 42, 43, 45, 48-50. Not rendered: text-only slides, five tables,
  slide 17 (crop of 18), slides 32-34 (crops of 36). All 29 are placed in the wiki page by hand (it cites each), and two in the new topic page.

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

## Run 6 — lecture 5 (catalog position 7, started 2026-12-27)

Same settings as runs 1-5 (public repo, `chaimantec <nantapon@chaimantec.com>`, PDFs linked, figure slides
rendered). Files are `07-loss-landscapes-basins-river-valleys-saddle-points`.

- [x] raw/slides/07 — transcribed from page images, headings verified
- [x] Figure audit, all 65 slides
- [x] raw/transcripts/07 — edited, checked against `original/`
- [x] raw/images/07 — rendered, embedded
- [x] wiki/07 lecture page
- [x] Topic pages: new ones, and existing ones updated
- [x] sources.md, INDEX.md, AGENTS.md, LICENSE.md, kb.json
- [x] verify_kb.py clean, review section read
- [x] Commit and push

### Record

- **Deck.** `lecture_05.pdf`, 65 pages, no `.pptx` on the site (404). No printed slide numbers, so slide N = PDF page N; `slide_number_map.py --verify` passes. No licence notice.
- **Transcription.** Claude Sonnet 5.6 from 1400px page renders. Claude Opus 5.6 compared all 65 slides with the renders, 20 charts at higher zoom. The printed text, equations and tables, including the table of slide 23, had no errors. Seven
  slides corrected. Axis scales: the ImageNet axes of 14, 15, 17 and 47 are stretched to the right and slide 37's loss axis is logarithmic, all described as linear; values on 14, 15 and 47 were re-read by interpolating between ticks. Slide 21: the
  four methods start at 77.55 for one model (79.5 came from a faint background line). Slide 28: the test barrier starts at about 0.8 (was 0.85).
- **Transcript.** Edited by a script of 112 anchored replacements. 97 of 97 timestamps match; no number lost, 9 gained (two restored "8"s, the rest in `[Ed: …]` notes). Three paragraph ratios are above the band (34:44, 37:54 and 1:14:11, 1.12-1.14), all
  from speaker labels and notes. Restorations are listed in the file's header. Two are readings the slides do not settle: "can't then move" (15:32) and "a distribution it obeys" (1:02:39).
- **Not presented in the recording:** slides 14, 15, 16 and 27; also slide 2 (Quiz 2 results), which is on the logistics page. The wiki page says so.
- **Printed slips.** 5 "its possible"; 21 "gets better performance may even be essential"; 22 "separate fine-tuned can be"; 27 "checkpoints is"; 28 "is share"; 29 "enter the same run" for basin; 32 "Lancsoz"; 36 and 37 "Gauss-Newtown"; 38 local minima
  "(all negative)" for positive; 45 "rewarmup"; 47 a repeated clause; 49 "from have a shared"; 60 "matrix multiplication" for completion; 61 "have came up"; 62 "global minima" for local, corrected aloud; 65 "model can be", and "Next week" for
  a lecture two days later.
- **Talk and slide.** The talk repeats slide 38's slip (37:54, `[Ed: …]` note). Slide 63 says training ends at a global minimizer; the talk says a local minimum.
- **Our note, not the lecture's:** slide 62 glosses "strict" saddles as having nonzero eigenvalues; the wiki adds the usual definition and marks it as ours.
- **Images.** 38 rendered (4.7 MB): 2-5, 7-9, 12, 14-22, 25-28, 32, 36, 37, 41, 43-47, 49, 50, 54, 58-61, 63. The slide file's `images:` header says why the others were not. All but slide 2 are on the wiki page, placed by hand.
- **Quotes.** 82 citations and 13 quotations on the lecture page match.

## Run 7 — lecture 6 (catalog position 8, started 2026-12-27)

Same settings as runs 1-6 (public repo, `chaimantec <nantapon@chaimantec.com>`, PDFs linked, figure slides
rendered). Files are `08-sharpness-edge-of-stability-flat-minima`.

- [x] raw/slides/08 — transcribed from page images, headings verified
- [x] Figure audit, all 70 slides
- [x] raw/transcripts/08 — edited, checked against `original/`
- [x] raw/images/08 — rendered, embedded
- [x] wiki/08 lecture page
- [x] Topic pages: new ones, and existing ones updated
- [x] sources.md, INDEX.md, AGENTS.md, LICENSE.md, kb.json
- [x] verify_kb.py clean, review section read
- [x] Commit and push

### Record

- **Deck.** `lecture_06.pdf`, 70 pages, and its `.pptx` (70 slides, same order). No printed slide numbers, so slide N = PDF page N; `slide_number_map.py --verify` passes. No licence notice.
- **Animations.** 24 slides hold 26 GIFs, and the PDF shows only their first, nearly empty frame: 4, 5, 7-11, 16, 18, 23-26, 28, 36-40, 42, 45, 48-50. The last frame of each was complete, so it was laid over a copy of the PDF at the same place, and that copy was used
  for the page renders, the transcription and the images.
- **Transcription.** Claude Sonnet 5.6 from 1400px page renders. Claude Opus 5.6 compared all 70 slides with the renders: text slides on contact sheets, the image equations and the charts and tables of 31-33, 52, 54, 59, 60, 62, 64 and 66-68 at higher zoom, the animations by first, middle and last frame. A script
  compared the printed words of every page with the slide file and found none missing. One value corrected (slide 52, first orange point, 1.9e-3 for 2.1e-3). Quote marks directly around ten formulas were removed, because GitHub does not render math there.
- **Transcript.** Edited by a script of 136 anchored replacements. 92 of 92 timestamps match; one number lost (a false start, "1 plus beta form-- 1 plus beta"), six gained, all in `[Ed: …]` notes or restored text. Three paragraph ratios are above the band (27:13, 35:02 and 37:21, 1.11-1.18), all from
  speaker labels and notes. Restorations are listed in the file's header. The lecturer says "mu" for nu until 38:09, and at 1:06:15 says "more destructive" where the sense needs "less"; both have notes.
- **Speakers.** A question at 27:13 is answered by another member of the staff, who is not named and is marked `*[Instructor]*`. The remarks on progressive sharpening at 28:47 are attributed to Hashimoto because Kotha credits "Tatsu" with them at 56:58.
- **Not presented in the recording:** slide 2 (how to carry out assignments), which is on the logistics page.
- **Printed slips.** 8 "the the loss", and "eigenvalue" for eigenvector; 26 a repeated "without annealing"; 30 $w_t$ for $w_{t+1}$ on the left; 32 the variance sum (below); 37 the effective sharpness without its $S$; 39, 40 and 42 chart titles without $\eta$; 39 "In the long run ... in the long term";
  55 "between second-order methods"; 62 "], Furthermore"; 63 "is that is not"; 64 "Suppose believed"; 67 "SAM optimize for", and an axis labelled % that shows fractions; 70 "Sharpness" where low sharpness is meant.
- **Our note, not the lecture's:** slide 32 sums variances and gets $1/(1-\beta)$, where independent gradients give $1/(1-\beta^2)$. The measurements on slide 33 follow $1-\beta$. The wiki says so and marks it as ours.
- **Talk and slide disagree.** Slide 67: Kotha says batch size 1 generalizes best; on the chart, 4 is slightly lower. At 37:21 the thresholds are spoken wrongly; slide 35 has them right.
- **Images.** 37 rendered (4.0 MB), all on the wiki page, placed by hand. The slide file's `images:` header says why the others were not.
- **Quotes.** 112 citations and 6 quotations on the lecture page and the three new topic pages match.
- **New topic pages:** edge of stability, adaptive step sizes, flat minima and SAM. Ten existing topic pages and the Lecture 5 page were updated.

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
- [x] Commit and push (68b48fa)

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

## Run 9 — lecture 7 (catalog position 10, started 2026-12-27)

Same settings as runs 1-8 (public repo, `chaimantec <nantapon@chaimantec.com>`, PDFs linked, figure slides
rendered). Files are `10-signal-propagation-residual-connections`.

- [x] raw/slides/10 — transcribed from page images, headings verified
- [x] Figure audit, all 59 slides
- [x] raw/transcripts/10 — edited, checked against `original/`
- [x] raw/images/10 — rendered, embedded
- [x] wiki/10 lecture page
- [x] Topic pages: new ones, and existing ones updated
- [x] sources.md, INDEX.md, AGENTS.md, LICENSE.md, kb.json
- [x] verify_kb.py clean, review section read
- [x] Commit and push

### Record

- **Deck.** `lecture_07.pdf`, 59 pages, no `.pptx` on the site (404). No printed slide numbers, so slide N = PDF page N; `slide_number_map.py --verify` passes. No licence notice. No animations found.
- **Transcription.** Claude Sonnet 5.6 from 1400px page renders, interrupted once by a usage limit after slide 40 and resumed; nothing was lost, because it appends block by block. Claude Opus 5.6 compared all 59 slides with the renders, and slides 15, 17, 26, 29-32, 37-39, 41, 43, 47, 52, 53, 56 and 58
  at higher zoom. No value needed correcting. Ten formulas were rewritten because GitHub strips the backslash of `\,`, `\;` and `\\`, or pairs a `*`.
- **Transcript.** Edited by a script of 106 anchored replacements. 102 of 102 timestamps match; no number lost, 9 gained, all in `[Ed: …]` notes except "d8". Three paragraph ratios are above the band (10:55, 22:29 and 46:28, 1.13-1.35), all from speaker labels and notes. Restorations are listed in the file's header.
  "Output weight of 0" (47:15) and "keep-the-residuals-clean" (1:16:46) are readings the slides do not settle. Andrew Saxe and Jay McClelland are spelled from general knowledge.
- **Speakers.** A second member of the staff speaks at 10:55, 58:05 and 58:52 and is marked `*[Instructor]*`. At 58:05 Hashimoto says that Suhas tried to replicate the plot, so the speaker there may be Kotha, but the words do not say so.
- **Not presented in the recording:** slide 2 (logistics), which is on the logistics page. Slides 57 and 58 (attention residuals) were only flashed up and deferred to the next lecture; the wiki says so. Slide 42 was mentioned in passing.
- **Printed slips.** 7 "a optimization", and a claim about 34 and 18 layers on CIFAR-10 beside a chart of 56 and 20; 8 "with the same layers" for networks of 34 and 18 layers; 16 "lengths ... follows"; 22 "Variables ... defines"; 26 "it shrinks" and "descreases"; 27 "scalers"; 37 "tell us"; 38 "units Jacobian";
  41 the heat maps' axis reads omega where the caption has w; 42 "leakly"; 44 mixes two forms of the letter l; 47 "training loss" where the charts of longer training show C4 evaluation loss; 51 "a initialization"; 58 "seems to works".
- **Talk and slide disagree.** At 22:29 the angular distance between late layers is called high; slide 17 shows it low (the similarity is high). At 1:08:58 the MLP is credited with the skip for preventing token collapse; in slide 43 the MLP alone does not help at initialization. At 56:32 a student cites slide "39", probably 29. The wiki or the transcript says so.
- **Our addition, not the slide's:** slide 10's sum is written without limits, and the wiki adds them and says so. The definition of a doubly stochastic matrix is the standard one; slide 54 gives only an example.
- **Images.** 37 rendered (4.4 MB), all on the wiki page, placed by hand. The slide file's `images:` header says why the others were not.
- **Quotes.** 107 citations and 14 quotations on the lecture page and the three new topic pages match.
- **New topic pages:** signal propagation, norm placement, hyper-connections and attention residuals. Seven existing topic pages and the Lecture 2 and Quiz 3 review pages were updated; residual connections gained four sections.
- **Lesson.** Math written by the transcriber breaks on github.com unless its prompt names the forms to avoid. Added to `AGENTS.md`.

## Run 10 — lecture 8 (catalog position 11, started 2026-12-27)

Same settings as runs 1-9 (public repo, `chaimantec <nantapon@chaimantec.com>`, PDFs linked, figure slides
rendered). Files are `11-time-mixing-lstms-attention-ssms`.

- [x] raw/slides/11 — transcribed from page images, headings verified
- [x] Figure audit, all 56 slides
- [x] raw/transcripts/11 — edited, checked against `original/`
- [x] raw/images/11 — rendered, embedded
- [x] wiki/11 lecture page
- [x] Topic pages: new ones, and existing ones updated
- [x] sources.md, INDEX.md, AGENTS.md, LICENSE.md, kb.json
- [x] verify_kb.py clean, review section read
- [x] Commit and push

### Record

- **Deck.** `lecture_08.pdf`, 56 pages, no `.pptx` on the site (404). No printed slide numbers, so slide N = PDF page N; `slide_number_map.py --verify` passes. No licence notice. No page looked half empty, so no hidden animation is suspected.
- **Transcription.** Claude Sonnet 5.6 from 1400px page renders. Claude Opus 5.6 compared all 56 slides with the renders (contact sheets), and slides 4, 11, 19, 21, 23, 28-30, 33, 38, 46, 48, 50-52, 54 and 55 at higher zoom. No value needed correcting. A script compared the printed words of every page with the slide file and found none missing.
- **Transcript.** Edited by a script of 99 anchored replacements. 104 of 104 timestamps match and every paragraph ratio is in the band. Numbers: "0.3" lost (Qwen3, slide 35), "6:00" lost (a loss of 6), "3" and "51" gained (Qwen3 and an `[Ed: …]` note). Restorations are listed in the file's header.
- **Speakers.** A second member of the staff answers at 49:42 and 50:27 and is marked `*[Instructor]*`; the words do not say who.
- **Not presented in the recording:** slide 2 (reminders), which is on the logistics page. Slides 3 and 4 repeat Lecture 7's slides 57 and 58 and are presented here for the first time.
- **Printed slips.** 7 "tell us"; 9 "storing and propagation"; 13 "Schmidthuber", and a figure with a forget gate beside an equation without one; 23 the right chart's axis reads 6, 4, 5, 3, 2 from the top; 33 "erase ... and makes"; 37 "inference efficiently"; 38 "There is a lot more words"; 40, 41 and 55 write the state transposed and alpha for gamma.
- **Talk and slide disagree.** Slide 50: the best linear store is called exact up to 128, where the slide's definition has interference equal to signal, and the delta rule is grouped with linear attention although it is clearly worse beyond 64. Slide 54: the attention cost of a 3-to-1 hybrid is called a third. Slide 33: a sink token is said to
  make the massive activations go away; the chart shows them moving to that token. The wiki gives the slide's version, and says so for the first two.
- **Our additions, marked as ours:** the projection remark on slide 39, the reading of the two unlabelled paths on slide 12, and the meaning of gamma on slide 12.
- **Images.** 30 rendered (3.4 MB), all on the wiki page. The slide file's `images:` header says why the others were not.
- **Quotes.** 127 citations and 14 quotations on the lecture page and the four new topic pages were checked; one phrase that was not a quotation lost its quote marks.
- **New topic pages:** recurrent networks, attention and attention sinks, linear attention and state space models, memory capacity. Nine existing topic pages and the Lecture 7 page were updated, and `SEE_ALSO.md` gained CS224N.
- **Lesson.** The live GitHub math check is the slow part of `verify_kb.py`. `check_math.mjs --github` takes a list of files, so run it in four parallel shards.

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
- [x] Commit and push (29eb400)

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

## Run 12 — lecture 9 (catalog position 13, started 2026-12-27)

Same settings as runs 1-11 (public repo, `chaimantec <nantapon@chaimantec.com>`, PDFs linked, figure slides
rendered). Files are `13-depth-vs-width-transformer-bottlenecks`.

- [x] raw/slides/13 — transcribed from page images, headings verified
- [x] Figure audit, all 51 slides
- [x] raw/transcripts/13 — edited, checked against `original/`
- [x] raw/images/13 — rendered, embedded
- [x] wiki/13 lecture page
- [x] Topic pages: new ones, and existing ones updated
- [x] sources.md, INDEX.md, AGENTS.md, LICENSE.md, kb.json
- [x] verify_kb.py clean, review section read
- [x] Commit and push (8fae39a)

### Record

- **Deck.** `lecture_09.pdf`, 51 pages, no `.pptx` on the site (404). No printed slide numbers, so slide N = PDF page N; `slide_number_map.py --verify` passes. No licence notice. The image behind the right half of slide 13 extends past the page: a third folding panel never shows. No page looks half empty.
- **Transcription.** Claude Sonnet 5.6 from 1400px page renders and higher-zoom crops. Claude Opus 5.6 compared all 51 slides with the renders (contact sheets), and slides 13, 15-18, 20, 27-30, 38, 40, 41, 43, 47 and 48 at higher zoom. One correction: on slide 43 both "b c" pairs are shaded, not only the first. A script compared the printed words of every page with the slide file and found none missing.
- **Transcript.** Edited by a script of 101 anchored replacements. 102 of 102 timestamps match and every paragraph ratio is in the band. No number lost; the 11 gained are all inside `[Ed: …]` notes. Restorations are listed in the file's header.
- **Speakers.** At 48:45 someone in the room offers an analogy; the words do not say who, and the passage is marked so.
- **Not presented in the recording:** slide 2 (reminders), which is on the logistics page.
- **Printed slips.** 6 "approximated 1d"; 7 "a very difficult to find minimum"; 10 "A shallow networks"; 17 "Lconv"; 29 "those"; 31 "functions require"; 35 and 42 "Lets look"; 41 "some what", and the lowest y tick reads 0.001 where the spacing makes it 0.0005; 44 "a finite state automata"; 46 "every automata".
- **Decks disagree.** Slide 35 gives d8's MLP inner size as 2048; Lecture 1's configuration table (slide 43) gives 3.5 × 512 = 1792. Noted on the wiki page and under the slide.
- **Talk and slide disagree.** 10:54 "at most some constant", where the theorem gives a lower bound; 33:21 "2 minus z", where the slide has 2 − 2z; 19:32 calls the aspect ratio depth to width, where slide 15 has width over depth; 1:17:28 says log n extra tokens "can get into L", where slide 50 gives L as an upper limit and "no known problem it helps". The wiki follows the slides and says so for the last.
- **Our additions, marked as ours or as read from the chart:** the order of the depths on slide 28, and the reading of "Scratchpad+recency" on slide 48.
- **Images.** 32 rendered (3.5 MB), all on the wiki page. The slide file's `images:` header says why the others were not.
- **Quotes.** 129 citations and 19 quotations on the lecture page and the five new topic pages were checked; one phrase that was not a quotation lost its quote marks.
- **Math.** The changed files pass `check_math.mjs --github`, run in four shards; `verify_kb.py` ran without the live pass. The live check caught one formula directly inside parentheses that were themselves followed by a comma, which GitHub showed as raw text.
- **New topic pages:** depth versus width, realized expressivity, mixture of experts, rank bottlenecks, what sequence models can compute. Four existing topic pages gained a passage (attention, memory capacity, scaling laws, logistics), eight more pages and three lecture pages gained links.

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
- [x] Commit and push (4d20379)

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
- [x] Commit and push (11999fc)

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

## Run 15 — lecture 11 (catalog position 16, started 2026-12-28)

Same settings as runs 1-14 (public repo, `chaimantec <nantapon@chaimantec.com>`, PDFs linked, figure slides rendered). Files are
`16-compression-description-length-generalization`.

- [x] raw/slides/16 — transcribed from page images, headings verified
- [x] Figure audit, all chart and table pages
- [x] raw/transcripts/16 — edited, checked against `original/`
- [x] raw/images/16 — rendered, embedded
- [x] wiki/16 lecture page
- [x] Topic pages: new ones, and existing ones updated
- [x] sources.md, INDEX.md, AGENTS.md, LICENSE.md, kb.json
- [x] verify_kb.py clean, review section read
- [x] Commit and push (7ae14b6)

### Record

- **Model.** Claude Opus 5.6 for the whole run, with Claude Sonnet 5.6 agents for the slides and the audit. No safeguard flag or model change.
- **Deck.** `lecture_11.pdf`, 104 pages, 16:9; no `.pptx` on the site (404). Printed numbers equal the PDF pages; 68, 79 and 80 print none.
  `slide_number_map.py --verify` passes. No licence notice. The deck is titled "Generalization Lecture 2 — Compression". The schedule lists no readings for it.
- **Transcription.** Claude Sonnet 5.6, two agents (slides 1-52 and 53-104), from 1400px renders and zoomed crops. Claude Opus 5.6 viewed contact sheets of 78 pages before
  reading their output, and read all of both files against them, finding no error. A Claude Sonnet 5.6 audit compared slides 45, 51, 57, 60, 63, 64, 76, 77, 79, 83, 84,
  88, 92 and 93 with 600 dpi crops: eleven clean; slide 60's y axis is logarithmic and had been read as linear (values up to 0.08 too low), one error bar of slide 64 runs off the
  panel, and slide 93(a)'s dip goes to about -5π/8.
- **Transcript.** Captions arrived punctuated, 97 paragraphs. Edited by a script of 118 anchored replacements: timestamps identical; no number lost; the 8 gained are seven inside
  `[Ed: …]` notes and "the negative s1", restored from slide 15; no paragraph outside the ratio band; overall 0.995. Restorations are listed in the file's header.
- **Speakers.** Suhas Kotha throughout (video title). Student questions marked at 7:55, 8:42, 30:29, 42:48, 44:19, 45:06, 45:54, 1:03:50 and 1:11:33.
- **Printed slips** (listed in the slide file): 9, 14, 20, 21, 23, 27, 38, 41, 43, 44, 45, 47, 50, 60, 64, 70, 71, 73, 78, 80, 90, 91. Slides 44-45 write KL for a cross-entropy (Kotha says so at 28:04);
  slide 78's "high sharpness" should be low. The wiki uses the corrected forms and says so. Slide 36's additive O(1) is replaced on the wiki by "≈", with a note, because the slide itself says "equivalent up to constants".
- **Talk and slide disagree.** 57:41-58:26 describes the CLIP experiment as 640M samples against a filtered 128M; slide 84's caption says a 128M pool, a filtered tenth, and 640M samples *seen*. The wiki follows the caption.
- **Our additions, marked or plain arithmetic:** the sum 1.75; that a 1/n rate needs twice the samples to halve the error; the table comparing one-pass and repeated-data results, assembled from slides 56-65 and 77.
- **Images.** 30 rendered (2.9 MB). Slide 83 was rendered and then dropped as a repeat of Lecture 1, slide 47. The slide file's `images:` header says why each other slide is not rendered. All but slide 99 are on the lecture page.
- **Quotes and links.** `check_quotes.py`: 151 citations and 31 quotations on the five new pages match, and 50 and 10 on three updated pages. `check_links.py`: 2,618 relative links, none broken.
  `check_math.mjs --github` on the changed files, four shards: 3 errors in the slide file (math after "≈" or a straight quote), fixed.
- **New topic pages:** information theory and compression; Kolmogorov complexity and Solomonoff induction; minimum description length; data filtering and augmentation. Passages added to pre-training with limited data, mixture of experts,
  depth versus width, flat minima and SAM, weight decay, bias and variance, the d8 model organism, course logistics and the Lecture 10 page.
- **Lesson.** None new in general form; slide 60 is another case of the rule on checking an axis by its tick spacing.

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
- [x] Commit and push (396afc0)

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
- [x] Commit and push (4fe4a3b)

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

## Run 18 — answer keys of Quizzes 1, 2 and 3 (catalog positions 3, 6 and 9, 2026-12-28)

No new recording: the YouTube playlist holds the catalog's 18 videos, and a search found no recording of the seventh quiz (Exotic). This run did the
one open line left by run 11.

- [x] Quiz files 03, 06 and 09: add the answer key and explanations from the site's interactive quiz pages (`quiz-basics.js`,
  `quiz-hyperparameter-scaling.js`, `quiz-optimization-2.js`), found in run 11. Those runs read only the PDFs.
- [x] wiki/03, 06, 09 and course logistics, INDEX.md, sources.md, LICENSE.md, kb.json
- [x] verify_kb.py clean, review section read
- [x] Commit and push

### Record

- **Model.** Claude Opus 5.6 for the whole run, without subagents. No safeguard flag or model change.
- **May the keys be published?** The user asked before any file was edited. The three scripts are served without a login, the site says that "All recordings and class materials will be
  made public", its honor code section covers collaboration and AI tools and does not mention sharing answers, and the quizzes were held on 9/29, 10/8 and 10/20. Stanford's full
  Honor Code was not read. The user decided to go ahead. The site states no licence (LICENSE.md, layer 2).
- **Quizzes 1 and 2.** The key and explanation follow each question. Every keyed option was compared with the correct options a script extracted from the page's own data. Every answer agrees with the answer slides.
- **Quiz 1, two sets of measurements.** The key's values differ slightly from the answer slides' (seed standard deviation 0.002915 against 0.002807; mean peak train gap 0.095 against 0.088; final gap 0.57 against
  0.44 standard deviations). No source explains it. The slide values stay in the text, and the wiki page lists the key's values under its answer table.
- **Quiz 2, Q3.** The key's "about 0.008" is the trendline's prediction; the measured optimum is 0.00877 (slide 19). Noted in the quiz file.
- **Quiz 3.** The key's full-credit and half-credit options equal the table from the solutions' answer sheet, and a script found every number of its explanations in the solution to the same question. The explanations
  shorten the solutions, so they are not repeated; a closing section of the quiz file says so.
- **Lesson.** None new in general form.
