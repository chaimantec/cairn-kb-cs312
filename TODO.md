# KB build — CS312 (Deep Learning Alchemy)

Open work only. Every run reads this file in full before doing anything and does
only unchecked work. Tick a box the moment its artifact is written, and commit
this file with it. When a run is committed and pushed, move its section verbatim
to [`BUILD_LOG.md`](BUILD_LOG.md): nothing ticked stays here.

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
- [ ] Commit and push

### Record

- **Decks.** `lecture_02.pdf`, 57 pages; `lecture_03.pdf`, 50 pages, and its `.pptx`. No printed slide numbers in either, so slide N = PDF page N;
  `slide_number_map.py --verify` passes for both. No licence notice on either deck.
- **Transcription.** Claude Sonnet 5.6 from 1400px page renders. Claude Opus 5.6 checked 27 slides of Lecture 2 and 24 of Lecture 3 (listed in each
  slide file's header), and found no errors.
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
  40's heading says weight decay improves loss, which its chart shows only marginally at the very end. Slides 35 and 37 give different
  effective-learning-rate formulas. Each is noted on the wiki page concerned, except the caption mismatch, which is noted in the transcript.
- **Images.** 38 for Lecture 2 and 30 for Lecture 3. Each slide file's `images:` header says why the others were not rendered.
- **Quotes.** 394 citations match. Four quotations do not, and are not meant to: three are rhetorical phrases, and one is from the course website.
- **A mistake to avoid.** A caption-replacing regex run over the slide files overwrote 12 bold first lines of slide text. They were restored
  from the transcribers' logs, each with one unambiguous original. The rule is now in `AGENTS.md`.

## Not started

Lectures 4-12 and the six quiz reviews (catalog positions 3 and 5-18) are not built. Start a new
section here when a run begins; `sources.md` has each session's materials.
