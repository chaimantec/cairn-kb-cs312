# KB build — CS312 (Deep Learning Alchemy)

Open work only. Every run reads this file in full before doing anything and does
only unchecked work. Tick a box the moment its artifact is written, and commit
this file with it. When a run is committed and pushed, move its section verbatim
to [`BUILD_LOG.md`](BUILD_LOG.md): nothing ticked stays here.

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
- [ ] Commit and push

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

## Not started

Lectures 5-12 and the six quiz reviews (catalog positions 3 and 6-18) are not built. Start a new
section here when a run begins; `sources.md` has each session's materials.
