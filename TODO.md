# KB build — CS312 (Deep Learning Alchemy)

Open work only. Every run reads this file in full before doing anything and does
only unchecked work. Tick a box the moment its artifact is written, and commit
this file with it. When a run is committed and pushed, move its section verbatim
to [`BUILD_LOG.md`](BUILD_LOG.md): nothing ticked stays here.

## Not started

Lectures 7-12 and the four remaining quiz reviews (catalog positions 9-18) are not built. Start a new
section here when a run begins; `sources.md` has each session's materials.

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
