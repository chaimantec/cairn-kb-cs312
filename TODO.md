# KB build — CS312 (Deep Learning Alchemy)

Open work only. Every run reads this file in full before doing anything and does
only unchecked work. Tick a box the moment its artifact is written, and commit
this file with it. When a run is committed and pushed, move its section verbatim
to [`BUILD_LOG.md`](BUILD_LOG.md): nothing ticked stays here.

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
- [ ] Commit and push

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

## Not started

Lectures 8-12 and the three remaining quiz reviews (catalog positions 11-18) are not built. Start a new
section here when a run begins; `sources.md` has each session's materials.
