# KB build — CS312 (Deep Learning Alchemy)

Open work only. Every run reads this file in full before doing anything and does
only unchecked work. Tick a box the moment its artifact is written, and commit
this file with it. When a run is committed and pushed, move its section verbatim
to [`BUILD_LOG.md`](BUILD_LOG.md): nothing ticked stays here.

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

## Not started

Lectures 9-12 and the three remaining quiz reviews (catalog positions 12-18) are not built. Start a new
section here when a run begins; `sources.md` has each session's materials.
