# KB build — CS312 (Deep Learning Alchemy)

Open work only. Every run reads this file in full before doing anything and does
only unchecked work. Tick a box the moment its artifact is written, and commit
this file with it. When a run is committed and pushed, move its section verbatim
to [`BUILD_LOG.md`](BUILD_LOG.md): nothing ticked stays here.

## Not started

Lectures 10-12 and the last two quiz reviews (catalog positions 14-18) are not built. Start a new
section here when a run begins; `sources.md` has each session's materials.

- [ ] Quiz files 03, 06 and 09: add the answer key and explanations from the site's interactive quiz pages (`quiz-basics.js`,
  `quiz-hyperparameter-scaling.js`, `quiz-optimization-2.js`), found in run 11. Those runs read only the PDFs.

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
- [ ] Commit and push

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
