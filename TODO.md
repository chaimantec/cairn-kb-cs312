# KB build — CS312 (Deep Learning Alchemy)

Open work only. Every run reads this file in full before doing anything and does
only unchecked work. Tick a box the moment its artifact is written, and commit
this file with it. When a run is committed and pushed, move its section verbatim
to [`BUILD_LOG.md`](BUILD_LOG.md): nothing ticked stays here.

## Not started

Lectures 5-12 and the six quiz reviews (catalog positions 3 and 6-18) are not built. Start a new
section here when a run begins; `sources.md` has each session's materials.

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
