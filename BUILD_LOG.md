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
| 1 Deep Learning by Prediction: Intro | Run 1 (2026-12-26) |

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
  45, 46, 47, 49, 51, 54, 60, 61, 62 and 63 against the same renders, and found no errors.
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
