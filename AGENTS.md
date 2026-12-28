# How this knowledge base is organized

This repo is the knowledge base for **Stanford CS312 — Deep Learning Alchemy (Fall 2026)**. It is read
by Cairn's in-extension AI chat, which starts at `INDEX.md`, fetches files over
raw.githubusercontent.com and follows relative markdown links.

The chat never reads this file. It is for whoever builds the KB, and Claude Code
loads it into every step of every build agent, so keep it to the rules every
lecture's build follows. The per-lecture record (licence notices, audit findings,
printed slips, which slides were rendered and why) goes in
[`BUILD_LOG.md`](BUILD_LOG.md); anything the chat needs goes in `INDEX.md`.

## Layout

| Path                | Contents                                                      |
| ------------------- | ------------------------------------------------------------- |
| `INDEX.md`          | Entry point. Course summary + annotated table of contents.    |
| `wiki/`             | Durable pages: one per lecture, plus cross-lecture topics.    |
| `raw/slides/`       | Full text of every slide, headed `## Slide N`.                |
| `raw/quizzes/`      | Quiz papers as text: every question, its options and scoring. |
| `raw/transcripts/`  | Copy-edited transcripts with `[MM:SS]` paragraph marks.       |
| `raw/transcripts/original/` | Verbatim captions. **Gitignored**, local reference only. |
| `raw/pdfs/`         | Downloaded decks. **Gitignored**; cite the canonical URL.     |
| `raw/images/`       | Rendered figure slides, if any. Linked from the pages using them. |
| `sources.md`        | Every course document by session, with canonical URLs (maintained by hand). |
| `LICENSE`, `LICENSE.md` | Licence terms; layers of authorship and image attribution. |
| `kb.json`           | Machine-readable coverage and provenance.                     |
| `TODO.md`           | Open work only. Finished runs move to `BUILD_LOG.md`.       |
| `BUILD_LOG.md`      | Finished runs, one section each. Not needed to answer questions. |

## Conventions

- **INDEX.md is the front door.** The chat reads it first on every conversation.
  Every wiki page must appear there with a one-line description of what it holds.
  An unindexed page is effectively invisible.
- **Relative links only** (`[gradient descent](gradient-descent.md)`,
  including images). Absolute GitHub URLs break when the repo is renamed or forked.
  Decks link to their canonical course-site URL, never to `raw/pdfs/`.
- **Cite everything.** Claims trace back to a transcript timestamp or a slide.
- **Never invent course content.** If the transcript is unclear at some point,
  say so on the page. Do not fill the gap from outside knowledge — the chat
  presents these pages as authoritative material from this course.
- **Prose over fragments.** The chat quotes these pages to learners; bullet
  fragments quote badly.
- **Math in LaTeX**: `$...$` inline, `$$...$$` displayed. Renders both in
  Cairn's chat and on github.com. Never inside a code fence — that shows the
  source instead of the formula. Define each symbol on first use, and follow the
  course's own notation rather than a tidier one, since the learner is comparing
  the page against the lecturer's board.
- **Transcripts keep notation as spoken.** Reconstructing it in LaTeX belongs in `wiki/`.
- **No bare dollar amounts** in any file: a dollar sign opens a math span. Write "0.50 dollars".
- **No `<` or `>` in inline math** (`\lt`, `\gt`), and a space after an underscore that follows `}` or `)`.
- **GitHub strips a backslash before punctuation in math**, so write `\thinspace`, `\cr` and `\ast` for `\,`, `\\` and `*`. Put this in the slide transcriber's prompt too.
- **Never rank lectures against each other**, and use names, not gendered pronouns, for staff.
- **Mark what a number depends on.** Losses here are specific to one run and one learning-rate
  grid, and the same configuration can appear with slightly different values on different slides.
  Quote the slide the number came from.

## Course materials

- The site is one page plus one page per quiz; everything it links to is on the same host, so the
  crawler downloads it. `sources.md` is a table kept by hand from the schedule: update "In this KB"
  when a session lands.
- The catalog numbers 18 recordings, counting quiz reviews, so **catalog position is not the
  lecture number** after position 2 (position 4 is Lecture 3). Name files by catalog position and
  put the course's own lecture number in the title.
- Quiz recordings pair with the quiz PDF and the answer-slides PDF, not with a lecture deck. The answer slides are the slide file
  (`raw/slides/NN-…`, images as for a deck); the quiz paper is typeset text, so transcribe it from its text layer into
  `raw/quizzes/NN-…`, reducing code diffs to the runs they launch. The wiki page quotes each question before its answer.
- If the site also publishes typeset solutions for a quiz, transcribe them into the same quiz file after each question: they carry the
  measured values the answer slides only plot. Name a quiz by its slides and paper; video titles can number it differently, so say so.
- A quiz may also have an interactive page on the site (`quiz-<name>.html`). Its script holds the answer key, half-credit options and a
  short explanation per question, often with measured values; transcribe them into the quiz file after each question, as for solutions.

## Transcripts

- Lecture 1's captions arrived punctuated, with `[INAUDIBLE]` tags and no speaker labels. For such
  captions, make the edit as a script of replacements anchored to a timestamp, each required to match
  exactly once, instead of retyping the lecture.
- Two instructors share a lecture. Add a speaker name only where the words make the speaker clear, and
  `*[Instructor]*` where they do not. Mark students with `*[Student question]*`.
- Check with `kb-checkers/check_transcript.py`; adjudicate every number it lists.

## Slides

- `slide_number_map.py` finds no printed numbers in Lecture 1's deck, and none is visible on its pages:
  slide N = PDF page N. Check this for each new deck.
- Render all pages once at 1400px and have the Sonnet transcriber read those PNGs, cropping charts and
  code from the PDF at higher zoom. The Opus parent then checks the chart and table pages against the
  same renders.
- **A PDF can hide part of a slide.** Animations export as their first frame, and shapes used to reveal a figure in class stay on
  top of it. If the site also has a `.pptx`, take the finished animation from it (`ppt/media/`, frames with ffmpeg; overlay the last frames on a copy of the PDF first and transcribe from that); if a page looks half
  empty, look at the image embedded in the PDF. Describe the full figure in the slide file, render it in place, and say so in both.
- **Check eye-read values against printed ones first.** An answer key's measured values, or a table of the same runs' means and maxima,
  checks a chart reading by arithmetic; spend the render audit on what nothing printed constrains.
  Where the embedded chart is a clean raster, measure the markers' pixel positions against the axis ticks with a script instead of reading by eye.
- **Check each axis by its tick spacing, not by its numbers.** Accuracy and loss axes in paper figures are often stretched or logarithmic although
  the labels look evenly stepped, and values interpolated as if linear come out wrong.
- Record a printed slip under its slide, and write the corrected form in `wiki/`, saying so.
- **One embedded image can serve several slides.** A wide figure is often placed on several pages, each showing a different part with the
  rest off the page (`get_image_rects` extends past the page). Describe only what each page shows, note any panel that never appears on
  a page, and render a crop that a later slide shows whole only once, on the slide that shows it whole.

## Images

- One image per rendered slide at `raw/images/NN-<slug>/slide-N.jpg` (or `.png`), 1400px wide, placed by
  `embed_slide_images.py`: under `## Slide N` in the slide file, and after the first block citing slide N in
  a wiki page. Then replace its default captions in `wiki/` with ones saying what to look at. The slide file gets no captions, so never run a
  caption replacement over it: a slide whose text starts with a bold line looks like one.
- Do not render text, code, equations or tables that the slide file reproduces exactly, staff
  photographs, QR codes, or the intermediate steps of an incremental build.
- Slide ranges ("slides 14–24") count as citations and pull in an image. Avoid them in coverage notes.
- The script cannot tell lectures apart. On a topic page citing more than one lecture, place images by hand.

| Lecture | Images | Notes |
| --- | --- | --- |
| 1 Intro | 22 of 64 pages | the motivation figures, the black-box diagram, the pipeline and pre-training diagrams, the default architecture, optimization and data slides, and every result chart |
| 2 Hyperparameters | 38 of 57 pages | every slide with a chart or diagram of its own; slide 9 shows the whole embedded heatmap |
| 3 Quiz 1 (Basics) review | 29 of 52 pages | every answer slide with a chart, photograph or diagram of its own; tables are transcribed, and crops of slides 18 and 36 are not rendered again |
| 4 Noisy quadratic model (course Lecture 3) | 30 of 50 pages | every slide with a chart or diagram of its own; eleven show a later frame of an animation, the last one except on slide 12 |
| 5 µP and Muon (course Lecture 4) | 16 of 49 pages | every slide with a chart or diagram of its own; tables and the constraint derivation are transcribed instead |
| 6 Quiz 2 (Optimization 1) review | 23 of 36 pages | every answer slide with a chart of its own; pasted question text and the table of slide 7 are transcribed |
| 7 Loss landscapes (course Lecture 5) | 38 of 65 pages | every slide with a chart or diagram of its own; the table and equations are transcribed, and slide 11 repeats a Lecture 2 chart |
| 8 Sharpness (course Lecture 6) | 37 of 70 pages | every slide with a chart or diagram of its own; 24 show the last frame of an animation; equations and tables are transcribed instead |
| 9 Quiz 3 (Optimization 2) review | 27 of 39 pages | every answer slide with a chart, schedule or answer sketches of its own; pasted question text, tables, an abstract and a paper's paragraph are transcribed |
| 10 Signal propagation (course Lecture 7) | 37 of 59 pages | every slide with a chart or diagram of its own; tables, equations and paper headings are transcribed; slides 12, 40 and 49 repeat other charts |
| 11 Time mixing (course Lecture 8) | 30 of 56 pages | every slide with a chart or diagram of its own; tables, equations and abstracts are transcribed; slides 3 and 4 repeat Lecture 7 figures |
| 12 Quiz 4 (Architecture 1) review | 26 of 41 pages | every answer slide with a chart, heatmap or diagram of its own; pasted question text, equations and a table are transcribed; slides 13, 16 and 36 repeat the figure before them, 19 is 20 without its ellipses, 34 shows two of 35's panels, and 2's figure is shown larger on 3 and 5 |
| 13 Depth vs. width (course Lecture 9) | 32 of 51 pages | every slide with a chart or diagram of its own; equations and abstracts are transcribed; slides 25, 39 and 42 repeat other figures |
| 14 Quiz 5 (Architecture 2) review | 25 of 43 pages | every answer slide with a chart or diagram of its own; pasted question text and tables are transcribed; slides 14-17 repeat 13's chart and 18 is 19 without the answer's additions |
| 15 Limited data and fine-tuning (course Lecture 10) | 39 of 116 pages | every slide with a chart, diagram or photograph of its own, each build shown once at its last step; equations and tables (including slide 101's) are transcribed |
| 16 Compression (course Lecture 11) | 30 of 104 pages | every slide with a chart or diagram of its own; equations and tables are transcribed; slides 45, 51, 56, 59, 67, 78 and 83 repeat figures of other recordings, and 6 and 87 are photographs of a person |
| 17 Quiz 6 (Generalization) review | 24 of 56 pages | every answer slide with a chart or diagram of its own; pasted question text and tables are transcribed; slides 26, 30 and 47 repeat charts, 3 is 4 without the answer's box, 5 repeats half of a Lecture 11 figure, and 49-54 build 55 |
| 18 Reinforcement learning (course Lecture 12) | 29 of 86 pages | every slide with a chart or diagram of its own; equations, a table and pasted paper excerpts are transcribed; slide 4 is 5 without highlights, 10 is a collage, 59 and 70 repeat other charts, and 18 and 81 are decorative |

## Provenance

- Record which model did which step. If the session's model changes partway through a lecture (a safeguard flag can hand a session to
  another model), say so in that lecture's files, in `kb.json` (`builtBy` and a caveat) and in `BUILD_LOG.md`, quoting the notice.

## Rebuilding

Built and updated by the `cairn-kb` skill. To add newly released lectures,
append entries to `TODO.md` and re-run the skill — it only does unchecked work.
The live GitHub math check is slow: split the `.md` files into about four lists and run `check_math.mjs <files> --github` on them in parallel.
`verify_kb.py` repeats that check serially when it finds `gh`; run it with `gh` off its PATH (and the real `python3`, not a pyenv shim) beside the four lists, and it does the rest in a second.
When a run is committed and pushed, move its `TODO.md` section verbatim to
`BUILD_LOG.md`, so `TODO.md` keeps only open work. Add here only a lesson
that applies to every lecture, stated in general form.
