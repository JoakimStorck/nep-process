# Style guide for chapter drafts

Drafts are written from the material notes (`material/NN-….md`, in Swedish)
and the model's documents, and then reworked by the author into his own
voice. The reference chapters for depth and tone are
`chapters/15-water.tex` and `chapters/14-climate.tex`: read one before
writing.

## Voice and reader

- British English. Popular science for an educated, curious reader who is not
  a biologist, geologist or programmer: a reader of *New Scientist* or a
  good natural-history book.
- Calm, precise, narrative. Concrete images and real numbers; no hype, no
  jokes for their own sake, no rhetorical questions in series.
- Name the people behind the findings and say what they did ("In 1953 two
  Japanese botanists ... carried a light meter down through meadows").
- The book describes the model **as it is**. History appears only where it
  explains why something is as it is; the odd dead end is welcome when it
  teaches something. Never a chronicle of patches.
- Be honest about what is missing or uncertain, briefly and without
  apology.

## Language

*Proposed 6 December 2026, drawn from how the drafts are written; the author
decides. Where a rule here and the author's own text disagree, the author's
text wins and the rule is changed.*

### Spelling and usage

- British spelling with **-ise** (organise, colonise, recognise), *metre*,
  *colour*, *grey*, *programme* (but a computer *program*), *modelling*,
  *per cent* in two words and never the sign in running text.
- Single quotation marks are not used; quotations stand in double marks
  (` ``…'' `), with the full stop outside unless it belongs to the quotation.
  A quotation is word for word from a source that has been read.
- The dash is the unspaced em dash (`---`) for an aside---like this---and
  the en dash (`--`) for ranges and pairs: 2--3 per cent, the
  Lotka--Volterra equations. At most one pair of dashes in a sentence.
- No serial comma, except where a list would otherwise be misread.
- *That* for a clause that defines, *which* after a comma for one that adds.
- Numbers one to ten in words when they count things, figures when they
  measure (three plants, 3 metres). Decimal point, never comma. Always a
  unit, and the same unit for the same quantity throughout the book.
- Species by English name; the Latin name once, in italics, at first
  mention, if it matters.

### Sentences

- Plain declarative sentences, the main clause first. The drafts run at
  about twenty words a sentence; a paragraph should mix shorter ones in.
  Break a sentence that needs two semicolons.
- Active voice with the real agent as subject: *water runs downhill*, *the
  model moves a tenth of the surplus each day*, *Monsi and Saeki carried a
  light meter*. The passive only when the agent does not matter.
- One idea a paragraph, and the paragraph's first sentence says what it is
  about. No summary sentence at the end that repeats the paragraph.
- A technical term is explained where it first appears and set in
  `\emph{…}` there, once. After that the same word is used every time:
  do not vary terms for elegance (not *leaf area index*, then *foliage
  density*, then *canopy cover*).
- No sentence that only announces the next ("Let us now turn to…"), no
  rhetorical questions in a row, no exclamation marks.

### Tense and person

- **Nature** in the present: *a plant opens its stomata*.
- **History** in the past, with the year and the person: *in 1855 Pratt
  worked out*.
- **The model as it is** in the present: *each cell holds*. **What was
  measured** in the past, with the run it came from: *over 150 years the
  share fell to*.
- **The reader** is not addressed as *you* except in a thought experiment
  (*stand on a hill thirty metres high*). The impersonal *one* is kept
  rare.
- **The author** is *I*, in the foreword and wherever the building of the
  model is told: what was tried, what failed, what surprised. That is where
  the book gets its personal voice. *We* means the author and the reader
  following an argument together, never a team. *(To be settled with the
  author: the drafts are almost wholly impersonal today.)*

### Nature and model kept apart

- A sentence is about the world or about the model, and the reader must
  never wonder which. Outside the boxes, anything about the model says so:
  *the model's plants*, *in the model*.
- Animals and plants in the model do things; they do not want, know or
  decide unless the text has said what that means in the mechanism.
  *The animal moves towards the herd* rather than *the animal feels
  lonely*, except where the model has a quantity by that name and the text
  has introduced it.
- Claims are graded by what carries them: *is* for what is measured and
  sourced, *is thought to* or *the evidence suggests* where the sources
  disagree, *in the model* for what only the model shows. One hedge a
  claim, never two.

### Words to avoid

- Emphasis that adds nothing: *very*, *really*, *quite*, *extremely*,
  *incredibly*, *simply*, *obviously*, *of course*, *it is important to
  note that*, *interestingly*.
- Hype: *revolutionary*, *groundbreaking*, *stunning*, *powerful*,
  *cutting-edge*.
- Programmer's words in running text: *implement*, *parameter* (say what
  the number is), *output*, *run-time*, *array*, except in Part I where they
  are the subject and are explained.
- Vague quantities where a number exists: *a lot*, *huge*, *tiny*,
  *significant* (keep it for statistics).

### English written by a Swede

Things worth a second look, because Swedish pulls the other way:

- **False friends:** *eventually* (till slut, not eventuellt), *actual*
  (verklig, not aktuell), *control* (styra, not kontrollera = *check*),
  *consequent* (not konsekvent = *consistent*), *fabric* (not fabrik),
  *sympathetic*, *overtake*.
- **Prepositions:** *different from*, *depend on*, *consist of*, *at a
  rate*, *on a scale*, *in the 1970s*, *for forty years* (not *since*
  forty years).
- **Articles:** abstract and mass nouns take none in English (*evolution
  works on variation*, *nature*, *life*, *society*), where Swedish often
  has the definite form.
- **Tense:** *I have wanted this since I was ten* (still true) against *I
  wanted it then* (over). No present for the future (*I will show*, not *I
  show later*).
- **Sentence joins:** two main clauses take *and*, a semicolon or a full
  stop, not a comma. A *because*-clause is not a sentence of its own.
- **Word order:** the adverb before the main verb (*it often rains*), and
  no verb-second after an opening phrase (*In 1953 two botanists
  carried…*).
- **Compounds:** English writes most of them apart or hyphenates before a
  noun (*leaf area index*, *a two-column page*).
- **Register:** contractions (*didn't*, *it's*) belong to the foreword and
  the personal passages, not to the exposition.

## Shape of a chapter

1. `\chapter{…}` followed by `\asof{0424}` (the patch the chapter describes).
2. An opening of one or two paragraphs: a scene or a question, and what the
   reader will understand by the end.
3. Sections as in the skeleton (headings may be adjusted slightly). In each:
   - **Nature first.** How the phenomenon or process works in the real
     world: mechanism, orders of magnitude, classic findings and the people
     behind them. This is the journey of learning; give it room.
   - **Then the model**, inside the box:

         \begin{inmodel}[Built]
         ...
         \end{inmodel}

     The optional argument is the status word from the model's documents
     (Built, Measured, Decided, Proposed, Falsified). The box says what the
     model does in words: what is state, what is computed, at what rhythm,
     what it gives. Measured outcomes and the comparison with reality may go
     in the box. The model's **liberties** (simplifications, calibrated or
     chosen numbers, conventions) belong at the end of the box or right
     after it, plainly stated.
   - Figures go **just before or after a box, never inside it** (floats
     cannot stand in a box).
4. Optionally a short closing section that places the chapter in the whole.

## Formulas, numbers, code

- At most one or two displayed formulas per chapter, and only the central
  ones. Everything else in words.
- Numbers in running text with units in words or plain symbols ("about 0.5",
  "200 kilograms of water per kilogram", "2--3 per cent", "20\,°C").
  Thousands with a thin space: `1\,500`.
- No code identifiers, file names, function names or patch numbers in the
  running text. (The book is not documentation; a rare `\code{...}` is
  allowed where the name itself matters.)

## Sources

- Cite with biblatex: `\textcite{key}` or `\parencite[table~5]{key}`,
  `\parencite[p.~553]{key}`, `\parencite[eq.~1]{key}`. The key is the refs
  file name without extension (`muller-2013`). **Only keys that exist in
  `references.bib` or `book-extra.bib`.**
- A claim without a source: write it if it is standard knowledge and mark
  it `\note{source needed: …}`. Never invent a citation key or
  bibliographic detail.
- A source is not checked until its full text lies in `refs/` and the
  passage has been read against it; until then it carries a mark in the
  draft. The procedure is in `README.md` under *Collecting and checking
  sources*.
- Say what a source did and found, with the number and where it stands
  (page, table, equation). Do not attribute to a source what was computed
  from it: write that it follows from the source's figures, and mark the
  calculation with a `\note`.
- The material notes mark general knowledge as "[allmän kunskap — källa
  behövs]"; carry that over as `\note{source needed}`.

## Figures and tables

- Placeholders until the figure exists:
  `\figplaceholder{NN-k}{caption}` for one column,
  `\figplaceholderwide{NN-k}{caption}` for both columns (maps, flowcharts,
  wide diagrams). Use the figure ids and descriptions from the material's
  figure table; pick 4--7 per chapter, the ones that teach most.
- A two-column float (`\figplaceholderwide`, `table*`) never appears on the
  page where it is defined: put it a page or two of text **before** the
  passage that refers to it, not at the end of the chapter.
- Tables: `booktabs`, `\footnotesize`; a narrow table in one column
  (`table`), a wide one in both (`table*`).

## Cross-references

Chapters are labelled `ch:` plus the file name without number:
`\ref{ch:planet-and-landscape}`, `ch:climate`, `ch:water`, `ch:nutrients`,
`ch:plants-and-light`, `ch:plant-form`, `ch:plant-lives`, `ch:animal-body`,
`ch:animal-form`, `ch:senses-and-decisions`, `ch:day-and-herd`,
`ch:population`, `ch:image`, `ch:what-is-missing`; Part I: `ch:why-simulate`,
`ch:simulation-and-games`, `ch:space-and-time`, `ch:organisms-as-data`,
`ch:knowing-it-is-right`, `ch:mechanism-and-source`; Part IV:
`ch:iteration`, `ch:working-with-ai`. Write "Chapter~\ref{ch:water}".

## Length

Length is not a constraint for now (the author's decision, 6 December
2026): chapters are deepened first, and the book is cut afterwards if it
needs it. The word budgets in OUTLINE.md are a first sketch, not a limit.
When something must go, cut detail before cutting nature: the comparison
with the real world is the point.

## Working notes

`\note{…}` for anything the author must check or decide: missing sources,
numbers that need a fresh measurement, contradictions between the material
and the code. They show in red in drafts and vanish in print.
