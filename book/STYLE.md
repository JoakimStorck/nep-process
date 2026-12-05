# Style guide for chapter drafts

Drafts are written from the material notes (`material/NN-….md`, in Swedish)
and the model's documents, and then reworked by the author into his own
voice. The reference chapter is `chapters/17-plants-and-light.tex`: read it
before writing.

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
  `references.bib`** — check with `grep -c '{key,' references.bib`.
- A claim not backed by a source in `refs/`: write it if it is standard
  knowledge and mark it `\note{source needed: …}`. Never invent a citation
  key or bibliographic detail.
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

The book aims at 150–160 pages in its two-column format, about 70 000
words. Each chapter has a word budget (see OUTLINE.md); keep within ±10 %.
Cut detail before cutting nature: the comparison with the real world is the
point.

## Working notes

`\note{…}` for anything the author must check or decide: missing sources,
numbers that need a fresh measurement, contradictions between the material
and the code. They show in red in drafts and vanish in print.
