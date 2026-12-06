# The book

A popular-science book about nep-process, written in English:
simulation and method (Part I), artificial life from von Neumann to the
present (Part II), the model's world and the real world it is built on
(Part III), and how the world was built: non-linear iteration and working
with AI (Part IV). The outline is in `OUTLINE.md`.

## Principles

- **What became.** The book describes the model as it is, not the chronicle
  of its changes. History appears only where it explains a choice; the odd
  dead end has its place. `KRONIKA.md` is raw material, not a template.
- **A journey of learning.** Each part of the model is described together
  with an informed account of how the corresponding phenomenon works in
  nature.
- **Popular science, not documentation.** Central formulas may appear in the
  running text, sparingly. The model's full description lives in `docs/`.
- **Drafts and the author's voice.** Chapter drafts are lifted from the
  model's documents, code and sources (via `material/`); the author reworks
  them into his own voice. Chapter 28 (working with AI) is the author's own.
- **As of.** The model changes while the book is written. Each chapter marks
  the patch it describes (`\asof{…}`); the status words of the model's
  documents (Built, Measured, Decided, Proposed, Falsified) follow into the
  book in the heading of each model box.

## Format and typography

- **Page:** 215 × 260 mm (8.5 × 10.25 in), two columns of 85 mm with an 8 mm
  gap, 9 pt type (about 60 characters per line). Changing the trim size later touches only the `geometry`
  line in `book.tex`.
- **In the model.** The recurring passages that describe how the model builds
  what the surrounding text describes in nature stand in their own
  environment, a lightly tinted green box with a rule on the left:

      \begin{inmodel}[Built]
      ...
      \end{inmodel}

  The optional argument is the status word (Built, Measured, Decided,
  Proposed, Falsified) and appears in the box heading. A reader can follow the
  natural history in the white text and the model in the boxes. Floats cannot
  stand inside a box: put figures just before or after it.
- **As of.** `\asof{0424}` right after `\chapter` puts the patch under the
  chapter title. `\status{Open}` marks a status in running text.
- **Figures and tables** take one column (`figure`, `\figplaceholder`) or both
  (`figure*`, `table*`, `\figplaceholderwide`). A two-column float can never
  appear on the page where it is defined, only at the top (or, with
  `dblfloatfix`, the bottom) of a later page, so define it a page or two
  before the text that refers to it. Final placement is tuned when the book
  is typeset for print.

## Layout

| path | contents |
|---|---|
| `book.tex` | main file: KOMA `scrbook`, LuaLaTeX, babel British English, biblatex/biber |
| `chapters/` | one `.tex` per chapter; `contents.tex` ties them together |
| `material/` | one `.md` per chapter (in Swedish): notes from the model's documents, code and sources; template in `material/README.md`; `contradictions.md` lists places where the documents lag behind the code |
| `references.bib` | **generated** from `refs/README.md` by `tools/refs_to_bib.py`; never edited by hand |
| `book-extra.bib` | sources only the book needs (mainly Part II) |
| `figures/` | finished figures included by the book |
| `figure-scripts/` | scripts that make the figures from `runs/` and the model's code, one per figure, named by figure id (`17-1-light-in-a-stand.py`) |
| `tools/` | `make_skeleton.py` (outline → chapter files), `refs_to_bib.py` |

## Building

    cd book && make          # latexmk -lualatex; the bib file is remade when refs/README.md changes
    make bib                 # only the bib file
    make clean               # remove build files

Everything needed is in TeX Live on the reference machine (lualatex, biber,
KOMA-Script). `\draftfalse` in `book.tex` hides working notes (`\note{…}`).

## Sources and citations

The key is the refs file name without extension: `\textcite{muller-2013}`,
`\parencite[table 5]{muller-2013}`. Sources that anchor something in the
model belong in `refs/` and `refs/README.md`, by the rule there; sources the
book alone needs go in `book-extra.bib`.

## Figures

Figures from the model are made by scripts, so that they can be remade when
the model changes. A script reads runs in `runs/` (not under version
control) or calls the model's own functions, and writes to `figures/`.
Sketches and schematics drawn by hand go straight into `figures/` with their
source (svg) beside them. Until a figure exists, the text uses
`\figplaceholder{id}{description}`. Images from the web client need a photo
mode without the HUD text; it can be done without code changes through
`webbprov.py --js`, hiding `#hud`, `#konv` and `#selftest`.

## Language

The book is in English. The material notes, commit messages and the rest of
the project remain in Swedish, as CLAUDE.md prescribes.
