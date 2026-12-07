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
| `figure-scripts/` | scripts that make the figures from `runs/` and the model's code, one per figure, named by figure id (`14-10-et0-och-regn.py` → `figures/14-10.pdf`); `stil.py` holds the shared style, `varldar.py` the shared model objects |
| `figure-data/` | tables the figures read that the model does not hold, each with its provenance |
| `tools/` | `make_skeleton.py` (outline → chapter files), `refs_to_bib.py`, `kallstatus.py` (the state of the sources) |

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

### Collecting and checking sources

A source the book cites is collected and checked by the same rule as the
model's: the full text lies in `refs/`, named after its key, and the passage
that cites it has been read against it. Three files keep track:

| file | role |
|---|---|
| `kallor.tsv` | **owner** of the reading level and the review date for each entry in `book-extra.bib`; edited by hand or by a source pass |
| `KALLOR.md` | **generated**: what is cited where, what is on file, what remains to fetch and check, with links |
| `kallstatus.tex` | **generated**: the marks in the draft |

Whether a full text exists is decided by the files themselves:
`refs/<key>.pdf` (or `.txt`) is a source that has been taken in;
`refs/inkommande/<key>.pdf` is one that has been fetched but not gone
through. `make` runs `tools/kallstatus.py`, which rewrites the two generated
files.

In the draft every citation and every entry in the list of references
carries a mark until the source is checked: † no full text on file, ‡ on
file but not checked. Set `\kallmarkenfalse` in `book.tex` for a build
without them.

The steps for one source:

1. **Found.** A source pass adds the entry to `book-extra.bib` with
   `verifiedat`, and a row in `kallor.tsv` with what was actually read
   (`fulltext`, `hamtverktyg`, `sammanfattning` or `post`). The pass saves
   every full text it reads to `refs/inkommande/`. Mark: † or ‡.
2. **Fetched.** Sources behind a paywall are fetched by the author and put
   in `refs/inkommande/`. `KALLOR.md` lists them with links, those that
   carry most first.
3. **Checked.** The passages that cite the source are read against the file:
   numbers with page, table or equation, quotations word for word. The file
   moves to `refs/`, the source gets its row in `refs/README.md`, and the
   date goes in the `granskad` column of `kallor.tsv`. The mark disappears.
4. **Not obtainable.** The passage is rewritten to say through whom the
   source is known, or the claim is struck.

A number or a quotation must not go to print with a mark on it.

## Figures

Figures from the model are made by scripts, so that they can be remade when
the model changes. A script reads runs in `runs/` (not under version
control) or calls the model's own functions, and writes to `figures/`.
A script calls the model's functions rather than copying its formulas, so
the figure follows the code: where a formula lives inside a method, the
script calls the method on a bare object with the fields it reads.
Such objects that several scripts share live in `varldar.py` (the world
without terrain, and the decomposers' climate factor). Data that a figure
needs and the model does not hold, such as the sleep compilation of figure
23-3, lie in `figure-data/` with their provenance in its README.

The PDF files are build products (`*.pdf` is ignored by git); the scripts
are the source. `make` runs `tools/rita_figurer.py`, which redraws a figure
when its PDF is missing or older than its script, the shared helpers
(`stil.py`, `varldar.py`: every script without a figure id) or any of the
model's modules (`make figurer-alla` redraws all). The scripts run at the
lowest priority, so a timed run is not disturbed. In a chapter a scripted
figure is `\figscript{id}{caption}` (`\figscriptwide` for both columns): it
includes `figures/<id>.pdf` and falls back to the placeholder frame while
the file is missing.

`stil.py` sets the format: 85 mm for one column, 178 mm for both, Latin
Modern Sans at 7 pt. The colours have roles: the model in the book's model
green, sources and measurements in near-black (as points where they are
data), a second and third series in blue and ochre, and grey for guides.
The pairs were checked for colour blindness (Machado 2009, distance in
OKLab). Identity never rests on colour alone: curves are labelled where
they are drawn.
Sketches and schematics drawn by hand go straight into `figures/` with their
source (svg) beside them. Until a figure exists, the text uses
`\figplaceholder{id}{description}`. Images from the web client need a photo
mode without the HUD text; it can be done without code changes through
`webbprov.py --js`, hiding `#hud`, `#konv` and `#selftest`.

## Language

The book is in English. The material notes, commit messages and the rest of
the project remain in Swedish, as CLAUDE.md prescribes.

## Back-references and index

The reference list ends each entry with the pages on which the source is
cited (`backref` in biblatex; the numbers are links). This is for
cross-reading: from a source to every place that leans on it.

The index is built from a word list, `indexwords.txt`, not from `\index`
marks in the chapters. `tools/gor_index.py` searches the typeset pages of
`book.pdf` (main text only, headers and footers cropped) for each word and
writes `book.ind`; `make` then sets the book once more. The format of the
list is described at the top of the script:

    word                         entry = the word
    word -> main!sub             grouped under a main entry
    word; variant -> main!sub    several search forms for one entry
    main => other entry          a "see" reference

`python3 tools/gor_index.py --kontroll` lists the number of pages per entry
and the words that found nothing.

