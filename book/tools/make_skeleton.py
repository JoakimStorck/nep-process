"""Create the book skeleton: one file per chapter, the contents file and OUTLINE.md.

Run from book/:  python3 tools/make_skeleton.py

Existing chapter files are never overwritten; chapters/contents.tex and
OUTLINE.md are rewritten. Change the structure here and run again, or edit
the files by hand and leave this script alone.

Each chapter has a working file in chapters/ (the book's text) and a material
file in material/ with the same name (notes compiled from the model's
documents, code and sources; in Swedish).
"""
import os

PARTS = [
    ("Simulating a World", [
        ("01-why-simulate", "Why Simulate a World", [
            "Models and reality", "Mechanism and pattern",
            "What a simulation can show, and what it cannot",
            "This world in brief"]),
        ("02-simulation-and-games", "A Simulation Is Not a Game", [
            "The game world serves the player", "Conservation instead of budgets",
            "Nothing comes from nothing", "Fixed time and frame time",
            "The image as an instrument", "Where simulations and games meet"]),
        ("03-space-and-time", "Space and Time", [
            "The cell and the scale", "Ticks and rhythms", "Time-step invariance",
            "The boundary: a window onto a larger world"]),
        ("04-organisms-as-data", "Organisms as Data", [
            "One ontology for plants and animals", "Columns instead of objects",
            "Identity and place", "Neighbourhoods and local perception",
            "Computing fast: reference path and kernel", "Where the time goes"]),
        ("05-knowing-it-is-right", "Knowing That It Is Right", [
            "Bookkeeping: what must not vanish", "Invariants",
            "Determinism and seeds", "The bit-identical trajectory",
            "Noise, transients and statistics"]),
        ("06-mechanism-and-source", "Mechanism, Source and Licence", [
            "Mechanism before heuristic", "Numbers from the literature",
            "Derived, calibrated and chosen",
            "Built, measured, decided, proposed, falsified",
            "The model's liberties"]),
    ]),
    ("Artificial Life", [
        ("07-automata", "Machines That Make Themselves", [
            "Von Neumann's automaton", "Cellular automata and Conway's Life",
            "Langton and life at the edge of chaos"]),
        ("08-evolution-in-silico", "Evolution in the Computer", [
            "Genetic algorithms", "Biomorphs", "Tierra and Avida"]),
        ("09-bodies-and-flocks", "Bodies, Brains and Flocks", [
            "Braitenberg's vehicles", "Boids", "Evolved creatures",
            "Neuroevolution"]),
        ("10-ecology-in-silico", "Ecology in the Computer", [
            "From equations to individuals", "Daisyworld",
            "Sugarscape and agent-based societies",
            "Forest gap models and vegetation models",
            "ODD: describing a model"]),
        ("11-games", "The Games", [
            "Simulated planets", "Creatures to care for",
            "Evolution as a game mechanic"]),
        ("12-open-questions", "Open Questions", [
            "Open-ended evolution", "Continuous worlds",
            "What the field is looking for today"]),
    ]),
    ("The World As It Is", [
        ("13-planet-and-landscape", "The Planet and the Landscape", [
            "A piece of a planet", "The crust and the sea",
            "The roughness of the land", "Water carves the land"]),
        ("14-climate", "Climate", [
            "The sun and the seasons", "Temperature", "Rain",
            "The thirst of the air"]),
        ("15-water", "Water", [
            "Soil water", "Evaporation and transpiration", "Groundwater",
            "Streams, lakes and the sea", "Why water is solved at equilibrium"]),
        ("16-nutrients", "Nutrients", [
            "Rock weathers", "Nitrogen from the air", "Litter and decomposers",
            "The chemistry of plants and animals", "The road to the sea"]),
        ("17-plants-and-light", "Plants and Light", [
            "What a plant is in the model", "Light in a stand",
            "Photosynthesis and respiration", "Water against carbon",
            "The carbon store"]),
        ("18-plant-form", "The Shape of a Plant", [
            "Root or shoot", "Height as an arms race", "The stem as a column",
            "The plant as its shoots"]),
        ("19-plant-lives", "The Lives and Deaths of Plants", [
            "Growth and the law of the minimum", "The seed: size against number",
            "Dispersal and establishment", "Starvation and rot",
            "Strategies that emerge"]),
        ("20-animal-body", "The Animal Body", [
            "Energy and nitrogen", "What a body is made of", "Food and the gut",
            "The cost of living", "Reserves, starvation and growth",
            "Pregnancy and suckling", "Ageing without a clock"]),
        ("21-animal-form", "The Shape of an Animal", [
            "Measures from mass", "Mouth and reach", "Legs and speed",
            "The template"]),
        ("22-senses-and-decisions", "Senses and Decisions", [
            "What an animal sees", "Sight obstructed", "The call", "Memory",
            "The network and the ladder of needs", "Movement"]),
        ("23-day-and-herd", "The Day and the Herd", [
            "Sleep", "The herd", "Company as a need"]),
        ("24-population", "The Population", [
            "Inheritance", "Two sexes", "Reproduction as capital",
            "Fighting, rank and giving way", "Predator and prey",
            "Boom and bust", "Immigration across the boundary"]),
        ("25-image", "The Image", [
            "Seeing a model", "Near, middle and far", "Light and air",
            "The conventions"]),
        ("26-what-is-missing", "What Is Still Missing", [
            "Soil that owns something", "Regulating the fauna",
            "What the model leaves out on purpose", "An idea: the Maiar"]),
    ]),
    ("Building a World", [
        ("27-iteration", "Iteration", [
            "Plans and what happened", "The missing mechanism",
            "Documents as memory", "Measuring before building"]),
        ("28-working-with-ai", "Working with AI", []),
    ]),
]
APPENDICES = [("A-timeline", "Timeline"),
              ("B-quantities", "Quantities, Units and Terms")]


def chapter_text(name, title, sections):
    lines = [f"% {title}. Material: material/{name}.md",
             f"\\chapter{{{title}}}\\label{{ch:{name[3:]}}}", ""]
    for s in sections:
        lines += [f"\\section{{{s}}}", "% (text)", ""]
    return "\n".join(lines) + "\n"


def main():
    os.makedirs("chapters", exist_ok=True)
    inc = []
    md = ["# Outline", "",
          "Generated by `tools/make_skeleton.py`. Each chapter has a text file in",
          "`chapters/` and a material file in `material/`.", ""]
    for part, chapters in PARTS:
        inc.append(f"\\part{{{part}}}")
        md += [f"## {part}", ""]
        for name, title, sections in chapters:
            p = os.path.join("chapters", name + ".tex")
            if not os.path.exists(p):
                with open(p, "w") as f:
                    f.write(chapter_text(name, title, sections))
            inc.append(f"\\include{{chapters/{name}}}")
            md.append(f"- **{name[:2]} {title}**")
            md += [f"  - {s}" for s in sections]
        md.append("")
    inc.append("\\appendix")
    md += ["## Appendices", ""]
    for name, title in APPENDICES:
        p = os.path.join("chapters", name + ".tex")
        if not os.path.exists(p):
            with open(p, "w") as f:
                f.write(f"% {title}. Material: material/{name}.md\n"
                        f"\\chapter{{{title}}}\\label{{app:{name[2:]}}}\n% (text)\n")
        inc.append(f"\\include{{chapters/{name}}}")
        md.append(f"- **{name[0]} {title}**")
    with open(os.path.join("chapters", "contents.tex"), "w") as f:
        f.write("% Generated by tools/make_skeleton.py\n" + "\n".join(inc) + "\n")
    with open("OUTLINE.md", "w") as f:
        f.write("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
