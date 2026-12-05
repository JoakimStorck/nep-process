.PHONY: bok bib skelett rent

bok: litteratur.bib
	latexmk -lualatex -interaction=nonstopmode -halt-on-error bok.tex

litteratur.bib: ../refs/README.md verktyg/refs_till_bib.py
	python3 verktyg/refs_till_bib.py

bib:
	python3 verktyg/refs_till_bib.py

skelett:
	python3 verktyg/skapa_skelett.py

rent:
	latexmk -C bok.tex
	rm -f bok.bbl bok.run.xml
