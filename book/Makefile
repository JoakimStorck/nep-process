.PHONY: book bib skeleton clean

book: references.bib
	latexmk -lualatex -interaction=nonstopmode -halt-on-error book.tex

references.bib: ../refs/README.md tools/refs_to_bib.py
	python3 tools/refs_to_bib.py

bib:
	python3 tools/refs_to_bib.py

skeleton:
	python3 tools/make_skeleton.py

clean:
	latexmk -C book.tex
	rm -f book.bbl book.run.xml chapters/*.aux
