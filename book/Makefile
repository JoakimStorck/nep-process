.PHONY: book bib kallor skeleton clean

book: references.bib kallor
	latexmk -lualatex -interaction=nonstopmode -halt-on-error book.tex

references.bib: ../refs/README.md tools/refs_to_bib.py
	python3 tools/refs_to_bib.py

# Källornas läge: skriver KALLOR.md och kallstatus.tex ur kallor.tsv,
# bib-filerna, kapitlen och filerna i ../refs/.
kallor: references.bib
	python3 tools/kallstatus.py

bib:
	python3 tools/refs_to_bib.py

skeleton:
	python3 tools/make_skeleton.py

clean:
	latexmk -C book.tex
	rm -f book.bbl book.run.xml chapters/*.aux
