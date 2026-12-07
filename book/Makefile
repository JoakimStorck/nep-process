.PHONY: book bib kallor figurer figurer-alla skeleton clean

book: references.bib kallor figurer
	latexmk -lualatex -interaction=nonstopmode -halt-on-error book.tex
	@# Indexet läses ur den satta boken; ändras det sätts boken en gång till.
	@python3 tools/gor_index.py; s=$$?; \
	if [ $$s -eq 3 ]; then \
	  latexmk -g -lualatex -interaction=nonstopmode -halt-on-error book.tex; \
	elif [ $$s -ne 0 ]; then exit $$s; fi

references.bib: ../refs/README.md tools/refs_to_bib.py
	python3 tools/refs_to_bib.py

# Källornas läge: skriver KALLOR.md och kallstatus.tex ur kallor.tsv,
# bib-filerna, kapitlen och filerna i ../refs/.
kallor: references.bib
	python3 tools/kallstatus.py

# Figurerna ur figure-scripts/ (byggprodukter, ignoreras av git): bara de
# inaktuella ritas om. `make figurer-alla` ritar allt.
figurer:
	python3 tools/rita_figurer.py

figurer-alla:
	python3 tools/rita_figurer.py --alla

bib:
	python3 tools/refs_to_bib.py

skeleton:
	python3 tools/make_skeleton.py

clean:
	latexmk -C book.tex
	rm -f book.bbl book.run.xml book.ind book.idxmap chapters/*.aux
