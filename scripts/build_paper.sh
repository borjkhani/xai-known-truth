#!/bin/bash
# Build the paper (paper/main.tex) from the repository root; the PDF is written to paper/main.pdf.
set -e
cd "$(dirname "$0")/.."
for pass in 1 2; do pdflatex -no-shell-escape -interaction=nonstopmode -output-directory paper paper/main.tex >/dev/null || true
  [ $pass = 1 ] && bibtex paper/main >/dev/null; done
pdflatex -no-shell-escape -interaction=nonstopmode -output-directory paper paper/main.tex | grep "Output written"
rm -f paper/main.{aux,log,out,blg,bbl}
