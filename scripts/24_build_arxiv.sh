#!/bin/bash
# arXiv source package from the Overleaf main_v5.tex: only the figures used, file names without version suffixes,
# a matching .bbl, \pdfoutput=1.
set -e
SRC=${1:-manuscript/overleaf_v5}; OUT=/tmp/arxiv_v5; rm -rf $OUT; mkdir -p $OUT/figures
{ echo '\pdfoutput=1'; sed -e 's/fig_rg_curves_v42/fig_rg_curves/; s/fig_frontier_v42/fig_frontier/; s/pipeline_v5/pipeline/; s/\\bibliography{refs_v4}/\\bibliography{refs}/' $SRC/main_v5.tex; } > $OUT/main.tex
cp $SRC/refs_v4.bib $OUT/refs.bib
for f in $(grep -o 'figures/[A-Za-z0-9_]*\.png' $SRC/main_v5.tex | sort -u); do
  g=$(echo $f | sed 's/_v42\././; s/pipeline_v5/pipeline/'); cp $SRC/$f $OUT/$g; done
cd $OUT && pdflatex -no-shell-escape -interaction=nonstopmode main.tex >/dev/null; bibtex main >/dev/null; pdflatex -no-shell-escape -interaction=nonstopmode main.tex >/dev/null; pdflatex -no-shell-escape -interaction=nonstopmode main.tex >/dev/null; pdflatex -no-shell-escape -interaction=nonstopmode main.tex | grep "Output written"
echo "warnings:"; grep -E "undefined|Overfull|Rerun|same identifier" main.log || true
cp main.pdf /tmp/arxiv_main.pdf
rm -f main.aux main.log main.out main.blg main.pdf
ls -R $OUT
