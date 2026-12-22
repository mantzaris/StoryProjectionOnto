#!/bin/sh
# Self-contained poster build. The existing slide and transcript builds are separate.
set -eu
cd "$(dirname "$0")"
out=.build/poster
mkdir -p "$out/tmp"
export LC_ALL=C TZ=UTC SOURCE_DATE_EPOCH=1797897600 FORCE_SOURCE_DATE=1
export TMPDIR="$PWD/$out/tmp" TEXMFOUTPUT="$PWD/$out"
export TEXMFVAR="$PWD/$out/texmf-var" TEXMFCONFIG="$PWD/$out/texmf-config"
for program in pdflatex pdfinfo pdffonts pdftotext pdftoppm; do
  command -v "$program" >/dev/null || { echo "Missing $program" >&2; exit 1; }
done
for pass in 1 2; do
  pdflatex -no-shell-escape -file-line-error -halt-on-error -interaction=nonstopmode \
    -output-directory="$out" Poster_82.tex > "$out/pass$pass.txt" 2>&1 ||
    { tail -n 42 "$out/pass$pass.txt" >&2; exit 1; }
done
pdf="$out/Poster_82.pdf"
log="$out/Poster_82.log"
if grep -E 'Overfull|pdfTeX warning|Missing character|undefined references|undefined citations|LaTeX (Font )?Warning|Rerun to get' "$log"; then
  echo "Check $log before using the PDF." >&2
  exit 1
fi
pdfinfo "$pdf" > "$out/pdfinfo.txt"
pdffonts "$pdf" > "$out/fonts.txt"
pdftotext -layout "$pdf" "$out/poster.txt"
awk '/^Pages:/ {p=$2} /^Page size:/ {w=$3*25.4/72; h=$5*25.4/72}
     /^Page rot:/ {r=$3}
     END {if(p!=1 || w<840.98 || w>841.02 || h<1188.98 || h>1189.02 || r!=0) exit 1}' \
  "$out/pdfinfo.txt" || { echo 'Expected one unrotated A0 portrait page.' >&2; exit 1; }
awk 'NR>2 && NF && ($(NF-4)!="yes" || /Type 3/) {exit 1} END {if (NR<3) exit 1}' \
  "$out/fonts.txt" || { echo 'A font is missing or unsuitable for print.' >&2; exit 1; }
grep -q 'Alexander V. Mantzaris' "$out/poster.txt"
bytes=$(wc -c < "$pdf")
test "$bytes" -lt 10000000 || { echo 'Poster exceeds 10 MB.' >&2; exit 1; }
pdftoppm -png -singlefile -scale-to 5200 "$pdf" "$out/Poster_82_preview"
cp "$pdf" Poster_82.pdf
cp "$out/Poster_82_preview.png" Poster_82_preview.png
printf 'Poster_82.pdf, %s bytes, one A0 portrait page. Wrote Poster_82_preview.png.\n' "$bytes"
