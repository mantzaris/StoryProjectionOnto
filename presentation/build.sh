#!/bin/sh
# Offline, deterministic build. Always refresh the audience deck before the article.
set -eu
cd "$(dirname "$0")"
export SOURCE_DATE_EPOCH=1797897600 FORCE_SOURCE_DATE=1 TZ=UTC LC_ALL=C
mkdir -p .build/tmp
export TMPDIR="$PWD/.build/tmp" TEXMFOUTPUT="$PWD/.build"
export TEXMFVAR="$PWD/.build/texmf-var" TEXMFCONFIG="$PWD/.build/texmf-config"
for tool in pdflatex biber; do
  command -v "$tool" >/dev/null || { echo "Missing $tool" >&2; exit 1; }
done
tex_pass() {
  # Job name, input file, pass number
  pdflatex -no-shell-escape -halt-on-error -interaction=nonstopmode -file-line-error \
    -output-directory=.build -jobname="$1" "$2" > ".build/$1-pass$3.txt" 2>&1 ||
    { tail -n 50 ".build/$1-pass$3.txt" >&2; exit 1; }
}
publish_pdf() {
  log=".build/$1.log"
  if grep -E 'Overfull|pdfTeX warning|undefined (references|citations)|Citation .* undefined|Reference .* undefined|Label\(s\) may have changed|Please .*run Biber|Missing character|LaTeX Font Warning' "$log"; then
    echo "Check $log before presenting." >&2
    exit 1
  fi
  grep -Eq "Output written on .*$1\.pdf \(21 pages[,)]" "$log" ||
    { echo "Expected exactly 21 pages in $1.pdf. See $log." >&2; exit 1; }
  cp ".build/$1.pdf" "$1.pdf"
  echo "Wrote $1.pdf (21 pages)."
}

deck=Mantzaris_82
tex_pass "$deck" main.tex 1
cp references.bib .build/references.bib
biber --input-directory=.build --output-directory=.build "$deck" > .build/biber.txt 2>&1 ||
  { cat .build/biber.txt >&2; exit 1; }
tex_pass "$deck" main.tex 2
tex_pass "$deck" main.tex 3
publish_pdf "$deck"

# Each article page imports its corresponding page from the PDF just built.
tex_pass Transcript_82 Transcript_82.tex 1
tex_pass Transcript_82 Transcript_82.tex 2
publish_pdf Transcript_82
