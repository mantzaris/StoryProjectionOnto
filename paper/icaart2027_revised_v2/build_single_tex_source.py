"""Package one self-contained main TeX file and verify an isolated build."""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAIN = "ICAART2027_revised_v2"


def run(*args, cwd=None):
    return subprocess.check_output(args, cwd=cwd, text=True, stderr=subprocess.STDOUT)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    original_pdf = HERE / (MAIN + ".pdf")
    original_hash = sha(original_pdf)
    bibliography = HERE / "build" / (MAIN + ".bbl")
    if not bibliography.exists():
        raise RuntimeError("Run build.sh first to compile the current bibliography.")
    source = (HERE / (MAIN + ".tex")).read_text()
    source = source.replace(r"\input{generated/numbers}", (HERE / "generated/numbers.tex").read_text())
    source = source.replace(r"\input{figure_blocks}", "")
    definitions = (HERE / "figure_blocks.tex").read_text()
    figures = re.findall(r"\\newcommand\{\\(\w+)\}\{\s*(\\begin\{figure\*\}.*?\\end\{figure\*\})\s*\}", definitions, re.S)
    assert len(figures) == 3
    for name, figure in figures:
        assert source.count("\\" + name) == 1
        source = source.replace("\\" + name, figure)
    source = re.sub(r"\\input\{(tables/[^}]+)\}", lambda m: (HERE / (m[1] + ".tex")).read_text(), source)
    source = source.replace(r"\bibliographystyle{apalike}", "")
    source = source.replace(r"\bibliography{references}", bibliography.read_text())
    assert not re.search(r"\\(?:input|include|bibliography|bibliographystyle)\s*\{", source)
    assert source.count(r"\begin{document}") == source.count(r"\end{document}") == 1

    build = """#!/bin/sh
set -eu
cd "$(dirname "$0")"
export SOURCE_DATE_EPOCH=1794614400
export FORCE_SOURCE_DATE=1
mkdir -p build
for pass in 1 2 3 4; do
  pdflatex -no-shell-escape -interaction=nonstopmode -halt-on-error -output-directory=build ICAART2027_revised_v2.tex > "build/pass${pass}.log"
done
cp build/ICAART2027_revised_v2.pdf .
"""
    readme = """ICAART 2027 paper 82 — camera-ready v2

Exactly one .tex file: ICAART2027_revised_v2.tex.
All manuscript text, numerical definitions, figures/captions, tables and
bibliography entries are inline. No BibTeX or other .tex inputs are needed.
The three figure PDFs and required conference class/style files are included.
No companion, diff, compiled manuscript PDF or intermediate files are included.

Extract the entire ZIP, then run: sh build.sh
Alternatively, compile ICAART2027_revised_v2.tex with pdfLaTeX repeatedly
until references settle. Use the same installed LaTeX packages as the
conference template. The build needs no Python, model files or GPU.
"""
    files = {
        MAIN + ".tex": source.encode(),
        "build.sh": build.encode(),
        "README.txt": readme.encode(),
    }
    for name in ["article.cls", "SCITEPRESS.sty", "apalike.sty",
                 "figures/orchard_network.pdf", "figures/fable.pdf", "figures/alice.pdf"]:
        files[name] = (HERE / name).read_bytes()
    assert [name for name in files if name.endswith(".tex")] == [MAIN + ".tex"]
    archive = HERE / (MAIN + "_single_tex_source.zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for name, content in files.items():
            item = zipfile.ZipInfo(name, (2026, 11, 19, 0, 0, 0))
            item.compress_type = zipfile.ZIP_DEFLATED
            item.external_attr = 0o644 << 16
            z.writestr(item, content)
    with tempfile.TemporaryDirectory(prefix="icaart-single-tex-") as tmp:
        folder = Path(tmp)
        with zipfile.ZipFile(archive) as z:
            z.extractall(folder)
        run("sh", "build.sh", cwd=folder)
        built = folder / (MAIN + ".pdf")
        assert run("pdftotext", "-layout", str(built), "-") == run("pdftotext", "-layout", str(original_pdf), "-")
        info = run("pdfinfo", str(built))
        assert re.search(r"Pages:\s+8\b", info)
        log = (folder / "build" / (MAIN + ".log")).read_text()
        for forbidden in ["Overfull", "Float too large", "undefined", "Label(s) may have changed"]:
            assert forbidden not in log, forbidden
        # Compare rendered pages as well as text to catch changes to figures/layout.
        run("pdftoppm", "-r", "72", "-png", str(original_pdf), str(folder / "expected"))
        run("pdftoppm", "-r", "72", "-png", str(built), str(folder / "actual"))
        expected = sorted(folder.glob("expected-*.png"))
        actual = sorted(folder.glob("actual-*.png"))
        assert len(expected) == len(actual) == 8
        assert all(a.read_bytes() == b.read_bytes() for a, b in zip(expected, actual)), "Rendered pages differ"
    assert sha(original_pdf) == original_hash
    report = {
        "archive": archive.name, "archive_sha256": sha(archive),
        "files": list(files), "tex_file_count": 1,
        "source_pdf_sha256": original_hash, "pages": 8,
        "isolated_compile_passed": True, "extracted_text_identical": True,
        "all_eight_rendered_pages_identical_at_72_dpi": True,
    }
    (HERE / "single_tex_verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Created {archive.name}: one .tex file, isolated compile passed, all eight pages render identically.")


if __name__ == "__main__":
    main()
