#!/usr/bin/env python3
"""Build, verify and independently rebuild both the 21-slide talk and its speaking copy."""
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import tempfile
import unicodedata
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parent
ARCHIVE = "ICAART2027_082_presentation_source.zip"
DECK = "Mantzaris_82.pdf"
TRANSCRIPT = "Transcript_82.pdf"
FILES = (
    ".gitignore", "README.md", "coverage.md", "speaker_notes.md",
    "main.tex", "layout.tex", "Transcript_82.tex", "build.sh", "package.py",
    "beamerthemePegasusUCF.sty", "LICENSE-PegasusBeamer.txt", "references.bib",
    "tables/compact.tex", "tables/prose.tex", "figures/orchard_network.pdf",
    "figures/fable.pdf", "figures/alice.pdf",
)
# SHA-256 of the v2 tables' body rows in paper order, using compact JSON.
# Entries are strings so trailing zeros, NA values and slash counts matter.
TABLES = (
    "ed629bc3f0f0d51d07ef4cbb260ccb41c26ef5a1026cd262f1f6a6beca9427f7",
    "50e98336169deafc779981a8b1a3a77003060afe3a88e8affe52ec9f6d1806f7",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pdf_pages(pdf, mode="-raw"):
    data = subprocess.check_output(["pdftotext", mode, str(pdf), "-"]).decode("utf-8")
    pages = data.rstrip("\n\f").split("\f")
    require(len(pages) == 21, f"Expected 21 pages in {pdf.name}")
    return pages


def compact(text):
    # Ignore line wrapping and typographic substitutions in PDF text.
    return "".join(unicodedata.normalize("NFKC", text).replace("’", "'").split())


def clock(seconds):
    return f"{seconds // 60}:{seconds % 60:02d}"


def check_transcript(folder):
    slides = pdf_pages(folder / DECK)
    pages = pdf_pages(folder / TRANSCRIPT)
    source = (folder / "Transcript_82.tex").read_text(encoding="utf-8")
    scripts = re.findall(r"(?m)^\\ReadAloud\{(.+)\}$", source)
    notes = (folder / "speaker_notes.md").read_text(encoding="utf-8")
    entries = re.findall(r"(?m)^## (\d+)\. (.+)\n\n\*\*(\d+) seconds\*\* +"
                         r"\((\d+:\d\d)–(\d+:\d\d)\)\n\n(.+)$", notes)
    require(len(scripts) == len(entries) == 21, "Expected one script per slide")
    elapsed = total_words = 0
    for i, (slide, page, speech, entry) in enumerate(zip(slides, pages, scripts, entries), 1):
        number, title, duration, start, finish, script = entry
        seconds = int(duration)
        require(int(number) == i and 0 < seconds <= 30, f"Timing for slide {i}")
        require(start == clock(elapsed) and finish == clock(elapsed + seconds),
                f"Discontinuous timing at slide {i}")
        require(speech.replace("~", " ") == script, f"Rehearsal wording differs on slide {i}")
        words = len(script.split())
        require(words * 60 <= 150 * seconds, f"Script exceeds 150 wpm on slide {i}")
        total_words += words
        elapsed += seconds
        page = compact(page)
        title = compact(title.replace("*", ""))
        header = compact(f"ICAART 2027 Paper 82 Slide {i} of 21 {seconds} seconds")
        require(page.startswith(header + title), f"Transcript heading on page {i}")
        require(title in compact(slide), f"Audience title on slide {i}")
        require(compact(slide) in page, f"Missing or mismatched slide on page {i}")
        spoken = compact(f"READ ALOUD {start} – {finish} {script}")
        require(spoken in page, f"Check the printed script and time on page {i}")
        labels = ("Pointout", "READALOUD", "Whyitmatters", "Observation",
                  "Transition" if i < 21 else "Close")
        require(all(label in page for label in labels), f"Missing guidance on page {i}")
    require(elapsed == 416, "Expected a 6:56 rehearsal schedule")
    print(f"{total_words} spoken words, {total_words * 60 / 150:.1f} s at 150 wpm, "
          f"{clock(elapsed)} including pauses, {clock(600 - elapsed)} for questions.")
    return slides, pages


def build(folder):
    subprocess.run(["sh", "build.sh"], cwd=folder, check=True)
    pages = pdf_pages(folder / DECK, "-layout")
    for page_no, text in enumerate(pages[1:], 2):
        require(re.search(rf"\b{page_no}\s*/\s*21\s*$", text), f"Footer on page {page_no}")

    def rows(num, pattern):
        return [line.split() for line in pages[num-1].splitlines() if re.match(pattern, line)]

    synthetic = r"^\s*(Harbor|Museum|Orchard)\s+(Possession|Location|Belief/reality)\s+\d"
    a, b = rows(12, synthetic), rows(13, synthetic)
    prose = rows(18, r"^\s*(Alice|Fable|Holmes)\s+(Actions|Claims)\s+[AB]\s+")
    require(len(a) == len(b) == 9 and len(prose) == 12, "Missing table rows")
    combined = []
    for left, right in zip(a, b):
        require(left[:2] == right[:2] and left[-1] == right[-1], "Misaligned Table 1 fields")
        combined.append(left + right[2:-1])
    for num, data in enumerate((combined, prose), 1):
        encoded = json.dumps(data, separators=(",", ":")).encode("ascii")
        require(sha256(encoded).hexdigest() == TABLES[num-1], f"Paper Table {num} differs from v2")
    return check_transcript(folder)


def render(folder):
    target = folder / ".build" / "review"
    target.mkdir(exist_ok=True)
    images = {}
    for name, prefix, size in ((DECK, "slide", "960"), (TRANSCRIPT, "transcript", "1060")):
        subprocess.run(["pdftoppm", "-png", "-scale-to", size, str(folder / name),
                        str(target / prefix)], check=True)
        for n in range(1, 22):
            png = target / f"{prefix}-{n:02}.png"
            images[png.name] = sha256(png.read_bytes()).hexdigest()
    return images


def main():
    text = build(ROOT)
    images = render(ROOT)
    logos = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "stylefiles").rglob("*.png"))
    require(len(logos) == 39, "Expected the complete PegasusBeamer stylefiles directory")
    with tempfile.TemporaryDirectory(prefix="archive-check-", dir=ROOT / ".build") as temp:
        path = Path(temp)
        candidate = path / ARCHIVE
        with ZipFile(candidate, "w") as archive:
            for name in (*FILES, *logos):
                entry = ZipInfo(name, (2026, 12, 22, 0, 0, 0))
                entry.create_system = 3
                entry.external_attr = (0o100755 if name == "build.sh" else 0o100644) << 16
                archive.writestr(entry, (ROOT / name).read_bytes(), compress_type=ZIP_DEFLATED)
        fresh = path / "fresh"
        with ZipFile(candidate) as archive:
            require(archive.testzip() is None, "ZIP integrity check failed")
            archive.extractall(fresh)
        require(not any(fresh.glob("*.pdf")), "Archive must contain sources only")
        require(build(fresh) == text, "Different PDF text after extraction")
        require(render(fresh) == images, "Different slide or transcript rendering after extraction")
        for name in (DECK, TRANSCRIPT):
            identical = (ROOT / name).read_bytes() == (fresh / name).read_bytes()
            print(name, "identical PDF bytes:", identical)
        candidate.replace(ROOT / ARCHIVE)
    print("Matched v2 tables, 21 slide/transcript pairs and all 42 page renders.")
    print(ARCHIVE)


if __name__ == "__main__":
    main()
