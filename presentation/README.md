# ICAART 2027, Paper 82

**Contextual Ontology Extraction and Inspection of Temporal Narrative Networks**

Alexander V. Mantzaris  
Dr. Yvette Kanouff School of Data, Mathematical, and Statistical Sciences  
University of Central Florida

## Present and rehearse

Share only [Mantzaris_82.pdf](Mantzaris_82.pdf) with the audience. It has **21 slides** in 4:3 format, including the title and selected references. Each slide occupies one PDF page. There are no timed advances, overlays or presenter notes.

Keep [Transcript_82.pdf](Transcript_82.pdf) on the second monitor in single-page view. Each of its **21 portrait A4 pages** embeds the corresponding audience slide at full vector quality. The bold sentence beneath the slide gives the main point. Read only the paragraph in the pale gold **Read Aloud** area. Its clock shows elapsed talk time. The pointing cue, interpretation, observation and transition are private reminders. The [Markdown rehearsal notes](speaker_notes.md) carry the same spoken text with additional technical details.

The **912 spoken words** take about **6:05** at 150 words per minute. The **6:56** rehearsal schedule allows about 51 seconds for pointing, pauses and slide changes, leaving **3:04** of the ten-minute slot for questions. No slide exceeds 29 seconds. The word count uses whitespace-separated words in the 21 speech paragraphs, with contractions, hyphenated words and F1 each counting as one word. Actual delivery time depends on pace.

The online talk accompanies the accepted short paper. The [coverage guide](coverage.md) maps the manuscript figures, tables and scientific qualifications to the slides.

## Build offline

Run the following command in the directory that contains `main.tex`, either here or after extracting the complete source ZIP.

```sh
sh build.sh
```

The script runs pdfLaTeX on `main.tex` under the job name `Mantzaris_82`, then Biber and two more pdfLaTeX passes. After checking the log and page count, it writes `Mantzaris_82.pdf`. It then runs pdfLaTeX twice on the separate article `Transcript_82.tex`, checks the article and writes `Transcript_82.pdf` alongside the slides. Every build imports the newly compiled pages directly. Rerun the same command after editing the slides. The script keeps intermediate files in `.build/`.

All theme files, logos, figures, tables, references and transcript sources are local. Neither the paper repository nor network access, an inference server or a GPU is needed to build the PDFs.

Use a POSIX shell and TeX Live or an equivalent distribution providing pdfLaTeX, Beamer, PGF, textpos, booktabs, array, colortbl, etoolbox, type1cm, the standard PSNFSS fonts (Bookman, Palatino and Times), biblatex and a matching Biber. The article uses Source Sans Pro (the `sourcesanspro` package), graphicx, xcolor, geometry, microtype and hyperref. The tested environment used TeX Live 2023/Debian, pdfTeX 1.40.25, Beamer 3.71, biblatex 3.19 and Biber 2.19. Typical Debian package groups are `texlive-latex-recommended`, `texlive-latex-extra`, `texlive-fonts-recommended`, `texlive-fonts-extra`, `texlive-pictures`, `texlive-bibtex-extra` and `biber`.

## Edit or reproduce the package

- `main.tex` contains the frames. `layout.tex` handles the cover, figure coordinates, table sizing and reference formatting.
- `Transcript_82.tex` uses the article class. The first argument of each `Slide` environment supplies the page number for the header, bookmark and `\includegraphics` command. Keep the titles, times and `\ReadAloud` paragraphs in sync with `speaker_notes.md` when changing the talk.
- `tables/compact.tex` holds all nine synthetic rows once. Slides 12 and 13 select different columns. `tables/prose.tex` contains the twelve prose rows.
- `figures/` contains three unmodified PDF figures. Each pair of slides shares one placement macro.
- `references.bib` contains five verbatim entries from the revised bibliography. Author–year citations lead to slide 21, where the titles link to their sources.
- `ICAART2027_082_presentation_source.zip` contains the sources and documentation at its root. It includes the three manuscript figures as PDFs and omits the two compiled documents and auxiliary files. Both documents build from a fresh extraction.

To recreate and test the ZIP, run `python3 package.py`. This optional step requires Python 3.9 or newer and Poppler's `pdftotext` and `pdftoppm`. It checks the two camera-ready tables against fixed digests of their original rows. It also checks slide numbering, the text of each imported slide, printed titles, script wording, word counts and rehearsal times. It renders both documents under `.build/review/`, extracts the candidate ZIP into a clean directory, rebuilds both PDFs there and compares all 42 pages of text and images before replacing the archive. The timing and table checks apply to this version of the talk.

## Manuscript and submission evidence

The scientific source is [the author-identified v2 manuscript](https://github.com/mantzaris/StoryProjectionOnto/blob/38daf44261f8d80a012f9f4e950f6aa5c58e53a4/paper/icaart2027_revised_v2/ICAART2027_revised_v2.tex) in `paper/icaart2027_revised_v2/`. Its [eight-page PDF](https://github.com/mantzaris/StoryProjectionOnto/blob/38daf44261f8d80a012f9f4e950f6aa5c58e53a4/paper/icaart2027_revised_v2/ICAART2027_revised_v2.pdf) and both source archives support the choice. The revision README's November 19, 2026 camera-ready check explicitly designates the main v2 PDF. The repository's top-level README still links the earlier anonymous submission.

The local and GitHub main branches both pointed to `38daf44261f8d80a012f9f4e950f6aa5c58e53a4` on inspection. No later camera-ready package or portal receipt was found. The review PDF confirms the conference, title and paper number. The author supplied the acceptance and presentation format. No conference portal was accessed, so the exact file uploaded to ICAART remains unverified.

## PegasusUCF

The original light [PegasusBeamer template](https://github.com/mantzaris/PegasusBeamer/tree/aedd0481688b66e0c59a73043a7947165ddfb2d5) by Alexander V. Mantzaris supplies `beamerthemePegasusUCF.sty` and the complete `stylefiles/` directory. The package includes the [upstream license](LICENSE-PegasusBeamer.txt). The theme file is unchanged. Department 1 loads the supplied SDMSS mark. The full current school name also appears as text on the cover.

Local adjustments use the original theme's title and author boxes, allow two title lines, trim transparent logo padding, and keep the page number and footer within the slide. Section names remain in the footer. Automatic section dividers are disabled and the cover counts as page 1.
