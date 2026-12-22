# ICAART 2027 · Paper 82

**Contextual Ontology Extraction and Inspection of Temporal Narrative Networks**  
Alexander V. Mantzaris · University of Central Florida

Use [Poster_82.pdf](Poster_82.pdf) for the online poster. It is **one A0 portrait page, 841 × 1189 mm, 645,965 bytes**. The [PNG preview](Poster_82_preview.png) measures **3679 × 5200 pixels**. The [online presentation instructions](https://icaart.scitevents.org/presentationdetails.aspx?y=2027) allow an A0 portrait PDF up to 10 MB.

## Build offline

Extract the entire `Poster_82_source.zip` and run the following command in the directory containing `Poster_82.tex`.

```sh
sh build_poster.sh
```

The script runs pdfLaTeX twice, checks the PDF, then renders the PNG with Poppler. It puts intermediate files in `.build/poster/`. The archive contains the editable poster, diagram, chart, logo, vector panels and original figures. It requires no files from the rest of the repository.

Use a POSIX shell, pdfLaTeX with Source Sans Pro, fix-cm, geometry, AMS math, graphicx, TikZ and hyperref, plus Poppler’s pdfinfo, pdffonts, pdftotext and pdftoppm. The tested installation used TeX Live 2023 on Debian. The relevant Debian packages include `texlive-latex-recommended`, `texlive-fonts-extra`, `texlive-pictures` and `poppler-utils`. The supplied panels are ready for use. Only the optional panel export utility needs Python and pypdf.

## Evidence and artwork

The [author-identified v2 manuscript](https://github.com/mantzaris/StoryProjectionOnto/tree/38daf44261f8d80a012f9f4e950f6aa5c58e53a4/paper/icaart2027_revised_v2) is the source of record. Its 19 November 2026 camera-ready check designates `ICAART2027_revised_v2.pdf`. The poster follows the manuscript, the 21-slide talk and its transcript. The checkout contained no recorded talk for a separate comparison.

- **Figures 1–3.** The Orchard networks show attribution and selection. The fable compares actions. Alice shows a preserved thought, an incorrect participant and an unresolved reading. The four panels retain the original vector paths and labels. Surrounding excerpts and repeated explanations are omitted. The original PDFs are in `poster_assets/`. The optional `extract_panels.py` reproduces the crops.
- **Tables 1–2.** `poster_assets/results.tex` contains Orchard strict F1 values and draws each bar on a 0–1 scale. It pairs strict F1 and full semantic coverage for fable actions and Alice claims. Orchard precision and recall follow the saved filter check. Failed Holmes responses remain unscored.
- **Methods.** `poster_assets/workflow.tex` draws the two extraction paths and describes the follow-up filter. The five numbered citations link to sources in the manuscript bibliography.
- **Identity.** The unchanged SDMSS lockup comes from the existing [PegasusBeamer](https://github.com/mantzaris/PegasusBeamer/tree/aedd0481688b66e0c59a73043a7947165ddfb2d5) assets. Only transparent padding is trimmed. The palette follows [UCF visual guidance](https://www.ucf.edu/brand/visual-expression/).

## Verification

Both manuscript archives and the camera-ready PDF agree on the results. CPU replay verified 21 calls, 30 answers and 15 filter cases. The plotted values, bar lengths and prose scores match their source rows. Each vector panel matches its original region pixel for pixel at 360 dpi. The full poster and enlarged sections were inspected. The final log is clean, all 16 fonts are embedded and the text is selectable.

A fresh extraction rebuilt both PDF and preview byte for byte. The poster build leaves the audience slides and transcript untouched.

PDF SHA-256 is `e7ae9b2aa1509fdb6511b41cf5c8320f1aa288d49ba76dc9d367cf1f9ed77cef`.
