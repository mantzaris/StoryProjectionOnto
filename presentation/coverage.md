# Manuscript coverage and verification

## Which manuscript controls the talk?

The eight-page `ICAART2027_revised_v2.pdf` and its matching `ICAART2027_revised_v2.tex` in `paper/icaart2027_revised_v2/` control the content. The [revision directory](https://github.com/mantzaris/StoryProjectionOnto/tree/38daf44261f8d80a012f9f4e950f6aa5c58e53a4/paper/icaart2027_revised_v2) contains the November 19 camera-ready check, review responses, comparison with v1, visual checks and verification records. The December 1 revision commit is the latest paper change in the inspected history. The other available branch predates it.

The repository's root submission link leads to the anonymous review package. The v2 README recommends the second revision, identifies the author and corrected affiliation, and designates the main v2 PDF as camera-ready. The review file `paper/Reviews_ICAART_2027_82.pdf` confirms the title and paper number. Neither those reviews nor a local build establishes the uploaded file. No portal receipt was present and the conference portal was not accessed.

All 14 files in the standard v2 source ZIP match the checked-out files byte for byte. The single-TeX ZIP inlines the numerical definitions and both result tables and carries the same three figure PDFs. The v2 verification record identifies the same manuscript PDF. Its SHA-256 is `054780ed18665a5751645bf9aea1a2b326f05f90744d4cc831c205a33f8012e2`.

## Every figure and table

Page numbers below refer to the camera-ready PDF. Slide numbers count the title as 1.

| Manuscript item | Page | Slides | What the audience sees |
| --- | ---: | ---: | --- |
| Figure 1, `figures/orchard_network.pdf` | 2 | 10–11 | Both slides contain the complete figure. Slide 10 follows 14 records down to five ownership and carrying records connecting six nodes. Slide 11 compares S11 and S12, keeping Jun's belief separate from direct narration. Slides 2 and 6 enlarge the same example in text and record form. |
| Figure 2, `figures/fable.pdf` | 5 | 14–15 | The complete A/B action networks stay fixed. Slide 14 contrasts the rescue with B's missed capture and release. Slide 15 examines the conditional plea and the missing face-specific detail. |
| Figure 3, `figures/alice.pdf` | 6 | 16–17 | Both views show the full actions and claims figure. Slide 16 explains semantic coverage despite zero strict claims F1. Slide 17 distinguishes the unsupported reading assignment from unresolved deliberation. |
| Table 1, `tables/compact.tex` | 7 | 12–13 | All 9 rows and 11 columns. Slide 12 gives story, question, A's prediction count, precision, recall and F1. Slide 13 repeats the identifiers and A's F1 alongside B's count, precision, recall, F1 and the filtered B+f F1. The shaded Orchard location row is the same case on both slides. |
| Table 2, `tables/prose.tex` | 7 | 18 | All 12 rows and 9 columns. Passage, question, method, count, precision, recall, F1, S/P/X/U and coverage include the three unavailable rows. Bold entries point back to fable action F1 and Alice claims coverage. |

The figure commands in `figure_blocks.tex` and the two table inputs in the manuscript match this inventory and the compiled captions. Additional files such as `tables/filter_check.tex` and the companion's supplemental networks are outside the main paper. Table 1 already contains the follow-up filter scores.

The three original PDFs remain vector artwork. Each slide pair uses the same embedded PDF form at the same coordinates. The source figures themselves select what to display. Orchard shows ten of fourteen supplied sentences and all 14 original plus five selected records. The fable shows five of eight A records and all five B records. Alice shows two of five B actions and two of three B claims. The evaluation counts all predictions from parseable answers.

## Scientific claims and qualifications

| Slides | Basis in v2 | Check on interpretation |
| --- | --- | --- |
| 1–3 | Title page, §§1 and 3.1, Figure 1 | The opening quotations reproduce Orchard S11 and S12. The Nara example is illustrative. Its query [3, 4) selects the evidence interval [2, 5) without clipping. |
| 4–5, 21 | §2 and `references.bib` | TextRunner, OWL-Time, GRaSP, RelVis and coordinated views motivate the design. None served as an experimental baseline. The five copied keys are `banko2007`, `time2017`, `fokkens2017`, `schneider2017` and `heer2012`. |
| 6–8 | §§3.1–3.3, Equation 1 and §4.2 | Eight fields retain the directed edge, evidence, intrinsic validity and attribution. A freezes one extraction before fixed selection. B uses the same complete text independently for each question. B+f reuses saved B answers and adds no generated records or semantic judgments. |
| 9 | §4.1, Appendix, Acknowledgements and `generated/numbers.tex` | Three 14-sentence stories and three published texts produce 12 + 9 calls. Qwen generated relationship records. Codex prepared study-specific references before generation and assessed meaning afterward using a fixed rubric. Neither received independent human validation. |
| 10–13 | §§4.2 and 5.1, Equation 2, Table 1 and `tables/filter_check.csv` | All 12 story responses parsed. In Orchard locations B matched three of four targets among five predictions. B+f retained three matches among three predictions. Recall stayed at 0.750 while F1 rose from 0.667 to 0.857. Filtered belief/reality F1 was 0.000 in all three stories. |
| 14–17 | §5.2, Figures 2–3, `FIGURE_DETAILS.md` and companion §6 | Fable actions favor A on strict F1 (0.625 vs 0.308) and full coverage (6/8 vs 4/8). Alice claims favor B on coverage (3/4 vs 1/4) with strict F1 of 0.000 for both. The sister reads. Alice peeps. The daisy-chain interpretation is unresolved. |
| 18–19 | §§4.1–5.2, Tables 1–2 and `generated/numbers.tex` | Seven of nine prose responses parsed. One invalid shared extraction removes both Holmes A answers, and one invalid B response removes Holmes actions. NA indicates unavailable scores. The 79/79 interval count conditions on emitted records with identifiable, explicitly timed sources, including irrelevant ones. It cannot establish temporal recall. |
| 20–21 | §§6–7 | The findings describe six short texts, one model, one seed and passage-specific filters. Shared outputs preclude treating records as independent trials. Conclusions make no general performance ranking or guarantee of completeness or logical consistency. |

**Scoring.** The strict matcher normalizes case and whitespace and permits only prespecified alternatives. It checks evidence sets, bounds and attribution. The synthetic matcher accepts absent nullable fields as unspecified. Prose matching requires all eight fields. Precision uses all predictions, including duplicates and irrelevant or unresolved records. Recall uses reference targets. Semantic coverage counts distinct fully preserved meanings and cannot change strict scores. A single prediction can cover multiple targets.

**Symbols.** In the figures, + indicates support, ~ partial support, x an unsupported participant and ? an unresolved reading. Node colors identify display categories. The table's S/P/X/U counts refer to supported, partial, unsupported and unresolved records. NA differs from a scored zero. Only a trailing comma before a closing bracket or brace outside quoted text was eligible for repair. Neither batch used that repair.

## Delivery checks

- Each of the 21 rendered slides was inspected individually. The final PDF uses the authentic light theme and matches the author, school, university and paper title. The 20 visible footers run from 2/21 through 21/21.
- The 66 authored explanatory sentences comprise 2–4 per slide and 8–13 words each. This count excludes titles, reference records, formulas, table cells and annotations embedded in the original artwork.
- The two tables' 207 body cells match the TeX and the camera-ready PDF, including identifiers, trailing zeros, S/P/X/U counts, coverage fractions and NA entries. The extra repeated comparison column agrees on slides 12 and 13.
- The three figure pairs have identical rendered artwork within each pair. All fonts are embedded. No overfull boxes, unresolved citations, missing glyphs or out-of-page text remain. All five author–year links lead to slide 21.
- `Mantzaris_82.pdf` preserves the reviewed deck. The Beamer source, layout, theme, artwork, bibliography and table inputs are unchanged.
- Page *n* of `Transcript_82.pdf` embeds page *n* of the audience PDF. Each of the **21** portrait pages was reviewed at presentation scale. The original PDF page streams match the embedded vector forms. All private prompts remain in the separate speaking copy.
- The **912** read-aloud words take about **6:05** at 150 words per minute. The rehearsal schedule totals **416 seconds** with pauses, leaving **184 seconds** for questions.
- The ZIP test compiles the deck and then the article without either precompiled document. It compares all **42** pages of extracted text and rendered images with the local build.
