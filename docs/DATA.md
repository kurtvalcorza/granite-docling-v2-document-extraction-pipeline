# Data

What the pipeline trains on, checks and shows, where it comes from, and under which licence. Everything that is
downloaded is checked against a SHA-256 written in the code and is refused when it differs. Downloads are kept in
`weights/belfort/` and `weights/pages/`, which git ignores. No account or token is used.

| Set | Train | Validation | Test | Target known | Code |
|---|---|---|---|---|---|
| Belfort handwritten lines | 600 | 60 | 140 | yes, the transcript | `samples.py` |
| Drawn pages (`group="rendered"`) | 48 | 12 | 12 | yes, exact DocLang | `pages.py` |
| Real pages (`group="real"`) | 0 | 4 | 8 | no DocLang; the PDF text | `pages.py` |
| Sample page (`group="demo"`) | 0 | 0 | 0 | no, shown only | `pages.py` |

## Handwritten lines

- **Source:** `Teklia/Belfort-line` on the Hugging Face Hub, at `c4a74bbd39f2df314752e7e6026649a39d365cbb` (the Hub's
  parquet conversion), file `default/test/0000.parquet`, first eight row groups: 800 lines, about 43 MB.
- **Content:** minutes of the municipal council of Belfort, France, 19th and 20th century, in French. The transcripts
  come from a crowdsourcing campaign (Tarride et al. 2023, <https://doi.org/10.1145/3604951.3605517>).
- **Licence:** MIT.
- **Split:** the lines are shuffled with seed 42 and cut into 600, 60 and 140. `SAMPLE_DIGEST` pins the result.

The lines all come from the test file of the original dataset. Its own training lines are not used.

## Drawn pages

`build_rendered_pages()` draws 72 report pages of 850 × 1100 pixels with Pillow, from seed 42. Every page has a title, at
least one more heading, paragraphs, and one or two tables. The texts were written for this repository; the places, firms
and numbers in them are invented, and the sentences are put together at random.

The picture and the DocLang are made from the same list of elements, so they cannot disagree. The DocLang follows what
the untuned 500M model writes: the same tags in the same order, all headings at level 2, and the box of each element as
left, top, right and bottom in steps of 1/512 of the page. Tags that are not in the recorded output of the model, such as
lists and captions, are not used, so these pages say nothing about them.

No layout, sentence, heading, place name or table label is in two splits:

| Split | Subject | Layouts |
|---|---|---|
| train | roads, water and farming | `single-column-grid`, `header-footer-rules`, `two-columns`, `table-first`, `numbered-wide-margins`, `two-columns-table-below`, `two-tables`, `small-print` |
| validation | libraries and museums | `side-headings`, `table-between-columns` |
| test | weather, sea and clinic | `left-table-right-text`, `indented-text` |

The three splits still share one generator, one typeface and a clean white background. Scans and other typefaces are
outside what these pages can show.

`PAGES_DIGEST` pins the pictures, the DocLang, the ids, the groups, the layouts and the splits. Another seed gives other
valid pages, but not that digest. The pages were checked to be identical on Windows and Linux with Pillow 13.0.0.

### Fonts

`assets/fonts/` holds DejaVu Sans and DejaVu Sans Bold, unchanged, from matplotlib's tag `v3.11.2`
(`lib/matplotlib/mpl-data/fonts/ttf/`). Without that folder the same two files are downloaded from the tag.

| File | SHA-256 |
|---|---|
| `DejaVuSans.ttf` | `3fdf69cabf06049ea70a00b5919340e2ce1e6d02b0cc3c4b44fb6801bd1e0d22` |
| `DejaVuSans-Bold.ttf` | `b184b89e3c1075f22f6b71575b6fc20d4972b3cfd3b23322ca6fd596dcaef167` |

**Licence:** the DejaVu Fonts licence (Bitstream Vera and Arev terms; DejaVu's own changes are in the public domain). The
text is in `assets/fonts/LICENSE_DEJAVU`. It allows copying and embedding, and changed fonts must get another name.

## Real pages

- **Source:** `docling-project/DocLayNet-v1.2` on the Hugging Face Hub, at `0daf93102e2efce76c3e11a274a5e0d0969391d3`,
  files `data/test-0000N-of-00006.parquet` for N = 0, 3 and 4.
- **Licence:** CDLA-Permissive-1.0, for the dataset. The pages show documents published by companies and public bodies.
- **Use:** never for training. There is no DocLang for them. The retention check scores both models against each
  page's PDF text instead (since 2026-12-12; see the spec, 5.6).
- **PDF text:** the `text` of every cell in the row's `pdf_cells` column, in dataset order, joined by single spaces.
  It is the PDF's own text layer as DocLayNet ships it, with the dataset's licence, CDLA-Permissive-1.0. It has no
  layout and may differ from what the page shows: letter-spaced headings come out as single letters, for example.
- **Images:** 1025 × 1025 pixels as in the dataset, which stretches every page to a square.

`fetch_real_pages()` reads the images and the PDF cells of the first row group of each file with range requests, and
keeps only the 12 pages, an image and a text file each. They are not in this repository.

**Choice.** `tools/pick_real_pages.py` takes, in row order, the first four pages of each file that have a table and a
section header in DocLayNet's labels, each from a different document. File 0 gives validation and files 3 and 4 give
test, so the two splits share no document and no type of document. Every page was then looked at.

| Id | Split | Document and `page_no` | What it shows |
|---|---|---|---|
| `doclaynet-test0-row1` | validation | `OTC_NSANY_2004.pdf`, 83 | Annual report, note on retirement benefits, two tables of amounts |
| `doclaynet-test0-row4` | validation | `NYSE_HNI_2003.pdf`, 48 | Annual report in two columns on a cream background, six tables |
| `doclaynet-test0-row5` | validation | `NASDAQ_ATRI_2003.pdf`, 20 | Annual report in blue on pale green, three tables, spaced headings |
| `doclaynet-test0-row6` | validation | `ASX_MRM_2000.pdf`, 57 | Annual report with a photo strip, a bullet list and tables without lines |
| `doclaynet-test3-row12` | test | `EN-ECHA2020_666_Tender Specifications_002.pdf`, 26 | Tender rules, a table of criteria, a numbered heading, long paragraphs |
| `doclaynet-test3-row24` | test | `EN-c4l tenderform en.pdf`, 1 | Tender form, two tables with empty cells, footnotes, `<specify>` as page text |
| `doclaynet-test3-row38` | test | `EN-c4g annexivfinoffer en.pdf`, 3 | Price form for 3D printers, one framed table, little text |
| `doclaynet-test3-row39` | test | `EN-Changes No 1 to TD.pdf`, 0 | Scanned change notice, three tables, some text struck through |
| `doclaynet-test4-row8` | test | `FzMechAusbV.pdf`, 13 | German training regulation, two long tables with lists in the cells |
| `doclaynet-test4-row24` | test | `FABaumPflPrV.pdf`, 13 | German examination regulation, several headings, a table of grades |
| `doclaynet-test4-row28` | test | `FloristMFPrV.pdf`, 7 | German examination regulation, a table with merged cells, two lists |
| `doclaynet-test4-row40` | test | `FSBeitrV.pdf`, 40 | German fee regulation, a formula, a centred heading, a table of fees |

`REAL_PAGE_PINS` in `pages.py` has the SHA-256 of each image and, as `text_sha256`, of each PDF text in UTF-8.

**Replacements.** Two pages that the tool took first were left out, because their "table" is not one that a reader would
see:

- File 3, row 23 (`EN-Draft contract.pdf`) is a table of contents. Row 39 took its place.
- File 4, row 4 (`FzMechAusbV.pdf`, page 5) has only five numbered lines with a percentage at the right. Row 8, another
  page of the same document, took its place.

The replacements come from the same files and are under the same licence, CDLA-Permissive-1.0. The pins are printed by
`python tools/pick_real_pages.py --out <folder> --skip 3:23 --skip 4:4`.

## Sample page

`fetch_demo_page()` returns `docling_technical_report_p1.png`, the first page of the Docling Technical Report
(arXiv:2408.09869). IBM ships it with `ibm-granite/granite-docling-v2-500m`; it is fetched at the model's pinned revision
`5c755096c2bda47ca448794fb842f758dd959a58`. The model repository declares Apache-2.0. The page is used to show a
conversion and an export, and is never scored. SHA-256:
`6b8456348cbaf29e10c5837414e9d1ecdcfaaa9f31bd1e58ae6071cd228caa05`.
