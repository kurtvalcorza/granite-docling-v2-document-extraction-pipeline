# Data

What the pipeline trains on, checks and shows, where it comes from, and under which licence. Everything that is
downloaded is checked against a SHA-256 written in the code and is refused when it differs. Downloads are kept in
`weights/belfort/` and `weights/pages/`, which git ignores. No account or token is used.

| Set | Train | Validation | Test | Target known | Code |
|---|---|---|---|---|---|
| Belfort handwritten lines | 600 | 60 | 140 | yes, the transcript | `samples.py` |
| Drawn pages (`group="rendered"`) | 48 | 12 | 12 | yes, exact DocLang | `pages.py` |
| Real pages (`group="real"`) | 24 replay | 4 | 8 | no DocLang; the PDF text. Replay: the frozen model's output | `pages.py` |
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
- **Use:** the validation and test pages are never trained on. There is no DocLang for them. The retention check
  scores both models against each page's PDF text instead (since 2026-12-12; see the spec, 5.6). The 24 replay pages
  (split `replay`, since 2026-12-13) are trained on, with the frozen model's own output as the target; see "Replay
  pages" below.
- **PDF text:** the `text` of every cell in the row's `pdf_cells` column, in dataset order, joined by single spaces.
  It is the PDF's own text layer as DocLayNet ships it, with the dataset's licence, CDLA-Permissive-1.0. It has no
  layout and may differ from what the page shows: letter-spaced headings come out as single letters, for example.
- **Images:** 1025 × 1025 pixels as in the dataset, which stretches every page to a square.

`fetch_real_pages()` reads the images and the PDF cells of the first row group of each file with range requests, and
keeps only the 36 pages, an image and a text file each. They are not in this repository.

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

### Replay pages

Tuning trains on these pages so that real-page conversion stays where the frozen model has it
(`docs/superpowers/specs/2026-12-13-real-page-replay-design.md`). No label is taken from DocLayNet: before tuning, the
frozen 500M converts each page with the prompt, greedy decoding and 4096-token budget of `convert`, and that DocLang
becomes the page's target. An output that was cut off, does not parse, has no text, or fails `check_targets`
(longer than `MAX_PAGE_TARGET`, 1536 tokens, or holding a foreign control token) drops its page, with one printed
line. The target is the DocLang text of the frozen output,
tokenized again, so it can differ from the tokens the model generated by a few tokens per page. Fewer than 16 usable pages stop the run. `results.json` and the
adapter manifest record, under `replay`, the list of page ids used (`pages`), the list of page ids dropped
(`dropped`) and a SHA-256 over the targets (`targets_sha256`). In the adaptation record, `data.replay_pages` is the
number of replay pages used and `data.train_pages` counts the drawn training pages plus those replay pages (48 plus
the replay pages used, so 72 when all 24 are usable).

**Choice.** `python tools/pick_real_pages.py --out <folder> --replay` takes, from the same first row groups of files 0, 3
and 4, in row order, the first 8 pages per file that have at least 100 words of PDF text and at most 1,000 tokens of it
(the 500M's tokenizer, so that the output with its markup can fit `MAX_PAGE_TARGET`), each from a different document
and none from a document of a validation or test page. So no replay page shares a document with a page that is scored,
and none repeats a pinned row. The files are the ones read anyway, so no new file is opened. Unlike the validation and
test pages, replay pages come from all three files, so they share the types of document of both scored splits.
The document rule compares document names only, and it still holds. But 6 replay pages from file 4 (`FinaRisikoV.pdf`,
`FStrKrV.pdf`, `FeuAO.pdf`, `FANG.pdf`, `FinStabDEV.pdf`, `FStrBAG.pdf`) are German federal law pages from the same
publisher as the 4 test pages of file 4, and each shares the publisher's footer, about 16 words, word for word with
each of those test pages. Retention on those 4 test pages is therefore measured on a page footer the adapter was
trained to keep. It is not a label leak: the targets are frozen outputs and no test page is read.

Rows that the rules left out, in row order before the last pick of each file:

- File 0: rows 7 and 15 (`NASDAQ_SHEN_2003.pdf`, 1,133 and 1,031 tokens) and 24 (`NASDAQ_SANM_2004.pdf`, 2,006 tokens)
  are too long; rows 11 (`NASDAQ_EMMS_2004.pdf`, 36 words) and 12 (`NYSE_HIG_2001.pdf`, 21 words, only a page header)
  are near-empty. The other rows are pages of the four validation documents (17 rows, 1 to 34) or further pages of
  documents already taken.
- File 3: rows 0 to 11 (`wang_luo_an_quan_fa_cybersecurity_law_.pdf`) have fewer than 100 words, because their Chinese
  text has no spaces; row 16 (`FR-Projet de contrat-cadre 18-05-21.pdf`, 62 words) is near-empty; rows 19 to 22 of
  that document are too long (1,004 to 1,276 tokens), so its row 30 was taken. The other rows are pages of the four
  test documents of this file (13 rows, 12 to 50) or further pages of documents already taken.
- File 4: row 5 (`FinAusglVtr_AUT.pdf`, 85 words) is near-empty; row 25 (`FStrPrivFinG.pdf`, 1,105 tokens) is too
  long, and so is its row 32 (1,054). Rows 43 to 93 are further pages of `s24Bc003781002en13.0_r01C168.pdf`, taken
  at row 42. The other rows are pages of the four test documents of this file (26 rows, 1 to 41).

Every one of the 24 pages was then looked at. None is blank, near-empty or only a picture, so none was skipped. Two are
worth knowing: row 45 of file 3 is a spreadsheet in small type, and row 35 of file 0 is half bar charts.

| Id | Document and `page_no` | PDF words | What it shows |
|---|---|---|---|
| `doclaynet-test0-row0` | `NASDAQ_FFIN_2002.pdf`, 9 | 208 | Bank brochure: a customer's portrait, a profile in short text, a large quotation |
| `doclaynet-test0-row3` | `NASDAQ_EEFT_2000.pdf`, 12 | 436 | Annual report on mobile banking, two columns of text and a boxed case study |
| `doclaynet-test0-row8` | `NYSE_HRL_2004.pdf`, 43 | 567 | Annual report notes in grey type: assumptions, small tables of rates and amounts |
| `doclaynet-test0-row10` | `ASX_STO_2004.pdf`, 75 | 510 | Notes to the financial statements: a dense table of cash flows and a list of notes |
| `doclaynet-test0-row13` | `NYSE_MGM_2004.pdf`, 49 | 643 | Auditor's report: one column of long paragraphs and a signature |
| `doclaynet-test0-row18` | `NYSE_HIG_2001.pdf`, 10 | 278 | Annual report: a large photo and the word "people", two columns of text below |
| `doclaynet-test0-row21` | `NASDAQ_SHEN_2003.pdf`, 27 | 584 | Notes on plant and debt: two tables of amounts and long paragraphs |
| `doclaynet-test0-row35` | `NYSE_RSG_2004.pdf`, 1 | 401 | Financial highlights: a table of amounts, six bar charts and an address footer |
| `doclaynet-test3-row14` | `EN-Procurement Document 3 - General Administrative And Submission Clauses (GASC).pdf`, 6 | 392 | Tender clauses: numbered headings, paragraphs and a framed envelope label |
| `doclaynet-test3-row17` | `EN-Technical Annex A_DPR_12924-Lot 1, Tasks and DL table.pdf`, 8 | 344 | Tender specifications: a three-column table of deliverables with long cell text |
| `doclaynet-test3-row18` | `EN-Draft FWC for services 0142.pdf`, 29 | 472 | Draft framework contract on invoices and price revision, numbered headings, a "DRAFT" watermark |
| `doclaynet-test3-row23` | `EN-Draft contract.pdf`, 2 | 181 | Contract table of contents: headings with page numbers |
| `doclaynet-test3-row30` | `FR-Projet de contrat-cadre 18-05-21.pdf`, 61 | 419 | French technical annex: numbered paragraphs on product labelling and storage |
| `doclaynet-test3-row32` | `EN-01. Invitation to Tender e-submission_F-COD-20-T03.pdf`, 1 | 470 | Invitation to tender: paragraphs, a bullet list and footnotes |
| `doclaynet-test3-row45` | `EN-Annex 2.1 - Overview of components.pdf`, 5 | 336 | Component list as a spreadsheet: many rows of small type with prices |
| `doclaynet-test3-row53` | `EN-AA-000799-002-C-07_TAGUA EN.pdf`, 0 | 562 | Pre-financing guarantee form with highlighted fields to fill in |
| `doclaynet-test4-row0` | `FinaRisikoV.pdf`, 5 | 365 | German regulation: numbered paragraphs, section headings, annex references |
| `doclaynet-test4-row2` | `FStrKrV.pdf`, 0 | 333 | German regulation, first page: title, dates, numbered paragraphs and a dash list |
| `doclaynet-test4-row6` | `FeuAO.pdf`, 5 | 252 | German fire regulation: numbered paragraphs, a numbered list, closing formula |
| `doclaynet-test4-row13` | `FANG.pdf`, 7 | 444 | German pension law: numbered paragraphs with lettered lists |
| `doclaynet-test4-row17` | `FinStabDEV.pdf`, 0 | 405 | German regulation, first page: title, dates, definitions with numbered lists |
| `doclaynet-test4-row27` | `FStrBAG.pdf`, 0 | 385 | German law, first page: title, dates, footnote, numbered tasks |
| `doclaynet-test4-row42` | `s24Bc003781002en13.0_r01C168.pdf`, 3 | 511 | Japanese export rules in English: long numbered conditions |
| `doclaynet-test4-row94` | `IBM-i-s5445349.pdf`, 257 | 240 | IBM manual: two tables of function keys and a bullet list |

`REAL_PAGE_PINS` holds them as split `replay`, with the SHA-256 of each image and of each PDF text, like the other
pins. The licence is the same, CDLA-Permissive-1.0.

## Sample page

`fetch_demo_page()` returns `docling_technical_report_p1.png`, the first page of the Docling Technical Report
(arXiv:2408.09869). IBM ships it with `ibm-granite/granite-docling-v2-500m`; it is fetched at the model's pinned revision
`5c755096c2bda47ca448794fb842f758dd959a58`. The model repository declares Apache-2.0. The page is used to show a
conversion and an export, and is never scored. SHA-256:
`6b8456348cbaf29e10c5837414e9d1ecdcfaaa9f31bd1e58ae6071cd228caa05`.
