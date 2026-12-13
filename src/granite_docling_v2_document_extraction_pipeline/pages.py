"""Pages for training and checking page conversion: drawn pages with known DocLang, pinned public pages
with their PDF text, and IBM's sample page.

`Page.group` says which kind a page is, and the retention check scores each kind by its own rules:

- `"rendered"`: drawn here. `doclang` is the exact target and `layout` names the page design.
- `"real"`: a page of a public document (DocLayNet v1.2). `doclang` and `layout` are `None`, because no
  DocLang exists for it. `reference_text` is the PDF's own text layer as the dataset gives it: the text of
  every cell of `pdf_cells`, in dataset order, joined by single spaces. It has words but no layout, and the
  retention check scores the outputs against it. A validation or test page is never trained on. The pages of
  the split `"replay"` are trained on, with the frozen model's own output as the target (see `adaptation`).
- `"demo"`: IBM's sample page, for showing a conversion. It is never scored, and `doclang` is `None`.

`reference_text` is `None` on rendered and demo pages.

`Page.source` says in words where the page comes from: the seed, or the dataset, file, row and document.

**Drawn pages.** Each page is a list of elements; both the picture and the DocLang are made from that list.
The DocLang has the form that the untuned model writes (`tests/fixtures/frozen_outputs.json`): only its tags,
every heading at level 2, one `<text>` per paragraph with its lines joined by a space, headers first and
footers last. An element's four `<location>` values are left, top, right and bottom of its ink, in steps of
1/512 of the page width and height, from 0 to 511 and rounded outwards.

Every split has its own layouts, sentences, headings, place names and table labels. Text that does not fit its
column or cell, and elements that touch, are errors, so no seed can give a page whose text is cut.

**Downloads.** Fonts, real pages, their PDF texts and the sample page are used only when their SHA-256
matches its pin. They
are kept under `weights/pages`, which git ignores and which is outside the model folders.
"""

from __future__ import annotations

import functools
import hashlib
import io
import json
import os
import random
import re
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops, ImageDraw, ImageFont

from granite_docling_v2_document_extraction_pipeline.doclang import escape_text
from granite_docling_v2_document_extraction_pipeline.pipeline import REPO_ROOT, VARIANTS, prepare_image
from granite_docling_v2_document_extraction_pipeline.samples import (
    USER_AGENT,
    _declared_size,
    _HttpRangeFile,
    _with_retries,
    image_digest,
)

Box = tuple[int, int, int, int]  # left, top, right, bottom

PAGE_SEED = 42
PAGE_SPLIT = {"train": 48, "validation": 12, "test": 12}
PAGE_SIZE = (850, 1100)
# pages_digest(build_rendered_pages()); it changes when a font, Pillow's drawing or anything below changes
PAGES_DIGEST = "b8d20078dbd77bdff555636c73bfd8e542bd18e1509c3b979a7ee1c6c35e43dc"

PAGE_CACHE_DIR = REPO_ROOT / "weights" / "pages"  # git-ignored; not relative to the current folder

FONT_DIR = REPO_ROOT / "assets" / "fonts"
FONT_URL = (
    "https://raw.githubusercontent.com/matplotlib/matplotlib/v3.11.2/lib/matplotlib/mpl-data/fonts/ttf/{name}"
)
FONT_PINS = {
    "DejaVuSans.ttf": "3fdf69cabf06049ea70a00b5919340e2ce1e6d02b0cc3c4b44fb6801bd1e0d22",
    "DejaVuSans-Bold.ttf": "b184b89e3c1075f22f6b71575b6fc20d4972b3cfd3b23322ca6fd596dcaef167",
}

DEMO_PAGE = "docling_technical_report_p1.png"
DEMO_PAGE_SHA256 = "6b8456348cbaf29e10c5837414e9d1ecdcfaaa9f31bd1e58ae6071cd228caa05"

REAL_PAGE_REPO = "docling-project/DocLayNet-v1.2"
REAL_PAGE_REVISION = "0daf93102e2efce76c3e11a274a5e0d0969391d3"
REAL_PAGE_LICENSE = "CDLA-Permissive-1.0"
REAL_PAGE_URL = (
    f"https://huggingface.co/datasets/{REAL_PAGE_REPO}/resolve/{REAL_PAGE_REVISION}/"
    "data/test-{shard:05d}-of-00006.parquet"
)
REAL_PAGE_SHARDS = {  # test shard: (bytes, rows)
    0: (515_258_598, 834),
    3: (458_137_785, 833),
    4: (266_503_202, 833),
}
REPLAY_PAGES = 24  # real pages of the split "replay"
# Printed by tools/pick_real_pages.py and looked at one by one; see docs/DATA.md. `row` counts from 0 in the
# shard's first row group, `page` is the dataset's `page_no`, `sha256` is that of the image file in the
# dataset, and `text_sha256` that of the page's PDF text in UTF-8 (see `pdf_text`), added on 2026-12-12.
REAL_PAGE_PINS: tuple[dict[str, Any], ...] = (
    {
        "split": "validation",
        "shard": 0,
        "row": 1,
        "document": "OTC_NSANY_2004.pdf",
        "page": 83,
        "category": "financial_reports",
        "sha256": "4f8e6c07b95de859db56ed128cd5d1cc252ef7aed93d7fbef4c5a0fb40f2c3c2",
        "text_sha256": "a7944c54f43cc68001678c5d0807d25dcba4c39c3c2bd8e21df8e17706f8fd3e",
    },
    {
        "split": "validation",
        "shard": 0,
        "row": 4,
        "document": "NYSE_HNI_2003.pdf",
        "page": 48,
        "category": "financial_reports",
        "sha256": "0869492ffa3903b35fa234bcd88976e37cc8656a1d390b09d74d4d215619721d",
        "text_sha256": "beb8fb284efc0ff594a91d9a42f88c300cc97e6df011103332832d48102e5914",
    },
    {
        "split": "validation",
        "shard": 0,
        "row": 5,
        "document": "NASDAQ_ATRI_2003.pdf",
        "page": 20,
        "category": "financial_reports",
        "sha256": "9f3addfd634e1b23f7e2e0e6dbca580273a7150c3940c4a2f489cf62ec6c240c",
        "text_sha256": "3a916a28ebea7d6da359949edc4743f406e90eb80cdeb601a6b538635b6f4790",
    },
    {
        "split": "validation",
        "shard": 0,
        "row": 6,
        "document": "ASX_MRM_2000.pdf",
        "page": 57,
        "category": "financial_reports",
        "sha256": "cbd681ab7232be93ec842f8df6f08f4142279406cb61c6ff0177ef4056585b02",
        "text_sha256": "c8ad72e4e7dc3661ecfaec4aff4ed50aaa4b6a36d6de57f14f8f3484adb35757",
    },
    {
        "split": "test",
        "shard": 3,
        "row": 12,
        "document": "EN-ECHA2020_666_Tender Specifications_002.pdf",
        "page": 26,
        "category": "government_tenders",
        "sha256": "b9fe569d671a2f2ec6a44022717adf55b898cac194c180df659c9546390130d0",
        "text_sha256": "4c1e8c21761d4715ba602876174d8906f243eb2fd5d70acf4921f9c4b46fb09a",
    },
    {
        "split": "test",
        "shard": 3,
        "row": 24,
        "document": "EN-c4l tenderform en.pdf",
        "page": 1,
        "category": "government_tenders",
        "sha256": "48688f12987771a2096f46f500a5736f7d68daf4a6c89ab2e6a290edfc798fdc",
        "text_sha256": "fa1d1c08851ac789bb93cbc55ff811378bbbbcc8141569052319ccedf9acc5e5",
    },
    {
        "split": "test",
        "shard": 3,
        "row": 38,
        "document": "EN-c4g annexivfinoffer en.pdf",
        "page": 3,
        "category": "government_tenders",
        "sha256": "b918a9d298e0f2cb80e5f8edb6bca26d686f1012dde3bd8e50b3e76764e2a01e",
        "text_sha256": "aeca1f6f58170a190935154db215cb8ccde35629e0fbdc75005940f9bb75111b",
    },
    {
        "split": "test",
        "shard": 3,
        "row": 39,
        "document": "EN-Changes No 1 to TD.pdf",
        "page": 0,
        "category": "government_tenders",
        "sha256": "81eead12599f7deb23df95592b2c9b1b4b4df200aa903c61d8a8d155739f4238",
        "text_sha256": "ad3d25756f3825c4c7b981bedd2abb2a89022665ec59ae0c4bd19b17940b5842",
    },
    {
        "split": "test",
        "shard": 4,
        "row": 8,
        "document": "FzMechAusbV.pdf",
        "page": 13,
        "category": "laws_and_regulations",
        "sha256": "1a9f259d36c5f7420a0deaa6f34063a642d2a9784e5a8c445f6be7ca447019c0",
        "text_sha256": "39842cd807c31248acc16d7fbc88332d0963d4f8a03b4d326e35002effe53509",
    },
    {
        "split": "test",
        "shard": 4,
        "row": 24,
        "document": "FABaumPflPrV.pdf",
        "page": 13,
        "category": "laws_and_regulations",
        "sha256": "7d891a216e906432d30c20130082b1a3599af2d7e29257c76a285abd0dedafcc",
        "text_sha256": "141ccf351bcf896e093d3d8ab5b00d6073e0fbd74482ba21a9273f8ec5fd05ef",
    },
    {
        "split": "test",
        "shard": 4,
        "row": 28,
        "document": "FloristMFPrV.pdf",
        "page": 7,
        "category": "laws_and_regulations",
        "sha256": "1ae3f88ac5689f848afd2d188e17650ce53eae3179962b389d6ffb8abe21d210",
        "text_sha256": "193765ae86ca4e861cd2c7654fc40c86ccf21f73ccfb1cc6e2d54c8870638c93",
    },
    {
        "split": "test",
        "shard": 4,
        "row": 40,
        "document": "FSBeitrV.pdf",
        "page": 40,
        "category": "laws_and_regulations",
        "sha256": "b2790b4eee765beae3a81446d7cd09a7678185e1250a9a466cdcc5f5b69dce59",
        "text_sha256": "37af4a2b8e95027129238b3c40ba94aa729d42e6ba78605127da1d250b5059a2",
    },  # The replay pages, added on 2026-12-13: trained on, with the frozen model's output as the target.
    {
        "split": "replay",
        "shard": 0,
        "row": 0,
        "document": "NASDAQ_FFIN_2002.pdf",
        "page": 9,
        "category": "financial_reports",
        "sha256": "ddce1967f1c93d53a14d0a50b53d64360e0147c4505825048652a65fbef58146",
        "text_sha256": "b7266db038ade219431ac70d6c66eefcf2f759b36a74f4293b47cab9e5439477",
    },
    {
        "split": "replay",
        "shard": 0,
        "row": 3,
        "document": "NASDAQ_EEFT_2000.pdf",
        "page": 12,
        "category": "financial_reports",
        "sha256": "3127138270085c85ec658b008ce54fb96b439cd706e15abf5cc26574fdfa77f0",
        "text_sha256": "e0f63c0860e82f0ccb292c7a4b428bd8ec686c64e797f0fc909a23cfec1b35a5",
    },
    {
        "split": "replay",
        "shard": 0,
        "row": 8,
        "document": "NYSE_HRL_2004.pdf",
        "page": 43,
        "category": "financial_reports",
        "sha256": "663f81db03a15aa34f080100449ded0afe1d75490fe1c946599e2b59c3288aca",
        "text_sha256": "5655727ec0961195e01ebe8945aab8f0b0ce3ecc7a293b07b6b2054017fc809e",
    },
    {
        "split": "replay",
        "shard": 0,
        "row": 10,
        "document": "ASX_STO_2004.pdf",
        "page": 75,
        "category": "financial_reports",
        "sha256": "1973c18df34daa3bb72132acbefc2755e6846783182207bdd3ff971ad114610d",
        "text_sha256": "5d7bc4bd4f1b1cd48acbeb2bbaaa07100a2fa5d56d23f2fe79ec94a6b1636fe8",
    },
    {
        "split": "replay",
        "shard": 0,
        "row": 13,
        "document": "NYSE_MGM_2004.pdf",
        "page": 49,
        "category": "financial_reports",
        "sha256": "da1dd4e41a4c69b4dc86618638301b4a104b797db650193cb829996b663fdc36",
        "text_sha256": "85189dd10682828c66be9119e21ad0d3c9f86617c646fb79f125a60ab49b3c11",
    },
    {
        "split": "replay",
        "shard": 0,
        "row": 18,
        "document": "NYSE_HIG_2001.pdf",
        "page": 10,
        "category": "financial_reports",
        "sha256": "8e07d54381892f80607bfab4d3b44480724173f4cd88d6ec9a2c017dd2746743",
        "text_sha256": "f8b9119dd6f5d441bdafb14f33e412870bb7b0a532171e1f4952fc955e75fc99",
    },
    {
        "split": "replay",
        "shard": 0,
        "row": 21,
        "document": "NASDAQ_SHEN_2003.pdf",
        "page": 27,
        "category": "financial_reports",
        "sha256": "f772a66e784303d97b6ebfd1e290f68315fce03186232f0f506d8f75d6c8d7e6",
        "text_sha256": "cba16f22c611fdb3c77878c466762352102eeef09af771c6ef01de613b5b7024",
    },
    {
        "split": "replay",
        "shard": 0,
        "row": 35,
        "document": "NYSE_RSG_2004.pdf",
        "page": 1,
        "category": "financial_reports",
        "sha256": "42d5ba153458ae65cc2cdd689d8b3feed3e7d1ab9bbdd0414326d7eef81a6625",
        "text_sha256": "a7f1a9834786a1aff60395faa8efda862d407a65d9a7b77736c1c76f96e4dbb8",
    },
    {
        "split": "replay",
        "shard": 3,
        "row": 14,
        "document": "EN-Procurement Document 3 - General Administrative And Submission Clauses (GASC).pdf",
        "page": 6,
        "category": "government_tenders",
        "sha256": "ee16a998afeb52c141ae14df59ca96d226ea70634824e561020749c790d7be21",
        "text_sha256": "7872f2b6fcdfd5f5543ddffb56f589982e66c934d7eefb0213c5ff62d515e4ea",
    },
    {
        "split": "replay",
        "shard": 3,
        "row": 17,
        "document": "EN-Technical Annex A_DPR_12924-Lot 1, Tasks and DL table.pdf",
        "page": 8,
        "category": "government_tenders",
        "sha256": "b96204bff92ee34bb41ca6c5d5183f76234de8d46b769f3666d8b07900c875f4",
        "text_sha256": "e905dcc79b681ab256ff36a3590c80c8a0b38595aa22c875a15a6a725cccc0b4",
    },
    {
        "split": "replay",
        "shard": 3,
        "row": 18,
        "document": "EN-Draft FWC for services 0142.pdf",
        "page": 29,
        "category": "government_tenders",
        "sha256": "dcc01390181519d6c42e9eb3207ec61713e59b24c18aae30409016ad996b3ede",
        "text_sha256": "90ec00a0a6dc0a968bbfd9778a9ceb85f630bf9c87400b8964bd491cd84361ca",
    },
    {
        "split": "replay",
        "shard": 3,
        "row": 23,
        "document": "EN-Draft contract.pdf",
        "page": 2,
        "category": "government_tenders",
        "sha256": "a67507a3154776fb1587fb6915bab3d622f6e32233a81a608792f63de9bb5217",
        "text_sha256": "266162d28ad4a48cbc8f766b45064bdd3f5e579c9884175dbfa41176c8e20ab9",
    },
    {
        "split": "replay",
        "shard": 3,
        "row": 30,
        "document": "FR-Projet de contrat-cadre 18-05-21.pdf",
        "page": 61,
        "category": "government_tenders",
        "sha256": "4848374254a7062426fa2e23cb5fbca42915dbbc2a8ca807033c9f4ba07488de",
        "text_sha256": "c06b0285e26e204fae76f2e8bb620280fe9807c5d7a5d3963f6f872b80f2e7d7",
    },
    {
        "split": "replay",
        "shard": 3,
        "row": 32,
        "document": "EN-01. Invitation to Tender e-submission_F-COD-20-T03.pdf",
        "page": 1,
        "category": "government_tenders",
        "sha256": "1041efcea880f9ae437f736c7e3c295085a5864239567faabcbdcfba2ee17305",
        "text_sha256": "49d956ff088fb2b30715dad0649b3e0faeca9b535b97d6e50ec31faffed40c37",
    },
    {
        "split": "replay",
        "shard": 3,
        "row": 45,
        "document": "EN-Annex 2.1 - Overview of components.pdf",
        "page": 5,
        "category": "government_tenders",
        "sha256": "2a48f93cbf472ac238a4bda8761b48c0fc82bb397524e9a2875c47d15d187b2a",
        "text_sha256": "ae77696c476535595697b2d9c36c81e4b2d50dae8c5782f679bd7faad25e391a",
    },
    {
        "split": "replay",
        "shard": 3,
        "row": 53,
        "document": "EN-AA-000799-002-C-07_TAGUA EN.pdf",
        "page": 0,
        "category": "government_tenders",
        "sha256": "a8899de7458c4d4f3f8d70b4dc1cbdf91adff807489b111f0376ffb7b1ef8ddd",
        "text_sha256": "8df20e5b3f84c3acc1aab33afdfa3581c77c729b12c7fe8f853e3ca3b49790d2",
    },
    {
        "split": "replay",
        "shard": 4,
        "row": 0,
        "document": "FinaRisikoV.pdf",
        "page": 5,
        "category": "laws_and_regulations",
        "sha256": "a6add614ed331a88a9827cda03b6dead4b11b856f3db590c7c7e3a2909541d17",
        "text_sha256": "33a0347cd1d22cdaa2b6cafeaf72bdc5718da0e810a7473fa74207214e07a253",
    },
    {
        "split": "replay",
        "shard": 4,
        "row": 2,
        "document": "FStrKrV.pdf",
        "page": 0,
        "category": "laws_and_regulations",
        "sha256": "91a6baf7b32cb13c648d018e4446094b2a1f071eac0ad06a9534c9ed251f90ca",
        "text_sha256": "829975701d239b2fca612881cb558534d9bbb703d25d9730e87f32c2091af487",
    },
    {
        "split": "replay",
        "shard": 4,
        "row": 6,
        "document": "FeuAO.pdf",
        "page": 5,
        "category": "laws_and_regulations",
        "sha256": "1f20dc294a26866d866bf6cedd255c3251e32b3a158232db88c531b9089d0b74",
        "text_sha256": "e71045c7d88f69bacc9a2f38adff393b8370916bd497cef920b4257cb8e45ede",
    },
    {
        "split": "replay",
        "shard": 4,
        "row": 13,
        "document": "FANG.pdf",
        "page": 7,
        "category": "laws_and_regulations",
        "sha256": "4b4a1e74dc0aa36043a9a728d81f719354f7d898fc8374fd5806c5f276fb3173",
        "text_sha256": "9acc1dd020a2ea2ce0d5eab1cf3150a9284a9b4329a0413d5668dc48d4949ca5",
    },
    {
        "split": "replay",
        "shard": 4,
        "row": 17,
        "document": "FinStabDEV.pdf",
        "page": 0,
        "category": "laws_and_regulations",
        "sha256": "9e56d845b2f7dd6372099621091b7e960ffa32ec03366b1bf1fe4f9c9f7531ec",
        "text_sha256": "5b1b4040f28e601a94dee0fe90a9e117975292e6907a06a2aa350d716b19db9c",
    },
    {
        "split": "replay",
        "shard": 4,
        "row": 27,
        "document": "FStrBAG.pdf",
        "page": 0,
        "category": "laws_and_regulations",
        "sha256": "9b91aad179ea141fa7d91f30b71a96a478a5c5a6db4013571e327d0d201fbb7b",
        "text_sha256": "fe02d527142f7a5eff45425ff520af81c3aa8fd1999e6f8cdcdc7235b168d1b1",
    },
    {
        "split": "replay",
        "shard": 4,
        "row": 42,
        "document": "s24Bc003781002en13.0_r01C168.pdf",
        "page": 3,
        "category": "laws_and_regulations",
        "sha256": "a18b1e5508743d48986ed50a5ae7541462f905e7b932f603a8fb3bb6258dea17",
        "text_sha256": "8d66d7748b225db74c218a7e6273aedd081fe1d532ffa3c463cd1e5e12813e11",
    },
    {
        "split": "replay",
        "shard": 4,
        "row": 94,
        "document": "IBM-i-s5445349.pdf",
        "page": 257,
        "category": "manuals",
        "sha256": "8ef5e18c8d56aac1fb106bc06b4818cab7ecb8a5151596f7a02a2af9b9e924f3",
        "text_sha256": "c384ad50d0b1f43c075fcc9f3c933c14bc7bd6e8faca2a5a0f1fdacc9d26b0c2",
    },
)


@dataclass(frozen=True)
class Page:
    """One page image. `doclang` is its target, or `None` when no target is known. `reference_text` is the
    PDF text of a real page, and `None` on the others. See the module text."""

    id: str
    image: Image.Image
    doclang: str | None
    group: str
    layout: str | None
    source: str
    reference_text: str | None = None


# --- pinned files ---------------------------------------------------------------------------------


def _download(url: str) -> bytes:
    def fetch() -> bytes:
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=300) as response:
            return response.read()

    return _with_retries(fetch)


def _check_sha256(name: str, data: bytes, pin: str) -> None:
    found = hashlib.sha256(data).hexdigest()
    if found != pin:
        raise ValueError(f"{name}: sha256 {found} != pinned {pin}")


def _pinned_file(path: Path, pin: str, load: Callable[[], bytes]) -> bytes:
    """The content of a cached file. A file that is missing or damaged is loaded again, checked and kept."""
    if path.is_file():
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() == pin:
            return data
    data = load()
    _check_sha256(path.name, data, pin)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    try:
        partial.write_bytes(data)
        os.replace(partial, path)  # an interrupted write leaves nothing under the final name
    finally:
        partial.unlink(missing_ok=True)
    return data


def font_path(bold: bool = False) -> Path:
    """The pinned DejaVu Sans file: the one in this repository, or the same file from matplotlib's tag.

    The second route serves an installation without the repository's `assets` folder. A repository file with
    another digest is an error, because the pages would be drawn differently.
    """
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    path = FONT_DIR / name
    if path.is_file():
        _check_sha256(name, path.read_bytes(), FONT_PINS[name])
        return path
    path = PAGE_CACHE_DIR / "fonts" / name
    _pinned_file(path, FONT_PINS[name], lambda: _download(FONT_URL.format(name=name)))
    return path


# --- words of the drawn pages, one set for each split ---------------------------------------------


@dataclass(frozen=True)
class _TableWords:
    corner: str  # the label above the row names
    rows: tuple[str, ...]
    columns: tuple[tuple[str, str], ...]  # label and kind of value, see `_fill`


@dataclass(frozen=True)
class _Words:
    titles: tuple[str, ...]
    headings: tuple[str, ...]
    sentences: tuple[str, ...]
    places: tuple[str, ...]
    running: tuple[str, ...]  # texts for page headers and footers
    tables: tuple[_TableWords, ...]


def _lines(text: str) -> tuple[str, ...]:
    return tuple(line.strip() for line in text.strip().splitlines())


def _table(corner: str, rows: str, columns: str) -> _TableWords:
    """Rows are separated by `;`, and columns are written as `label=kind`."""
    pairs = [column.strip().split("=") for column in columns.split(";")]
    names = tuple(row.strip() for row in rows.split(";"))
    return _TableWords(corner, names, tuple((label, kind) for label, kind in pairs))


# In these texts `{n}` is a number of two digits, `{k}` one in the thousands, `{d}` a number with one decimal,
# `{y}` a year and `{s}` a place. Every slot gets its own random value, so the texts are worded
# such that no two values on a page can contradict each other: a year stands only in titles, and no two
# columns of a table, and no sentence and table, count parts of the same thing.
_WORDS = {
    "train": _Words(
        titles=_lines("""
            Annual Works Report {y}
            Roads & Drainage Review for {s}
            Water Supply in {s}
            Farm Roads Programme, Phase {n}
            Budget Summary for {y}
            Inspection of Bridges in {s}
            Irrigation Plan {y}
            Street Lighting Survey of {s}
            Waste Collection Review {y}
            Flood Defence Works at {s}
            Public Transport Costs in {y}
            Market Halls of {s}
            Housing Repairs Report {y}
            Energy Use in Council Buildings
        """),
        headings=_lines("""
            Scope of the Works
            Findings from the Site Visits
            Cost & Funding
            Drainage and Culverts
            Progress since the Last Report
            Maintenance Schedule
            Traffic on the Main Routes
            Water Losses
            Contractors and Tenders
            Safety Measures
            Remaining Risks
            Work Planned for Next Year
            Crop Yields and Storage
            Survey Method
            Repairs Completed
            Materials and Suppliers
            Complaints from Residents
            Pumping Stations
            Next Steps for the Council
            Equipment on Hand
        """),
        sentences=_lines("""
            The council repaired {n} kilometres of road in {s} before the rainy season.
            Work at {s} started two weeks late because the gravel did not arrive.
            The pumping station now supplies {k} households with clean water.
            Engineers inspected {n} bridges and closed two of them for repairs.
            The new depot cost {k} pesos, which is {d}% below the estimate.
            Most of the delay came from the approval of permits.
            Farmers in {s} asked for a second irrigation canal.
            The contractor replaced {n} damaged culverts along the coast road.
            Water losses fell after {n} kilometres of old pipe were replaced.
            A new storage shed can hold {k} sacks of rice.
            The drainage channel at {s} was widened by {d} metres.
            Residents reported {n} broken street lights during the year.
            The survey team visited every village between {s} and the coast.
            Repair crews work in two shifts from Monday to Saturday.
            The council approved the new budget without changes.
            Pipes with a wall thickness < {d} mm were rejected on delivery.
            Roads with a slope < {d}% need an extra side ditch.
            Costs for labour & materials rose by {d}% in one year.
            The firm Hale & Sons won the tender for the concrete works.
            Loads > {n} tonnes are not allowed on the old bridge.
            The old market hall in {s} will be taken down next spring.
            Each truck carried about {d} tonnes of crushed stone.
            The reservoir above {s} was at {d}% of its capacity in June.
            Three offers were received, and the lowest one was accepted.
            The workshop keeps spare parts for {n} pumps.
            Heavy rain in May washed away part of the embankment.
            Bus line {n} now stops at the new hospital.
            The road to {s} carries more than {k} vehicles on a working day.
            All site visits were recorded with photographs and notes.
            The harvest was sold within {n} days.
            New signs were placed at {n} crossings near schools.
            Unused funds will be moved to the repair of the sea wall.
            The inspection found no damage to the main dam.
            Local workers made up {d}% of the labour force.
            The team measured the flow at {n} points along the canal.
            Solar lamps were tested on the road from {s} to the ferry.
            The waste trucks collected {k} tonnes in six months.
            Two wells in {s} were closed because of high salt levels.
            The final report is due at the end of the quarter.
            Painting of the handrails will follow after the concrete has dried.
            Nine vehicles are out of service until {n} new parts arrive.
            Electricity use in the town hall dropped by {d}%.
            A fence of {k} metres now protects the pumping field.
            The price of cement changed four times during the project.
            Workers cleared the drains before the first storm of the season.
            The land survey for the new depot was finished in {s}.
            Every household paid the same connection fee.
            Training was given to {n} operators of heavy machines.
        """),
        places=_lines("""
            San Rafael
            Mabini
            Northfield
            Santa Clara
            Upper Valley
            Riverside
            Del Carmen
            Hillcrest
            Poblacion
            Easton
        """),
        running=_lines("""
            Office of the Municipal Engineer
            Public Works Department
            Council Paper {n}
            Works Report No. {n}
            Department of Roads & Water
            For the Finance Committee
            Infrastructure Review
            Internal Draft {n}
        """),
        tables=(
            _table(
                "Road section",
                "River road; Market street; School lane; North bypass; Canal road; Mill road; Hill road;"
                " East loop",
                "Length (km)=d; Traffic=k; Cost=k; Repairs=n; Done (%)=d",
            ),
            _table(
                "Budget item",
                "Labour; Fuel & oil; Gravel; Cement; Steel bars; Equipment hire; Permits; Insurance;"
                " Site office",
                "Spent=k; Reserve=k; Days to pay=d; Invoices=n; Price index=n",
            ),
            _table(
                "Pump",
                "Pump A; Pump B; Pump C; Pump D; Booster East; Booster West; Standby unit; Deep well",
                "Flow (l/s)=d; Hours=k; Faults=n; Age (years)=n; Noise (dB)=n",
            ),
            _table(
                "Crop",
                "Rice; Maize; Cassava; Sugar cane; Coconut; Banana; Onion; Mung bean; Peanut",
                "Area (ha)=k; Moisture (%)=d; Farms=n; Price=d; Seed cost=k",
            ),
            _table(
                "Vehicle",
                "Dump truck; Excavator; Road roller; Water tanker; Grader; Pickup; Street sweeper; Crane",
                "Units=n; Age (years)=d; Service cost=k; Days used=n; Litres=k",
            ),
            _table(
                "Pipe size",
                "Size < 50 mm; 50 to 75 mm; 75 to 100 mm; 100 to 150 mm; 150 to 200 mm; 200 to 300 mm;"
                " Main line; Side branch",
                "Metres laid=k; Leaks=n; Price per m=d; Valves=n; Loss (%)=d",
            ),
        ),
    ),
    "validation": _Words(
        titles=_lines("""
            The City Library in {y}
            Museum Visitors at {s}
            Archive Digitisation Plan
            Reading Rooms of {s}
            Collections Survey {y}
            Exhibition Review: {s}
        """),
        headings=_lines("""
            Visitors and Opening Hours
            New Acquisitions
            Digital Copies
            Care of the Collection
            Loans to Other Museums
            School Groups
            Storage Conditions
            Volunteers
            Catalogue Corrections
            Plans for the Reading Room
        """),
        sentences=_lines("""
            The library sent {k} reminders to its members last year.
            Visitors spent an average of {d} minutes in the map room.
            The museum at {s} received {n} letters from the estate of a painter.
            Scanning of the parish registers ended before the summer.
            Two curators checked the labels of {n} glass cases.
            Humidity in the vault stayed close to {d}% all winter.
            Books with a spine < {d} cm are kept in closed boxes.
            Prints & drawings are shown for three months at most.
            The gallery shop sold {k} postcards of the old harbour.
            School classes from {s} came on {n} mornings.
            The catalogue lists {k} photographs without a known author.
            Readers asked for longer opening hours on Sundays.
            A leaking window in the attic damaged {n} newspapers.
            The exhibition on clocks moved to {s} in autumn.
            Volunteers typed {k} index cards into the new database.
            The oldest manuscript was bound again in plain leather.
            Donations paid for a lift and a wider entrance.
            Negatives with a fading score < {n} were copied first.
            The bookbinder Moss & Field restored {n} atlases.
            Sound recordings from {s} can now be heard online.
            The reading room has {n} seats and a quiet corner for children.
            Objects on loan travel in padded crates with a courier.
            The audio guide is offered in {n} languages.
            Attendance was highest during the week of the book fair.
        """),
        places=_lines("""
            Ashgrove
            Castle Square
            Bellmore
            Old Priory
            Wexcombe
        """),
        running=_lines("""
            Libraries and Museums Service
            Collections Bulletin {n}
            Report to the Trustees
            Heritage Notes, Volume {n}
        """),
        tables=(
            _table(
                "Collection",
                "Maps & atlases; Coins; Posters; Letters; Textiles; Portraits; Musical scores; Film reels",
                "Objects=k; On show=n; Insured for=k; Light (lux)=d",
            ),
            _table(
                "Visitor group",
                "Age < 12; Age 12 to 18; Students; Families; Seniors; Guided tours; Members; Press",
                "Visits=k; Cafe sales=k; Minutes=d; Returns=n",
            ),
            _table(
                "Branch library",
                "Central branch; Harbour branch; Park branch; Mobile library; Music branch; Garden branch;"
                " Annex",
                "Books lent=k; Visits=k; Events=n; Staff=d",
            ),
        ),
    ),
    "test": _Words(
        titles=_lines("""
            Weather Station Report {y}
            Tide Measurements at {s}
            Clinic Laboratory Results {y}
            Seabird Count on {s}
            Ocean Buoy Trial
            Air Quality Study, {s}
        """),
        headings=_lines("""
            Instruments and Calibration
            Sampling Procedure
            Observed Wind Speeds
            Blood Test Results
            Sea Temperature
            Data Quality
            Comparison with Earlier Seasons
            Limits of the Study
            Patient Follow-up
            Sensor Failures
        """),
        sentences=_lines("""
            The buoy off {s} sent {k} readings before its battery failed.
            Mean air temperature over the season was {d} degrees.
            Nurses collected {n} blood samples on the first morning.
            A difference with p < 0.0{n} was treated as significant.
            Gusts on the outer reef broke {n} cable ties.
            The laboratory repeated {n} tests that gave unclear results.
            Salinity & oxygen were measured at every depth.
            Observers counted {k} terns on the cliffs of {s}.
            The rain gauge was cleaned and levelled each month.
            Patients with a fever were examined again after {n} hours.
            Samples held at < {n} degrees stayed stable for a week.
            The tide at {s} peaked {d} centimetres above the forecast.
            One thermometer drifted by {d} degrees and was replaced.
            The dose was lowered for {n} adults with kidney disease.
            Fog hid the colony at {s} on {n} of the survey days.
            Waves longer than {d} seconds came from distant storms.
            Plankton nets were towed at a constant speed.
            The assay by Reed & Lowe needs only a drop of plasma.
            No participant left the trial after the second visit.
            Dust levels doubled when the wind turned south.
            The satellite link dropped {n} messages in one week.
            Chicks were weighed, ringed and returned to the nest.
            Cloud cover was estimated by eye at noon.
            Heart rates were recorded while the patients were resting.
        """),
        places=_lines("""
            Gull Island
            Cape Verity
            Stony Point
            Lantern Bay
            Port Elsin
        """),
        running=_lines("""
            Coastal Research Institute
            Field Notes, Series {n}
            Laboratory Record {n}
            Joint Health & Climate Group
        """),
        tables=(
            _table(
                "Station",
                "Lighthouse; Pier head; Outer reef; Airfield; Lagoon; Summit; Ferry dock; South cliff",
                "Rain (mm)=d; Wind (m/s)=d; Gaps=n; Records=k",
            ),
            _table(
                "Blood marker",
                "Iron; Glucose; Calcium; Sodium & potassium; Urea; Vitamin D; Platelets; Cholesterol",
                "Median=d; Run time=d; Tested=n; Units used=k",
            ),
            _table(
                "Water layer",
                "Surface; Kelp belt; Mixed layer; Thermocline; Light < 1%; Deep water; Sea floor",
                "Temp.=d; Salinity=d; Casts=n; Particles=k",
            ),
        ),
    ),
}


def _fill(template: str, words: _Words, rng: random.Random) -> str:
    """The template with a drawn value in each slot."""
    values: dict[str, Callable[[], str]] = {
        "n": lambda: str(rng.randint(12, 98)),
        "k": lambda: f"{rng.randint(1_000, 98_000):,}",
        "d": lambda: f"{rng.randint(1, 98)}.{rng.randint(0, 9)}",
        "y": lambda: str(rng.randint(2009, 2024)),
        "s": lambda: rng.choice(words.places),
    }
    return re.sub(r"\{(\w)\}", lambda slot: values[slot.group(1)](), template)


# --- layouts --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Layout:
    """One page design. `bands` are stacked from the top; the columns of a band stand side by side, and each
    is `(left, right, blocks)`, with the blocks `title`, `heading`, `text` and `table` in reading order."""

    name: str
    split: str
    bands: tuple[tuple[tuple[int, int, str], ...], ...]
    sizes: tuple[int, int, int] = (14, 18, 26)  # font sizes of text, headings and title in pixels
    table_style: str = "grid"  # grid, rules, shaded, zebra, frame or plain
    table_columns: int = 4
    table_rows: tuple[int, int] = (4, 6)  # without the row of column labels
    sentences: tuple[int, int] = (2, 4)  # for each paragraph
    centred_title: bool = False
    numbered: bool = False  # headings start with "1", "2", ...
    upper: bool = False  # headings in capitals
    numbers_right: bool = False  # numbers in tables are aligned right
    colour: str = "black"  # of the title and the headings
    header: tuple[str, ...] = ()  # "left", "centre" and "right": a running text at that place
    footer: tuple[str, ...] = ()  # the same; "number-left", "number-centre", "number-right": the page number


_LAYOUTS = (
    _Layout(
        "single-column-grid",
        "train",
        (((70, 780, "title text text heading text table heading text text"),),),
    ),
    _Layout(
        "header-footer-rules",
        "train",
        (((90, 760, "title text heading text text heading text table"),),),
        sizes=(15, 19, 28),
        table_style="rules",
        table_columns=3,
        numbers_right=True,
        header=("left",),
        footer=("left", "number-right"),
    ),
    _Layout(
        "two-columns",
        "train",
        (
            ((60, 790, "title"),),
            ((60, 410, "heading text text heading text"), (440, 790, "text heading table text")),
        ),
        sizes=(13, 16, 24),
        table_style="frame",
        table_columns=3,
        centred_title=True,
        footer=("number-centre",),
    ),
    _Layout(
        "table-first",
        "train",
        (((80, 770, "title table heading text text heading text"),),),
        sizes=(14, 17, 22),
        table_style="shaded",
        table_columns=5,
        table_rows=(5, 8),
        colour="#1f3a5f",
    ),
    _Layout(
        "numbered-wide-margins",
        "train",
        (((150, 700, "title heading text heading text table heading text"),),),
        sizes=(16, 18, 24),
        table_style="plain",
        table_columns=3,
        table_rows=(3, 5),
        sentences=(2, 3),
        numbered=True,
        header=("right",),
    ),
    _Layout(
        "two-columns-table-below",
        "train",
        (
            ((55, 795, "title"),),
            ((55, 410, "heading text text"), (440, 795, "heading text text")),
            ((55, 795, "heading table"),),
        ),
        sizes=(13, 17, 30),
        table_columns=5,
        numbers_right=True,
        header=("left", "right"),
        footer=("number-left",),
    ),
    _Layout(
        "two-tables",
        "train",
        (((75, 775, "title text heading table text heading table text"),),),
        sizes=(13, 16, 22),
        table_style="rules",
        table_rows=(3, 5),
        upper=True,
        footer=("centre",),
    ),
    _Layout(
        "small-print",
        "train",
        (((60, 790, "title heading text text heading table heading text text text"),),),
        sizes=(12, 14, 20),
        table_style="shaded",
        sentences=(3, 5),
        centred_title=True,
        header=("centre",),
        footer=("number-right",),
    ),
    _Layout(
        "side-headings",
        "validation",
        (
            ((60, 790, "title"),),
            ((60, 250, "heading"), (280, 790, "text text")),
            ((60, 250, "heading"), (280, 790, "text table")),
            ((60, 250, "heading"), (280, 790, "text")),
        ),
        sizes=(14, 15, 27),
        table_style="zebra",
        table_columns=3,
        header=("right",),
        footer=("left", "number-right"),
    ),
    _Layout(
        "table-between-columns",
        "validation",
        (
            ((65, 785, "title text table"),),
            ((65, 300, "heading text"), (330, 785, "heading text text")),
        ),
        sizes=(13, 18, 25),
        table_style="frame",
        table_rows=(5, 7),
        centred_title=True,
        numbers_right=True,
        colour="#5a2d0c",
        footer=("number-centre",),
    ),
    _Layout(
        "left-table-right-text",
        "test",
        (
            ((60, 790, "title text"),),
            ((60, 420, "heading table text"), (455, 790, "heading text heading text")),
        ),
        sizes=(13, 17, 23),
        table_style="zebra",
        table_columns=3,
        table_rows=(5, 7),
        numbers_right=True,
        header=("centre",),
        footer=("number-left", "right"),
    ),
    _Layout(
        "indented-text",
        "test",
        (
            ((60, 790, "title heading"),),
            ((120, 730, "text text"),),
            ((60, 790, "heading table"),),
            ((120, 730, "text"),),
            ((60, 790, "heading"),),
            ((120, 730, "text"),),
        ),
        sizes=(15, 20, 32),
        table_style="rules",
        numbered=True,
        colour="#14532d",
        header=("left", "right"),
    ),
)

_TOP, _BOTTOM = 92, 1030  # the body of the page; headers and footers lie outside it
_HEADER_TOP, _FOOTER_TOP, _MARGIN_SIZE = 44, 1048, 12
_GAP = 16  # below every element


# --- drawing --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Element:
    """Something drawn on the page: its words, the box of its ink, and each line or cell of text as
    `(text, box of its ink, box it must stay in)`."""

    kind: str  # title, heading, text, table, page_header or page_footer
    content: str | tuple[tuple[str, ...], ...]  # the text, or the rows of a table with the labels first
    box: Box
    runs: tuple[tuple[str, Box, Box], ...]


@functools.cache
def _font(size: int, bold: bool) -> ImageFont.FreeTypeFont:
    # The basic layout engine is always there. The other one, Raqm, places letters differently and is missing
    # from some builds of Pillow.
    return ImageFont.truetype(font_path(bold), size, layout_engine=ImageFont.Layout.BASIC)


def _line_height(size: int) -> int:
    return size * 14 // 10


def _text_width(text: str, font: ImageFont.FreeTypeFont) -> int:
    """Pixels to keep free for the text: its length rounded up, and one at each side for letter edges."""
    return int(font.getlength(text)) + 3


def _ink(image: Image.Image, area: Box) -> Box:
    """The box of everything in the area that is not white."""
    crop = image.crop(area)
    found = ImageChops.difference(crop, Image.new("RGB", crop.size, "white")).getbbox()
    if found is None:
        raise ValueError(f"nothing is drawn in {area}")
    return area[0] + found[0], area[1] + found[1], area[0] + found[2], area[1] + found[3]


def _wrap(text: str, font: ImageFont.FreeTypeFont, width: int) -> list[str]:
    lines = [""]
    for word in text.split():
        longer = f"{lines[-1]} {word}".strip()
        if lines[-1] and _text_width(longer, font) > width:
            lines.append(word)
        else:
            lines[-1] = longer
    return lines


class _Canvas:
    """A white page on which elements are drawn one by one. Each must stay inside the area it was given."""

    def __init__(self) -> None:
        self.image = Image.new("RGB", PAGE_SIZE, "white")
        self.draw = ImageDraw.Draw(self.image)
        self.elements: list[_Element] = []

    def _run(
        self, text: str, font: ImageFont.FreeTypeFont, area: Box, align: str, colour: str
    ) -> tuple[str, Box, Box]:
        """Write one line of text in its area."""
        left, top, right, bottom = area
        width, size = _text_width(text, font), int(font.size)
        if width > right - left:
            raise ValueError(f"{text!r} does not fit a width of {right - left} pixels")
        x = {"left": left, "centre": left + (right - left - width) // 2, "right": right - width}[align] + 1
        baseline = top + (bottom - top - size) // 2 + size * 9 // 10
        # Also drawn alone on an empty layer, so that its ink is measured without what is beside or below it.
        layer = Image.new("RGB", (PAGE_SIZE[0], bottom - top + 2 * size), "white")
        ImageDraw.Draw(layer).text((x, baseline - top + size), text, fill=colour, font=font, anchor="ls")
        ink = _ink(layer, (0, 0, *layer.size))
        ink = (ink[0], ink[1] + top - size, ink[2], ink[3] + top - size)
        if not (left <= ink[0] and top <= ink[1] and ink[2] <= right and ink[3] <= bottom):
            raise ValueError(f"{text!r} does not fit {area}: its ink takes {ink}")
        self.draw.text((x, baseline), text, fill=colour, font=font, anchor="ls")
        return text, ink, area

    def text(
        self,
        kind: str,
        text: str,
        column: tuple[int, int],
        top: int,
        font: ImageFont.FreeTypeFont,
        align: str = "left",
        colour: str = "black",
    ) -> int:
        """Write a paragraph in the column `(left, right)` from `top` on, and return where it ends."""
        left, right = column
        height = _line_height(int(font.size))
        lines = _wrap(text, font, right - left)
        bottom = top + height * len(lines)
        if bottom > PAGE_SIZE[1]:
            raise ValueError(f"{text!r} does not fit the page")
        runs = [
            self._run(line, font, (left, top + i * height, right, top + (i + 1) * height), align, colour)
            for i, line in enumerate(lines)
        ]
        inks = [ink for _, ink, _ in runs]  # not the whole area: a second header can share it
        box = (*(min(ink[i] for ink in inks) for i in (0, 1)), *(max(ink[i] for ink in inks) for i in (2, 3)))
        self.elements.append(_Element(kind, " ".join(lines), box, tuple(runs)))
        return bottom

    def table(
        self, rows: tuple[tuple[str, ...], ...], column: tuple[int, int], top: int, layout: _Layout
    ) -> int:
        """Draw a table over the whole width of the column, and return where it ends."""
        left, right = column
        style, size, pad = layout.table_style, layout.sizes[0], 7
        fonts = [_font(size, index == 0) for index in range(len(rows))]
        needed = [
            2 * pad + max(_text_width(row[i], font) for row, font in zip(rows, fonts, strict=True))
            for i in range(len(rows[0]))
        ]
        spare, extra = divmod(right - left - sum(needed), len(needed))
        if spare < 0:
            raise ValueError(f"the table {rows[0]} does not fit a width of {right - left} pixels")
        edges = [left]
        for i, width in enumerate(needed):
            edges.append(edges[-1] + width + spare + (i < extra))
        height = _line_height(size) + 8
        tops = [top + index * height for index in range(len(rows) + 1)]
        bottom, last = tops[-1], right - 1  # the last row and the last column of pixels of the table
        if bottom >= PAGE_SIZE[1]:
            raise ValueError(f"the table {rows[0]} does not fit the page")

        for index, y in enumerate(tops[:-1]):
            if style == "shaded" and index == 0 or style == "zebra" and index % 2 == 0:
                self.draw.rectangle((left, y, last, y + height - 1), fill="#dde1e6")
        lined = {"grid": tops, "shaded": tops[1:], "rules": [*tops[:2], bottom], "frame": [*tops[:2], bottom]}
        for y in lined.get(style, []):
            self.draw.rectangle((left, y, last, y), fill="black")
        for x in {"grid": [*edges[:-1], last], "frame": [left, last]}.get(style, []):
            self.draw.rectangle((x, top, x, bottom), fill="black")

        runs = []
        for y, row, font in zip(tops[:-1], rows, fonts, strict=True):
            for i, cell in enumerate(row):
                area = (edges[i] + pad, y + 2, edges[i + 1] - pad, y + height - 1)
                align = "right" if layout.numbers_right and i else "left"
                runs.append(self._run(cell, font, area, align, "black"))
        self.elements.append(
            _Element("table", rows, _ink(self.image, (left, top, right, bottom + 1)), tuple(runs))
        )
        return bottom + 1


def _table_rows(
    table: _TableWords, layout: _Layout, words: _Words, rng: random.Random
) -> tuple[tuple[str, ...], ...]:
    columns = rng.sample(table.columns, layout.table_columns - 1)
    names = rng.sample(table.rows, rng.randint(*layout.table_rows))
    body = [(name, *(_fill(f"{{{kind}}}", words, rng) for _, kind in columns)) for name in names]
    return ((table.corner, *(label for label, _ in columns)), *body)


def _check_apart(elements: Sequence[_Element], layout: str) -> None:
    """Refuse elements with fewer than 4 pixels between them; two steps of the location scale are 4.3 pixels
    high, so boxes with less room could touch after rounding."""
    for one, other in combinations(elements, 2):
        a, b = one.box, other.box
        if not (a[2] + 4 < b[0] or b[2] + 4 < a[0] or a[3] + 4 < b[1] or b[3] + 4 < a[1]):
            raise ValueError(f"{layout}: {one.kind} at {a} and {other.kind} at {b} touch")


def _draw_page(layout: _Layout, rng: random.Random) -> tuple[Image.Image, list[_Element]]:
    """Draw one page. The elements come back in reading order: headers, bands from the top with their columns
    from the left, footers."""
    words, canvas = _WORDS[layout.split], _Canvas()
    body, heading, title = layout.sizes
    # Shuffled lists that the page takes from, so nothing is said twice on a page.
    sentences = iter(rng.sample(words.sentences, len(words.sentences)))
    headings = iter(rng.sample(words.headings, len(words.headings)))
    tables = iter(rng.sample(words.tables, len(words.tables)))
    running = iter(rng.sample(words.running, len(words.running)))
    page_number, count = str(rng.randint(2, 98)), 0

    def margin(kind: str, places: tuple[str, ...], top: int) -> None:
        column = layout.bands[0][0][0], layout.bands[0][-1][1]
        for place in places:
            text = page_number if place.startswith("number-") else _fill(next(running), words, rng)
            align = place.removeprefix("number-")
            canvas.text(kind, text, column, top, _font(_MARGIN_SIZE, False), align)

    def block(name: str, column: tuple[int, int], top: int) -> int:
        nonlocal count
        if name == "table":
            return canvas.table(_table_rows(next(tables), layout, words, rng), column, top, layout)
        if name == "text":
            chosen = [_fill(next(sentences), words, rng) for _ in range(rng.randint(*layout.sentences))]
            return canvas.text("text", " ".join(chosen), column, top, _font(body, False))
        if name == "title":
            align = "centre" if layout.centred_title else "left"
            text = _fill(rng.choice(words.titles), words, rng)
            return canvas.text("title", text, column, top, _font(title, True), align, layout.colour)
        count += 1
        text = _fill(next(headings), words, rng)
        text = text.upper() if layout.upper else text
        text = f"{count} {text}" if layout.numbered else text
        return canvas.text("heading", text, column, top, _font(heading, True), colour=layout.colour)

    margin("page_header", layout.header, _HEADER_TOP)
    top = _TOP
    for band in layout.bands:
        ends = []
        for left, right, blocks in band:
            y = top
            for name in blocks.split():
                y = block(name, (left, right), y) + _GAP
            ends.append(y)
        top = max(ends)
    if top - _GAP > _BOTTOM:
        raise ValueError(f"{layout.name}: the text does not fit the page, it ends at {top - _GAP}")
    margin("page_footer", layout.footer, _FOOTER_TOP)
    _check_apart(canvas.elements, layout.name)
    return canvas.image, canvas.elements


# --- DocLang --------------------------------------------------------------------------------------


def _locations(box: Box, size: tuple[int, int]) -> Box:
    """The box on the model's scale: 512 steps over the width and over the height, rounded outwards."""
    (left, top, right, bottom), (width, height) = box, size
    return (
        left * 512 // width,
        top * 512 // height,
        min(511, -(-right * 512 // width)),
        min(511, -(-bottom * 512 // height)),
    )


_TAGS = {  # kind of element: name of its tag, and the opening markup before the locations
    "title": ("heading", '<heading level="2">'),  # the model gives the title of a page level 2 as well
    "heading": ("heading", '<heading level="2">'),
    "text": ("text", "<text>"),
    "table": ("table", "<table>"),
    "page_header": ("page_header", '<page_header><layer value="furniture"/>'),
    "page_footer": ("page_footer", '<page_footer><layer value="furniture"/>'),
}


def _element_doclang(element: _Element) -> str:
    name, opening = _TAGS[element.kind]
    locations = "".join(f'<location value="{value}"/>' for value in _locations(element.box, PAGE_SIZE))
    if element.kind == "table":
        cells = ["<ched/>"] + ["<fcel/>"] * (len(element.content) - 1)
        rows = zip(cells, element.content, strict=True)
        content = "".join("".join(tag + escape_text(cell) for cell in row) + "<nl/>" for tag, row in rows)
    else:
        content = escape_text(element.content)
    return f"{opening}{locations}{content}</{name}>"


def build_rendered_pages(seed: int = PAGE_SEED) -> dict[str, list[Page]]:
    """Draw the 48 training, 12 validation and 12 test pages. The same seed gives the same pages."""
    rng = random.Random(seed)
    source = f"drawn by pages.py with seed {seed}"
    pages: dict[str, list[Page]] = {}
    for split, count in PAGE_SPLIT.items():
        layouts = [layout for layout in _LAYOUTS if layout.split == split]
        pages[split] = []
        for index in range(count):
            layout = layouts[index % len(layouts)]
            image, elements = _draw_page(layout, rng)
            doclang = f"<doclang>{''.join(map(_element_doclang, elements))}</doclang>"
            page_id = f"rendered-{split}-{index:02d}"
            pages[split].append(Page(page_id, image, doclang, "rendered", layout.name, source))
    return pages


def pages_digest(pages: Mapping[str, Sequence[Page]]) -> str:
    """SHA-256 over the split, id, group, layout, DocLang and pixels of every page, in any order."""
    parts = [
        [split, page.id, page.group, page.layout, page.doclang, image_digest(page.image)]
        for split, part in pages.items()
        for page in part
    ]
    parts.sort(key=lambda part: part[:2])
    return hashlib.sha256(json.dumps(parts).encode("utf-8")).hexdigest()


# --- real pages -----------------------------------------------------------------------------------


def _open_shard(shard: int, opener: Any = None) -> Any:
    """A parquet reader for one test shard of DocLayNet that reads only the byte ranges it needs."""
    import pyarrow.parquet as pq

    url, (size, rows) = REAL_PAGE_URL.format(shard=shard), REAL_PAGE_SHARDS[shard]
    if opener is not None:
        reader = pq.ParquetFile(opener(url))
    else:
        declared = _with_retries(lambda: _declared_size(url))
        if declared != size:
            raise ValueError(f"DocLayNet test shard {shard}: declared size {declared} != pinned {size}")
        reader = pq.ParquetFile(_HttpRangeFile(url, size))
    if reader.metadata.num_rows != rows:
        raise ValueError(f"DocLayNet test shard {shard}: {reader.metadata.num_rows} rows, pinned {rows}")
    return reader


def _decode(data: bytes) -> Image.Image:
    return prepare_image(Image.open(io.BytesIO(data)))


def pdf_text(cells: Sequence[Sequence[Mapping[str, Any]]]) -> str:
    """The text of a DocLayNet row's `pdf_cells`: every cell's `text` in dataset order (the outer list, then
    the inner one), joined by single spaces. Each cell's text is kept as it is."""
    return " ".join(cell["text"] for group in cells for cell in group)


def fetch_real_pages(cache_dir: str | Path | None = None, *, opener: Any = None) -> dict[str, list[Page]]:
    """The 4 validation, 8 test and 24 replay pages of `REAL_PAGE_PINS`, without DocLang and with their PDF
    text. `adapt` trains on the replay pages, with the frozen model's own output as the target.

    They are read from the cache, an image file and a text file each, or from the Hub. A shard is opened only
    when a file of it is missing; then the images and the PDF cells of its first row group are read (35 to
    44 MB of images) and only the pinned rows are kept. An image or a text is refused unless its SHA-256
    matches its pin.
    """
    cache = Path(cache_dir) if cache_dir is not None else PAGE_CACHE_DIR / "real"
    rows: dict[int, Any] = {}  # the two columns of the shard that was opened last

    def row_of(pin: Mapping[str, Any]) -> Any:
        shard = pin["shard"]
        if shard not in rows:
            rows.clear()  # the pins are taken in order of shard, so one shard in memory is enough
            rows[shard] = _open_shard(shard, opener).read_row_group(0, columns=["image", "pdf_cells"])
        return rows[shard]

    def image(pin: Mapping[str, Any]) -> bytes:
        return row_of(pin).column("image")[pin["row"]].as_py()["bytes"]

    def text(pin: Mapping[str, Any]) -> bytes:
        return pdf_text(row_of(pin).column("pdf_cells")[pin["row"]].as_py()).encode("utf-8")

    pages: dict[str, list[Page]] = {"validation": [], "test": [], "replay": []}
    for pin in sorted(REAL_PAGE_PINS, key=lambda pin: pin["shard"]):  # stable: the pin order within a shard
        place = f"test shard {pin['shard']}, row {pin['row']}"
        page_id = f"doclaynet-test{pin['shard']}-row{pin['row']}"
        data = _pinned_file(cache / f"{page_id}.png", pin["sha256"], functools.partial(image, pin))
        words = _pinned_file(cache / f"{page_id}.txt", pin["text_sha256"], functools.partial(text, pin))
        source = f"DocLayNet v1.2, {place}: {pin['document']}, page_no {pin['page']}"
        page = Page(page_id, _decode(data), None, "real", None, source, words.decode("utf-8"))
        pages[pin["split"]].append(page)
    return pages


def fetch_demo_page(cache_dir: str | Path | None = None) -> Page:
    """IBM's sample page, from the repository and revision of the 500M model."""
    cache = Path(cache_dir) if cache_dir is not None else PAGE_CACHE_DIR / "demo"
    model = VARIANTS["500m"]
    url = f"https://huggingface.co/{model.model_id}/resolve/{model.revision}/{DEMO_PAGE}"
    data = _pinned_file(cache / DEMO_PAGE, DEMO_PAGE_SHA256, lambda: _download(url))
    source = f"{model.model_id} at {model.revision}, {DEMO_PAGE}"
    return Page(Path(DEMO_PAGE).stem, _decode(data), None, "demo", None, source)
