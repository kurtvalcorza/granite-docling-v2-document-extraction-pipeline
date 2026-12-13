---
license: apache-2.0
library_name: transformers
pipeline_tag: image-text-to-text
base_model: ibm-granite/granite-4.0-1b
base_model_relation: finetune
language:
  - en
  - zh
  - ja
  - ko
  - ar
  - de
  - es
  - fr
  - it
  - nl
  - pl
  - pt
tags:
  - granite
  - docling
  - doclang
  - ocr
  - document-parsing
  - document-conversion
  - layout-analysis
  - table-recognition
  - formula-recognition
  - vllm
  - mlx
---

<p align="center">
  <img src="assets/granite_docling_v2.png" width="300" alt="Three Docling ducks with hammers and chisels carving a granite statue of a duck that holds a DocLang scroll">
</p>

<h1 align="center">Granite Docling V2 2B</h1>

<p align="center">
  <b>Lean on compute, rich in structure: any page becomes DocLang, with text, tables, formulas, layout and every picture described.</b>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2611.37727">📄 Technical report</a> ·
  <a href="https://docling.ai/benchmarks">📊 Benchmark Explorer</a> ·
  <a href="https://huggingface.co/spaces/ibm-granite/granite-docling-v2-playground">🤗 Demo</a> ·
  <a href="https://github.com/docling-project/docling">🦆 Docling</a> ·
  <a href="https://huggingface.co/ibm-granite/granite-docling-v2-500m">⚡ 500M sibling</a>
</p>

**Granite Docling V2 2B** is a compact vision-language model that converts a page image into
**DocLang**, a markup language that records each element's type, position and reading order along with its
content. One generation gives you headings, paragraphs, lists, tables with merged and header cells, LaTeX formulas,
code, pictures with their captions and the text printed inside them, and page headers and footers. You can export the result to Markdown, HTML or JSON
with [`docling-core`](https://github.com/docling-project/docling-core). It succeeds [SmolDocling](https://huggingface.co/docling-project/SmolDocling-256M-preview) and
[Granite-Docling 258M](https://huggingface.co/ibm-granite/granite-docling-258M), from the Docling team at IBM.

- 🏆 **Top accuracy**: 95.8% content 1 − NED pooled over 20,502 pages from ten benchmarks, ahead of every
  system we compared, including models more than twice its size. The edit distance falls from 23.3% with
  Granite-Docling 258M to 4.2%, more than five times lower.
- 🧱 **Structure is part of the output**: every element carries its type and bounding box. Tables keep their
  full cell structure, and inline math, sub- and superscripts are marked inside the text.
- 🖼️ **Pictures are read, not skipped**: each picture keeps its type, its caption and the text printed inside it; the `[<detailed>]` prompt adds a description.
- 🎯 **Prompt for only what you need**: ask for just the tables, the formulas, or the text with boxes, and the
  model decodes nothing else.
- 🌍 **Multilingual**: far stronger than Granite-Docling 258M beyond English, above all on Chinese, Japanese, Korean, Hindi, Russian and Arabic, and on mixed Chinese–English pages.
- ✍️ **Handwriting**: reads handwritten notes and forms far better than Granite-Docling 258M, though printed text remains more accurate.
- 🚀 **Fast and light**: about 10 pages per second on one H100 with vLLM and MTP speculative decoding, about 7 without. Runs in 🤗 Transformers, vLLM and MLX.

<p align="center">
  <img src="assets/accuracy_vs_speed_v4.png" width="900" alt="Accuracy against speed on one H100: Granite Docling V2 2B is the most accurate system at about 10 pages per second and its Flash edition at about 12; Granite Docling V2 500M reaches 94.0% at about 18.5 pages per second; its Flash edition, at about 24, is ahead of Nemotron 3.5 Parse on both axes; dots.mocr, MinerU 2.5 Pro, Chandra, Unlimited-OCR 2 and LightOnOCR 3 are slower or less accurate">
  <br>
  <sub>Page content 1 − NED (all text on the page, including table cells, formulas and code), pooled over 20,502 pages
  from ten benchmarks, against throughput on one H100 (the setup of the <a href="#throughput">Throughput</a> table:
  <code>vllm serve</code>, each system with the settings its model card recommends, 2,078 ParseBench pages, peak over
  8–256 pages in flight). Granite Docling V2 uses MTP speculative decoding and Nemotron 3.5 Parse its DFlash2 drafter.
  The 2B <i>Flash</i> and 500M <i>Flash</i> points have the accuracy of the 2B and 500M and are available in the
  <a href="https://www.ibm.com/products/docling">IBM watsonx editions of Docling</a>. Bubble area is proportional to
  parameter count; a double ring marks two-pass systems.</sub>
</p>

## What is DocLang?

DocLang is an XML vocabulary for documents. Each element opens with its type, then its bounding box as four
**location tokens** (`x0 y0 x1 y1` on a 512 × 512 grid from the top-left corner), then its content. Captions sit
inside the table, picture, code or formula they describe. Tables use
[OTSL](https://arxiv.org/abs/2305.03393) cell tokens (`<ched/>` header, `<fcel/>` filled cell, `<nl/>` row
break, plus merge tokens). Formulas are LaTeX, and inline formatting such as bold, superscript and handwriting is
marked inside running text.

<p align="center">
  <img src="assets/doclang.png" width="850" alt="A two-column page with a page header, headings, paragraphs, a numbered list, a formula, a captioned picture, a table with merged and section cells, a footnote and a page footer, numbered in reading order, next to its abridged DocLang markup, which includes a picture description from the detailed prompt">
</p>

Every tag and every coordinate is a **single token**, so a page's full structure costs far fewer tokens than
HTML. The format is strict enough to validate mechanically. A DocLang page converts losslessly into a
[`DoclingDocument`](https://github.com/docling-project/docling-core) and from there into Markdown, HTML or JSON.
DocLang is the successor of the DocTags format used by
[SmolDocling](https://huggingface.co/docling-project/SmolDocling-256M-preview) and
[Granite-Docling 258M](https://huggingface.co/ibm-granite/granite-docling-258M).
[DocLang 0.9 specification →](https://doclang.ai/)

## Quick start

### 🤗 Transformers

```bash
pip install "transformers>=5.23.0" torch torchvision pillow docling-core
```

```python
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

model_id = "ibm-granite/granite-docling-v2-2b"
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda")

image = Image.open("page.png").convert("RGB")
messages = [{"role": "user", "content": [
    {"type": "image", "image": image},
    {"type": "text", "text": "<doclang>"},
]}]
inputs = processor.apply_chat_template(
    messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
).to(model.device, dtype=torch.bfloat16)

output = model.generate(**inputs, max_new_tokens=16384, do_sample=False)
doclang = processor.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=False)
doclang = doclang.removesuffix(processor.tokenizer.eos_token)
print(doclang)
```

<div style="background-color: #faf5ff; border: 1px solid #e9d5ff; color: #7e22ce; padding: 12px 16px; border-radius: 12px; margin-bottom: 16px;">
<strong>Important:</strong> Decode with <code>skip_special_tokens=False</code>. DocLang tags and location tokens are special tokens, and skipping
them leaves bare text.
</div>

### ⚡ vLLM

<!-- RELEASE: once a vLLM release includes Granite Docling, pin that release here instead of the nightly. -->
```bash
pip install -U vllm --pre "transformers==5.23.0" \
  --extra-index-url https://wheels.vllm.ai/nightly
```

**Server (highest throughput).** The model drafts 3 tokens per step with its own multi-token-prediction (MTP)
heads; the output is the same as without them. On one H100 this setup converts about 10 pages per second, compared with about 7 without MTP.

```bash
vllm serve ibm-granite/granite-docling-v2-2b \
  --model-impl transformers \
  --max-model-len 32768 \
  --max-num-batched-tokens 16384 \
  --limit-mm-per-prompt '{"image": 1}' \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}' \
  --api-server-count 8
```

<details>
<summary><b>Python client</b> (sends many pages in parallel)</summary>

```python
import base64
import mimetypes
from concurrent.futures import ThreadPoolExecutor

from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")
model = client.models.list().data[0].id

def convert(path):
    with open(path, "rb") as f:
        url = f"data:{mimetypes.guess_type(path)[0]};base64,{base64.b64encode(f.read()).decode()}"
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": url}},
            {"type": "text", "text": "<doclang>"},
        ]}],
        temperature=0.0,
        max_tokens=16384,
        extra_body={"skip_special_tokens": False},
    )
    return response.choices[0].message.content

pages = ["page-1.png", "page-2.png", "page-3.png"]
with ThreadPoolExecutor(64) as pool:  # keep many pages in flight
    for page, doclang in zip(pages, pool.map(convert, pages)):
        print(page, doclang[:200])
```

Send one page per request and keep 64 or more in flight. `--api-server-count 8` spreads the image preprocessing
over eight processes; give the server about 32 CPU cores. `--max-num-batched-tokens 16384` fits the largest pages
(two-page spreads).

</details>

<details>
<summary><b>Offline batch</b> (no server)</summary>

```python
from PIL import Image
from transformers import AutoProcessor
from vllm import LLM, SamplingParams

model_id = "ibm-granite/granite-docling-v2-2b"
llm = LLM(
    model=model_id,
    model_impl="transformers",
    max_model_len=32768,
    max_num_batched_tokens=16384,
    limit_mm_per_prompt={"image": 1},
    speculative_config={"method": "mtp", "num_speculative_tokens": 3},
)
processor = AutoProcessor.from_pretrained(model_id)
prompt = processor.apply_chat_template(
    [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "<doclang>"}]}],
    tokenize=False, add_generation_prompt=True,
)
params = SamplingParams(temperature=0.0, max_tokens=16384, skip_special_tokens=False)

pages = ["page-1.png", "page-2.png", "page-3.png"]
requests = [{"prompt": prompt, "multi_modal_data": {"image": Image.open(p).convert("RGB")}} for p in pages]
for page, out in zip(pages, llm.generate(requests, params)):
    doclang = out.outputs[0].text
    print(page, doclang[:200])
```

For a PDF, render each page to an image (for example with `pypdfium2` at **144 DPI**) and pass the pages as one batch.

</details>

### 🍎 MLX

Runs on Apple silicon with [MLX-VLM](https://github.com/Neywa-Labs/mlx-vlm), with no conversion.

```bash
pip install "mlx-vlm>=0.8.1" pillow docling-core
```

```python
from mlx_vlm import generate, load
from mlx_vlm.prompt_utils import apply_chat_template

model_id = "ibm-granite/granite-docling-v2-2b"
model, processor = load(model_id)
prompt = apply_chat_template(processor, model.config, "<doclang>", num_images=1)

result = generate(model, processor, prompt, image=["page.png"], max_tokens=16384, temperature=0.0)
doclang = result.text
print(doclang)
```

The output keeps the DocLang tags and location tokens.

<details>
<summary>Command line, batches, 8-bit weights and speculative decoding</summary>

**Command line**

```bash
mlx_vlm.generate --model ibm-granite/granite-docling-v2-2b \
  --image page.png --prompt "<doclang>" --max-tokens 16384 --temperature 0
```

**Several pages.** `batch_generate` adds the chat template itself, so give it the bare prompt. For a PDF, render
each page to an image (for example with `pypdfium2` at **144 DPI**).

```python
from mlx_vlm.generate import batch_generate

pages = ["page-1.png", "page-2.png", "page-3.png"]
response = batch_generate(model, processor, images=pages, prompts=["<doclang>"] * len(pages), max_tokens=16384)
for page, doclang in zip(pages, response.texts):
    print(page, doclang[:200])
```

**Less memory.** The checkpoint needs about 6 GB in bfloat16. An 8-bit copy needs about 4 GB and is faster.
Give `./granite-docling-v2-2b-8bit` as the model after this:

```bash
mlx_vlm.convert --hf-path ibm-granite/granite-docling-v2-2b \
  --mlx-path ./granite-docling-v2-2b-8bit -q --q-bits 8
```

<!-- RELEASE: once an MLX-VLM release after 0.8.1 contains https://github.com/Neywa-Labs/mlx-vlm/pull/2830,
     replace the git install below with that version. -->
**Speculative decoding.** The multi-token prediction heads of the checkpoint draft up to three tokens for each
step, and the model verifies them. The drafter is in MLX-VLM's main branch and not yet in a release, so install
it from GitHub. Give the original checkpoint as the draft model:

```bash
pip install -U "mlx-vlm @ git+https://github.com/Neywa-Labs/mlx-vlm.git"
mlx_vlm.generate --model ./granite-docling-v2-2b-8bit \
  --draft-model ibm-granite/granite-docling-v2-2b \
  --image page.png --prompt "<doclang>" --max-tokens 16384 --temperature 0
```

```python
from mlx_vlm.speculative.drafters import load_drafter

draft_model, draft_kind = load_drafter("ibm-granite/granite-docling-v2-2b")
result = generate(model, processor, prompt, image=["page.png"], max_tokens=16384, temperature=0.0,
                  draft_model=draft_model, draft_kind=draft_kind)
```

Greedy decoding of one page is about 1.9× faster. The gain is smaller in a batch and with sampling.

</details>


### 📝 Export to Markdown, HTML or JSON

```python
from docling_core.transforms.deserializer.doclang import DocLangDocDeserializer

document = DocLangDocDeserializer().deserialize_str(doclang)
print(document.export_to_markdown())
document.save_as_markdown("page.md")
document.save_as_html("page.html")
document.save_as_json("page.json")
```

<!-- RELEASE: restore once Docling has the Granite Docling V2 presets (preset name and minimum Docling version to confirm).

### 🦆 Docling

```bash
pip install -U docling
docling --pipeline vlm --vlm-model granite_docling_v2_2b document.pdf
```
-->

## Prompts

The default prompt `<doclang>` converts the whole page. A **task prompt** lists the tasks you want in
square brackets after `<doclang>`, allowing you to control what the model generates.

The complete list of supported tasks is: `<ocr>`, `<table>`, `<formula>`, `<picture>`, `<code>`,
`<layout>` and `<detailed>`.

The prompts in the table below are **examples only, not an exhaustive list**. You can use any
combination of the supported tasks, in any order, provided that the exact prompt structure is preserved.

| Prompt | Output |
| --- | --- |
| `<doclang>` | The full page: every element with its type, location and content |
| `<doclang> [<table>]` | Only the tables |
| `<doclang> [<table>, <formula>]` | Only the tables and formulas |
| `<doclang> [<ocr>, <layout>]` | Text with location tokens; without `<layout>` the output has content only |
| `<doclang> [<detailed>]` | The full page plus a generated description of each picture |

<div style="background-color: #faf5ff; border: 1px solid #e9d5ff; color: #7e22ce; padding: 12px 16px; border-radius: 12px; margin-bottom: 16px;">
<strong>Important:</strong> Write task prompts exactly as in the table: one space after <code>&lt;doclang&gt;</code>, tasks in angle
brackets, separated by <code>, </code>. Other spacing or punctuation lowers quality. The model only takes <code>&lt;doclang&gt;</code>
and these task prompts; it does not follow free-form instructions or answer questions.
</div>

<p align="center">
  <img src="assets/prompts.png" width="850" alt="Outputs of four prompts on the same page: table only, formula only, text with layout, and the detailed prompt adding a picture description">
  <br>
  <sub>Abridged outputs for the page shown above. Small gray numbers are location tokens, shown by their values.</sub>
</p>

Task prompts also work on crops of a single element.
When the requested content is absent, the model returns an empty `<doclang></doclang>`.

## Model size

| Part | Parameters |
| --- | ---: |
| Vision encoder (SigLIP2, 27 layers) | 414M |
| Connector to the language model (pixel shuffle, DeepStack) | 55M |
| Language decoder (Granite 4.0, 24 layers) | 1,460M |
| Token embeddings (133,800 tokens × 2,048) | 274M |
| **Model** | **2.2B** |
| Output head (133,800 × 2,048, not shared with the token embeddings) | 274M |
| MTP heads (3 layers, 69M each) | 208M |
| **All weights in the checkpoint** | **2.68B** |

The 2.2B covers the vision encoder, the connector and the language model with its token embeddings, as in the
technical report. The output head has the shape of the token embeddings but its own weights; counted with it, the
model has 2.48B parameters. The MTP heads are stored in the checkpoint and used only for speculative decoding: they
draft tokens that the model then checks. The parameter count shown on the Hub covers every stored weight, 2.68B.

## Evaluation

<div style="background-color: #f0f9ff; border: 1px solid #bae6fd; color: #0369a1; padding: 12px 16px; border-radius: 12px; margin-bottom: 16px;">
<strong>Note:</strong> We score every system against <strong>ground truth that we converted to DocLang and revised by hand</strong>, with one
scorer and one conversion path for all models. These numbers are <strong>not comparable</strong> with scores published on the
original benchmarks or their leaderboards. Per-page predictions for the public benchmarks are browsable in the
<a href="https://docling.ai/benchmarks" style="color:#0284c7; font-weight:bold; text-decoration:underline;">Docling Benchmark Explorer</a>, a live
resource that we keep extending with new datasets, tasks and features.
</div>

**Content 1 − NED** (%, higher is better) is the character-level similarity of the whole page's text, weighted
by characters. Missing and invented text count as errors. Greedy decoding with the `<doclang>` prompt.

| Model | Params | OmniDocBench 1.6 | DocLayNet v1 | DocLayNet v2† | Creative Layouts† | MDPBench | ParseBench | ParseBench v2 | olmOCR-Bench | RealDocBench | VAREX | **All (20,502 pages)** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Granite Docling V2 2B** | 2.2B | 95.6 | 98.2 | **95.8** | **97.7** | **92.5** | **96.5** | **92.6** | 98.2 | **91.3** | **97.7** | **95.8** |
| **Granite Docling V2 500M** | 0.54B | 93.6 | 97.3 | 94.8 | 96.9 | 83.3 | 94.5 | 91.1 | 96.9 | 87.5 | 95.7 | 94.0 |
| dots.mocr | 3B | 96.0 | **98.6** | 93.8 | 94.9 | 92.4 | 95.6 | 88.3 | **98.3** | 78.8 | 87.8 | 93.5 |
| MinerU 2.5 Pro | 1.2B | **97.2** | 97.6 | 94.7 | 97.1 | 89.6 | 94.9 | 86.8 | 97.8 | 81.5 | 89.3 | 93.0 |
| Nemotron 3.5 Parse | 0.6B | 92.1 | 97.0 | 93.2 | 97.0 | 82.1 | 93.8 | 86.6 | 96.5 | 78.0 | 87.8 | 91.6 |
| Chandra | 5.3B | 91.6 | 97.9 | 93.6 | 91.6 | 67.1 | 88.4 | 83.1 | 97.8 | 77.3 | 77.9 | 88.4 |
| Unlimited-OCR 2 | 3.3B | 84.8 | 96.5 | 90.5 | 97.4 | 58.9 | 87.4 | 85.5 | 95.4 | 77.2 | 86.9 | 88.2 |
| LightOnOCR 3 | 4B | 76.3 | 94.0 | 90.9 | 97.3 | 61.0 | 90.8 | 82.0 | 94.5 | 71.4 | 86.3 | 86.3 |
| LightOnOCR 3 | 0.8B | 66.1 | 93.3 | 88.5 | 97.2 | 50.7 | 91.1 | 80.9 | 96.6 | 79.5 | 84.0 | 84.4 |
| Granite-Docling 258M | 0.26B | 67.6 | 91.6 | 77.6 | 81.8 | 51.3 | 78.3 | 67.4 | 90.2 | 49.0 | 68.4 | 76.7 |

<sub>† Internal held-out benchmarks; their pages and ground truth are not released. Pages per benchmark:
1,649 / 4,999 / 2,067 / 1,034 / 673 / 2,023 / 4,297 / 1,403 / 580 / 1,777. Other systems are mapped to DocLang with
Docling's public converters. Every system is pooled over all pages, and an output that cannot be read as DocLang
scores 0. Scores are from the Explorer snapshot of 26 November 2026.</sub>
<!-- RELEASE: add TEDS / layout F1 columns if the paper's table is finalized. -->

### Throughput

Pages per second on one H100 80GB, end to end, at the best of 8, 64 and 256 pages in flight:

| Model | Params | Pages / s |
| --- | ---: | ---: |
| **Granite Docling V2 2B** + MTP (3 draft tokens) | 2.2B | 10.1 |
| **Granite Docling V2 2B** | 2.2B | 6.8 |
| Granite Docling V2 500M (density router) + MTP (3 draft tokens) | 0.54B | 18.5 |
| Granite Docling V2 500M (density router) | 0.54B | 14.2 |
| Nemotron 3.5 Parse + DFlash2 (16 draft tokens) | 0.6B | 20.4 |
| Granite-Docling 258M | 0.26B | 12.9 |
| LightOnOCR 3 | 0.8B | 9.8 |
| Unlimited-OCR 2 | 3.3B | 6.1 |
| LightOnOCR 3 | 4B | 4.3 |
| dots.mocr | 3B | 3.2 |
| MinerU 2.5 Pro (two passes per page) | 1.2B | 3.1 |
| Chandra | 5.3B | 1.8 |

<sub>(The same for every system: one H100 80GB, 32 CPU cores, `vllm serve` with `--api-server-count 8` (SGLang with eight
tokenizer workers for Unlimited-OCR 2, which vLLM cannot load), the same 2,078 ParseBench pages and no prefix or image
caching. Each system uses the server and request settings of its model card or official client, including its own
speculative decoding; Granite Docling V2 uses the commands in the vLLM section above. Timed end to end: image file
read, the system's own preprocessing and every request until the page's final text.)</sub>

## Citation

```bibtex
@misc{nassar2026granitedoclingv2technical,
      title={Granite Docling V2: Technical Report},
      author={Ahmed Nassar and Matteo Omenetti and Christoph Auer and Cesar Berrospi Ramis and Michele Dolfi and Said Gürbüz and Viktor Kuropiatnyk and Nikolaos Livathinos and Maksym Lysak and Ingmar Meijer and Tim Strohmeyer and Panos Vagenas and Valery Weber and Ahmetcan Yavuz and Daniel DeAlcala and Peter El Hachem and Vittorio Pippi and Emmanuele Vivoli and Peter Staar},
      year={2026},
      eprint={2611.37727},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2611.37727},
}
```

## License

Released under the [Apache 2.0 license](https://www.apache.org/licenses/LICENSE-2.0).
