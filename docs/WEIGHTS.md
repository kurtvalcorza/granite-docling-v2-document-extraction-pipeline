# Weight provenance

Both checkpoints are pinned to a commit and checked file by file against a committed manifest before any load. There is
no fallback revision. The weights themselves are never committed (`weights/**/*.safetensors` is git-ignored).

| | 500M (default, adapted) | 2B (optional, inference only) |
|---|---|---|
| Upstream | `ibm-granite/granite-docling-v2-500m` | `ibm-granite/granite-docling-v2-2b` |
| Revision | `5c755096c2bda47ca448794fb842f758dd959a58` | `1188de9c73d1944d15bbd03ea8691fffe9d1ac09` |
| Manifest | `weights/granite-docling-v2-500m/dimer-base-manifest.json` | `weights/granite-docling-v2-2b/dimer-base-manifest.json` |
| Weights file | `model.safetensors`, 1,153,217,716 bytes | `model.safetensors`, 5,367,138,000 bytes |
| Weights SHA-256 | `eb24074394103f012c7286c221bcc44bd90724b1d0ee7a592efb205cdeac8338` | `c2b92b0eb8d8d94b839f186d4fc6a622dca4e512ca893b5b191439db56cb86a3` |
| Weights obtained by | downloaded, hashed, compared with the Hub's LFS SHA-256 | **not downloaded**: size and SHA-256 are the Hub's LFS metadata for that revision |
| Weights files | 1 (no shards, no index file) | 1 (no shards, no index file) |
| Files in manifest | 9, 1,166,755,289 bytes | 9, 5,380,675,848 bytes |
| Decoder layers (`config.json`) | 28 | 24 |
| Density router | `model.density_router.*` tensors present | `density_router_hidden_size` is null in `config.json` |

## Measured on the 2B

The 2B weights were downloaded on Colab, not on this machine, by `probe/two_b.ipynb` (2026-12-12,
`docs/execution-evidence/2026-12-12-two-b-page/`); the manifest's SHA-256 held. Its `lm_head` answer:

> TIED IN EFFECT: model.safetensors stores lm_head.weight, identical to the stored embeddings, and the loaded lm_head
> shares storage with the input embeddings.

Loaded in float32 on a T4 it took 8.84 GB of GPU memory.

## Licence

Both repositories declare `license: apache-2.0` in the front matter of their `README.md`, carry the Hub tag
`license:apache-2.0`, and say "Released under the Apache 2.0 license" in the README's License section. No
discrepancy was found between those places. The upstream repositories contain no separate LICENSE file; the licence
text does not travel with the manifest's files, so redistributing the weights means adding it.

## What was measured on the 500M

Read from the safetensors header of the downloaded `model.safetensors` (68,264 header bytes): 543 tensors, all `BF16`;
metadata `{"format": "pt"}`. 39 tensors are named `mtp.*` (the multi-token-prediction heads the spec says Transformers
ignores) and 6 are `model.density_router.*`. The 2B weights were not opened, so nothing is recorded about their tensors
beyond what the Hub lists (one file) and what its `config.json` says (`dtype: bfloat16`).

## Left out of the manifests

Each manifest's `excludedUpstream` lists them with their sizes. They are not downloaded and not verified.

- `.gitattributes` (Hub repository plumbing).
- Images: `assets/accuracy_vs_speed_v4.png`, `assets/doclang.png`, `assets/granite_docling_v2.png`,
  `assets/prompts.png`, `docling_technical_report_p1.png`.
- Neither repository holds a pickle (`.bin`, `.pt`, `.pth`, `.ckpt`, `.pkl`) or ONNX file at these revisions. The tool
  would leave such files out too, and a test fails if any of those suffixes enters a manifest.

`model.sig` (a Sigstore bundle, about 8.4 KB) is kept in the manifest as a file. Its signature was not verified here.
`tokenizer.json` is byte-identical in both variants (same SHA-256) and is committed twice, 13,385,514 bytes each.

## Fresh clone

`stage_missing_files(variant=..., allow_download=True)` fetches only manifest-listed files absent on disk, at the pinned
revision and without a token. `verify_snapshot(variant=...)` then checks the size and SHA-256 of every file. It also
refuses a manifest that does not list `model.safetensors`, and any file in the folder that the manifest does not list
(only the manifest itself and the `.cache/` folder are allowed).

Neither function deletes or replaces a file. If one fails the check, delete it yourself and stage it again. A 2B snapshot
is complete only after its weights are downloaded (5.4 GB). `weights/** -text` in `.gitattributes` stops line-ending
conversion from breaking the committed digests.

## Re-staging

`python tools/stage_snapshot.py --variant 500m|2b` rebuilds a manifest from the Hub. Every downloaded file is compared
with the Hub's own record (LFS SHA-256, or the git blob id for plain files). It refuses to overwrite a manifest whose
content would differ unless `--replace-manifest` is passed.
