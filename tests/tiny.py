"""A tiny random Granite Docling V2 with the real processor and vocabulary, for tests that need no weights."""

from __future__ import annotations

import hashlib
import json
import shutil

import torch
from transformers import AutoProcessor, GraniteDoclingConfig, GraniteDoclingForConditionalGeneration

from granite_docling_v2_document_extraction_pipeline import (
    VARIANTS,
    GraniteDoclingV2Pipeline,
    default_weights_dir,
)


def tiny_pipeline(variant: str = "500m") -> GraniteDoclingV2Pipeline:
    """The variant's own configuration with small widths and depths. Its text is meaningless.

    The weights are drawn much wider than usual. With the normal spread the output barely depends on the
    image, and tests would pass even with the wrong image features.
    """
    folder = default_weights_dir(variant)
    values = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    text = {"hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 4, "num_attention_heads": 4}
    vision = {"hidden_size": 48, "intermediate_size": 96, "num_hidden_layers": 3, "num_attention_heads": 4}
    wide = {"initializer_range": 0.2, "embedding_multiplier": 1.0, "attention_multiplier": 0.25}
    values["text_config"] |= text | wide | {"num_key_value_heads": 2, "residual_multiplier": 1.0}
    values["vision_config"] |= vision | {"out_hidden_size": 64, "deepstack_visual_indexes": [0, 1, 2]}
    values["vision_config"]["initializer_range"] = 0.1
    if values["density_router_hidden_size"] is not None:
        values["density_router_hidden_size"] = 16
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = GraniteDoclingForConditionalGeneration(GraniteDoclingConfig(**values))
    model.generation_config.pad_token_id = model.config.pad_token_id
    model.generation_config.eos_token_id = model.config.text_config.eos_token_id
    processor = AutoProcessor.from_pretrained(folder, local_files_only=True)
    return GraniteDoclingV2Pipeline(model.float().eval().requires_grad_(False), processor, variant)


def write_snapshot(pipe, root):
    """A model as a complete snapshot that `from_pretrained` accepts."""
    pipe.model.save_pretrained(root)
    for name in ("chat_template.jinja", "processor_config.json", "tokenizer.json", "tokenizer_config.json"):
        shutil.copyfile(default_weights_dir("500m") / name, root / name)
    files = [
        {"path": p.name, "bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
        for p in sorted(root.iterdir())
    ]
    manifest = {"modelId": VARIANTS["500m"].model_id, "revision": VARIANTS["500m"].revision, "files": files}
    (root / "dimer-base-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root
