"""CLIP zero-shot triage: is the image a form (in scope)? which kind of form (-> form_id)?

The image is scored against text prompts from data/tool_db/form_types.json: 8 form types plus
4 off-scope classes (selfie, scene, object, app screenshot). P(form) = sum of the form-type
probabilities. Only in-scope images go on to the VLM (design decision D3: saves a 3-8 s VLM call
and blocks off-scope abuse). The same CLIP model also gives image embeddings, used to compare
two uploaded forms ("is this the same form as before?").
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from functools import lru_cache

import numpy as np
from PIL import Image

from formbuddy.config import TOOL_DB_DIR, device, hf_snapshot, profile, thresholds


@dataclass
class TriageResult:
    """CLIP verdict for one image."""

    in_scope: bool
    p_form: float
    form_id: str  # best form type (always filled, even if out of scope)
    top_types: list[tuple[str, float]] = field(default_factory=list)  # top-3 form types
    offscope_label: str | None = None  # best non-form class when out of scope

    def as_dict(self) -> dict:
        """JSON-friendly view for the trace log."""
        return asdict(self)


@lru_cache(maxsize=1)
def _labels() -> tuple[list[str], list[str], list[str]]:
    """(class ids, prompts, kinds) from form_types.json; kind is 'form' or 'offscope'."""
    d = json.loads((TOOL_DB_DIR / "form_types.json").read_text(encoding="utf-8"))
    ids, prompts, kinds = [], [], []
    for t in d["form_types"]:
        ids.append(t["form_id"])
        prompts.append(t["prompt"])
        kinds.append("form")
    for t in d["not_a_form"]:
        ids.append(t["label"])
        prompts.append(t["prompt"])
        kinds.append("offscope")
    return ids, prompts, kinds


def _features(out):
    """Projected CLIP embedding as a tensor. Transformers 5 returns an output object (pooler_output = projection)."""
    return out.pooler_output if hasattr(out, "pooler_output") else out


@lru_cache(maxsize=1)
def _model():
    """Load CLIP + its own processor once, and pre-compute the prompt text embeddings."""
    import torch
    from transformers import CLIPModel, CLIPProcessor

    path = hf_snapshot(profile()["embedding"]["model"])
    model = CLIPModel.from_pretrained(path).to(device()).eval()
    proc = CLIPProcessor.from_pretrained(path)
    _, prompts, _ = _labels()
    with torch.no_grad():
        t = proc(text=prompts, return_tensors="pt", padding=True).to(device())
        text_emb = _features(model.get_text_features(**t))
        text_emb = text_emb / text_emb.norm(dim=-1, keepdim=True)
    return model, proc, text_emb


def embed_image(img: Image.Image) -> np.ndarray:
    """L2-normalised CLIP image embedding (512-d), for image-to-image similarity."""
    import torch

    model, proc, _ = _model()
    with torch.no_grad():
        x = proc(images=img.convert("RGB"), return_tensors="pt").to(device())
        e = _features(model.get_image_features(**x))
        e = e / e.norm(dim=-1, keepdim=True)
    return e[0].cpu().numpy()


def classify(img: Image.Image) -> TriageResult:
    """Zero-shot triage of one image: in scope or not, and the most likely form type."""
    import torch

    model, _, text_emb = _model()
    ids, _, kinds = _labels()
    img_emb = torch.from_numpy(embed_image(img)).to(text_emb.device)
    with torch.no_grad():  # logit_scale is a trainable parameter; no gradients needed here
        logits = model.logit_scale.exp() * img_emb @ text_emb.T
    probs = logits.softmax(dim=-1).cpu().numpy()

    form_idx = [i for i, k in enumerate(kinds) if k == "form"]
    off_idx = [i for i, k in enumerate(kinds) if k == "offscope"]
    p_form = float(probs[form_idx].sum())
    ranked = sorted(form_idx, key=lambda i: -probs[i])
    in_scope = p_form >= thresholds()["clip_form_min_prob"]
    return TriageResult(
        in_scope=in_scope,
        p_form=round(p_form, 3),
        form_id=ids[ranked[0]],
        top_types=[(ids[i], round(float(probs[i]) / max(p_form, 1e-9), 3)) for i in ranked[:3]],
        offscope_label=None if in_scope else ids[max(off_idx, key=lambda i: probs[i])],
    )


def similarity(a: Image.Image, b: Image.Image) -> float:
    """Cosine similarity of two images' CLIP embeddings (1.0 = identical look)."""
    return round(float(embed_image(a) @ embed_image(b)), 3)
