"""FUNSD loader.

FUNSD (Jaume, Ekenel, Thiran, ICDAR-OST 2019) has 199 noisy scanned forms
(149 train / 50 test). Each annotation JSON lists text entities with:
  - label: question | answer | header | other
  - box:   [x0, y0, x1, y1] in image pixels
  - linking: [[from_id, to_id], ...], question -> answer pairs
  - words: word-level text and boxes

In FormBuddy, FUNSD is the ground truth for grounding "this box":
question entities are field labels, the linked answer entities are what was
filled in, and both carry bboxes, which is enough to score field localisation
(IoU) and answer accuracy.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Literal

from formbuddy.config import funsd_dir

Split = Literal["train", "test"]
_SPLIT_DIRS = {"train": "training_data", "test": "testing_data"}

Box = tuple[int, int, int, int]


def norm_text(s: str) -> str:
    """Comparison key for FUNSD text, which keeps scan-style spacing ("12 /10 /98").

    Lowercases and drops all whitespace. Used when scoring answers against ground truth.
    """
    return "".join(s.lower().split())


@dataclass(frozen=True)
class Entity:
    """One annotated text block on a form: a field label (question), its value (answer), a header or other text."""

    id: int
    text: str
    label: str
    box: Box
    links: tuple[tuple[int, int], ...] = ()

    @property
    def center(self) -> tuple[float, float]:
        """Centre point (x, y) of the entity's box, used to find the box nearest to a tap."""
        x0, y0, x1, y1 = self.box
        return ((x0 + x1) / 2, (y0 + y1) / 2)


@dataclass
class QAPair:
    """A field label (question entity) paired with the value written for it (answer entity)."""

    question: Entity
    answer: Entity


@dataclass
class FormDoc:
    """One FUNSD form: its id, split, image path and all annotated entities."""

    doc_id: str
    split: Split
    image_path: Path
    entities: list[Entity] = field(default_factory=list)

    def entity(self, eid: int) -> Entity:
        """Return the entity with this id (KeyError if absent)."""
        for e in self.entities:
            if e.id == eid:
                return e
        raise KeyError(eid)

    def by_label(self, label: str) -> list[Entity]:
        """All entities with the given label, e.g. every "question" (field label) on the form."""
        return [e for e in self.entities if e.label == label]

    def qa_pairs(self) -> list[QAPair]:
        """Question->answer pairs from the linking info (each link listed once)."""
        ids = {e.id: e for e in self.entities}
        seen: set[tuple[int, int]] = set()
        pairs: list[QAPair] = []
        for e in self.entities:
            for a, b in e.links:
                if (a, b) in seen or a not in ids or b not in ids:
                    continue
                seen.add((a, b))
                q, ans = ids[a], ids[b]
                if q.label == "question" and ans.label == "answer":
                    pairs.append(QAPair(q, ans))
        return pairs

    def answers_for(self, question_id: int) -> list[Entity]:
        """The answer entities linked to one question (a field can have several value blocks)."""
        return [p.answer for p in self.qa_pairs() if p.question.id == question_id]

    def entity_at(self, x: float, y: float, labels: tuple[str, ...] = ("question", "answer")) -> Entity | None:
        """Entity whose box contains (x, y); else the nearest one by centre distance.

        This is the offline version of resolving a tap on "this box".
        """
        cands = [e for e in self.entities if e.label in labels and e.text.strip()]
        if not cands:
            return None
        inside = [e for e in cands if e.box[0] <= x <= e.box[2] and e.box[1] <= y <= e.box[3]]
        pool = inside or cands
        return min(pool, key=lambda e: (e.center[0] - x) ** 2 + (e.center[1] - y) ** 2)


def _parse(path: Path, split: Split, image_dir: Path) -> FormDoc:
    """Read one FUNSD annotation JSON into a FormDoc (image path taken from the same file stem)."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    ents = [
        Entity(
            id=int(e["id"]),
            text=str(e.get("text", "")),
            label=str(e["label"]),
            box=tuple(int(v) for v in e["box"]),  # type: ignore[arg-type]
            links=tuple((int(a), int(b)) for a, b in e.get("linking", [])),
        )
        for e in raw["form"]
    ]
    return FormDoc(doc_id=path.stem, split=split, image_path=image_dir / f"{path.stem}.png", entities=ents)


def iter_forms(split: Split | None = None, root: Path | None = None) -> Iterator[FormDoc]:
    """Yield every form of one split ("train"/"test"), or of both, in file-name order."""
    root = root or funsd_dir()
    splits: list[Split] = [split] if split else ["train", "test"]
    for s in splits:
        base = root / _SPLIT_DIRS[s]
        ann_dir = base / "annotations"
        if not ann_dir.is_dir():
            raise FileNotFoundError(
                f"FUNSD annotations not found at {ann_dir}. Download FUNSD and set FUNSD_DIR (see README)."
            )
        for p in sorted(ann_dir.glob("*.json")):
            yield _parse(p, s, base / "images")


def load_form(doc_id: str, root: Path | None = None) -> FormDoc:
    """Load a single form by its id (file stem, e.g. "82092117"), searching both splits."""
    root = root or funsd_dir()
    for s, d in _SPLIT_DIRS.items():
        p = root / d / "annotations" / f"{doc_id}.json"
        if p.exists():
            return _parse(p, s, root / d / "images")  # type: ignore[arg-type]
    raise FileNotFoundError(f"No FUNSD form with id {doc_id!r} under {root}")
