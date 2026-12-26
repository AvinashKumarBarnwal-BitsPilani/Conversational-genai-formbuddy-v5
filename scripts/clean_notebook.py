"""Clean a notebook downloaded from Colab before it is submitted (D1: the demo outputs stay saved in the cells).

Removes only what can't be shown outside Colab: progress-bar widget outputs (Colab does not save widget state, so
they appear as "Could not render content for application/vnd.jupyter.widget-view+json") and the widget metadata.
Text, tables, marked images and audio players are kept.

Run:  python scripts/clean_notebook.py notebooks/FormBuddy_MP2_V5.ipynb [out.ipynb]   (default: overwrite)
"""
import json
import sys

WIDGET = "application/vnd.jupyter.widget-view+json"


def clean(nb: dict) -> int:
    """Drop widget outputs and metadata in place; return how many outputs were removed."""
    removed = 0
    for cell in nb.get("cells", []):
        outs = cell.get("outputs")
        if outs is None:
            continue
        keep = [o for o in outs if WIDGET not in o.get("data", {})]
        removed += len(outs) - len(keep)
        cell["outputs"] = keep
        cell.get("metadata", {}).pop("widgets", None)
    nb.get("metadata", {}).pop("widgets", None)
    return removed


if __name__ == "__main__":
    src = sys.argv[1]
    dst = sys.argv[2] if len(sys.argv) > 2 else src
    nb = json.load(open(src, encoding="utf-8"))
    n = clean(nb)
    json.dump(nb, open(dst, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"removed {n} widget outputs -> {dst}")
