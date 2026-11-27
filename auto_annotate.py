"""Auto-annotate images with a Qwen vision-language model served by LM Studio.

The image folder is expected to contain some images already labelled with
LabelMe (a ``<image>.json`` next to the image).  Those are used to:

* learn the label set (unless --labels is given), and
* serve as few-shot examples shown to the model.

Every image without a LabelMe JSON (or with an empty one) is sent to the model,
and its boxes are written back as a LabelMe JSON of rectangle shapes, so you can
open the folder in LabelMe and review / correct the result.

Usage:
    python auto_annotate.py path/to/images
    python auto_annotate.py path/to/images --model qwen3.5-9b --shots 3 --limit 5
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import random
import re
import sys
from pathlib import Path

import requests
from PIL import Image, ImageOps

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


# --------------------------------------------------------------------------- data
def find_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS)


def load_labelme(img: Path) -> dict | None:
    js = img.with_suffix(".json")
    if not js.exists():
        return None
    try:
        return json.loads(js.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None


def shape_to_box(shape: dict) -> tuple[float, float, float, float] | None:
    """Bounding box of any LabelMe shape (rectangle, polygon, circle, ...)."""
    pts = shape.get("points") or []
    if not pts:
        return None
    if shape.get("shape_type") == "circle" and len(pts) == 2:
        (cx, cy), (px, py) = pts
        r = ((px - cx) ** 2 + (py - cy) ** 2) ** 0.5
        return cx - r, cy - r, cx + r, cy + r
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


def open_image(img: Path) -> Image.Image:
    im = Image.open(img)
    im = ImageOps.exif_transpose(im)  # LabelMe also honours EXIF orientation
    return im.convert("RGB")


def encode_image(im: Image.Image, max_side: int) -> str:
    im = im.copy()
    im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


# --------------------------------------------------------------------------- prompt
def system_prompt(labels: list[str], hint: str) -> str:
    return (
        "You are an expert image annotator. Detect every object in the image that "
        "belongs to one of these labels: " + ", ".join(labels) + ".\n"
        + (hint.strip() + "\n" if hint else "")
        + "Return ONLY a JSON array, no prose. Each item: "
        '{"label": <one of the labels>, "bbox_2d": [x1, y1, x2, y2]} where the '
        "coordinates are integers normalised to 0-1000 relative to the image width "
        "and height (0,0 = top-left). Return [] if nothing is present."
    )


def example_answer(doc: dict, w: int, h: int, labels: set[str]) -> str:
    out = []
    for s in doc.get("shapes", []):
        box = shape_to_box(s)
        if box is None or s.get("label") not in labels:
            continue
        x1, y1, x2, y2 = box
        out.append({"label": s["label"],
                    "bbox_2d": [round(x1 / w * 1000), round(y1 / h * 1000),
                                round(x2 / w * 1000), round(y2 / h * 1000)]})
    return json.dumps(out)


def build_messages(target: Path, examples: list[Path], labels: list[str],
                   hint: str, max_side: int) -> list[dict]:
    msgs = [{"role": "system", "content": system_prompt(labels, hint)}]
    label_set = set(labels)
    for ex in examples:
        im = open_image(ex)
        doc = load_labelme(ex) or {}
        msgs.append({"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": encode_image(im, max_side)}},
            {"type": "text", "text": "Annotate this image."}]})
        msgs.append({"role": "assistant",
                     "content": example_answer(doc, im.width, im.height, label_set)})
    im = open_image(target)
    msgs.append({"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": encode_image(im, max_side)}},
        {"type": "text", "text": "Annotate this image."}]})
    return msgs


# --------------------------------------------------------------------------- model
def pick_model(base_url: str, wanted: str | None) -> str:
    try:
        ids = [m["id"] for m in requests.get(f"{base_url}/models", timeout=10).json()["data"]]
    except Exception as e:  # noqa: BLE001
        sys.exit(f"Cannot reach LM Studio at {base_url} ({e}). "
                 "Start the server in LM Studio (Developer tab) and load the model.")
    if wanted:
        if wanted not in ids:
            print(f"warning: model '{wanted}' not in LM Studio list {ids}; trying anyway")
        return wanted
    qwen = [i for i in ids if "qwen" in i.lower() and ("vl" in i.lower() or "3.5" in i)]
    if not qwen:
        sys.exit(f"No Qwen VL model found in {ids}; pass --model explicitly.")
    return qwen[0]


def ask(base_url: str, model: str, messages: list[dict], temperature: float,
        timeout: int, reasoning: str = "none") -> str:
    body = {"model": model, "messages": messages, "temperature": temperature,
            "max_tokens": 4096, "stream": False}
    if reasoning != "default":
        body["reasoning_effort"] = reasoning  # "none" switches Qwen3.5 thinking off
    r = requests.post(f"{base_url}/chat/completions", timeout=timeout, json=body)
    r.raise_for_status()
    choice = r.json()["choices"][0]
    if choice.get("finish_reason") == "length":
        print("   warning: reply cut off at max_tokens (thinking too long?)")
    return choice["message"].get("content") or ""


def parse_boxes(text: str) -> list[dict]:
    """Pull the JSON array out of a model reply (tolerates <think>, ``` fences, prose)."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"```(?:json)?", "", text)
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end <= start:
        return []
    try:
        data = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        # fall back to grabbing individual objects
        data = []
        for m in re.finditer(r"\{[^{}]*\}", text[start:end + 1]):
            try:
                data.append(json.loads(m.group()))
            except json.JSONDecodeError:
                pass
    return [d for d in data if isinstance(d, dict)]


# --------------------------------------------------------------------------- output
def to_shapes(items: list[dict], w: int, h: int, labels: list[str],
              coords: str, max_side: int = 10**9) -> list[dict]:
    lower = {l.lower(): l for l in labels}
    shapes = []
    for it in items:
        label = lower.get(str(it.get("label", "")).strip().lower())
        box = it.get("bbox_2d") or it.get("bbox") or it.get("box")
        if label is None or not isinstance(box, (list, tuple)) or len(box) != 4:
            continue
        try:
            x1, y1, x2, y2 = map(float, box)
        except (TypeError, ValueError):
            continue
        if coords == "norm1000":
            x1, x2, y1, y2 = x1 * w / 1000, x2 * w / 1000, y1 * h / 1000, y2 * h / 1000
        else:  # pixels of the resized image the model actually saw
            k = max(1.0, max(w, h) / max_side)
            x1, y1, x2, y2 = x1 * k, y1 * k, x2 * k, y2 * k
        x1, x2 = sorted((max(0, min(w, x1)), max(0, min(w, x2))))
        y1, y2 = sorted((max(0, min(h, y1)), max(0, min(h, y2))))
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        shapes.append({"label": label, "points": [[x1, y1], [x2, y2]],
                       "group_id": None, "description": "qwen auto",
                       "shape_type": "rectangle", "flags": {}})
    return shapes


def write_labelme(img: Path, shapes: list[dict], w: int, h: int) -> None:
    doc = {"version": "5.4.1", "flags": {}, "shapes": shapes,
           "imagePath": img.name, "imageData": None,
           "imageHeight": h, "imageWidth": w}
    img.with_suffix(".json").write_text(json.dumps(doc, indent=2), encoding="utf-8")


# --------------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path, help="folder of images + LabelMe JSONs")
    ap.add_argument("--url", default="http://localhost:1234/v1", help="LM Studio server URL")
    ap.add_argument("--model", help="model id in LM Studio (default: first Qwen VL model loaded)")
    ap.add_argument("--labels", help="comma-separated label list (default: from existing JSONs)")
    ap.add_argument("--hint", default="", help="extra instructions about the labels/domain")
    ap.add_argument("--shots", type=int, default=2, help="labelled example images per request")
    ap.add_argument("--max-side", type=int, default=1024, help="resize images to this longest side")
    ap.add_argument("--coords", choices=["norm1000", "pixel"], default="norm1000",
                    help="how the model's boxes are expressed (Qwen3+/3.5 use norm1000)")
    ap.add_argument("--reasoning", default="none",
                    choices=["none", "low", "medium", "high", "default"],
                    help="model thinking effort; 'none' is fastest (default)")
    ap.add_argument("--temperature", type=float, default=0.1)
    ap.add_argument("--timeout", type=int, default=600, help="seconds per request")
    ap.add_argument("--limit", type=int, help="annotate at most N images")
    ap.add_argument("--overwrite", action="store_true", help="also redo images that have shapes")
    ap.add_argument("--dry-run", action="store_true", help="print replies, write nothing")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    if not a.folder.is_dir():
        sys.exit(f"Not a folder: {a.folder}")
    images = find_images(a.folder)
    docs = {img: load_labelme(img) for img in images}
    labelled = [i for i in images if docs[i] and docs[i].get("shapes")]
    todo = images if a.overwrite else [i for i in images if i not in labelled]

    if a.labels:
        labels = [l.strip() for l in a.labels.split(",") if l.strip()]
    else:
        labels = sorted({s["label"] for i in labelled for s in docs[i]["shapes"] if s.get("label")})
    if not labels:
        sys.exit("No labels found in existing JSONs; pass --labels.")

    print(f"{len(images)} images, {len(labelled)} labelled, {len(todo)} to annotate")
    print(f"labels: {labels}")
    if a.limit:
        todo = todo[:a.limit]
    if not todo:
        return 0

    model = pick_model(a.url.rstrip("/"), a.model)
    print(f"model: {model}")
    rng = random.Random(a.seed)
    failed = 0
    for n, img in enumerate(todo, 1):
        pool = [e for e in labelled if e != img]
        examples = rng.sample(pool, min(a.shots, len(pool)))
        try:
            reply = ask(a.url.rstrip("/"), model,
                        build_messages(img, examples, labels, a.hint, a.max_side),
                        a.temperature, a.timeout, a.reasoning)
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"[{n}/{len(todo)}] {img.name}: request failed: {e}")
            continue
        im = open_image(img)
        shapes = to_shapes(parse_boxes(reply), im.width, im.height, labels, a.coords, a.max_side)
        print(f"[{n}/{len(todo)}] {img.name}: {len(shapes)} boxes")
        if a.dry_run:
            print("   reply:", reply.strip()[:500])
        else:
            write_labelme(img, shapes, im.width, im.height)
    print(f"done, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
