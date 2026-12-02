"""Auto-annotate images with a Qwen vision-language model served by LM Studio.

Works with two annotation formats:

* **labelme** - a ``<image>.json`` next to each image (rectangles are written).
* **yolo**    - a ``<image>.txt`` with ``class cx cy w h`` lines (normalised),
  either next to the images or in a ``labels/`` folder beside ``images/``.
  Class names come from ``classes.txt`` / ``data.yaml`` or ``--labels``.

Images that already have boxes supply the label set (LabelMe) and are shown to
the model as few-shot examples.  Modes:

* ``fill`` (default) - annotate images that have no boxes yet.
* ``add``  - go over images that already have boxes and add any objects that
  were missed; existing boxes are kept untouched.
* ``all``  - both of the above.

Usage:
    python auto_annotate.py path/to/images
    python auto_annotate.py path/to/images --format yolo --mode all --limit 5 --dry-run
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import random
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from PIL import Image, ImageDraw, ImageOps

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

# A box is (label, x1, y1, x2, y2) with coordinates normalised to 0..1.
Box = tuple


# --------------------------------------------------------------------------- images
def find_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS)


def open_image(img: Path) -> Image.Image:
    im = Image.open(img)
    im = ImageOps.exif_transpose(im)  # LabelMe and Ultralytics both honour EXIF
    return im.convert("RGB")


def encode_image(im: Image.Image, max_side: int) -> str:
    im = im.copy()
    im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def iou(a: Box, b: Box) -> float:
    ix = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    iy = max(0.0, min(a[4], b[4]) - max(a[2], b[2]))
    inter = ix * iy
    union = (a[3] - a[1]) * (a[4] - a[2]) + (b[3] - b[1]) * (b[4] - b[2]) - inter
    return inter / union if union > 0 else 0.0


# --------------------------------------------------------------------------- LabelMe
def shape_to_box(shape: dict) -> tuple[float, float, float, float] | None:
    """Pixel bounding box of any LabelMe shape (rectangle, polygon, circle, ...)."""
    pts = shape.get("points") or []
    if not pts:
        return None
    if shape.get("shape_type") == "circle" and len(pts) == 2:
        (cx, cy), (px, py) = pts
        r = ((px - cx) ** 2 + (py - cy) ** 2) ** 0.5
        return cx - r, cy - r, cx + r, cy + r
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


class LabelMeStore:
    name = "labelme"

    def __init__(self, folder: Path):
        self.folder = folder

    def _read(self, img: Path) -> dict | None:
        js = img.with_suffix(".json")
        if not js.exists():
            return None
        try:
            return json.loads(js.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            return None

    def load(self, img: Path) -> list[Box] | None:
        doc = self._read(img)
        if doc is None:
            return None
        w, h = doc.get("imageWidth"), doc.get("imageHeight")
        if not w or not h:
            w, h = open_image(img).size
        out = []
        for s in doc.get("shapes", []):
            b = shape_to_box(s)
            if b and s.get("label"):
                out.append((s["label"], b[0] / w, b[1] / h, b[2] / w, b[3] / h))
        return out

    def label_names(self, images: list[Path]) -> list[str]:
        return sorted({b[0] for i in images for b in (self.load(i) or [])})

    def save(self, img: Path, boxes: list[Box], w: int, h: int, append: bool) -> None:
        doc = self._read(img) if append else None
        if doc is None:
            doc = {"version": "5.4.1", "flags": {}, "shapes": [],
                   "imagePath": img.name, "imageData": None,
                   "imageHeight": h, "imageWidth": w}
        for lab, x1, y1, x2, y2 in boxes:
            doc["shapes"].append({"label": lab,
                                  "points": [[x1 * w, y1 * h], [x2 * w, y2 * h]],
                                  "group_id": None, "description": "qwen auto",
                                  "shape_type": "rectangle", "flags": {}})
        img.with_suffix(".json").write_text(json.dumps(doc, indent=2), encoding="utf-8")


# --------------------------------------------------------------------------- YOLO
def default_yolo_labels_dir(folder: Path) -> Path:
    """images/ -> sibling labels/ (Ultralytics layout), otherwise the same folder."""
    parts = list(folder.resolve().parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i].lower() == "images":
            cand = Path(*parts[:i], "labels", *parts[i + 1:])
            if cand.is_dir() or cand.parent.is_dir():
                return cand
    return folder


def read_yolo_names(folder: Path, labels_dir: Path) -> list[str] | None:
    for d in (labels_dir, folder, folder.parent, labels_dir.parent):
        f = d / "classes.txt"
        if f.exists():
            return [l.strip() for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
    for d in (folder, folder.parent, folder.parent.parent):
        for f in list(d.glob("*.yaml")) + list(d.glob("*.yml")):
            names = _yaml_names(f.read_text(encoding="utf-8"))
            if names:
                return names
    return None


def _yaml_names(text: str) -> list[str] | None:
    try:
        import yaml  # optional
        names = (yaml.safe_load(text) or {}).get("names")
    except Exception:  # noqa: BLE001
        m = re.search(r"^names:\s*\[(.*?)\]", text, flags=re.M | re.S)
        if m:
            return [n.strip().strip("'\"") for n in m.group(1).split(",") if n.strip()]
        m = re.search(r"^names:\s*\n((?:[ \t]+.*\n?)+)", text, flags=re.M)
        if not m:
            return None
        names = {}
        for i, line in enumerate(m.group(1).splitlines()):
            k, _, v = line.strip().lstrip("- ").partition(":")
            if v:
                names[int(k)] = v.strip().strip("'\"")
            else:
                names[i] = k.strip().strip("'\"")
    if isinstance(names, dict):
        return [str(names[k]) for k in sorted(names)]
    if isinstance(names, list):
        return [str(n) for n in names]
    return None


class YoloStore:
    name = "yolo"

    def __init__(self, folder: Path, labels_dir: Path, names: list[str]):
        self.folder, self.labels_dir, self.names = folder, labels_dir, list(names)
        self._names_changed = False

    def path(self, img: Path) -> Path:
        return self.labels_dir / (img.stem + ".txt")

    def load(self, img: Path) -> list[Box] | None:
        p = self.path(img)
        if not p.exists():
            return None
        out = []
        for line in p.read_text(encoding="utf-8").splitlines():
            v = line.split()
            if len(v) < 5:
                continue
            cid, nums = int(float(v[0])), list(map(float, v[1:]))
            lab = self.names[cid] if 0 <= cid < len(self.names) else str(cid)
            if len(nums) == 4:  # cx cy w h
                cx, cy, bw, bh = nums
                out.append((lab, cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2))
            else:  # segmentation polygon x y x y ...
                xs, ys = nums[0::2], nums[1::2]
                out.append((lab, min(xs), min(ys), max(xs), max(ys)))
        return out

    def class_id(self, label: str) -> int:
        if label not in self.names:
            self.names.append(label)
            self._names_changed = True
        return self.names.index(label)

    def save(self, img: Path, boxes: list[Box], w: int, h: int, append: bool) -> None:
        self.labels_dir.mkdir(parents=True, exist_ok=True)
        p = self.path(img)
        old = p.read_text(encoding="utf-8").rstrip("\n") if append and p.exists() else ""
        lines = [old] if old else []
        for lab, x1, y1, x2, y2 in boxes:
            lines.append(f"{self.class_id(lab)} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} "
                         f"{x2 - x1:.6f} {y2 - y1:.6f}")
        p.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        if self._names_changed:
            self.write_names()

    def write_names(self) -> None:
        f = self.labels_dir / "classes.txt"
        f.write_text("\n".join(self.names) + "\n", encoding="utf-8")
        self._names_changed = False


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


def boxes_json(boxes: list[Box], labels: set[str] | None = None) -> str:
    return json.dumps([{"label": b[0], "bbox_2d": [round(v * 1000) for v in b[1:]]}
                       for b in boxes if labels is None or b[0] in labels])


def user_turn(im: Image.Image, max_side: int, text: str) -> dict:
    return {"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": encode_image(im, max_side)}},
        {"type": "text", "text": text}]}


def build_messages(target: Path, examples: list[tuple[Path, list[Box]]],
                   labels: list[str], hint: str, max_side: int,
                   existing: list[Box] | None = None) -> list[dict]:
    msgs = [{"role": "system", "content": system_prompt(labels, hint)}]
    label_set = set(labels)
    for ex, ex_boxes in examples:
        msgs.append(user_turn(open_image(ex), max_side, "Annotate this image."))
        msgs.append({"role": "assistant", "content": boxes_json(ex_boxes, label_set)})
    if existing:
        text = ("This image is already partly annotated with these boxes:\n"
                + boxes_json(existing)
                + "\nFind any objects of the listed labels that are NOT already covered "
                  "by these boxes. Return ONLY the new boxes, or [] if every object is "
                  "already annotated.")
    else:
        text = "Annotate this image."
    msgs.append(user_turn(open_image(target), max_side, text))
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
        timeout: int, reasoning: str = "none",
        max_tokens: int = 4096, repeat_penalty: float = 0.0) -> tuple[str, bool]:
    body = {"model": model, "messages": messages, "temperature": temperature,
            "max_tokens": max_tokens, "stream": False}
    if repeat_penalty:
        body["repeat_penalty"] = repeat_penalty      # LM Studio / llama.cpp
        body["repetition_penalty"] = repeat_penalty  # vLLM
    if reasoning != "default":
        body["reasoning_effort"] = reasoning  # "none" switches Qwen3.5 thinking off
        # vLLM / SGLang: switch thinking off through the chat template
        body["chat_template_kwargs"] = {"enable_thinking": reasoning != "none"}
    r = requests.post(f"{base_url}/chat/completions", timeout=timeout, json=body)
    r.raise_for_status()
    choice = r.json()["choices"][0]
    truncated = choice.get("finish_reason") == "length"
    return choice["message"].get("content") or "", truncated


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
        data = []
        for m in re.finditer(r"\{[^{}]*\}", text[start:end + 1]):
            try:
                data.append(json.loads(m.group()))
            except json.JSONDecodeError:
                pass
    return [d for d in data if isinstance(d, dict)]


def to_boxes(items: list[dict], w: int, h: int, labels: list[str], coords: str,
             max_side: int = 10**9) -> list[Box]:
    """Model reply items -> normalised boxes, dropping unknown labels and junk."""
    lower = {l.lower(): l for l in labels}
    out = []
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
            x1, y1, x2, y2 = x1 / 1000, y1 / 1000, x2 / 1000, y2 / 1000
        else:  # pixels of the resized image the model actually saw
            k = max(1.0, max(w, h) / max_side)
            x1, y1, x2, y2 = x1 * k / w, y1 * k / h, x2 * k / w, y2 * k / h
        x1, x2 = sorted((max(0.0, min(1.0, x1)), max(0.0, min(1.0, x2))))
        y1, y2 = sorted((max(0.0, min(1.0, y1)), max(0.0, min(1.0, y2))))
        if (x2 - x1) * w < 2 or (y2 - y1) * h < 2:
            continue
        out.append((label, x1, y1, x2, y2))
    return out


def overlap(a: Box, b: Box) -> float:
    """Intersection over the smaller box: 1.0 when one box lies inside the other."""
    ix = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    iy = max(0.0, min(a[4], b[4]) - max(a[2], b[2]))
    small = min((a[3] - a[1]) * (a[4] - a[2]), (b[3] - b[1]) * (b[4] - b[2]))
    return ix * iy / small if small > 0 else 0.0


def drop_duplicates(new: list[Box], existing: list[Box], thr: float,
                    contain_thr: float = 1.1, max_area: float = 1.0) -> list[Box]:
    """Drop new boxes that repeat an existing/kept box (IoU >= thr, or overlap of the
    smaller box >= contain_thr, e.g. a loose box around an annotated fibre) and boxes
    covering more than max_area of the image."""
    kept: list[Box] = []
    for b in new:
        if (b[3] - b[1]) * (b[4] - b[2]) > max_area:
            continue
        if all(iou(b, e) < thr and overlap(b, e) < contain_thr for e in existing + kept):
            kept.append(b)
    return kept


def save_preview(im: Image.Image, old: list[Box], new: list[Box], out: Path,
                 new_colour: tuple = (255, 0, 0)) -> None:
    im = im.copy()
    im.thumbnail((1600, 1600))
    d, w, h = ImageDraw.Draw(im), im.width, im.height
    lw = max(2, w // 400)
    for boxes, col in ((old, (0, 200, 0)), (new, new_colour)):
        for lab, x1, y1, x2, y2 in boxes:
            d.rectangle([x1 * w, y1 * h, x2 * w, y2 * h], outline=col, width=lw)
            d.text((x1 * w + 3, y1 * h + 2), lab, fill=col)
    im.save(out, quality=85)


# --------------------------------------------------------------------------- main
def make_store(a) -> LabelMeStore | YoloStore:
    fmt = a.format
    labels_dir = a.labels_dir or default_yolo_labels_dir(a.folder)
    if fmt == "auto":
        if any(p.suffix.lower() == ".json" for p in a.folder.iterdir()):
            fmt = "labelme"
        elif labels_dir.is_dir() and any(p.name != "classes.txt"
                                         for p in labels_dir.glob("*.txt")):
            fmt = "yolo"
        else:
            sys.exit("Can't tell the annotation format; pass --format labelme or yolo.")
    if fmt == "labelme":
        return LabelMeStore(a.folder)
    names = read_yolo_names(a.folder, labels_dir)
    if names is None:
        if not a.labels:
            sys.exit("YOLO: no classes.txt or data.yaml found; pass --labels "
                     "(in class-id order) so class ids can be named.")
        names = [l.strip() for l in a.labels.split(",") if l.strip()]
        store = YoloStore(a.folder, labels_dir, names)
        if not a.dry_run:
            store.write_names()
            print(f"wrote {labels_dir / 'classes.txt'}")
        return store
    return YoloStore(a.folder, labels_dir, names)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path, help="folder of images")
    ap.add_argument("--format", choices=["auto", "labelme", "yolo"], default="auto",
                    help="annotation format (auto: .json next to images -> labelme, "
                         ".txt labels -> yolo)")
    ap.add_argument("--labels-dir", type=Path,
                    help="YOLO .txt folder (default: sibling labels/ of an images/ "
                         "folder, else the image folder)")
    ap.add_argument("--mode", choices=["fill", "add", "all"], default="fill",
                    help="fill: unlabelled images; add: add missed objects to labelled "
                         "images; all: both")
    ap.add_argument("--only-labels",
                    help="comma-separated labels: only go over labelled images that already "
                         "have a box with one of these labels (e.g. skip negative classes)")
    ap.add_argument("--same-labels", action="store_true",
                    help="in add mode, new boxes may only use labels already on that image "
                         "(keeps one material type per image)")
    ap.add_argument("--shot-min-boxes", type=int, default=1,
                    help="only use labelled images with at least this many boxes as "
                         "few-shot examples (well-annotated examples)")
    ap.add_argument("--max-new", type=int, default=0,
                    help="skip an image (write nothing) if the model proposes more than this "
                         "many new boxes - usually a repetition loop (0 = no limit)")
    ap.add_argument("--keep-truncated", action="store_true",
                    help="use replies cut off at max_tokens (default: discard them, they are "
                         "usually repetition loops)")
    ap.add_argument("--preview", type=Path,
                    help="save a JPEG per processed image with existing boxes (green) and "
                         "new boxes (red) drawn, for checking")
    ap.add_argument("--max-tokens", type=int, default=4096, help="reply length limit")
    ap.add_argument("--done-list", type=Path,
                    help="file listing finished images: they are skipped, and each image is "
                         "added when done, so an interrupted run can be restarted safely")
    ap.add_argument("--add-prompt", choices=["list", "fresh"], default="list",
                    help="add mode: 'list' shows the model the existing boxes and asks for "
                         "missed ones; 'fresh' asks for every object and keeps the boxes that "
                         "don't overlap an existing one (often better: models tend to repeat "
                         "the listed boxes)")
    ap.add_argument("--repeat-penalty", type=float, default=0.0,
                    help="repetition penalty sent to the server (e.g. 1.1; 0 = off)")
    ap.add_argument("--dup-contain", type=float, default=0.6,
                    help="also drop a new box if this much of the smaller of it and an "
                         "existing box overlaps the other (catches loose re-boxes)")
    ap.add_argument("--max-area", type=float, default=0.15,
                    help="drop new boxes covering more than this fraction of the image")
    ap.add_argument("--workers", type=int, default=1,
                    help="requests sent at once (raise for vLLM; keep 1 for LM Studio)")
    ap.add_argument("--dup-iou", type=float, default=0.5,
                    help="in add mode, drop new boxes overlapping an existing one this much")
    ap.add_argument("--url", default="http://localhost:1234/v1", help="LM Studio server URL")
    ap.add_argument("--model", help="model id in LM Studio (default: first Qwen VL model loaded)")
    ap.add_argument("--labels", help="comma-separated labels to detect (default: all known)")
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
    ap.add_argument("--limit", type=int, help="process at most N images")
    ap.add_argument("--overwrite", action="store_true",
                    help="discard existing boxes and re-annotate every image from scratch")
    ap.add_argument("--dry-run", action="store_true", help="print replies, write nothing")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    if not a.folder.is_dir():
        sys.exit(f"Not a folder: {a.folder}")
    store = make_store(a)
    images = find_images(a.folder)
    existing = {img: store.load(img) for img in images}
    labelled = [i for i in images if existing[i]]
    unlabelled = [i for i in images if not existing[i]]

    if a.labels:
        labels = [l.strip() for l in a.labels.split(",") if l.strip()]
    elif isinstance(store, YoloStore):
        labels = list(store.names)
    else:
        labels = store.label_names(labelled)
    if not labels:
        sys.exit("No labels found in existing annotations; pass --labels.")

    if a.overwrite:
        jobs = [(i, False) for i in images]
    else:
        jobs = []
        if a.mode in ("fill", "all"):
            jobs += [(i, False) for i in unlabelled]
        if a.mode in ("add", "all"):
            only = {l.strip().lower() for l in (a.only_labels or "").split(",") if l.strip()}
            jobs += [(i, True) for i in labelled
                     if not only or any(b[0].lower() in only for b in existing[i])]

    print(f"format: {store.name}"
          + (f" (labels in {store.labels_dir})" if isinstance(store, YoloStore) else ""))
    print(f"{len(images)} images, {len(labelled)} labelled, {len(jobs)} to process "
          f"(mode {'overwrite' if a.overwrite else a.mode})")
    print(f"labels: {labels}")
    if a.done_list and a.done_list.exists():
        done = set(a.done_list.read_text(encoding="utf-8").splitlines()) - {""}
        jobs = [j for j in jobs if j[0].name not in done]
        print(f"{len(done)} images already done ({a.done_list}), {len(jobs)} left")
    if a.limit:
        jobs = jobs[:a.limit]
    if not jobs:
        return 0

    model = pick_model(a.url.rstrip("/"), a.model)
    print(f"model: {model}")
    shot_pool = [i for i in labelled if len(existing[i]) >= a.shot_min_boxes] or labelled
    print(f"few-shot pool: {len(shot_pool)} images with >= {a.shot_min_boxes} boxes")
    if a.preview:
        a.preview.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    stats = {"added": 0, "skipped": 0, "failed": 0}

    def log(msg: str, finished: str = "", **inc: int) -> None:
        with lock:
            if finished and a.done_list and not a.dry_run:
                with a.done_list.open("a", encoding="utf-8") as f:
                    f.write(finished + "\n")
            for k, v in inc.items():
                stats[k] += v
            print(msg, flush=True)

    def process(n: int, img: Path, add: bool) -> None:
        rng = random.Random(f"{a.seed}:{img.name}")
        old = existing[img] or []
        allowed = labels
        if add and a.same_labels:
            allowed = [l for l in labels if any(b[0] == l for b in old)] or labels
        pool = [e for e in shot_pool if e != img]
        if allowed is not labels:  # show examples of the same material
            pool = [e for e in pool if any(b[0] in allowed for b in existing[e])] or pool
        examples = [(e, existing[e]) for e in rng.sample(pool, min(a.shots, len(pool)))]
        try:
            reply, truncated = ask(a.url.rstrip("/"), model,
                                   build_messages(img, examples, allowed, a.hint, a.max_side,
                                                  old if add and a.add_prompt == "list"
                                                  else None),
                                   a.temperature, a.timeout, a.reasoning, a.max_tokens,
                                   a.repeat_penalty)
        except Exception as e:  # noqa: BLE001
            log(f"[{n}/{len(jobs)}] {img.name}: request failed: {e}", failed=1)
            return
        im = open_image(img)
        boxes = to_boxes(parse_boxes(reply), im.width, im.height, allowed, a.coords, a.max_side)
        boxes = drop_duplicates(boxes, old if add else [], a.dup_iou, a.dup_contain,
                                a.max_area)
        if truncated and not a.keep_truncated:
            if a.preview:
                save_preview(im, old if add else [], boxes,
                             a.preview / (img.stem + "_skipped.jpg"), (255, 140, 0))
            log(f"[{n}/{len(jobs)}] {img.name}: skipped, reply cut off (repetition loop?)",
                finished=img.name, skipped=1)
            return
        if a.max_new and len(boxes) > a.max_new:
            if a.preview:
                save_preview(im, old if add else [], boxes,
                             a.preview / (img.stem + "_skipped.jpg"), (255, 140, 0))
            log(f"[{n}/{len(jobs)}] {img.name}: skipped, {len(boxes)} new boxes > --max-new",
                finished=img.name, skipped=1)
            return
        if a.preview:
            save_preview(im, old if add else [], boxes, a.preview / (img.stem + ".jpg"))
        if not a.dry_run and (boxes or not add):
            with lock:  # classes.txt may be rewritten
                store.save(img, boxes, im.width, im.height, append=add)
        what = f"+{len(boxes)} new boxes (had {len(old)})" if add else f"{len(boxes)} boxes"
        log(f"[{n}/{len(jobs)}] {img.name}: {what}"
            + (f"\n   reply: {reply.strip()[:500]}" if a.dry_run else ""),
            finished=img.name, added=len(boxes))

    with ThreadPoolExecutor(max_workers=max(1, a.workers)) as ex:
        list(ex.map(lambda t: process(t[0], *t[1]), enumerate(jobs, 1)))
    added, skipped, failed = stats["added"], stats["skipped"], stats["failed"]
    print(f"done: {added} boxes {'proposed' if a.dry_run else 'written'}, "
          f"{skipped} images skipped, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
