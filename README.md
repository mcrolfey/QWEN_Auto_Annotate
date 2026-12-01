# QWEN Auto Annotate

Finish a partly-labelled image folder using a Qwen vision-language model
(e.g. **Qwen3.5 9B**) running locally in [LM Studio](https://lmstudio.ai).
Works with [LabelMe](https://github.com/wkentaro/labelme) JSON and YOLO `.txt`
annotations.

Images that already have boxes are shown to the model as few-shot examples.
The program can:

* **fill** – annotate images that have no boxes yet (default), and/or
* **add** – go over images that already have boxes and add any objects that
  were missed. Existing boxes are never changed; new boxes that overlap an
  existing one are dropped as duplicates.

New LabelMe boxes are rectangles marked `description: "qwen auto"`, so you can
find and correct them in LabelMe.

## Setup

1. In LM Studio download a Qwen3.5 9B build with vision support, load it, and
   start the local server (Developer tab → Start server, default port 1234).
2. `pip install -r requirements.txt`

## Run

```powershell
python auto_annotate.py C:\path\to\images --dry-run --limit 3
```

Check the boxes look sensible, then drop `--dry-run --limit 3`.

Fill the gaps and add missed objects to labelled images in one pass:

```powershell
python auto_annotate.py C:\path\to\images --mode all
```

### YOLO datasets

```powershell
python auto_annotate.py C:\dataset\images\train --format yolo
```

* Labels are looked for in the sibling `labels\` folder of an `images\` folder
  (Ultralytics layout), otherwise next to the images; override with `--labels-dir`.
* Class names come from `classes.txt` (labels folder, image folder or parent) or
  the `names:` of a `data.yaml` nearby. If there is neither, pass `--labels` in
  class-id order and a `classes.txt` is written.
* A label the model uses that isn't in the class list yet is appended as a new id
  and `classes.txt` is updated – update your `data.yaml` to match.
* Segmentation-format label lines are read (as boxes for prompting) and kept;
  new objects are written as `class cx cy w h` boxes.

| Option | Default | Meaning |
|---|---|---|
| `--format` | `auto` | `labelme`, `yolo`, or auto-detect |
| `--mode` | `fill` | `fill` unlabelled images, `add` missed objects to labelled ones, or `all` |
| `--labels-dir` | see above | YOLO `.txt` folder |
| `--dup-iou` | 0.5 | add mode: drop new boxes overlapping an existing one this much |
| `--model` | first Qwen VL model loaded | LM Studio model id |
| `--labels` | all known labels | comma-separated labels to detect |
| `--hint` | | extra domain instructions for the prompt |
| `--shots` | 2 | labelled examples sent per request |
| `--max-side` | 1024 | image resize before sending |
| `--coords` | `norm1000` | box format the model replies in (`pixel` for Qwen2.5-VL) |
| `--reasoning` | `none` | thinking effort; `none` is much faster |
| `--overwrite` | off | discard existing boxes and re-annotate everything |
| `--url` | `http://localhost:1234/v1` | server address |

An empty annotation file (no boxes) counts as unlabelled and is filled in.

If boxes come out shifted or scaled, try `--coords pixel`. More shots usually
help accuracy but cost context and time; raise LM Studio's context length if
requests fail with several shots.
