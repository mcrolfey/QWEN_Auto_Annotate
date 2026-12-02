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
| `--only-labels` | | add mode: only go over images that already have one of these labels |
| `--same-labels` | off | add mode: new boxes only use labels already on that image |
| `--shot-min-boxes` | 1 | only images with at least this many boxes are used as examples |
| `--add-prompt` | `list` | add mode: `fresh` asks for every object and keeps the non-overlapping ones |
| `--dup-iou` | 0.5 | add mode: drop new boxes overlapping an existing one this much |
| `--dup-contain` | 0.6 | also drop new boxes mostly inside or around an existing one |
| `--max-area` | 0.15 | drop new boxes larger than this fraction of the image |
| `--repeat-penalty` | 0 | repetition penalty (e.g. 1.1) against looping replies |
| `--max-tokens` / `--max-new` | 4096 / 0 | cut-off replies are discarded; images with more new boxes are skipped |
| `--preview` | | save images with existing (green), new (red) and skipped (orange) boxes |
| `--workers` | 1 | parallel requests (for vLLM) |
| `--done-list` | | skip images listed in this file; makes runs restartable |
| `--model` | first Qwen VL model loaded | LM Studio model id |
| `--labels` | all known labels | comma-separated labels to detect |
| `--hint` | | extra domain instructions for the prompt |
| `--shots` | 2 | labelled examples sent per request |
| `--max-side` | 1024 | image resize before sending |
| `--coords` | `norm1000` | box format the model replies in (`pixel` for Qwen2.5-VL) |
| `--reasoning` | `none` | thinking effort; `none` is much faster |
| `--overwrite` | off | discard existing boxes and re-annotate everything |
| `--url` | `http://localhost:1234/v1` | server address |

### Adding missed objects to one class group

For example, to add unannotated fibres to the asbestos microscope images only,
keeping each image's own fibre type and using well-annotated images as examples:

```powershell
python auto_annotate.py C:\dataset\images --format yolo --mode add `
    --only-labels A-AM,A-CF,A-COF,A-CP,A-CRO --same-labels --shot-min-boxes 5
```

Run it on a copy of the dataset: added boxes are appended to the label files.

An empty annotation file (no boxes) counts as unlabelled and is filled in.

If boxes come out shifted or scaled, try `--coords pixel`. More shots usually
help accuracy but cost context and time; raise LM Studio's context length if
requests fail with several shots.

## On a supercomputer (vLLM, Slurm)

`slurm/annotate_vllm.sh` serves the model with [vLLM](https://docs.vllm.ai) on a
GPU node and runs the annotator against it with `--workers 16` parallel requests.
It copies `SRC` to `DST` (`<SRC>_autoannotate`) if the copy doesn't exist yet and
writes only to the copy. Previews go to `DST/preview/`, and finished images are
listed in `DST/annotated.txt`, so a job that hits its time limit can be resubmitted.

One-off setup on the login node:

```bash
python -m venv /fred/oz460/$USER/vllm-venv
source /fred/oz460/$USER/vllm-venv/bin/activate
pip install -U vllm requests pillow
HF_HOME=/fred/oz460/$USER/asbestos-vlm/hf_cache huggingface-cli download Qwen/Qwen3.5-27B
```

Run (from the repository root):

```bash
mkdir -p logs
sbatch --export=ALL,LIMIT=20 slurm/annotate_vllm.sh   # trial: check DST/preview
sbatch slurm/annotate_vllm.sh                          # the rest
```

Settings are environment variables at the top of the script (`SRC`, `DST`,
`MODEL` (default Qwen3.5-27B, ~56 GB: an 80 GB GPU, or `GPUS=2` with `--gres=gpu:2`), `VENV`, `MODULES`, `WORKERS`, `ONLY_LABELS`, `HINT`, ...). Other options
are passed through, e.g. `sbatch slurm/annotate_vllm.sh --shots 1`.
