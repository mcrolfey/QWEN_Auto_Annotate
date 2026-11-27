# QWEN Auto Annotate

Finish a partly-labelled [LabelMe](https://github.com/wkentaro/labelme) image
folder using a Qwen vision-language model (e.g. **Qwen3.5 9B**) running locally
in [LM Studio](https://lmstudio.ai).

Images that already have a LabelMe `.json` supply the label set and are shown to
the model as few-shot examples. Every image without one (or with no shapes) gets
a new LabelMe JSON with rectangle boxes, marked `description: "qwen auto"`, so
you can open the folder in LabelMe and correct them.

## Setup

1. In LM Studio download a Qwen3.5 9B build with vision support, load it, and
   start the local server (Developer tab → Start server, default port 1234).
2. `pip install -r requirements.txt`

## Run

```powershell
python auto_annotate.py C:\path\to\images --dry-run --limit 3
```

Check the boxes look sensible, then drop `--dry-run --limit 3`.

| Option | Default | Meaning |
|---|---|---|
| `--model` | first Qwen VL model loaded | LM Studio model id |
| `--labels` | from existing JSONs | comma-separated labels |
| `--hint` | | extra domain instructions for the prompt |
| `--shots` | 2 | labelled examples sent per request |
| `--max-side` | 1024 | image resize before sending |
| `--coords` | `norm1000` | box format the model replies in (`pixel` for Qwen2.5-VL) |
| `--overwrite` | off | re-annotate images that already have shapes |
| `--reasoning` | `none` | thinking effort; `none` is much faster |
| `--url` | `http://localhost:1234/v1` | server address |

If boxes come out shifted or scaled, try `--coords pixel`. More shots usually
help accuracy but cost context and time; raise LM Studio's context length if
requests fail with several shots.
