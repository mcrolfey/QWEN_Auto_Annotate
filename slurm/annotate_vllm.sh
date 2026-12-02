#!/bin/bash
#SBATCH --job-name=qwen-annotate
#SBATCH --account=oz460
#SBATCH --partition=milan-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64GB
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
#
# Auto-annotate a YOLO dataset on a GPU node: serves a Qwen VL model with vLLM on the
# node and runs auto_annotate.py against it. Works on a COPY of the dataset (DST);
# the original (SRC) is only read. If DST does not exist yet it is copied from SRC.
#
#   sbatch slurm/annotate_vllm.sh                       # full run
#   sbatch --export=ALL,LIMIT=20 slurm/annotate_vllm.sh # trial on 20 images
#
# Extra arguments go to auto_annotate.py, e.g. `sbatch slurm/annotate_vllm.sh --dry-run`.
# Submit from the repository root.
# Images already listed in ${DST}/annotated.txt are skipped, so a job that hits its
# time limit can simply be resubmitted.
set -euo pipefail

: "${SRC:=/fred/oz460/combinedImgs}"                # contains images/ and labels/
: "${DST:=${SRC}_autoannotate}"                    # the copy that gets the new boxes
: "${MODEL:=Qwen/Qwen3.5-27B}"                     # 9B localises fibres poorly
: "${GPUS:=1}"                                       # >1: also sbatch --gres=gpu:N
: "${VENV:=/fred/oz460/${USER}/vllm-venv}"
: "${MODULES=python/3.10 cuda/12.1}"
: "${HF_HOME:=/fred/oz460/${USER}/asbestos-vlm/hf_cache}"
: "${PORT:=8000}"
: "${WORKERS:=16}"                                  # parallel requests (vLLM batches them)
: "${MAX_LEN:=16384}"
: "${LIMIT:=}"
: "${MODE:=add}"
: "${ONLY_LABELS:=A-AM,A-CF,A-COF,A-CP,A-CRO}"
: "${HINT:=Microscope images of building-material samples taken with a smartphone clip-on microscope. Objects are individual asbestos fibres and fibre bundles: thin, straight or curved strands. Draw one tight box around each separate fibre or bundle. Never repeat a box.}"
export HF_HOME HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" PYTHONUNBUFFERED=1

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs
if [[ -n "${MODULES}" ]]; then module purge; module load ${MODULES}; fi
source "${VENV}/bin/activate"

# ---- the copy
if [[ "$(realpath -m "${DST}")" == "$(realpath -m "${SRC}")" ]]; then
    echo "ERROR: DST must differ from SRC" >&2; exit 1
fi
if [[ ! -d "${DST}" ]]; then
    echo "Copying ${SRC} -> ${DST}"
    cp -a "${SRC}" "${DST}.partial" && mv "${DST}.partial" "${DST}"
fi
echo "images: $(ls "${DST}/images" | wc -l)  labels: $(ls "${DST}/labels" | wc -l)"

# ---- model server
vllm serve "${MODEL}" --port "${PORT}" --served-model-name qwen \
    --max-model-len "${MAX_LEN}" --gpu-memory-utilization 0.92 \
    --tensor-parallel-size "${GPUS}" \
    --limit-mm-per-prompt '{"image": 4}' > "logs/vllm-${SLURM_JOB_ID:-local}.log" 2>&1 &
VLLM_PID=$!
trap 'kill ${VLLM_PID} 2>/dev/null || true' EXIT
echo "waiting for vLLM (log: logs/vllm-${SLURM_JOB_ID:-local}.log)"
for _ in $(seq 1 180); do
    curl -sf "http://localhost:${PORT}/v1/models" >/dev/null && break
    kill -0 ${VLLM_PID} 2>/dev/null || { echo "vLLM exited, see its log" >&2; exit 1; }
    sleep 10
done
curl -sf "http://localhost:${PORT}/v1/models" >/dev/null || { echo "vLLM not ready after 30 min" >&2; exit 1; }

# ---- annotate (writes only to ${DST}/labels and ${DST}/preview)
python auto_annotate.py "${DST}/images" --format yolo --labels-dir "${DST}/labels" \
    --url "http://localhost:${PORT}/v1" --model qwen --workers "${WORKERS}" \
    --mode "${MODE}" --only-labels "${ONLY_LABELS}" --same-labels --shot-min-boxes 5 \
    --add-prompt fresh --shots 1 --repeat-penalty 1.1 \
    --max-tokens 1500 --max-new 15 --hint "${HINT}" \
    --preview "${DST}/preview" --done-list "${DST}/annotated.txt" \
    ${LIMIT:+--limit ${LIMIT}} "$@"
