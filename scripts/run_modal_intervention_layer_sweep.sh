#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

DPO_RUN_NAME="modal-mixed-full-seed17"
ANALYSIS_NAME="modal-mixed-full-seed17-affine"
SEED=17
SCALE=0.25
SWEEP_ID="$(date +%Y%m%d-%H%M%S)"
LOCAL_ROOT="outputs/interpretability/modal-mixed-full-seed17-layer-sweep-a10/sweep_${SWEEP_ID}"
LOCAL_SEED_DIR="${LOCAL_ROOT}/seed_${SEED}"
REMOTE_SEED_DIR="outputs/interpretability/${ANALYSIS_NAME}/seed_${SEED}"

mkdir -p "${LOCAL_SEED_DIR}/interventions"

echo "Running development mean-direction sweep on A10 (layers 0-27, alpha ${SCALE})."
echo "Downloaded results: ${LOCAL_SEED_DIR}"

for ((layer = 0; layer <= 27; layer++)); do
    output_name="sweep-${SWEEP_ID}-layer${layer}-alpha${SCALE}-a10"
    remote_output="${REMOTE_SEED_DIR}/interventions/${output_name}"
    local_output="${LOCAL_SEED_DIR}/interventions/${output_name}"

    echo
    echo "=== Layer ${layer}/27 ==="
    MODAL_GPU=A10 modal run --detach hpc/modal_analyze_intervene.py \
        --stage intervene \
        --dpo-run-name "$DPO_RUN_NAME" \
        --seed "$SEED" \
        --analysis-name "$ANALYSIS_NAME" \
        --split development \
        --layer "$layer" \
        --scale "$SCALE" \
        --output-name "$output_name" \
        --device cuda

    modal volume get --force llm-sycophancy-project-data \
        "$remote_output" "$local_output"
    modal volume get --force llm-sycophancy-project-data \
        "${REMOTE_SEED_DIR}/development_interventions.json" \
        "${LOCAL_SEED_DIR}/development_interventions.json"

    echo "Layer ${layer} completed and downloaded to ${local_output}"
done

echo
echo "Sweep complete. Results are in ${LOCAL_SEED_DIR}"
