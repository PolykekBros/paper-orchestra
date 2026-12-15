# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

set -eu

cd "$(dirname "$0")"

MY_ENV="${CONDA_ENV:-paper_orchestra}"
PAPER_ID="${PAPER_ID:-test2025}"
MODEL="${MODEL:-qwen3.8-flash}"
RUN_ID="$(date +%Y%m%d_%H%M%S)"
OUTPUT_DIR="${OUTPUT_DIR:-./paper_output_${PAPER_ID}_${RUN_ID}}"
LOG_FILE="${LOG_FILE:-./paper_writing_${PAPER_ID}_${RUN_ID}.log}"
export OPENAI_TIMEOUT_SECONDS="${OPENAI_TIMEOUT_SECONDS:-600}"

PYTHONUNBUFFERED=1 nohup conda run --no-capture-output -n "$MY_ENV" python paper_writing_cli.py \
--raw_materials_dir "datasets/${PAPER_ID}" \
--latex_template_dir templates/cvpr2025 \
--output_dir "$OUTPUT_DIR" \
--use_plotting true \
--writer_model_name "$MODEL" \
--reflection_model_name "$MODEL" \
--plotting_model_name "$MODEL" \
--debug \
> "$LOG_FILE" 2>&1 &

RUN_PID=$!
printf 'Paper generation started (PID %s)\nOutput: %s\nLog: %s\n' \
  "$RUN_PID" "$OUTPUT_DIR" "$LOG_FILE"

