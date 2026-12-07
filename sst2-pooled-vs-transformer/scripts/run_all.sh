#!/usr/bin/env bash
# Full pipeline in documented order. SMOKE=1 bash scripts/run_all.sh  -> tiny mechanics check (results_smoke/).
set -euo pipefail
cd "$(dirname "$0")/.."
FLAG=""; [ "${SMOKE:-0}" = "1" ] && FLAG="--smoke"

python scripts/01_prepare_data.py ${FLAG}                       # download + manifest (data/manifest.json)
python scripts/02_tune_dev.py ${FLAG}                           # DEV-only grid search -> results/best_configs.json
echo ">>> commit results/best_configs.json and results/tuning/ NOW, before the final evaluation (freeze)."
python scripts/03_final_eval.py ${FLAG}                         # train on train, predict dev/test/shuffled-test, all seeds
python scripts/04_analyze.py ${FLAG}                            # tables, bootstrap CIs, figures, failure sheet
python scripts/05_demo_inference.py ${FLAG}                     # representative + boundary-case demo
