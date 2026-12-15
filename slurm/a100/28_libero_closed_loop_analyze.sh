#!/bin/bash
#SBATCH --job-name=hal_libero_cl_analyze
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=slurm/outputs/%j_%x.out
# Paired analysis of the LIBERO closed loop (exact McNemar on refine versus
# baseline, Holm on the rest), and the null_refine determinism check on the
# final MuJoCo state of every seed. CPU only.
source slurm/a100/common_libero.sh
P="$CLOSED/${PHASE:-tune}"
$RUN python scripts/analyze_closed_loop.py "$P"/*/results.json \
    --primary "baseline_${PHASE:-tune}" "refine_${PHASE:-tune}" --output_dir "$P/analysis"
if [[ -d "$P/baseline/episodes" && -d "$P/null_refine/episodes" ]]; then
    $RUN python - "$P" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
base = {f.name: json.loads(f.read_text()).get("final_state_sha256") for f in (p / "baseline/episodes").glob("ep_*.json")}
null = {f.name: json.loads(f.read_text()).get("final_state_sha256") for f in (p / "null_refine/episodes").glob("ep_*.json")}
both = sorted(set(base) & set(null))
diff = [n for n in both if base[n] != null[n]]
print(f"[determinism] null_refine vs baseline: {len(both) - len(diff)}/{len(both)} seeds end in the same state")
if diff:
    print("[determinism] differing:", ", ".join(diff[:20]))
PY
fi
