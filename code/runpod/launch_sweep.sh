#!/usr/bin/env bash
# Run the full KGW sweep + eval + attack + plots.
# Run from repo root after runpod/setup.sh.
set -euo pipefail

MODEL="${MODEL:-facebook/opt-1.3b}"
ORACLE="${ORACLE:-facebook/opt-2.7b}"
N_PROMPTS="${N_PROMPTS:-250}"
GEN_DIR="results/generations"
mkdir -p "$GEN_DIR" results/cache results/attacks results/figures

# (delta, gamma, sampling) sweep — multinomial main, beam done separately
DELTAS=(0 1 2 5 10)
GAMMAS=(0.25 0.5)
SAMPLINGS=(multinomial)
EXTRA_BEAM_CONFIG=("2 0.25 beam")  # one beam config for Fig 2 only

echo "[sweep] $((${#DELTAS[@]} * ${#GAMMAS[@]} * ${#SAMPLINGS[@]})) main configs + ${#EXTRA_BEAM_CONFIG[@]} beam, $N_PROMPTS prompts"

for d in "${DELTAS[@]}"; do
  for g in "${GAMMAS[@]}"; do
    for s in "${SAMPLINGS[@]}"; do
      out="$GEN_DIR/d${d}_g${g}_${s}.jsonl"
      if [[ -f "$out" ]]; then
        echo "[skip] $out exists"
        continue
      fi
      echo "[gen] delta=$d gamma=$g sampling=$s -> $out"
      python3 code/generate.py \
        --model "$MODEL" \
        --delta "$d" --gamma "$g" --sampling "$s" \
        --n-prompts "$N_PROMPTS" \
        --also-unwatermarked \
        --out "$out"
    done
  done
done

for cfg in "${EXTRA_BEAM_CONFIG[@]}"; do
  read -r d g s <<<"$cfg"
  out="$GEN_DIR/d${d}_g${g}_${s}.jsonl"
  if [[ -f "$out" ]]; then
    echo "[skip] $out exists"
  else
    echo "[gen-beam] delta=$d gamma=$g sampling=$s -> $out"
    python3 code/generate.py \
      --model "$MODEL" --delta "$d" --gamma "$g" --sampling "$s" \
      --n-prompts "$N_PROMPTS" --num-beams 4 \
      --also-unwatermarked --out "$out"
  fi
done

echo "[eval] computing z, AUROC, perplexity"
python3 code/eval.py --gen-dir "$GEN_DIR" --oracle "$ORACLE" --out results/eval.parquet

echo "[attack] T5 paraphrase on the canonical (delta=2, gamma=0.25, multinomial) config"
python3 code/attacks/t5_paraphrase.py \
  --gen-file "$GEN_DIR/d2_g0.25_multinomial.jsonl" \
  --epsilon 0.1 0.2 0.3 \
  --out results/attacks/d2_g0.25_t5.jsonl

echo "[plots] generating Table 2 / Fig 2 / Fig 4"
python3 code/plots.py --eval results/eval.parquet --out-dir results/figures

echo "[sweep] done. Headline numbers:"
python3 - <<'PY'
import pandas as pd
df = pd.read_parquet("results/eval.parquet")
key = df[(df.delta == 2) & (df.gamma == 0.25) & (df.sampling == "multinomial")]
print(key[["delta","gamma","sampling","tpr_at_thr","fnr_at_thr","auroc","ppl_wm_mean","ppl_base_mean"]].to_string(index=False))
PY
