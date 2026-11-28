#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-2.0-only
#
# Run the stock-vs-unlocked suite and keep everything under /results/<label>-<UTC time>/.
#
#   run.sh <label> [suite ...]    suites: issue validate sweep autotune torch tunable precision
#                                 (default: all, in that order)
#
# GPU telemetry (power, SM clock, temperature, throttle reasons) is sampled every
# 500 ms for the whole run. Run with the GPU otherwise idle.
set -euo pipefail

label=${1:?usage: run.sh <label> [suite ...]}; shift
suites=("$@"); [ ${#suites[@]} -gt 0 ] || suites=(issue validate sweep autotune torch tunable precision)
bin=/opt/bench/bin
out=/results/$label-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$out"
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$out/run.log"; }

nvidia-smi --query-gpu=uuid,name,pci.bus_id,driver_version,vbios_version,power.limit,clocks.max.sm,clocks.max.mem \
  --format=csv > "$out/gpu.csv"
cp /opt/bench/SHA256SUMS "$out/"
python3 -c 'import torch; print(torch.__version__, torch.version.cuda)' > "$out/torch.txt"
log "label=$label suites=${suites[*]}"; cat "$out/gpu.csv" | tee -a "$out/run.log"

nvidia-smi --query-gpu=timestamp,power.draw,clocks.sm,clocks.mem,temperature.gpu,utilization.gpu,clocks_event_reasons.active \
  --format=csv,nounits -lms 500 > "$out/telemetry.csv" &
tele=$!
trap 'kill $tele 2>/dev/null || true' EXIT

uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader | head -1)
plimit=$(nvidia-smi --query-gpu=power.limit --format=csv,noheader,nounits | head -1 | cut -d. -f1)

for s in "${suites[@]}"; do
  log "begin $s"
  case $s in
    issue)
      cubin=$bin/tensor_modes_issue_sm89.cubin
      python3 "$bin/tensor_modes_driver_runner.py" "$cubin" --sha256 "$(sha256sum "$cubin" | cut -d' ' -f1)" \
        --expect-uuid "$uuid" --expect-power-limit "$plimit" > "$out/tensor_modes.json"
      "$bin/mma_bench" > "$out/mma_bench.txt"
      cat "$out/mma_bench.txt" ;;
    validate)  "$bin/validate_gemm" > "$out/validate_gemm.txt"; tail -3 "$out/validate_gemm.txt" ;;
    sweep)     for d in fp16 bf16 tf32 fp8; do "$bin/cublaslt_sweep" "$d" > "$out/cublaslt_sweep_$d.csv"; done ;;
    autotune)  "$bin/autotune_demo" > "$out/autotune_demo.txt"; cat "$out/autotune_demo.txt" ;;
    torch)     PYTORCH_TUNABLEOP_ENABLED=0 python3 "$bin/torch_bench.py" | tee "$out/torch.jsonl" ;;
    tunable)   PYTORCH_TUNABLEOP_ENABLED=1 PYTORCH_TUNABLEOP_TUNING=1 \
               PYTORCH_TUNABLEOP_FILENAME="$out/tunableop_results%d.csv" \
               python3 "$bin/torch_bench.py" --only matmul fp8 train | tee "$out/torch_tunable.jsonl" ;;
    precision) "$bin/precision_probe" > "$out/precision_probe.txt"; tail -5 "$out/precision_probe.txt" ;;
    *) log "unknown suite $s"; exit 2 ;;
  esac
  log "end $s"
done
log "results in $out"
