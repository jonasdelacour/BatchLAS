#!/bin/bash
# Times syev_refine_trial once on an idle GPU; exits 1 when both are busy. Usage: run_syev_refine_trial.sh <binary>
for g in 1 0; do
  read -r use mem < <(nvidia-smi -i $g --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | tr -d ',')
  if [ "$use" -lt 5 ] && [ "$mem" -lt 1500 ]; then
    export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$g ONEAPI_DEVICE_SELECTOR='cuda:*'
    date; nvidia-smi -i $g --query-gpu=index,name,driver_version --format=csv,noheader
    for a in "64 8 0 1" "384 680 0 9" "128 2048 0 9" "256 1024 0 9" "512 256 0 9" "1024 64 0 7" "384 680 3 5" "384 680 1 5" "384 680 0 9"; do
      timeout 300 "$1" $a 2>&1 | tail -n 3 || echo "FAILED $a"
    done
    exit 0
  fi
done
echo busy; exit 1
