#!/bin/bash
# Times invsqrt_trial once on an idle GPU; exits 1 when both are busy. Usage: run_invsqrt_trial.sh <binary>
for g in 1 0; do
  read -r use mem < <(nvidia-smi -i $g --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | tr -d ',')
  if [ "$use" -lt 5 ] && [ "$mem" -lt 1500 ]; then
    export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$g ONEAPI_DEVICE_SELECTOR='cuda:*'
    date; nvidia-smi -i $g --query-gpu=index,name,driver_version --format=csv,noheader
    for a in "64 8 7 1" "64 8192 7 9" "120 4096 7 9" "240 1024 7 9" "240 1024 100 5" "480 256 7 9" "800 64 7 7" "240 1024 7 9"; do
      timeout 300 "$1" $a 2>&1 | tail -n 3 || echo "FAILED $a"
    done
    exit 0
  fi
done
echo busy; exit 1
