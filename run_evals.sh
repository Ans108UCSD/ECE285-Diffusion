#!/bin/bash
# runs after training finishes
cd "$(dirname "$0")"
while pgrep -f "train.py --out runs/ddpm64" >/dev/null; do sleep 30; done
P=".venv/bin/python -W ignore evaluate.py"
$P --sampler ddim --steps 100 --n 5000 --tag ddim100_n5000
$P --sampler ddim --steps 100 --n 2000 --tag ddim100_n2000 --reuse ddim100_n5000
$P --sampler ddim --steps 25 --n 2000 --tag ddim25_n2000
$P --sampler ddim --steps 50 --n 2000 --tag ddim50_n2000
$P --sampler ddpm --steps 1000 --n 2000 --bs 500 --tag ddpm1000_n2000
echo ALL_EVALS_DONE
