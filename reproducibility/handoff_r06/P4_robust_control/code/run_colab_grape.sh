#!/usr/bin/env bash
# P4 DEV2 on Colab: GRAPE through HEOM (exact gradients), seeds 0-2 sequentially, then verification.
set -e
cd /content/p4 && unzip -qo p4_bundle.zip code/p4_grape.py code/p4ctrl.py; [ -f run/data.npz ] || unzip -qo p4_bundle.zip
pip install -q qutip==5.3.1 > pip.log 2>&1
cd code
[ -f ../run/grape_check.json ] || python -u p4_grape.py --stage check --out ../run --depth 4
for s in 0 1 2; do python -u p4_grape.py --stage opt --out ../run --seed $s --iters 60 --restarts 2 --depth 4; done
python -u p4_grape.py --stage verify --out ../run --workers 2
echo "PIPELINE FINISHED"
