#!/bin/bash
# Projekt 2, skupina 10 – detekcia anomálií v EKG (ECG5000). Hotové behy sa preskočia (--force = znova).
cd "$(dirname "$0")"
PY=../projekt1/venv/bin/python
export PYTHONWARNINGS=ignore
mkdir -p data
if [ ! -f data/ecg.csv ]; then
  $PY -c "import kagglehub, shutil; p = kagglehub.dataset_download('devavratatripathy/ecg-dataset'); shutil.copy(p + '/ecg.csv', 'data/ecg.csv')"
fi
$PY src/train.py "$@"     # 7 modelov x 5 behov -> runs/
$PY src/analyze.py        # tabuľky a grafy -> results/
