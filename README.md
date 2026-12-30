# Student Dropout Early Warning

## Problem
Memprediksi mahasiswa yang berisiko dropout di akhir semester 1,
agar kampus bisa membantu lebih awal.

## Dataset
UCI "Predict Students' Dropout and Academic Success" (CC BY 4.0)
https://archive.ics.uci.edu/dataset/697

## Approach
- Fitur semester 2 dibuang untuk mencegah data leakage
- Model: HistGradientBoostingClassifier

## Results (test set)
- Accuracy: ISI_DARI_TRAIN_PY
- Recall Dropout: ISI_DARI_TRAIN_PY

## How to Run
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python train.py
```

## Limitations
Proyek edukasi. Data berasal dari satu institusi di Portugal,
sehingga belum tentu berlaku untuk kampus lain.