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
- Accuracy: 0.73
- Recall Dropout: 0.70

## How to Run
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python train.py

```
## API
Jalankan `python train.py` terlebih dahulu, lalu:

```
python -m uvicorn main:app --reload
```

Buka http://127.0.0.1:8000/docs, lalu coba POST /predict dengan isi `sample.json`.

| Method | Endpoint | Fungsi |
|---|---|---|
| GET | /health | Cek server |
| GET | /about | Info project |
| POST | /predict | Prediksi status mahasiswa |

## Limitations
Proyek edukasi. Data berasal dari satu institusi di Portugal,
sehingga belum tentu berlaku untuk kampus lain.