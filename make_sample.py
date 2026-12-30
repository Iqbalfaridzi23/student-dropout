import json

from train import load_data

X, y = load_data()
sample = {"features": X.iloc[0].to_dict()}   # baris pertama jadi dictionary

with open("sample.json", "w") as file:
    json.dump(sample, file, indent=2)