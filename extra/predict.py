from pathlib import Path
import joblib
import numpy as np
from functools import lru_cache
ROOT=Path(__file__).resolve().parent
@lru_cache(maxsize=1)
def load(): return joblib.load(ROOT/'digits_model.joblib')
def predict(pixels):
    arr=np.asarray(pixels,dtype=float)
    if arr.shape!=(64,) or not np.isfinite(arr).all() or np.any((arr<0)|(arr>16)):raise ValueError('Input harus 64 angka dalam rentang 0–16.')
    if not arr.any():raise ValueError('Gambar masih kosong.')
    model=load();p=model.predict_proba(arr.reshape(1,-1))[0]
    return {'prediction':int(model.classes_[p.argmax()]),'probabilities':{str(k):float(v) for k,v in zip(model.classes_,p)}}
