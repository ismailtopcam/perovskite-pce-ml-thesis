"""Kontamine test kayitlari analizi — holdout'ta sinir asan yayinlarin
test tarafindaki kayit sayisi ve bu kayitlarda model hatasi.
Amaç: sizintinin skoru sisirip sisirmedigini kayit duzeyinde olcmek.
Repo kokunden: python kontamine_test_maesi.py  (~15 sn, CatBoost gerekli)
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from perovskite_ml.config import load_config
from perovskite_ml.models.registry import build_models
from perovskite_ml.utils.doi import normalize_doi
from perovskite_ml.validation.splits import holdout_split

SEED = load_config(str(ROOT / "config.yaml"))["seed"]

M = pd.read_csv("data/processed/model_ready_dataset.csv", low_memory=False)
y = M["JV_default_PCE"].values
X = M.drop(columns=["JV_default_PCE", "Ref_DOI_number"])
groups = M["Ref_DOI_number"].fillna("unknown_doi").astype(str).values

# Pipeline ile birebir ayni holdout
tr, te = holdout_split(X, y, groups, seed=SEED)
side = np.empty(len(M), dtype=object)
side[tr] = "train"; side[te] = "test"

# Carpisan varyantlar ve holdout sinirini asanlar
nm = defaultdict(set)
for g in pd.unique(groups):
    if g != "unknown_doi":
        nm[normalize_doi(g)].add(g)

contam_test_idx, train_side_n = [], 0
for k, variants in nm.items():
    if len(variants) < 2:
        continue
    sides = {s for v in variants for s in set(side[groups == v])}
    if len(sides) > 1:
        for v in variants:
            n = int((groups == v).sum())
            if set(side[groups == v]) == {"test"}:
                contam_test_idx.extend(np.where(groups == v)[0].tolist())
            else:
                train_side_n += n

contam_test_idx = np.array(sorted(contam_test_idx))
print(f"Holdout sinirini asan yayinlarin TEST tarafindaki kayitlari : {len(contam_test_idx)} "
      f"(test setinin %{100*len(contam_test_idx)/len(te):.2f}'si)")
print(f"Ayni yayinlarin TRAIN tarafindaki kayitlari                : {train_side_n}")

# CatBoost — hiperparametreler tek yerde: models/registry.py
m = build_models(SEED)["CatBoost"]
m.fit(X.iloc[tr], y[tr])
p = m.predict(X.iloc[te])
ae = np.abs(y[te] - p)

contam_set = set(contam_test_idx.tolist())
mask_contam = np.array([j for j, idx in enumerate(te) if idx in contam_set], dtype=int)
mask_clean  = np.array([j for j, idx in enumerate(te) if idx not in contam_set], dtype=int)

# v0.4.0 (1-C): kanonik DOI anahtariyla sinir asimi beklenen deger 0'dir;
# bos kume denetimin BASARILI sonucudur (varyant kaynakli kontaminasyon yok).
mae_contam = float(ae[mask_contam].mean()) if len(mask_contam) else None
mae_clean = float(ae[mask_clean].mean()) if len(mask_clean) else None
if len(mask_contam) == 0:
    print("\nKontamine test kaydi YOK (kanonik DOI anahtari) — varyant kaynakli")
    print("sinir asimi sifir; denetim gecti. (Ham-anahtar karsilastirmasi icin")
    print("v0.3.5 arsiv ciktisina bakiniz.)")
else:
    print(f"\nKontamine test kayitlari (n={len(mask_contam)}): MAE = {mae_contam:.3f}")
    print(f"Temiz test kayitlari     (n={len(mask_clean)}): MAE = {mae_clean:.3f}")
    print("\nYorum: kontamine MAE, temiz MAE'den YUKSEK ise sizinti bu kayitlarda")
    print("olculebilir bir skor sisirmesi yaratmamis demektir.")

# Ozet JSON (tez 5.7'deki 35 kayit / MAE 3,36-3,15 degerleri commit'li dosyadan izlenebilsin)
summary = {
    "n_contaminated_test": int(len(mask_contam)),
    "n_clean_test": int(len(mask_clean)),
    "mae_contaminated": round(mae_contam, 3) if mae_contam is not None else None,
    "mae_clean": round(mae_clean, 3) if mae_clean is not None else None,
    "n_train_side_records": int(train_side_n),
}
outp = Path("outputs/robustness/kontamine_test_maesi.json")
outp.parent.mkdir(parents=True, exist_ok=True)
json.dump(summary, open(outp, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print(f"\nOzet JSON: {outp}")
