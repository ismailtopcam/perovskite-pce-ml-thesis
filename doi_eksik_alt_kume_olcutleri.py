# -*- coding: utf-8 -*-
"""DOI'si eksik kayitlarin holdout alt kume olcutleri (tez Bolum 4.1 ve 4.2).

DOI'si eksik 201 kayit tek grup ('unknown_doi') olarak tutulur ve tamami muhurlu test
kumesine dusmustur. Bu denetim, arsivlenmis test tahminlerinden uc alt kumenin
olcutlerini yazar: test kumesinin tamami, DOI'si olan kayitlar, DOI'si eksik kayitlar.
R2 her alt kumede o alt kumenin kendi ortalamasina gore hesaplanir.

Model kosulmaz; degerler surum kontrolundeki tahmin dosyasindan gelir ve ortam
farkindan etkilenmez.

Girdi : outputs/v4/best_model_holdout_predictions.csv (DOI, y_true, y_pred; 8.355 kayit)
        outputs/robustness/birincil_r2_bootstrap.json, doi_grup_dogrulama.json (capraz kontrol)
Cikti : outputs/robustness/doi_eksik_alt_kume_olcutleri.json
        outputs/manifests/manifest_doi_eksik_alt_kume_olcutleri.json
Calistirma (repo kokunden): python doi_eksik_alt_kume_olcutleri.py
Not   : run_thesis_audits.py listesinin sonundadir. Bir denetim tutmazsa betik durur.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from perovskite_ml.config import load_config
from perovskite_ml.utils.manifest import write_manifest

EKSIK = "unknown_doi"
GIRDI = "outputs/v4/best_model_holdout_predictions.csv"
BOOT = "outputs/robustness/birincil_r2_bootstrap.json"
GRUP = "outputs/robustness/doi_grup_dogrulama.json"
CIKTI = "outputs/robustness/doi_eksik_alt_kume_olcutleri.json"


def _sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while parca := f.read(1 << 20):
            h.update(parca)
    return h.hexdigest()


def dur(mesaj):
    sys.exit("DUR: " + mesaj)


def olcutler(alt):
    y, t = alt["y_true"].to_numpy(dtype=float), alt["y_pred"].to_numpy(dtype=float)
    hata = t - y
    kare_toplam = float(np.sum(hata ** 2))
    return {"n": int(len(alt)),
            "R2": float(1.0 - kare_toplam / np.sum((y - y.mean()) ** 2)),
            "MAE": float(np.mean(np.abs(hata))),
            "RMSE": float(np.sqrt(np.mean(hata ** 2))),
            "ortalama_gercek": float(y.mean()),
            "ortalama_tahmin": float(t.mean()),
            "ortalama_hata_tahmin_eksi_gercek": float(hata.mean()),
            "kare_hata_toplami": kare_toplam}


def main():
    cfg = load_config(str(ROOT / "config.yaml"))
    P = pd.read_csv(ROOT / GIRDI)
    if list(P.columns) != ["DOI", "y_true", "y_pred"] or len(P) != 8355:
        dur("tahmin dosyasinda DOI, y_true, y_pred sutunlari ve 8.355 satir bekleniyordu.")
    if P.isna().any().any():
        dur("tahmin dosyasinda bos hucre var.")
    eksik = P["DOI"] == EKSIK
    if int(eksik.sum()) != 201:
        dur(f"DOI'si eksik 201 kayit bekleniyordu, bulunan {int(eksik.sum())}.")

    tam, olan, yok = olcutler(P), olcutler(P[~eksik]), olcutler(P[eksik])

    boot = json.loads((ROOT / BOOT).read_text(encoding="utf-8"))
    nokta = boot["istatistikler"]["R2"]["nokta"]
    if round(tam["R2"], 6) != nokta:
        dur(f"tam kumenin R2 degeri ({tam['R2']:.6f}) birincil_r2_bootstrap.json nokta degeriyle ({nokta}) ayni degil.")
    grup = json.loads((ROOT / GRUP).read_text(encoding="utf-8"))
    if grup["n_doi_missing"] != 201:
        dur("doi_grup_dogrulama.json icindeki n_doi_missing 201 degil.")

    sayim = P["DOI"].value_counts()
    en_buyuk = sorted(sayim.items(), key=lambda kv: (-kv[1], kv[0]))[:2]
    ozet = {
        "girdi": GIRDI,
        "yontem": "Arsivlenmis holdout tahminlerinden alt kume olcutleri; model kosulmaz. DOI'si eksik kayitlar "
                  "DOI == 'unknown_doi' olan satirlardir. R2 her alt kumede o alt kumenin kendi ortalamasina gore "
                  "hesaplanir; hata = tahmin - olculen.",
        "capraz_kontrol": {"birincil_r2_bootstrap_nokta_R2": nokta, "tam_kume_R2_6_ondalik": round(tam["R2"], 6),
                           "doi_grup_dogrulama_n_doi_missing": int(grup["n_doi_missing"])},
        "n_doi_eksik_temiz_kume": int(grup["n_doi_missing"]),
        "test_kumesi": tam,
        "doi_olan_test_kayitlari": olan,
        "doi_eksik_test_kayitlari": yok,
        "doi_eksik_kayit_payi": yok["n"] / tam["n"],
        "doi_eksik_kare_hata_payi": yok["kare_hata_toplami"] / tam["kare_hata_toplami"],
        "R2_farki_doi_olan_eksi_tam": olan["R2"] - tam["R2"],
        "test_en_buyuk_iki_grup": [[str(k), int(v)] for k, v in en_buyuk]}
    (ROOT / CIKTI).write_text(json.dumps(ozet, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")

    write_manifest(ROOT / cfg["paths"]["outputs_dir"] / "manifests", "doi_eksik_alt_kume_olcutleri", cfg,
                   metrics={"n_test": tam["n"], "n_doi_eksik": yok["n"],
                            "girdi_sha256": {g: _sha256(ROOT / g) for g in (GIRDI, BOOT, GRUP)}},
                   outputs=[CIKTI])

    print(f"{'alt kume':26s} {'n':>6s} {'R2':>10s} {'MAE':>9s} {'RMSE':>9s} {'ort. olc.':>10s} {'ort. tah.':>10s}")
    for ad, o in (("test kumesinin tamami", tam), ("DOI'si olan kayitlar", olan), ("DOI'si eksik kayitlar", yok)):
        print(f"{ad:26s} {o['n']:6d} {o['R2']:10.6f} {o['MAE']:9.5f} {o['RMSE']:9.5f} "
              f"{o['ortalama_gercek']:10.3f} {o['ortalama_tahmin']:10.3f}")
    print(f"DOI'si eksik kayitlarin payi: kayit %{100 * ozet['doi_eksik_kayit_payi']:.2f}, "
          f"kare hata %{100 * ozet['doi_eksik_kare_hata_payi']:.2f}; ortalama hata "
          f"{yok['ortalama_hata_tahmin_eksi_gercek']:+.3f}")
    print("en buyuk iki test grubu:", ozet["test_en_buyuk_iki_grup"])


if __name__ == "__main__":
    main()
