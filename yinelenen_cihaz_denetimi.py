# -*- coding: utf-8 -*-
"""Farkli yayinlarda yinelenen cihaz denetimi (tez Bolum 5.7).

Hat, kayitlari yayina gore gruplar: ayni kanonik DOI'nin kayitlari egitim ve teste birlikte
dusmez. Bu anahtar, ayni cihazin iki AYRI yayinda raporlanmasini gormez (bir duzeltme notu ve
asil makale; bildiri ve dergi makalesi; ayni grubun sonraki makalesi). Boyle bir cift holdout
sinirinin iki yanina dusebilir. Denetim, bu durumun boyutunu ve holdout olcutlerine etkisini
verir.

Eslesme olcutu: dort olcum degeri (PCE, Voc, Jsc, FF) birebir ayni olan ve kanonik DOI'si farkli
kayitlar. Iki tanim yan yana raporlanir:

  olcum_ve_yigin : dort olcum + hucre yigin dizilimi (Cell_stack_sequence) birebir ayni
  yalniz_olcum   : yalnizca dort olcum birebir ayni (daha genis tanim)

Her tanimda; birden cok yayina yayilan deger demetleri, bu demetlerdeki kayitlar, egitimde esi
olan holdout kayitlari ve kat sinirini asan demetler sayilir. Holdout olcutleri (R2, MAE, RMSE)
surum kontrolundeki tahmin dosyasindan dort kez hesaplanir: test kumesinin tamami, yalnizca esi
olan kayitlar, bu kayitlar cikarildiginda ve bu kayitlarin yayinlari butunuyle cikarildiginda.

Kapsam siniri: ayni degerler ayni cihazi KANITLAMAZ; rastlantisal esitlik de sayilir. Ote yandan
ayni cihazin degerleri iki yayinda farkli yuvarlanmissa eslesme gorulmez. DOI'si eksik kayitlar
tek grupta tutulur ve kendi basina bir yayin gibi sayilir.

Model kosulmaz; degerler ham dosyadan ve arsivlenmis tahminlerden gelir, ortam farkindan
etkilenmez.

Girdi : data/raw/Perovskite_database_content_all_data.csv
        data/processed/model_ready_dataset.csv
        outputs/v4/best_model_holdout_predictions.csv (DOI, y_true, y_pred; 8.355 kayit)
        outputs/robustness/birincil_r2_bootstrap.json (capraz kontrol)
Cikti : outputs/robustness/yinelenen_cihaz_denetimi.json
        outputs/robustness/yinelenen_cihaz_eslesmeleri.csv (olcum_ve_yigin demetleri, kayit kayit)
        outputs/manifests/manifest_yinelenen_cihaz_denetimi.json
Calistirma (repo kokunden): python yinelenen_cihaz_denetimi.py
Not   : run_thesis_audits.py listesinin sonundadir. Bir denetim tutmazsa betik durur.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from perovskite_ml.config import load_config
from perovskite_ml.data.clean_data import clean_rows
from perovskite_ml.features.composition import vectorize_dataframe
from perovskite_ml.models.evaluate import metrics
from perovskite_ml.utils.manifest import write_manifest
from perovskite_ml.validation.splits import holdout_split, kat_atamasi

EKSIK = "unknown_doi"
OLCUM = ["JV_default_PCE", "JV_default_Voc", "JV_default_Jsc", "JV_default_FF"]
YIGIN = "Cell_stack_sequence"
YAZAR = "Ref_lead_author"
TANIMLAR = {"olcum_ve_yigin": OLCUM + [YIGIN], "yalniz_olcum": OLCUM}

TAHMIN = "outputs/v4/best_model_holdout_predictions.csv"
BOOT = "outputs/robustness/birincil_r2_bootstrap.json"
CIKTI = "outputs/robustness/yinelenen_cihaz_denetimi.json"
CIKTI_ESLESME = "outputs/robustness/yinelenen_cihaz_eslesmeleri.csv"


def _sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while parca := f.read(1 << 20):
            h.update(parca)
    return h.hexdigest()


def dur(mesaj):
    sys.exit("DUR: " + mesaj)


def yinelenenler(T, anahtar):
    """`anahtar` kolonlari dolu ve birebir ayni olup birden cok yayina ('doi') yayilan kayitlar.

    Donen tablo T'nin alt kumesidir; 'demet' kolonu ayni deger demetine 1'den baslayan numara verir
    (demetler anahtar degerlerine gore siralidir)."""
    S = T[T[anahtar].notna().all(axis=1)]
    g = S.groupby(anahtar, sort=True)
    S = S.assign(_yayin=g["doi"].transform("nunique"), demet=g.ngroup())
    S = S[S["_yayin"] >= 2].drop(columns="_yayin")
    return S.assign(demet=S["demet"].rank(method="dense").astype(int))


def egitimde_esi_olan(Y):
    """`Y` (yinelenenler ciktisi) icinde, ayni demette BASKA bir yayindan egitim kaydi bulunan holdout kayitlari."""
    egitim = Y[Y["bolme"] == "egitim"].groupby("demet")["doi"].agg(set)
    maske = [b == "holdout" and bool(egitim.get(d, set()) - {doi})
             for b, d, doi in zip(Y["bolme"], Y["demet"], Y["doi"])]
    return Y[np.array(maske, dtype=bool)]


def olcutler(P, maske):
    alt = P[maske]
    if len(alt) < 2:
        return {"n": int(len(alt))}
    m = metrics(alt["y_true"], alt["y_pred"])
    return {"n": int(len(alt)), **{k: round(float(m[k]), 6) for k in ("R2", "MAE", "RMSE")}}


def tanim_ozeti(T, P, anahtar):
    Y = yinelenenler(T, anahtar)
    E = egitimde_esi_olan(Y)
    g = Y.groupby("demet")
    kat_asan = g["kat"].nunique().gt(1)
    test = T.loc[T["bolme"] == "holdout"]
    esli = test.index.isin(E.index)
    yayini = test["doi"].isin(set(E["doi"])).to_numpy()
    ozet = {
        "anahtar": anahtar,
        "anahtari_dolu_kayit": int(T[anahtar].notna().all(axis=1).sum()),
        "demet": int(Y["demet"].nunique()),
        "kayit": int(len(Y)),
        "yayin": int(Y["doi"].nunique()),
        "ayni_bas_yazarli_demet": int(g[YAZAR].nunique(dropna=False).eq(1).sum()),
        "doi_eksik_kayit": int((Y["doi"] == EKSIK).sum()),
        "holdout": {"egitimde_esi_olan_kayit": int(len(E)),
                    "pay": round(len(E) / len(test), 6),
                    "bu_kayitlarin_yayini": int(E["doi"].nunique()),
                    "bu_yayinlarin_holdout_kaydi": int(yayini.sum())},
        "capraz_dogrulama": {"kat_sinirini_asan_demet": int(kat_asan.sum()),
                             "bu_demetlerdeki_kayit": int(Y["demet"].map(kat_asan).sum())},
        "olcutler": {"test_kumesi": olcutler(P, np.ones(len(P), dtype=bool)),
                     "yalniz_esi_olanlar": olcutler(P, esli),
                     "esi_olanlar_cikinca": olcutler(P, ~esli),
                     "bu_yayinlar_cikinca": olcutler(P, ~yayini)}}
    o = ozet["olcutler"]
    for ad in ("esi_olanlar_cikinca", "bu_yayinlar_cikinca"):
        o[ad]["R2_farki"] = round(o[ad]["R2"] - o["test_kumesi"]["R2"], 6)
    return Y, ozet


def main():
    t0 = time.time()
    cfg = load_config(str(ROOT / "config.yaml"))
    hedef, grup_kolonu = cfg["target"], cfg["group_col"]
    ham_yol = ROOT / cfg["paths"]["raw_csv"]
    hazir_yol = ROOT / cfg["paths"]["processed_dir"] / "model_ready_dataset.csv"
    ham = pd.read_csv(ham_yol, encoding="utf-8-sig", low_memory=False)
    temiz, _ = clean_rows(ham, cfg)
    vek = vectorize_dataframe(temiz, cfg)
    M = pd.read_csv(hazir_yol, low_memory=False)
    doi = vek[grup_kolonu].fillna(EKSIK).astype(str).to_numpy()
    if len(vek) != 41485 or len(M) != len(vek):
        dur(f"temiz kumede ve model-hazir kumede 41.485 kayit bekleniyordu, bulunan {len(vek)} ve {len(M)}.")
    if not (np.allclose(M[hedef], vek[hedef]) and (M[grup_kolonu].fillna(EKSIK).astype(str).to_numpy() == doi).all()):
        dur("temiz kume ile model-hazir kume ayni sirada degil.")

    T = ham.loc[vek.index, OLCUM + [YIGIN, YAZAR]].reset_index(drop=True)
    for k in OLCUM:
        T[k] = pd.to_numeric(T[k], errors="coerce")
    T["doi"] = doi
    T["kat"] = kat_atamasi(doi, 5) + 1                         # kayitli (arsiv) atama
    _, test = holdout_split(M, M[hedef], doi, seed=cfg["seed"])  # hattin holdout ayrimi
    T["bolme"] = "egitim"
    T.loc[test, "bolme"] = "holdout"

    # Arsivlenmis tahminler test kayitlarinin dosya sirasindadir; burada da ayni sira kurulur.
    P = pd.read_csv(ROOT / TAHMIN)
    if len(P) != 8355 or not (np.allclose(P["y_true"], M[hedef].to_numpy()[test]) and (P["DOI"] == doi[test]).all()):
        dur("tahmin dosyasi yeniden kurulan holdout bolmesiyle hizali degil.")
    if not np.array_equal(test, np.sort(test)):
        dur("holdout indeksleri sirali degil; tahminlerle eslestirme bozulur.")

    ozetler, eslesme = {}, None
    for ad, anahtar in TANIMLAR.items():
        Y, ozetler[ad] = tanim_ozeti(T, P, anahtar)
        eslesme = Y if eslesme is None else eslesme

    nokta = json.loads((ROOT / BOOT).read_text(encoding="utf-8"))["istatistikler"]["R2"]["nokta"]
    if ozetler["olcum_ve_yigin"]["olcutler"]["test_kumesi"]["R2"] != nokta:
        dur(f"test kumesinin R2 degeri birincil_r2_bootstrap.json nokta degeriyle ({nokta}) ayni degil.")

    ozet = {
        "girdi": [cfg["paths"]["raw_csv"], f"{cfg['paths']['processed_dir']}/model_ready_dataset.csv", TAHMIN],
        "yontem": "Temiz kumede, anahtar kolonlari birebir ayni olup en az iki ayri kanonik DOI'ye yayilan kayitlar. "
                  "Holdout olcutleri arsivlenmis tahminlerden hesaplanir; model kosulmaz. R2 her alt kumede o alt "
                  "kumenin kendi ortalamasina goredir.",
        "kapsam_siniri": "Ayni degerler ayni cihazi kanitlamaz; rastlantisal esitlik de sayilir. Degerleri iki yayinda "
                         "farkli yuvarlanmis ayni cihaz ise gorulmez.",
        "n_temiz": int(len(T)), "n_holdout": int(len(P)),
        "birincil_r2_bootstrap_nokta_R2": nokta,
        **ozetler}
    (ROOT / CIKTI).write_text(json.dumps(ozet, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    eslesme = eslesme.sort_values(["demet", "doi"], kind="stable")
    eslesme[["demet", "bolme", "kat", "doi"] + OLCUM + [YIGIN]].to_csv(
        ROOT / CIKTI_ESLESME, index=False, encoding="utf-8", lineterminator="\n")

    write_manifest(ROOT / cfg["paths"]["outputs_dir"] / "manifests", "yinelenen_cihaz_denetimi", cfg,
                   metrics={"n_temiz": int(len(T)), "n_holdout": int(len(P)),
                            "egitimde_esi_olan_holdout_kaydi":
                                ozetler["olcum_ve_yigin"]["holdout"]["egitimde_esi_olan_kayit"],
                            "girdi_sha256": {cfg["paths"]["raw_csv"]: _sha256(ham_yol), TAHMIN: _sha256(ROOT / TAHMIN)}},
                   outputs=[CIKTI, CIKTI_ESLESME])

    for ad, o in ozetler.items():
        h, c, m = o["holdout"], o["capraz_dogrulama"], o["olcutler"]
        print(f"[{ad}] {o['demet']} demet, {o['kayit']} kayit, {o['yayin']} yayin "
              f"(bas yazari ayni olan demet: {o['ayni_bas_yazarli_demet']})")
        print(f"   egitimde esi olan holdout kaydi: {h['egitimde_esi_olan_kayit']} / {len(P)} (%{100 * h['pay']:.2f}); "
              f"kat sinirini asan demet: {c['kat_sinirini_asan_demet']} ({c['bu_demetlerdeki_kayit']} kayit)")
        for alt in ("test_kumesi", "yalniz_esi_olanlar", "esi_olanlar_cikinca", "bu_yayinlar_cikinca"):
            print(f"   {alt:22s} n={m[alt]['n']:5d}  R2={m[alt]['R2']:.4f}  MAE={m[alt]['MAE']:.4f}  RMSE={m[alt]['RMSE']:.4f}")
    print(f"Cikti : {CIKTI}, {CIKTI_ESLESME}  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
