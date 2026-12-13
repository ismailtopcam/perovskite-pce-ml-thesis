# -*- coding: utf-8 -*-
"""Katman sirasi denetimli birincil aday listesi (tez Bolum 3.12 ve 4.5).

Arsivdeki birincil liste (candidates_compat_N5.csv, 504 aday) bir adayin destegini,
(mimari, ETL, HTL) uclusunun egitim bolmesindeki kayit sayisiyla olcer. Bu sayim
Cell_architecture etiketine dayanir. Bazi uclulerde egitim kayitlarinin yigin dizilimi
(Cell_stack_sequence) etiketin tersini gosterir: etiket 'pin' iken ETL perovskitten once
kaplanmistir (n-i-p sirasi) ya da tersi. Boyle bir kayit, etiketteki mimari icin destek
sayilamaz.

Bu betik her egitim kaydini aday_mimari_yigin_tutarliligi.siniflandir ile siniflar ve
destegi uc tanimla sayar:
  etiket       : etiket destegi >= N (arsivdeki tanim; karsilastirma icin)
  iki_uclu     : etiket tanimi; ayrica tezde belgelenen iki 'pin' uclusu cikarilir
                 (danismanin ornek tablosundaki kural)
  tum_uclular  : katman sirasi etiketle UYUMLU kayit sayisi >= N; ayni olcut 18 uclunun
                 hepsine uygulanir
Birincil kural asagidaki BIRINCIL_KURAL sabitidir.

Adim sirasi: destek suzgeci -> katman sirasi denetimi -> puana gore siralama ->
cesitlendirme (A, B, X ve HTL'si ayni olan adaylardan en yuksek puanli olan tutulur).

Model egitilmez. Aday puanlari arsiv dosyalarindan okunur; CatBoost puanlari ve tezin
baslik sayilari degismez. Liste, v0.4.1 listesinin sonuclari gorulduktan sonra
duzeltilmistir; v0.4.0-v0.4.1 listesi (candidates_compat_N5.csv ve
primary_designation.json) arsivde degismeden durur ve "onceki birincil liste"dir.

Girdi : data/raw/Perovskite_database_content_all_data.csv
        data/processed/model_ready_dataset.csv
        outputs/candidates_full/candidate_predictions.csv
        outputs/robustness/aday_tahminleri_4model.csv
        outputs/candidates_full/triple_cooccurrence.csv, triple_doi_support.csv (capraz kontrol)
        outputs/robustness/aday_mimari_yigin_tutarliligi.json (capraz kontrol)
        outputs/candidates_full/candidates_compat_N5.csv, top30_compat_N5.csv, top30_diverse.csv
Cikti : outputs/candidates_full/triple_katman_denetimi.csv
        outputs/candidates_full/candidates_katman_bayraklari.csv
        outputs/candidates_full/candidates_compat_N5_katman.csv
        outputs/candidates_full/top30_compat_N5_katman.csv
        outputs/candidates_full/primary_designation_katman.json
        outputs/robustness/aday_katman_celisen_kayitlar.csv
        outputs/robustness/aday_katman_denetimli_liste.json
        outputs/manifests/manifest_aday_katman_denetimli_liste.json
Calistirma (repo kokunden): python aday_katman_denetimli_liste.py
Not   : run_thesis_audits.py listesinin sonundadir. Bir denetim tutmazsa betik durur.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
from perovskite_ml.config import load_config
from perovskite_ml.data.clean_data import clean_rows
from perovskite_ml.features.composition import vectorize_dataframe
from perovskite_ml.utils.manifest import write_manifest
from perovskite_ml.validation.splits import holdout_split

from aday_mimari_yigin_tutarliligi import siniflandir

BIRINCIL_KURAL = "tum_uclular"   # "tum_uclular" ya da "iki_uclu"
ESIK_N = 5
ESIKLER = (1, 3, 5, 10)

# aday_uyumluluk_filtresi.py ile ayni sutun listeleri (2 x 3 x 3 = 18 uclu)
ARCH = ["arch_nip", "arch_pin"]
ETL = ["ETL_TiO2_c___TiO2_mp", "ETL_SnO2_np", "ETL_PCBM_60"]
HTL = ["HTL_Spiro_MeOTAD", "HTL_PTAA", "HTL_PEDOT_PSS"]
# Tezde belgelenen ve danismanin ornek tablosunda cikarilan iki uclu
IKI_UCLU = [("pin", "SnO2_np", "Spiro_MeOTAD"), ("pin", "TiO2_c___TiO2_mp", "Spiro_MeOTAD")]
ARSIV_UCLU_ADI = {"pin / SnO2-np / Spiro-MeOTAD": ("pin", "SnO2_np", "Spiro_MeOTAD"),
                  "pin / TiO2-c | TiO2-mp / Spiro-MeOTAD": ("pin", "TiO2_c___TiO2_mp", "Spiro_MeOTAD")}
BEKLENEN_SINIF = {"nip": "nip_sirali", "pin": "pin_sirali"}

ANAHTAR = ["A", "B", "X", "arch", "ETL", "HTL"]
UCLU = ["arch", "ETL", "HTL"]
CESIT = ["A", "B", "X", "HTL"]
MODELLER = ["CatBoost", "HistGBM", "XGBoost", "LightGBM"]
KURALLAR = ("etiket", "iki_uclu", "tum_uclular")

CAND = ROOT / "outputs" / "candidates_full"
ROB = ROOT / "outputs" / "robustness"


def _sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while parca := f.read(1 << 20):
            h.update(parca)
    return h.hexdigest()


def dur(mesaj):
    sys.exit("DUR: " + mesaj)


def sirala(df, puan="Predicted_PCE"):
    """Puan azalan; esit puanda A, B, X, arch, ETL, HTL artan; kararli siralama."""
    return df.sort_values([puan] + ANAHTAR, ascending=[False] + [True] * len(ANAHTAR),
                          kind="mergesort").reset_index(drop=True)


def cesitlendir(df):
    return df.drop_duplicates(subset=CESIT, keep="first").reset_index(drop=True)


def anahtar_kumesi(df):
    return set(map(tuple, df[ANAHTAR].astype(str).values.tolist()))


def dagilim(df, sutun):
    return {str(k): int(v) for k, v in df[sutun].value_counts().items()}


def csv_yaz(df, yol):
    df.to_csv(yol, index=False, encoding="utf-8", lineterminator="\n")


def json_yaz(nesne, yol, girinti=1):
    Path(yol).write_text(json.dumps(nesne, ensure_ascii=False, indent=girinti) + "\n", encoding="utf-8", newline="\n")


def destek_sutunu(tablo, kural, n):
    """Uclu tablosunda (ya da ona birlestirilmis aday tablosunda) kuralin destek bayragi."""
    if kural == "tum_uclular":
        return tablo["uyumlu_kayit"] >= n
    etiket = tablo["egitim_kayit_sayisi"] >= n
    if kural == "etiket":
        return etiket
    iki = pd.Series([tuple(x) in IKI_UCLU for x in tablo[UCLU].values.tolist()], index=tablo.index)
    return etiket & ~iki


def main():
    t0 = time.time()
    if BIRINCIL_KURAL not in ("tum_uclular", "iki_uclu"):
        dur("BIRINCIL_KURAL gecersiz.")
    cfg = load_config(str(ROOT / "config.yaml"))
    hedef, grup_sutunu = cfg["target"], cfg["group_col"]
    ham_yol = ROOT / cfg["paths"]["raw_csv"]
    mr_yol = ROOT / "data" / "processed" / "model_ready_dataset.csv"

    # ---------------------------------------------------------------- 1) hizalama
    ham = pd.read_csv(ham_yol, encoding="utf-8-sig", low_memory=False)
    temiz_satirlar, _ = clean_rows(ham, cfg)
    vek = vectorize_dataframe(temiz_satirlar, cfg)
    temiz = ham.loc[vek.index].reset_index(drop=True)
    M = pd.read_csv(mr_yol, low_memory=False)
    print(f"ham {len(ham)} kayit, temiz {len(temiz)} kayit, model-hazir {len(M)} kayit")
    if (len(ham), len(temiz), len(M)) != (43398, 41485, 41485):
        dur("kayit sayilari beklenenle (43.398 / 41.485 / 41.485) ayni degil.")
    pce_fark = float((pd.to_numeric(temiz[hedef], errors="coerce") - M[hedef]).abs().max())
    if not pce_fark <= 1e-9:
        dur(f"ham ve model-hazir hedef ayni degil (en buyuk fark {pce_fark}).")
    for a in ("nip", "pin"):
        if not ((temiz["Cell_architecture"] == a).values == (M[f"arch_{a}"] == 1).values).all():
            dur(f"ham Cell_architecture == '{a}' ile arch_{a} == 1 satirlari ayni degil.")

    # ---------------------------------------------------------------- 2) egitim bolmesi
    y = M[hedef]
    gruplar = M[grup_sutunu].fillna("unknown_doi").astype(str)
    egitim, test = holdout_split(M, y, gruplar, test_size=0.2, seed=cfg["seed"])
    print(f"egitim {len(egitim)} kayit, test {len(test)} kayit")
    if (len(egitim), len(test)) != (33130, 8355):
        dur("egitim / test kayit sayilari beklenenle (33.130 / 8.355) ayni degil.")
    Mt = M.iloc[egitim].reset_index(drop=True)
    Rt = temiz.iloc[egitim].reset_index(drop=True)
    Mt["_grup"] = gruplar.iloc[egitim].values

    # ---------------------------------------------------------------- 3) yigin sinifi
    sk = [siniflandir(s, e, h) for s, e, h in zip(Rt["Cell_stack_sequence"], Rt["ETL_stack_sequence"],
                                                  Rt["HTL_stack_sequence"])]
    Mt["_sinif"] = [s for s, _ in sk]
    Mt["_kural"] = [k for _, k in sk]
    Mt["_yigin"] = Rt["Cell_stack_sequence"].values
    beklenen = pd.Series("", index=Mt.index)
    beklenen[Mt["arch_nip"] == 1] = BEKLENEN_SINIF["nip"]
    beklenen[Mt["arch_pin"] == 1] = BEKLENEN_SINIF["pin"]
    Mt["_durum"] = "celisen"
    Mt.loc[Mt["_sinif"] == beklenen, "_durum"] = "uyumlu"
    Mt.loc[Mt["_sinif"] == "belirsiz", "_durum"] = "belirsiz"

    # ---------------------------------------------------------------- 4) uclu tablosu
    satirlar, celisen_parcalar = [], []
    for a in ARCH:
        for e in ETL:
            for h in HTL:
                alt = Mt[(Mt[a] == 1) & (Mt[e] == 1) & (Mt[h] == 1)]
                s = {"arch": a.replace("arch_", ""), "ETL": e.replace("ETL_", ""), "HTL": h.replace("HTL_", ""),
                     "egitim_kayit_sayisi": int(len(alt)), "benzersiz_doi_sayisi": int(alt["_grup"].nunique())}
                for d in ("uyumlu", "celisen", "belirsiz"):
                    parca = alt[alt["_durum"] == d]
                    s[f"{d}_kayit"] = int(len(parca))
                    s[f"{d}_doi"] = int(parca["_grup"].nunique())
                satirlar.append(s)
                c = alt[alt["_durum"] == "celisen"]
                if len(c):
                    g = c.groupby("_grup", sort=True).agg(
                        n_kayit=(hedef, "size"), pce_min=(hedef, "min"), pce_max=(hedef, "max"),
                        yigin=("_yigin", lambda v: " ;; ".join(sorted(set(map(str, v)))))).reset_index()
                    g.insert(0, "HTL", s["HTL"])
                    g.insert(0, "ETL", s["ETL"])
                    g.insert(0, "arch", s["arch"])
                    celisen_parcalar.append(g.rename(columns={"_grup": "doi"}))
    T = pd.DataFrame(satirlar)
    if not ((T["uyumlu_kayit"] + T["celisen_kayit"] + T["belirsiz_kayit"]) == T["egitim_kayit_sayisi"]).all():
        dur("uclu tablosunda uyumlu + celisen + belirsiz, etiket destegine esit degil.")
    for k in KURALLAR:
        T[f"destek_{k}_N{ESIK_N}"] = destek_sutunu(T, k, ESIK_N).astype(bool)
    T = T.sort_values(["egitim_kayit_sayisi"] + UCLU, ascending=[False, True, True, True],
                      kind="mergesort").reset_index(drop=True)

    # capraz kontroller (arsiv dosyalari)
    co = pd.read_csv(CAND / "triple_cooccurrence.csv")
    ds = pd.read_csv(CAND / "triple_doi_support.csv")
    b1 = T[UCLU + ["egitim_kayit_sayisi"]].merge(co, on=UCLU, suffixes=("", "_arsiv"))
    b2 = T[UCLU + ["benzersiz_doi_sayisi"]].merge(ds[UCLU + ["benzersiz_doi_sayisi"]], on=UCLU, suffixes=("", "_arsiv"))
    kayit_tamam = len(b1) == 18 and bool((b1["egitim_kayit_sayisi"] == b1["egitim_kayit_sayisi_arsiv"]).all())
    doi_tamam = len(b2) == 18 and bool((b2["benzersiz_doi_sayisi"] == b2["benzersiz_doi_sayisi_arsiv"]).all())
    if not kayit_tamam:
        dur("uclu kayit sayilari triple_cooccurrence.csv ile ayni degil.")
    if not doi_tamam:
        dur("uclu yayin sayilari triple_doi_support.csv ile ayni degil.")
    yigin_json = json.loads((ROB / "aday_mimari_yigin_tutarliligi.json").read_text(encoding="utf-8"))
    iki_uclu_arsiv = []
    for u in yigin_json["ucluler"]:
        anahtar = ARSIV_UCLU_ADI[u["uclu"]]
        satir = T[(T["arch"] == anahtar[0]) & (T["ETL"] == anahtar[1]) & (T["HTL"] == anahtar[2])].iloc[0]
        n_arsiv, doi_arsiv = int(u["egitim_bolmesi"]["n_kayit"]), int(u["egitim_bolmesi"]["n_doi"])
        if (int(satir["egitim_kayit_sayisi"]), int(satir["benzersiz_doi_sayisi"])) != (n_arsiv, doi_arsiv):
            dur(f"{u['uclu']}: egitim bolmesi sayilari aday_mimari_yigin_tutarliligi.json ile ayni degil.")
        if int(satir["uyumlu_kayit"]) != 0:
            dur(f"{u['uclu']}: uyumlu kayit bekleniyordu 0, bulunan {int(satir['uyumlu_kayit'])}.")
        iki_uclu_arsiv.append([u["uclu"], n_arsiv, doi_arsiv])

    # ---------------------------------------------------------------- 5) adaylar
    C = pd.read_csv(CAND / "candidate_predictions.csv")
    D = pd.read_csv(ROB / "aday_tahminleri_4model.csv")
    if len(C) != 756 or len(D) != 756:
        dur("aday dosyalarinda 756 satir bekleniyordu.")
    A = C.merge(D, on=ANAHTAR, how="left", validate="one_to_one")
    catboost_fark = float((A["Predicted_PCE"] - A["CatBoost"]).abs().max())
    if not catboost_fark <= 1e-9:
        dur(f"candidate_predictions.csv ile aday_tahminleri_4model.csv CatBoost puanlari ayni degil ({catboost_fark}).")
    A = A.rename(columns={"ortalama": "ortalama_4model", "std": "std_4model"})
    A = A.merge(T, on=UCLU, how="left", validate="many_to_one")
    A = sirala(A)
    farklar = (-A["Predicted_PCE"].diff().dropna())
    n_esit = int((farklar == 0).sum())

    def suzgec(kural, n=ESIK_N):
        return A[destek_sutunu(A, kural, n).values].reset_index(drop=True)

    listeler = {k: suzgec(k) for k in KURALLAR}
    ilk30 = {k: cesitlendir(listeler[k]).head(30) for k in KURALLAR}

    # 'etiket' tanimi arsiv dosyalarini aynen vermeli
    arsiv504 = pd.read_csv(CAND / "candidates_compat_N5.csv")
    arsiv30 = pd.read_csv(CAND / "top30_compat_N5.csv")
    cesit30 = pd.read_csv(CAND / "top30_diverse.csv")
    etiket_tamam = (len(listeler["etiket"]) == 504
                    and anahtar_kumesi(listeler["etiket"]) == anahtar_kumesi(arsiv504)
                    and ilk30["etiket"][ANAHTAR].astype(str).values.tolist() == arsiv30[ANAHTAR].astype(str).values.tolist())
    if not etiket_tamam:
        dur("'etiket' tanimi arsivdeki 504 adayi ve cesitlendirilmis ilk 30'u aynen vermiyor.")

    def kural_ozeti(k):
        L, t30 = listeler[k], ilk30[k]
        t10 = t30.head(10)
        return {"n_uclu": int(T[f"destek_{k}_N{ESIK_N}"].sum()), "n_aday": int(len(L)),
                "tavan": float(L["Predicted_PCE"].max()), "n_cesitlendirilmis": int(len(cesitlendir(L))),
                "ilk30": {s: dagilim(t30, s) for s in UCLU + ["A", "B", "X"]},
                "ilk10": {s: dagilim(t10, s) for s in UCLU + ["A", "B", "X"]},
                "ilk30_medyan": float(t30["Predicted_PCE"].median()),
                "ilk30_en_dusuk": float(t30["Predicted_PCE"].min()),
                "top30_compat_N5_ile_ortak": {"ilk10": len(anahtar_kumesi(t10) & anahtar_kumesi(arsiv30.head(10))),
                                              "ilk30": len(anahtar_kumesi(t30) & anahtar_kumesi(arsiv30))},
                "top30_diverse_ile_ortak": {"ilk10": len(anahtar_kumesi(t10) & anahtar_kumesi(cesit30.head(10))),
                                            "ilk30": len(anahtar_kumesi(t30) & anahtar_kumesi(cesit30))}}

    kural_ozetleri = {k: kural_ozeti(k) for k in KURALLAR}
    iki_kural_ayni = (ilk30["iki_uclu"][ANAHTAR].astype(str).values.tolist()
                      == ilk30["tum_uclular"][ANAHTAR].astype(str).values.tolist())

    # ---------------------------------------------------------------- 6) dort model
    birincil = listeler[BIRINCIL_KURAL]
    b30, b10 = ilk30[BIRINCIL_KURAL], ilk30[BIRINCIL_KURAL].head(10)
    dort_model, ilk10_kumeleri, ilk30_kumeleri = {}, {}, {}
    for m in MODELLER + ["ortalama_4model"]:
        puan = "Predicted_PCE" if m == "CatBoost" else m
        s30 = cesitlendir(sirala(birincil, puan)).head(30)
        s10 = s30.head(10)
        if m in MODELLER:
            ilk10_kumeleri[m], ilk30_kumeleri[m] = anahtar_kumesi(s10), anahtar_kumesi(s30)
        dort_model[m] = {"catboost_ile_ortak_ilk10": len(anahtar_kumesi(s10) & anahtar_kumesi(b10)),
                         "catboost_ile_ortak_ilk30": len(anahtar_kumesi(s30) & anahtar_kumesi(b30)),
                         "ilk10": {s: dagilim(s10, s) for s in ("arch", "ETL", "B")}}
    ortak10 = set.intersection(*ilk10_kumeleri.values())
    ortak30 = set.intersection(*ilk30_kumeleri.values())
    b10_anahtar = b10[ANAHTAR].astype(str).values.tolist()
    dort_model_ozet = {
        "dort_modelde_ortak_ilk10": len(ortak10), "dort_modelde_ortak_ilk30": len(ortak30),
        "ortak_ilk10_adaylar": sorted("|".join(x) for x in ortak10),
        "catboost_ilk10_da_olup_ortak_olmayan_siralar": [i + 1 for i, x in enumerate(b10_anahtar) if tuple(x) not in ortak10],
        "ilk10_modeller_arasi_std_ortalama": float(b10["std_4model"].mean()),
        "ilk10_modeller_arasi_std_en_buyuk": float(b10["std_4model"].max()),
        "ilk10_catboost_aciklik": float(b10["Predicted_PCE"].max() - b10["Predicted_PCE"].min())}

    # ---------------------------------------------------------------- 7) esik duyarliligi
    esik = {}
    for k in KURALLAR:
        esik[k] = {}
        ref_c = anahtar_kumesi(ilk30[k])
        ref_d = anahtar_kumesi(listeler[k].head(30))
        for n in ESIKLER:
            L = suzgec(k, n)
            esik[k][f"N>={n}"] = {
                "n_uclu": int(destek_sutunu(T, k, n).sum()), "destekli_aday": int(len(L)),
                "tahmin_tavani": float(L["Predicted_PCE"].max()),
                "ilk30_N5_ortusme_cesitlendirilmis": len(anahtar_kumesi(cesitlendir(L).head(30)) & ref_c),
                "ilk30_N5_ortusme_cesitlendirmesiz": len(anahtar_kumesi(L.head(30)) & ref_d)}

    # ---------------------------------------------------------------- 8) ciktilar
    tam_sayi = ["egitim_kayit_sayisi", "benzersiz_doi_sayisi", "uyumlu_kayit", "uyumlu_doi", "celisen_kayit",
                "celisen_doi", "belirsiz_kayit", "belirsiz_doi"]
    bayraklar = [f"destek_{k}_N{ESIK_N}" for k in KURALLAR]
    A[tam_sayi] = A[tam_sayi].astype(int)
    A[bayraklar] = A[bayraklar].astype(bool)
    csv_yaz(T[UCLU + tam_sayi + bayraklar], CAND / "triple_katman_denetimi.csv")
    bayrak_sutunlari = (ANAHTAR + ["Predicted_PCE", "HistGBM", "XGBoost", "LightGBM", "ortalama_4model", "std_4model",
                                  "egitim_kayit_sayisi", "benzersiz_doi_sayisi", "uyumlu_kayit", "uyumlu_doi",
                                  "celisen_kayit", "belirsiz_kayit"] + bayraklar)
    csv_yaz(A[bayrak_sutunlari], CAND / "candidates_katman_bayraklari.csv")
    birincil_sutunlar = ANAHTAR + ["Predicted_PCE", "egitim_kayit_sayisi", "benzersiz_doi_sayisi", "uyumlu_kayit", "uyumlu_doi"]
    csv_yaz(suzgec(BIRINCIL_KURAL)[birincil_sutunlar], CAND / "candidates_compat_N5_katman.csv")
    t30 = cesitlendir(suzgec(BIRINCIL_KURAL)).head(30).copy()
    t30.insert(0, "sira", range(1, len(t30) + 1))
    csv_yaz(t30[["sira"] + ANAHTAR + ["Predicted_PCE", "HistGBM", "XGBoost", "LightGBM", "ortalama_4model", "std_4model",
                                    "egitim_kayit_sayisi", "benzersiz_doi_sayisi", "uyumlu_kayit", "uyumlu_doi"]],
            CAND / "top30_compat_N5_katman.csv")
    celisen = pd.concat(celisen_parcalar, ignore_index=True)
    celisen = celisen.sort_values(UCLU + ["doi"], kind="mergesort").reset_index(drop=True)
    csv_yaz(celisen[UCLU + ["doi", "n_kayit", "pce_min", "pce_max", "yigin"]], ROB / "aday_katman_celisen_kayitlar.csv")

    diger = "iki_uclu" if BIRINCIL_KURAL == "tum_uclular" else "tum_uclular"
    atama = {
        "primary_candidate_list": "candidates_compat_N5_katman.csv",
        "primary_top30": "top30_compat_N5_katman.csv",
        "support_threshold_N": int(ESIK_N),
        "layer_order_rule": BIRINCIL_KURAL,
        "n_primary_candidates": int(len(birincil)),
        "primary_top_predicted_pce": round(float(birincil["Predicted_PCE"].max()), 2),
        "alternative_rule": {"layer_order_rule": diger, "n_candidates": int(len(listeler[diger])),
                             "top30_identical_to_primary": bool(iki_kural_ayni)},
        "supersedes": "primary_designation.json (v0.4.0-v0.4.1; candidates_compat_N5.csv, 504 aday)",
        "sensitivity_layers": ["candidates_compat_N5.csv (onceki birincil liste; etiket destegi N>=5, 504 aday)",
                               "candidate_predictions.csv (filtresiz tam enumerasyon)",
                               "top30_diverse.csv (cesitlendirilmis, filtresiz)"]}
    json_yaz(atama, CAND / "primary_designation_katman.json", girinti=2)   # primary_designation.json ile ayni bicim

    celisenli = T[T["celisen_kayit"] > 0]
    dusen = T[T[f"destek_etiket_N{ESIK_N}"] & ~T[f"destek_tum_uclular_N{ESIK_N}"]]
    ozet = {
        "birincil_kural": BIRINCIL_KURAL, "esik_N": int(ESIK_N),
        "yontem": {
            "siniflama": "aday_mimari_yigin_tutarliligi.siniflandir(Cell_stack_sequence, ETL_stack_sequence, "
                         "HTL_stack_sequence); sinif: nip_sirali | pin_sirali | belirsiz",
            "uyumlu": "sinif, mimari etiketinin bekledigi sinifla ayni (arch_nip -> nip_sirali; arch_pin -> pin_sirali)",
            "belirsiz": "sinif 'belirsiz'; belirsiz kayit uyumlu sayilmaz",
            "celisen": "uyumlu ve belirsiz disinda kalan kayitlar",
            "destek_tanimlari": {
                "etiket": "etiket destegi (uclunun egitim bolmesindeki kayit sayisi) >= N; arsivdeki tanim",
                "iki_uclu": "etiket tanimi; ayrica (pin, SnO2_np, Spiro_MeOTAD) ve (pin, TiO2_c___TiO2_mp, "
                            "Spiro_MeOTAD) ucluleri cikarilir",
                "tum_uclular": "katman sirasi etiketle uyumlu kayit sayisi >= N; ayni olcut 18 uclunun hepsine uygulanir"},
            "siralama": "Predicted_PCE azalan; esit puanda A, B, X, arch, ETL, HTL artan; kararli siralama (mergesort)",
            "cesitlendirme": "sirali listede A, B, X ve HTL'si ayni olan adaylardan ilki (en yuksek puanli) tutulur",
            "adim_sirasi": ["destek suzgeci", "katman sirasi denetimi", "puana gore siralama", "cesitlendirme"],
            "duzeltme_notu": "Liste, v0.4.1 listesinin sonuclari gorulduktan sonra duzeltilmistir.",
            "onceki_birincil_liste": "v0.4.0-v0.4.1 listesi (candidates_compat_N5.csv, 504 aday) arsivde degismeden "
                                     "durur ve onceki birincil listedir.",
            "model": "Model egitilmez; aday puanlari arsiv dosyalarindan okunur."},
        "hizalama": {"n_ham": int(len(ham)), "n_temiz": int(len(temiz)), "en_buyuk_PCE_farki": pce_fark,
                     "mimari_etiketi_esit": True},
        "egitim_bolmesi": {"n_kayit": int(len(Mt)), "n_test": int(len(test)), "n_doi": int(Mt["_grup"].nunique()),
                           "sinif_dagilimi": dagilim(Mt, "_sinif"), "kural_dagilimi": dagilim(Mt, "_kural")},
        "arsiv_capraz_kontrol": {"uclu_kayit_sayilari_18_18": kayit_tamam, "uclu_doi_sayilari_18_18": doi_tamam,
                                 "iki_uclu_arsiv_json": iki_uclu_arsiv,
                                 "catboost_puan_farki_en_buyuk": catboost_fark,
                                 "etiket_kurali_arsiv_504_ve_ilk30_ayni": bool(etiket_tamam)},
        "uclu_ozeti": {
            "toplam_celisen_kayit_18_uclu": int(T["celisen_kayit"].sum()),
            "toplam_celisen_kayit_etiket_destekli_uclulerde": int(T.loc[T[f"destek_etiket_N{ESIK_N}"], "celisen_kayit"].sum()),
            "toplam_belirsiz_kayit_18_uclu": int(T["belirsiz_kayit"].sum()),
            "celisen_kaydi_olan_ucluler": [
                {"arch": r.arch, "ETL": r.ETL, "HTL": r.HTL, "egitim_kayit_sayisi": int(r.egitim_kayit_sayisi),
                 "uyumlu_kayit": int(r.uyumlu_kayit), "celisen_kayit": int(r.celisen_kayit),
                 "celisen_doi": int(r.celisen_doi)} for r in celisenli.itertuples()],
            "etiket_destekli_olup_tum_uclular_kuralinda_dusenler": [f"{r.arch}/{r.ETL}/{r.HTL}" for r in dusen.itertuples()]},
        "siralama": {"n_esit_puan_cifti": n_esit, "en_kucuk_ardisik_fark": float(farklar.min())},
        "kurallar": kural_ozetleri,
        "iki_kuralin_ilk30u_ayni": bool(iki_kural_ayni),
        "dort_model": dort_model, "dort_model_ozet": dort_model_ozet,
        "esik_duyarliligi": esik}
    json_yaz(ozet, ROB / "aday_katman_denetimli_liste.json")

    girdiler = ["data/processed/model_ready_dataset.csv", "outputs/candidates_full/candidate_predictions.csv",
                "outputs/robustness/aday_tahminleri_4model.csv", "outputs/candidates_full/triple_cooccurrence.csv",
                "outputs/candidates_full/triple_doi_support.csv", "outputs/robustness/aday_mimari_yigin_tutarliligi.json",
                "outputs/candidates_full/candidates_compat_N5.csv", "outputs/candidates_full/top30_compat_N5.csv",
                "outputs/candidates_full/top30_diverse.csv"]
    girdi_sha = {cfg["paths"]["raw_csv"]: _sha256(ham_yol)}
    girdi_sha.update({g: _sha256(ROOT / g) for g in girdiler})
    write_manifest(ROOT / cfg["paths"]["outputs_dir"] / "manifests", "aday_katman_denetimli_liste", cfg,
                   metrics={"birincil_kural": BIRINCIL_KURAL, "esik_N": int(ESIK_N),
                            "n_birincil_aday": int(len(birincil)), "girdi_sha256": girdi_sha},
                   outputs=["outputs/candidates_full/triple_katman_denetimi.csv",
                            "outputs/candidates_full/candidates_katman_bayraklari.csv",
                            "outputs/candidates_full/candidates_compat_N5_katman.csv",
                            "outputs/candidates_full/top30_compat_N5_katman.csv",
                            "outputs/candidates_full/primary_designation_katman.json",
                            "outputs/robustness/aday_katman_celisen_kayitlar.csv",
                            "outputs/robustness/aday_katman_denetimli_liste.json"])

    # ---------------------------------------------------------------- konsol ozeti
    print("\nUclu tablosu (egitim bolmesi):")
    print(T[UCLU + tam_sayi + bayraklar].to_string(index=False))
    for k in KURALLAR:
        o = kural_ozetleri[k]
        print(f"{k:12s}: {o['n_uclu']} uclu, {o['n_aday']} aday, tavan {o['tavan']:.6f}, "
              f"ilk 30 mimari {o['ilk30']['arch']}")
    print(f"iki kuralin ilk 30'u ayni: {iki_kural_ayni} | esit puanli cift: {n_esit}")
    print(f"dort modelde ortak: ilk 10'da {len(ortak10)}, ilk 30'da {len(ortak30)}")
    print(f"Birincil kural: {BIRINCIL_KURAL} ({len(birincil)} aday). Ciktilar yazildi ({time.time() - t0:.0f} s).")


if __name__ == "__main__":
    main()
