"""Tezde raporlanan baslik sayilari, surum kontrolundeki ciktilardan yeniden elde edilir.

Ham veri ve model gerektirmez: sayilar arsivlenmis tahminlerden ve ozet dosyalardan hesaplanir.
Bir cikti dosyasi yanlislikla degisirse ya da bir islev baska sonuc vermeye baslarsa bu testler durur.
Commit'li ciktilar yoksa (hafif kurulum) atlanir."""
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr
from sklearn.model_selection import GroupShuffleSplit

from perovskite_ml.models.evaluate import metrics
from perovskite_ml.utils.doi import normalize_doi
from perovskite_ml.validation.splits import holdout_split

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
TAHMIN = OUT / "v4" / "best_model_holdout_predictions.csv"

pytestmark = pytest.mark.skipif(not TAHMIN.exists(), reason="commit'li ciktilar bulunamadi")


def _json(yol):
    return json.loads((OUT / yol).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def tahmin():
    return pd.read_csv(TAHMIN)


# ---------- Model basarimi (tez Bolum 4.2, 4.3) ----------
def test_holdout_olcutleri(tahmin):
    m = metrics(tahmin["y_true"], tahmin["y_pred"])
    assert (round(m["R2"], 3), round(m["MAE"], 2), round(m["RMSE"], 2)) == (0.394, 3.15, 4.10)
    assert len(tahmin) == 8355 and int((tahmin["DOI"] == "unknown_doi").sum()) == 201

    tablo = pd.read_csv(OUT / "v4" / "model_comparison_holdout.csv").set_index("model").loc["CatBoost"]
    boot = _json("robustness/birincil_r2_bootstrap.json")["istatistikler"]
    for ad in ("R2", "MAE", "RMSE"):
        assert tablo[ad] == pytest.approx(m[ad], abs=1e-9)
        assert boot[ad]["nokta"] == pytest.approx(m[ad], abs=1e-6)
    assert [round(v, 3) for v in boot["R2"]["ci95_doi_kumeli"]] == [0.336, 0.451]


def test_cv_ve_dogrulama_deneyleri():
    cv = pd.read_csv(OUT / "v4" / "model_comparison_groupkfold.csv")
    cb = cv.set_index("model").loc["CatBoost"]
    assert cv.loc[cv["R2_mean"].idxmax(), "model"] == _json("v4/metadata.json")["best_model"] == "CatBoost"
    assert (round(cb["R2_mean"], 3), round(cb["R2_std"], 3)) == (0.410, 0.016)
    assert (round(cb["MAE_mean"], 2), round(cb["RMSE_mean"], 2)) == (3.12, 4.02)

    d = pd.read_csv(OUT / "v4" / "validation_experiments.csv").groupby("deney")["R2_mean"].agg(list)
    rastgele, grup = d["A_bolme"]
    assert round(rastgele, 3) == 0.481 and round(rastgele - grup, 3) == 0.071
    assert [round(v, 3) for v in d["B_olcum_sonrasi"]] == [0.410, 0.937]
    assert [round(v, 3) for v in d["C_kapsam"]] == [0.261, 0.358, 0.410]
    assert grup == d["B_olcum_sonrasi"][0] == d["C_kapsam"][-1] == cb["R2_mean"]   # uc deneyin ortak tabani


# ---------- Tarama faydasi (tez Bolum 4.6) ----------
def test_tarama_olcutleri(tahmin):
    y, p = tahmin["y_true"].to_numpy(), tahmin["y_pred"].to_numpy()
    meta = _json("screening/metadata.json")
    assert spearmanr(y, p)[0] == pytest.approx(meta["spearman"], abs=1e-9) and round(meta["spearman"], 2) == 0.61

    E = pd.read_csv(OUT / "screening" / "enrichment.csv")
    for s in E.itertuples():
        # Esit tahminlerin sirasi ortama baglidir; raporlanan isabet, en az ve en cok arasinda kalmalidir.
        sinir = np.sort(p)[::-1][s.k - 1]
        ustte, sinirda = p > sinir, p == sinir
        alinan = s.k - int(ustte.sum())
        esik_ustu = int((y[sinirda] >= s.esik).sum())
        en_az = int((y[ustte] >= s.esik).sum()) + max(0, alinan - (int(sinirda.sum()) - esik_ustu))
        en_cok = int((y[ustte] >= s.esik).sum()) + min(alinan, esik_ustu)
        assert s.k == int(s.k_frac * len(y)) and s.taban_oran == pytest.approx((y >= s.esik).mean())
        assert en_az <= round(s.model_isabet * s.k) <= en_cok
        assert s.zenginlestirme == pytest.approx(s.model_isabet / s.taban_oran)
    assert round(E.query("esik == 20 and k_frac == 0.05")["zenginlestirme"].item(), 2) == 6.61


# ---------- Tahmin araliklari (tez Bolum 4.8) ----------
def test_conformal_yari_genislikler(tahmin):
    yol = ROOT / "scripts" / "10_conformal_uncertainty.py"
    spec = importlib.util.spec_from_file_location("stage10", yol)
    S10 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(S10)
    y, p, doi = (tahmin[k].to_numpy() for k in ("y_true", "y_pred", "DOI"))
    kal, tst = next(GroupShuffleSplit(n_splits=1, test_size=S10.CAL_FRAC,
                                      random_state=S10.CAL_SEED).split(y, y, doi))
    assert set(doi[kal]).isdisjoint(doi[tst])
    artik = np.abs(y - p)
    r = _json("conformal/conformal_results.json")
    assert (len(kal), len(tst)) == (r["n_calibration"], r["n_conformal_test"]) == (4144, 4211)
    for kapsama in S10.COVERAGES:
        q = S10.conformal_quantile(artik[kal], kapsama)
        kayit = r["marginal"][str(round(kapsama * 100))]
        assert kayit["half_width"] == pytest.approx(q, abs=1e-4)
        assert kayit["empirical_coverage"] == pytest.approx((artik[tst] <= q).mean(), abs=1e-4)
    assert round(r["marginal"]["90"]["half_width"], 2) == 6.66

    sinir = np.quantile(p[kal], np.linspace(0, 1, S10.N_BINS + 1))[1:-1]
    ceyrek = np.digitize(p[kal], sinir)
    yari = [S10.conformal_quantile(artik[kal][ceyrek == c], 0.90) for c in range(S10.N_BINS)]
    assert yari == pytest.approx(list(r["mondrian_90"]["per_quartile_half_width"].values()), abs=1e-4)
    assert [round(v, 2) for v in yari] == [6.54, 6.66, 7.41, 6.06]


# ---------- Aday listeleri (tez Bolum 4.5) ----------
def test_aday_sayilari_ve_tavanlar():
    C = OUT / "candidates_full"
    beklenen = {"candidate_predictions.csv": (756, 17.95), "candidates_compat_N5.csv": (504, 17.93),
                "candidates_compat_N5_katman.csv": (378, 17.93)}
    for ad, (n, tavan) in beklenen.items():
        L = pd.read_csv(C / ad)
        assert (len(L), round(L["Predicted_PCE"].max(), 2)) == (n, tavan), ad
    # destek esigi duyarliligi: N >= 5 satiri v0.4.0-v0.4.1 listesinin kendisidir
    esik = _json("robustness/aday_esik_duyarliligi.json")["esikler"]
    assert [esik[f"N>={n}"]["destekli_aday"] for n in (1, 3, 5, 10)] == [672, 546, 504, 462]
    assert esik["N>=5"]["ilk30_N5_ortusme"] == esik["N>=5"]["ilk30_cesitli_N5_ortusme"] == 30


# ---------- Veri ve grup anahtari (tez Bolum 3.8, 4.1, 5.5, 5.7) ----------
def test_ham_veri_doi_listesi():
    L = pd.read_csv(OUT / "robustness" / "ham_veri_doi_manifesti.csv")
    ref = _json("robustness/ref_id_denetimi.json")["ham"]["Ref_DOI_number"]
    assert L["DOI"].iloc[0] == "(eksik DOI)" and int(L["kayit_sayisi"].iloc[0]) == 286
    assert int(L["kayit_sayisi"].sum()) == 43398
    dizgi = L["DOI"].iloc[1:]
    assert dizgi.is_unique and len(dizgi) == 7499
    assert dizgi.map(normalize_doi).nunique() == 7454
    assert (ref["bos_kayit"], ref["ayri_deger_ham_dizgi"], ref["ayri_deger_kanonik"]) == (286, 7499, 7454)


def test_doi_grup_dagilimi():
    d7 = _json("robustness/thesis_data_analysis.json")["D7"]
    assert (d7["n_kayit"], d7["n_kayit_doi_olan"], d7["n_grup"]) == (41485, 41485 - 201, 7352)
    assert d7["ortalama_grup_boyutu"] == round(d7["n_kayit_doi_olan"] / d7["n_grup"], 3) == 5.615
    assert (d7["medyan_grup_boyutu"], d7["maks_grup_boyutu"], d7["n_singleton"]) == (4.0, 127, 681)


def test_yinelenen_cihaz_ciktilari(tahmin):
    o = _json("robustness/yinelenen_cihaz_denetimi.json")
    L = pd.read_csv(OUT / "robustness" / "yinelenen_cihaz_eslesmeleri.csv")
    dar = o["olcum_ve_yigin"]
    assert (L["demet"].nunique(), len(L), L["doi"].nunique()) == (dar["demet"], dar["kayit"], dar["yayin"])
    g = L.groupby("demet")
    assert (g["doi"].nunique() >= 2).all()                        # her demet en az iki yayina yayilir
    assert (g[dar["anahtar"]].nunique() == 1).all().all()         # ve degerleri birebir aynidir
    assert int(g["kat"].nunique().gt(1).sum()) == dar["capraz_dogrulama"]["kat_sinirini_asan_demet"]
    assert (L.groupby("doi")[["bolme", "kat"]].nunique() == 1).all().all()   # yayin bolunmez
    esi_olan = L[(L["bolme"] == "holdout") & g["bolme"].transform(lambda s: (s == "egitim").any())]
    assert len(esi_olan) == dar["holdout"]["egitimde_esi_olan_kayit"]
    assert set(L.loc[L["bolme"] == "holdout", "doi"]) <= set(tahmin["DOI"])
    assert set(L.loc[L["bolme"] == "egitim", "doi"]).isdisjoint(tahmin["DOI"])
    for tanim in ("olcum_ve_yigin", "yalniz_olcum"):
        m = o[tanim]["olcutler"]
        assert m["test_kumesi"]["n"] == m["yalniz_esi_olanlar"]["n"] + m["esi_olanlar_cikinca"]["n"] == 8355
        assert round(m["test_kumesi"]["R2"], 3) == 0.394


# ---------- Bolme ve kosu kayitlari ----------
def test_holdout_bolmesi_sabittir():
    """Tohum 42 ile bolme her ortamda ayni gruplari secer (sentetik 40 yayin; test payi 8 yayin)."""
    g = np.repeat([f"10.1000/y{i:02d}" for i in range(40)], 3)
    tr, te = holdout_split(g, g, g, seed=42)
    assert sorted(set(g[te])) == [f"10.1000/y{i:02d}" for i in (4, 12, 15, 16, 19, 26, 27, 37)]
    assert len(tr) == 96 and set(g[tr]).isdisjoint(g[te])


def test_manifest_ozetleri_dosyalarla_tutar():
    """Kosu-manifestlerindeki SHA-256 degerleri depodaki dosyalara aittir (LF ya da CRLF satir sonuyla)."""
    manifestler = sorted(OUT.rglob("manifest_*.json"))
    assert manifestler
    denetlenen, tutmayan = 0, []
    for m in manifestler:
        for yol, ozet in json.loads(m.read_text(encoding="utf-8"))["output_hashes"].items():
            p = ROOT / yol
            if yol.startswith("data/") or not p.exists():      # depoda tutulmayan veri dosyalari
                continue
            ham = p.read_bytes()
            lf = ham.replace(b"\r\n", b"\n")
            adaylar = {hashlib.sha256(b).hexdigest() for b in (ham, lf, lf.replace(b"\n", b"\r\n"))}
            denetlenen += 1
            if ozet not in adaylar:
                tutmayan.append(f"{m.name}: {yol}")
    assert not tutmayan and denetlenen >= 40
