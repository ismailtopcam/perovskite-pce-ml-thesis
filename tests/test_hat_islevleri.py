"""Hattin sayi ureten islevlerinin birim testleri (sentetik veri; model kutuphanesi gerekmez).

Kapsam: tarama olcutleri (zenginlestirme, kazanc egrisi), conformal yuzdelik, DOI-grup CV ve
izgara aramasi, Stage 3 modelinin secimi, DOI grup istatistikleri, ham veri DOI listesi ve
farkli yayinlarda yinelenen cihaz eslestirmesi."""
import importlib.util
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge

from perovskite_ml.models.registry import best_model, build_models
from perovskite_ml.models.tuning import grid_search_grouped, grouped_cv_r2, grouped_cv_r2_katlar
from perovskite_ml.simulation.screening import enrichment_table, gains_curve

ROOT = Path(__file__).resolve().parents[1]


def _betik(yol):
    """Adi rakamla baslayan ya da paket disindaki bir betigi modul olarak yukler (main kosulmaz)."""
    yol = ROOT / yol
    spec = importlib.util.spec_from_file_location("betik_" + yol.stem, yol)
    modul = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modul)
    return modul


# ---------- Tarama olcutleri (scripts/07) ----------
def test_zenginlestirme_elle_hesapla_ayni():
    # 10 kayit, 2'si esigi asiyor (taban %20); model birini ilk siraya, digerini 5. siraya koyuyor
    gercek = np.array([21, 5, 6, 7, 22, 8, 9, 10, 11, 12], dtype=float)
    tahmin = np.array([10, 9, 8, 7, 6, 5, 4, 3, 2, 1], dtype=float)
    satir = {s["k_frac"]: s for s in enrichment_table(gercek, tahmin, [20], [0.1, 0.5])}
    assert satir[0.1]["k"] == 1 and satir[0.5]["k"] == 5
    assert satir[0.1]["taban_oran"] == pytest.approx(0.2)
    assert satir[0.1]["model_isabet"] == pytest.approx(1.0) and satir[0.1]["zenginlestirme"] == pytest.approx(5.0)
    assert satir[0.5]["model_isabet"] == pytest.approx(0.4) and satir[0.5]["zenginlestirme"] == pytest.approx(2.0)


def test_zenginlestirme_esigi_asan_yoksa_tanimsiz():
    satir = enrichment_table([1.0, 2.0, 3.0], [3.0, 2.0, 1.0], [20], [0.5])[0]
    assert satir["taban_oran"] == 0 and np.isnan(satir["zenginlestirme"])


def test_kazanc_egrisi_monoton_ve_tamamlanir():
    rng = np.random.RandomState(0)
    gercek = rng.uniform(0, 25, 400)
    oran, yakalanan = gains_curve(gercek, gercek + rng.normal(0, 3, 400), threshold=18)
    assert len(oran) == len(yakalanan) == 50 and oran[-1] == 1.0
    assert (np.diff(yakalanan) >= 0).all() and yakalanan[-1] == pytest.approx(1.0)
    # kusursuz siralama: esigi asanlarin tamami, sayilari kadar kayitta yakalanir
    oran, yakalanan = gains_curve(gercek, gercek, threshold=18)
    assert yakalanan[oran >= (gercek >= 18).mean() + 0.02].min() == pytest.approx(1.0)


# ---------- Conformal yuzdelik (scripts/10) ----------
def test_conformal_yuzdelik_sonlu_orneklem_kurali():
    q = _betik("scripts/10_conformal_uncertainty.py").conformal_quantile
    artik = np.arange(1, 100, dtype=float)                  # n = 99: ceil(100 * 0,90) = 90. kucuk artik
    assert q(artik[::-1], 0.90) == 90.0 and q(artik, 0.80) == 80.0
    assert q(np.array([3.0, 1.0, 2.0]), 0.90) == 3.0        # ceil(4 * 0,90) = 4 > n: en buyuk artik
    # kapsama guvencesi: degis-tokus edilebilir artiklarda hedefin altina inmez
    rng = np.random.RandomState(1)
    kapsama = [(a[200:] <= q(a[:200], 0.90)).mean() for a in np.abs(rng.normal(size=(300, 400)))]
    assert np.mean(kapsama) >= 0.895


# ---------- DOI-grup CV ve izgara aramasi ----------
def _regresyon(n=240, n_grup=30, seed=0):
    rng = np.random.RandomState(seed)
    X = pd.DataFrame(rng.normal(size=(n, 3)), columns=list("abc"))
    y = X.to_numpy() @ np.array([2.0, -1.0, 0.5]) + rng.normal(0, 0.1, n)
    return X, y, np.array([f"doi{i % n_grup:02d}" for i in range(n)])


def test_grup_cv_skorlari():
    X, y, g = _regresyon()
    kat = grouped_cv_r2_katlar(Ridge(alpha=1e-3), X, y, g, n_splits=5, atama="kararli")
    ort, sapma = grouped_cv_r2(Ridge(alpha=1e-3), X, y, g, n_splits=5, atama="kararli")
    assert len(kat) == 5 and min(kat) > 0.99
    assert ort == pytest.approx(np.mean(kat)) and sapma == pytest.approx(np.std(kat))
    # ortalamayi tahmin eden model gorulmemis gruplarda 0'i gecemez
    assert grouped_cv_r2(DummyRegressor(), X, y, g, n_splits=5, atama="kararli")[0] <= 0


def test_izgara_aramasi_en_iyiyi_secer():
    X, y, g = _regresyon()
    en_iyi, satirlar = grid_search_grouped(lambda alpha: Ridge(alpha=alpha), {"alpha": [1e-3, 1e4]},
                                           X, y, g, n_splits=3, atama="kararli")
    assert [s["alpha"] for s in satirlar] == [1e-3, 1e4]
    assert en_iyi["alpha"] == 1e-3 and en_iyi["cv_r2_mean"] == max(s["cv_r2_mean"] for s in satirlar)


# ---------- Stage 3 modelinin secimi (scripts/04, 05) ----------
def test_secilen_model_uyarisiz_bulunur(tmp_path):
    meta = tmp_path / "metadata.json"
    meta.write_text(json.dumps({"best_model": "Ridge"}), encoding="utf-8")
    modeller = build_models(42)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ad, model = best_model(meta, modeller, fallback="HistGBM")
    assert ad == "Ridge" and model is modeller["Ridge"]


def test_geri_dusus_sessiz_degildir(tmp_path):
    modeller = build_models(42)
    with pytest.warns(UserWarning, match="metadata.json bulunamadi"):
        assert best_model(tmp_path / "metadata.json", modeller, fallback="HistGBM")[0] == "HistGBM"
    meta = tmp_path / "metadata.json"
    meta.write_text(json.dumps({"best_model": "KuruluOlmayanModel"}), encoding="utf-8")
    with pytest.warns(UserWarning, match="kurulu degil"):
        ad, model = best_model(meta, modeller, fallback="HistGBM")
    assert ad == "HistGBM" and model is modeller["HistGBM"]


# ---------- DOI grup istatistikleri (scripts/thesis_data_analysis.py, tez Bolum 4.1) ----------
def test_grup_ortalamasi_doisi_eksik_kayitlari_saymaz(capsys):
    D7 = _betik("scripts/thesis_data_analysis.py").d7_group_distribution
    df = pd.DataFrame({"doi": ["a"] * 6 + ["b"] * 2 + [None] * 12})
    o = D7(df, "doi")
    capsys.readouterr()
    assert (o["n_kayit"], o["n_kayit_doi_olan"], o["n_grup"]) == (20, 8, 2)
    assert o["ortalama_grup_boyutu"] == 4.0                 # 8 / 2; 20 / 2 degil
    assert o["en_buyuk_pct1_grup_kayit_payi_pct"] == 75.0   # 6 / 8


# ---------- Ham veri DOI listesi ----------
def test_doi_listesi_sirasi_ve_toplami():
    L = _betik("scripts/ham_veri_doi_manifesti.py").doi_listesi(
        pd.Series(["z", "a", None, "a", "Z", "m", "m", None, None]))
    # eksikler basta; sonra azalan sayi, esitlikte ilk gorulme sirasi; yazim varyantlari ayri kalir
    assert L["DOI"].tolist() == ["(eksik DOI)", "a", "m", "z", "Z"]
    assert L["kayit_sayisi"].tolist() == [3, 2, 2, 1, 1] and L["kayit_sayisi"].sum() == 9


# ---------- Farkli yayinlarda yinelenen cihazlar (yinelenen_cihaz_denetimi.py, tez Bolum 5.7) ----------
def test_yinelenen_cihaz_eslestirmesi():
    D = _betik("yinelenen_cihaz_denetimi.py")
    T = pd.DataFrame([
        # ayni degerler, iki ayri yayin, holdout sinirinin iki yaninda -> sayilir
        ("p1", 10.0, "x", "egitim"), ("p2", 10.0, "x", "holdout"),
        # ayni degerler, ayni yayin (kardes cihaz) -> sayilmaz
        ("p3", 11.0, "x", "egitim"), ("p3", 11.0, "x", "egitim"),
        # iki ayri yayin, ikisi de holdout -> demet sayilir, egitimde esi yok
        ("p4", 12.0, "x", "holdout"), ("p5", 12.0, "x", "holdout"),
        # yigin farkli -> dar tanimda sayilmaz, genis tanimda sayilir
        ("p6", 13.0, "x", "egitim"), ("p7", 13.0, "y", "holdout"),
        # yigin eksik -> dar tanimda sayilmaz
        ("p8", 14.0, None, "egitim"), ("p9", 14.0, None, "holdout"),
    ], columns=["doi", "pce", "yigin", "bolme"])
    dar = D.yinelenenler(T, ["pce", "yigin"])
    assert dar["doi"].tolist() == ["p1", "p2", "p4", "p5"] and dar["demet"].tolist() == [1, 1, 2, 2]
    assert D.egitimde_esi_olan(dar)["doi"].tolist() == ["p2"]
    genis = D.yinelenenler(T, ["pce"])
    assert genis["demet"].nunique() == 4
    assert D.egitimde_esi_olan(genis)["doi"].tolist() == ["p2", "p7", "p9"]
    assert D.egitimde_esi_olan(D.yinelenenler(T[T["doi"] == "p3"], ["pce"])).empty
