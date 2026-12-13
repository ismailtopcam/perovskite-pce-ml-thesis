"""Katman sirasi denetimli birincil aday listesinin ic tutarliligi (regresyon testi).

aday_katman_denetimli_liste.py ciktilari birbirinden ve kaynaklarindan YENIDEN
turetilip karsilastirilir: uclu tablosu, birincil liste (kural ve esik atama
dosyasindan okunur), cesitlendirilmis ilk 30 ve aday bayraklari. Ham veri ve model
gerektirmez; yalnizca pandas ve json kullanir. Commit'li ciktilar mevcut degilse
(hafif kurulum/CI disi senaryo) atlanir.
"""
import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
CAND = ROOT / "outputs" / "candidates_full"

pytestmark = pytest.mark.skipif(
    not (CAND / "candidates_compat_N5_katman.csv").exists(),
    reason="commit'li katman denetimli aday ciktilari bulunamadi")

UCLU = ["arch", "ETL", "HTL"]
ANAHTAR = ["A", "B", "X"] + UCLU
IKI_UCLU = {("pin", "SnO2_np", "Spiro_MeOTAD"), ("pin", "TiO2_c___TiO2_mp", "Spiro_MeOTAD")}


def _destek(tablo, kural, n):
    """Uclu tablosundan bir destek taniminin bayragi (betikteki uc tanim)."""
    if kural == "tum_uclular":
        return tablo["uyumlu_kayit"] >= n
    etiket = tablo["egitim_kayit_sayisi"] >= n
    if kural == "etiket":
        return etiket
    assert kural == "iki_uclu"
    cikan = pd.Series([tuple(u) in IKI_UCLU for u in tablo[UCLU].values.tolist()], index=tablo.index)
    return etiket & ~cikan


def _sirala(df):
    return df.sort_values(["Predicted_PCE"] + ANAHTAR, ascending=[False] + [True] * len(ANAHTAR),
                          kind="mergesort").reset_index(drop=True)


def _anahtarlar(df):
    return df[ANAHTAR].astype(str).values.tolist()


def test_katman_denetimli_liste_kaynaklariyla_tutarli():
    aday = pd.read_csv(CAND / "candidate_predictions.csv")
    arsiv = pd.read_csv(CAND / "triple_cooccurrence.csv")
    uclu = pd.read_csv(CAND / "triple_katman_denetimi.csv")
    birincil = pd.read_csv(CAND / "candidates_compat_N5_katman.csv")
    ilk30 = pd.read_csv(CAND / "top30_compat_N5_katman.csv")
    bayrak = pd.read_csv(CAND / "candidates_katman_bayraklari.csv")
    atama = json.loads((CAND / "primary_designation_katman.json").read_text(encoding="utf-8"))

    # (1) uclu tablosu: 18 satir; etiket destegi arsivle ayni; uc sinif etiket destegine toplanir
    assert len(aday) == 756 and len(uclu) == 18 and not uclu.duplicated(UCLU).any()
    b = uclu.merge(arsiv, on=UCLU, suffixes=("", "_arsiv"))
    assert len(b) == 18 and (b["egitim_kayit_sayisi"] == b["egitim_kayit_sayisi_arsiv"]).all()
    assert (uclu["uyumlu_kayit"] + uclu["celisen_kayit"] + uclu["belirsiz_kayit"] == uclu["egitim_kayit_sayisi"]).all()

    # (2) birincil liste: atama dosyasindaki kural ve esikle kaynaklarindan yeniden turetilir (ayni kume, ayni sira)
    kural, n = atama["layer_order_rule"], atama["support_threshold_N"]
    assert kural in ("tum_uclular", "iki_uclu")
    beklenen = _sirala(aday.merge(uclu.loc[_destek(uclu, kural, n), UCLU], on=UCLU))
    assert _anahtarlar(birincil) == _anahtarlar(beklenen)
    assert (birincil["Predicted_PCE"] - beklenen["Predicted_PCE"]).abs().max() < 1e-9

    # (3) ilk 30: birincil listenin cesitlendirilmis ilk 30'u (A, B, X ve HTL'si ayni olanlardan ilki)
    cesit = birincil.drop_duplicates(subset=["A", "B", "X", "HTL"], keep="first").head(30)
    assert len(ilk30) == 30 and ilk30["sira"].tolist() == list(range(1, 31))
    assert _anahtarlar(ilk30) == _anahtarlar(cesit)

    # (4) atama dosyasi: dosya adlari, aday sayisi ve tavan dosyalarla ayni
    assert atama["primary_candidate_list"] == "candidates_compat_N5_katman.csv"
    assert atama["primary_top30"] == "top30_compat_N5_katman.csv"
    assert atama["n_primary_candidates"] == len(birincil)
    assert atama["primary_top_predicted_pce"] == round(float(birincil["Predicted_PCE"].max()), 2)
    assert birincil["Predicted_PCE"].max() <= aday["Predicted_PCE"].max() + 1e-9

    # (5) aday bayraklari: 756 satir; uc bayrak uclu tablosundan turetilenle aday aday ayni
    assert len(bayrak) == 756 and sorted(_anahtarlar(bayrak)) == sorted(_anahtarlar(aday))
    turetilen = bayrak[UCLU].merge(uclu, on=UCLU, how="left")
    for ad, toplam in (("etiket", 504), ("iki_uclu", 420), ("tum_uclular", 378)):
        sutun = f"destek_{ad}_N5"
        assert (bayrak[sutun].astype(bool).values == _destek(turetilen, ad, 5).values).all()
        assert int(bayrak[sutun].sum()) == 42 * int(_destek(uclu, ad, 5).sum()) == toplam
