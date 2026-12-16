"""Kanonik DOI anahtari: grup-guvenli bolmenin dayandigi islev (perovskite_ml.utils.doi)."""
import pytest

from perovskite_ml.utils.doi import normalize_doi

KANONIK = "10.1021/ja809598r"


@pytest.mark.parametrize("yazim", [
    "10.1021/ja809598r",
    "10.1021/JA809598R",                       # buyuk harf
    "https://doi.org/10.1021/ja809598r",       # protokol ve alan adi
    "http://dx.doi.org/10.1021/ja809598r/",    # eski alan adi, sondaki egik cizgi
    "doi: 10.1021/ja809598r.",                 # 'doi:' on eki, sondaki nokta
    "﻿ 10.1021/ja809598r ",               # BOM ve bosluk
])
def test_yazim_varyantlari_tek_anahtara_iner(yazim):
    assert normalize_doi(yazim) == KANONIK
    assert normalize_doi(normalize_doi(yazim)) == KANONIK    # yeniden uygulamak sonucu degistirmez


def test_farkli_doi_ayri_kalir():
    assert normalize_doi("10.1021/ja809598s") != KANONIK
    assert normalize_doi("10.1002/adma.201706975") != normalize_doi("10.1002/adma.201804637")
    # on ek yalnizca bastaysa silinir; DOI'nin kendi govdesine dokunulmaz
    assert normalize_doi("10.1000/doi.org/x") == "10.1000/doi.org/x"
