#!/usr/bin/env python3
"""Kok-dizin saglamlik ve provenans denetimlerini sirayla calistirir.

Kullanim:
  python run_thesis_audits.py

On kosul: cekirdek hattin (python run_all.py) ciktilari mevcut olmalidir;
denetimler outputs/ altindaki holdout tahminleri, aday listeleri ve
temizlenmis veri kumesine dayanir.

Kapsam (tez bolum referanslariyla):
  - pce30_ustu_stack_incelemesi.py   : PCE > %30 uc kayitlarin yigin dizilimi (Bolum 3.4)
  - isik_siddeti_denetimi.py         : olcum aydinlatma kosulu; 100 mW/cm2 disi kayitlar ve duyarlilik CV'si (Bolum 3.4, 4.2, 4.7, 5.7)
  - doi_grup_dogrulama_v2.py         : kanonik anahtarin kat/holdout sinir asimi denetimi (beklenen: 0) ve ham-anahtar yazim-varyanti duyarliligi (Bolum 5.7)
  - doi_normalizasyon_duyarlilik.py  : DOI normalizasyonu duyarlilik kosumu (Bolum 5.7)
  - kontamine_test_maesi.py          : sinir asan kayitlarda ek skor-sisme denetimi (Bolum 5.7)
  - doi_makro_mae.py                 : DOI basina makro MAE ozeti (Bolum 4.7)
  - htl_free_yayin_ici.py            : HTL-free etkisinin yayin-ici sinamasi (Bolum 5.3)
  - aday_uyumluluk_filtresi.py       : (mimari, ETL, HTL) birlikte-gorulme denetimi (Bolum 4.5)
  - aday_destek_doi_sayilari.py      : aday desteginin yayin cesitliligi (Bolum 4.5)
  - aday_esik_duyarliligi.py         : destek esigi duyarliligi N>=1/3/10 (Bolum 4.5)
  - final_refit_aday_siralamasi.py   : tum-veri refit ile aday siralamasi denetimi (Bolum 4.5)
  - bandgapsiz_aday_siralamasi.py    : band gap'siz modelle aday siralamasi (Bolum 5.4)
  - bandgap_kestirim_temeli.py       : band gap kestirim temeli (olcum / kompozisyondan atama) dagilimi (Bolum 3.2, 4.9)
  - aday_mimari_yigin_tutarliligi.py : 'pin' etiketli kayitlarda yigin dizilimi (n-i-p/p-i-n) tutarliligi ve tezde anilan iki uclunun ham kayitlari (Bolum 4.5)
  - tarama_bootstrap.py              : Spearman ve ilk-k zenginlestirme icin DOI-kumeli bootstrap araliklari (Bolum 4.6)
  - aday_izgara_destegi.py           : aday A-site izgara noktalarinin veri destegi; Saliba recetesi (Bolum 3.12, 4.5)
  - veri_baglam_denetimleri.py       : yil kapsami, tarama yonu, boyutluluk, kursunsuz B-site, band gap/tavlama baglami (Bolum 3.1-5.7)
  - alan_doluluk_denetimi.py         : modele alinmayan sekiz alanin ham ve temiz kumedeki dolulugu (Bolum 3.2)
  - tarama_yonu_denetimi.py          : hedefin tarama yonu heterojenliginin basarima etkisi (yalnizca ters tarama; tarama yonu kovaryati) (Bolum 5.7)
  - birincil_r2_bootstrap.py         : holdout R2/MAE/RMSE icin DOI-kumeli bootstrap %95 araliklari (Bolum 4.2)
  - kat_atamasi_denetimi.py          : GroupKFold kat atamasinin ortama duyarliligi; arsiv/kararli atama, CatBoost-HistGBM farkinin atamaya ve surume bagliligi, zenginlestirmenin bag duyarliligi (Bolum 3.15, 4.2, 4.6)
  - aday_katman_denetimli_liste.py   : katman sirasi denetimli birincil aday listesi; destek, yigin dizilimi mimari etiketiyle uyumlu egitim kayitlarindan sayilir (Bolum 3.12, 4.5)
  - doi_eksik_alt_kume_olcutleri.py  : DOI'si eksik 201 kaydin holdout alt kume olcutleri (Bolum 4.1, 4.2)
  - ref_id_denetimi.py               : ham dosyada ve temiz kumede Ref_ID ve Ref_DOI_number kolonlarinin ayri deger sayilari; Ref_ID her kayitta farklidir (Bolum 5.5, Tablo 2.1)
  - yinelenen_cihaz_denetimi.py      : olcumleri birebir ayni olup farkli yayinlarda yer alan kayitlar; holdout ve kat sinirini asanlar ve holdout olcutlerine etkisi (Bolum 5.7)

Bir denetim basarisiz olursa (cikis kodu != 0) calisma durur.
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

AUDITS = [
    "pce30_ustu_stack_incelemesi.py",
    "isik_siddeti_denetimi.py",
    "doi_grup_dogrulama_v2.py",
    "doi_normalizasyon_duyarlilik.py",
    "kontamine_test_maesi.py",
    "doi_makro_mae.py",
    "htl_free_yayin_ici.py",
    "aday_uyumluluk_filtresi.py",
    "aday_destek_doi_sayilari.py",
    "aday_esik_duyarliligi.py",
    "final_refit_aday_siralamasi.py",
    "bandgapsiz_aday_siralamasi.py",
    "bandgap_kestirim_temeli.py",
    "aday_mimari_yigin_tutarliligi.py",
    "tarama_bootstrap.py",
    "aday_izgara_destegi.py",
    "veri_baglam_denetimleri.py",
    "alan_doluluk_denetimi.py",
    "tarama_yonu_denetimi.py",
    "birincil_r2_bootstrap.py",
    "kat_atamasi_denetimi.py",
    "aday_katman_denetimli_liste.py",
    "doi_eksik_alt_kume_olcutleri.py",
    "ref_id_denetimi.py",
    "yinelenen_cihaz_denetimi.py",
]


def run(script: str) -> None:
    cmd = [sys.executable, str(ROOT / script)]
    print(f"\n{'=' * 72}\n>>> {script}\n{'=' * 72}", flush=True)
    start = time.time()
    result = subprocess.run(cmd, cwd=ROOT)
    if result.returncode != 0:
        sys.exit(
            f"\nHATA: {script} cikis kodu {result.returncode} ile durdu. "
            f"Calisma durduruldu."
        )
    print(f"--- {script} tamamlandi ({time.time() - start:.1f} s) ---", flush=True)


def main() -> None:
    t0 = time.time()
    for script in AUDITS:
        run(script)
    print(
        f"\nTUM DENETIMLER BASARIYLA TAMAMLANDI "
        f"({time.time() - t0:.1f} s, {len(AUDITS)} betik)."
    )


if __name__ == "__main__":
    main()
