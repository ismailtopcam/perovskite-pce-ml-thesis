# -*- coding: utf-8 -*-
"""Ham veri dosyasinda Ref_ID ve Ref_DOI_number kolonlarinin kimlik duzeyi (tez Bolum 5.5, Tablo 2.1 notu).

Tez, kayitlari yayina gore gruplamak icin Ref_DOI_number alaninin kanonik bicimini kullanir
(config.yaml: group_col). Veri tabaninin disa aktariminda ayrica Ref_ID adli bir kolon vardir.
Tablo 2.1'deki calismalardan biri (Gholamrezaei Sarvelat vd., 2026) gruplu capraz dogrulamasinin
grup anahtarini Ref_ID olarak bildirir. Bu denetim, tezin kullandigi ham veri dosyasinda iki
kolonun kac ayri deger tasidigini sayar:

  Ref_ID          : dolu kayit, ayri deger, yinelenen deger, en kucuk ve en buyuk deger,
                    dosya sirasinda artan olup olmadigi
  Ref_DOI_number  : dolu kayit, ayri deger (ham dizgi ve normalize_doi ile kanonik bicim),
                    yayin basina kayit sayisinin dagilimi
  capraz sayim    : bir yayinin kayitlarinin kac ayri Ref_ID degerine dagildigi;
                    bir Ref_ID degerinin kac ayri yayina karsilik geldigi

Ayni sayim temiz kumede (41.485 kayit; hattin kendi koduyla kurulur) yinelenir ve iki kolonla
gruplamanin verdigi grup sayilari yan yana yazilir (hattin grup anahtari: 7.353 grup).

Kapsam siniri: sayim bu deponun ham dosyasina aittir. Baska bir calismanin grup anahtarini
nasil kurdugunu gostermez; yalnizca kolonun bu dosyadaki duzeyini belgeler.

Model kosulmaz; degerler ham dosyadan sayilir ve ortam farkindan etkilenmez.

Girdi : data/raw/Perovskite_database_content_all_data.csv
Cikti : outputs/robustness/ref_id_denetimi.json
        outputs/manifests/manifest_ref_id_denetimi.json
Calistirma (repo kokunden): python ref_id_denetimi.py
Not   : run_thesis_audits.py listesinin sonundadir. Beklenen kayit ya da grup sayisi tutmazsa betik durur.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from perovskite_ml.config import load_config
from perovskite_ml.data.clean_data import clean_rows
from perovskite_ml.features.composition import vectorize_dataframe
from perovskite_ml.utils.doi import normalize_doi
from perovskite_ml.utils.manifest import write_manifest

KIMLIK = "Ref_ID"
EKSIK = "unknown_doi"
CIKTI = "outputs/robustness/ref_id_denetimi.json"


def _sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while parca := f.read(1 << 20):
            h.update(parca)
    return h.hexdigest()


def dur(mesaj):
    sys.exit("DUR: " + mesaj)


def grup_ozeti(anahtar):
    """Bir grup anahtariyla gruplamanin ozeti (anahtar: bos degeri olmayan Series)."""
    boyut = anahtar.value_counts()
    return {"grup_sayisi": int(len(boyut)),
            "en_buyuk_grup": int(boyut.max()),
            "medyan_grup": float(boyut.median()),
            "ortalama_grup": float(boyut.mean()),
            "tek_kayitli_grup": int((boyut == 1).sum()),
            "cok_kayitli_grup": int((boyut > 1).sum()),
            "cok_kayitli_gruplardaki_kayit": int(boyut[boyut > 1].sum())}


def kimlik_ozeti(s):
    dolu = s.notna()
    d = s[dolu]
    sayisal = pd.to_numeric(d, errors="coerce")
    tam_sayi = bool(sayisal.notna().all() and (sayisal == sayisal.round()).all())
    return {"n": int(len(s)),
            "dolu_kayit": int(dolu.sum()),
            "ayri_deger": int(d.nunique()),
            "yinelenen_deger": int(d.duplicated(keep=False).sum()),
            "her_kayitta_farkli": bool(dolu.all() and d.is_unique),
            "tam_sayi": tam_sayi,
            "en_kucuk": int(sayisal.min()) if tam_sayi else None,
            "en_buyuk": int(sayisal.max()) if tam_sayi else None,
            "dosya_sirasinda_artan": bool(sayisal.is_monotonic_increasing) if tam_sayi else None,
            "ardisik_fark_1_olan_kayit": int((sayisal.diff() == 1).sum()) if tam_sayi else None}


def doi_ozeti(s):
    metin = s.fillna("").astype(str).str.strip()
    dolu = s.notna() & (metin != "")
    kanonik = metin[dolu].map(normalize_doi)
    return {"n": int(len(s)),
            "dolu_kayit": int(dolu.sum()),
            "bos_kayit": int((~dolu).sum()),
            "ayri_deger_ham_dizgi": int(metin[dolu].nunique()),
            "ayri_deger_kanonik": int(kanonik.nunique()),
            "yayin_basina_kayit_kanonik": grup_ozeti(kanonik)}, dolu, kanonik


def capraz(kimlik, dolu, kanonik):
    """Yayin (kanonik DOI) ile Ref_ID arasindaki eslesme; yalnizca DOI'si dolu kayitlar."""
    cift = pd.DataFrame({"doi": kanonik, "kimlik": kimlik[dolu]})
    yayin_basina = cift.groupby("doi")["kimlik"].nunique()
    kimlik_basina = cift.groupby("kimlik")["doi"].nunique()
    return {"doi_dolu_kayit": int(len(cift)),
            "yayin_basina_ayri_ref_id": {"medyan": float(yayin_basina.median()), "ortalama": float(yayin_basina.mean()),
                                         "en_cok": int(yayin_basina.max())},
            "ref_id_basina_ayri_yayin_en_cok": int(kimlik_basina.max()),
            "birden_cok_ref_id_tasiyan_yayin": int((yayin_basina > 1).sum()),
            "bu_yayinlardaki_kayit": int(cift["doi"].map(yayin_basina).gt(1).sum())}


def main():
    t0 = time.time()
    cfg = load_config(str(ROOT / "config.yaml"))
    grup_kolonu = cfg["group_col"]
    ham_yol = ROOT / cfg["paths"]["raw_csv"]
    ham = pd.read_csv(ham_yol, encoding="utf-8-sig", low_memory=False)
    if ham.shape != (43398, 410):
        dur(f"ham dosyada 43.398 kayit ve 410 kolon bekleniyordu, bulunan {ham.shape}.")
    for kolon in (KIMLIK, grup_kolonu):
        if kolon not in ham.columns:
            dur(f"ham dosyada {kolon} kolonu yok.")

    temiz_satirlar, _ = clean_rows(ham, cfg)
    vek = vectorize_dataframe(temiz_satirlar, cfg)
    if len(vek) != 41485:
        dur(f"temiz kumede 41.485 kayit bekleniyordu, bulunan {len(vek)}.")
    hat_anahtari = vek[grup_kolonu].fillna(EKSIK).astype(str)
    if hat_anahtari.nunique() != 7353:
        dur(f"hattin grup anahtarinda 7.353 grup bekleniyordu, bulunan {hat_anahtari.nunique()}.")
    temiz_kimlik = ham.loc[vek.index, KIMLIK]

    ham_doi, ham_dolu, ham_kanonik = doi_ozeti(ham[grup_kolonu])
    ham_kimlik = kimlik_ozeti(ham[KIMLIK])
    tmz_kimlik = kimlik_ozeti(temiz_kimlik)
    ozet = {
        "girdi": cfg["paths"]["raw_csv"],
        "yontem": "Ham dosyada ve temiz kumede (clean_rows + vectorize_dataframe; hat kodu) Ref_ID ve Ref_DOI_number "
                  "kolonlarinin ayri deger sayilari. Kanonik DOI: perovskite_ml.utils.doi.normalize_doi. Model kosulmaz.",
        "kapsam_siniri": "Sayim bu deponun ham dosyasina aittir; baska bir calismanin grup anahtarini nasil kurdugunu gostermez.",
        "ham": {"n_kayit": int(len(ham)), "n_kolon": int(ham.shape[1]),
                "Ref_ID": ham_kimlik,
                grup_kolonu: ham_doi,
                "capraz": capraz(ham[KIMLIK], ham_dolu, ham_kanonik),
                "Ref_ID_ile_gruplama": grup_ozeti(ham[KIMLIK].dropna())},
        "temiz": {"n_kayit": int(len(vek)),
                  "Ref_ID": tmz_kimlik,
                  "Ref_ID_ile_gruplama": grup_ozeti(temiz_kimlik.dropna()),
                  "hat_anahtari_ile_gruplama": grup_ozeti(hat_anahtari),
                  "hat_anahtari": f"{grup_kolonu} (kanonik; DOI'si eksik kayitlar tek grup: '{EKSIK}')",
                  "doi_eksik_kayit": int((hat_anahtari == EKSIK).sum())},
        "sonuc": {"ref_id_her_kayitta_farkli_ham": ham_kimlik["her_kayitta_farkli"],
                  "ref_id_her_kayitta_farkli_temiz": tmz_kimlik["her_kayitta_farkli"],
                  "ref_id_ile_gruplamada_her_grup_tek_kayit_ham": ham_kimlik["ayri_deger"] == len(ham)}}
    (ROOT / CIKTI).write_text(json.dumps(ozet, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")

    write_manifest(ROOT / cfg["paths"]["outputs_dir"] / "manifests", "ref_id_denetimi", cfg,
                   metrics={"n_ham": int(len(ham)), "n_temiz": int(len(vek)),
                            "ref_id_ayri_deger_ham": ham_kimlik["ayri_deger"],
                            "girdi_sha256": {cfg["paths"]["raw_csv"]: _sha256(ham_yol)}},
                   outputs=[CIKTI])

    g = ozet["ham"]["capraz"]
    print(f"ham   : {len(ham)} kayit | Ref_ID ayri deger {ham_kimlik['ayri_deger']} "
          f"(yinelenen {ham_kimlik['yinelenen_deger']}; {ham_kimlik['en_kucuk']}-{ham_kimlik['en_buyuk']}; "
          f"dosya sirasinda artan: {ham_kimlik['dosya_sirasinda_artan']})")
    print(f"        {grup_kolonu} dolu {ham_doi['dolu_kayit']}, bos {ham_doi['bos_kayit']}; ayri deger "
          f"{ham_doi['ayri_deger_ham_dizgi']} (ham dizgi), {ham_doi['ayri_deger_kanonik']} (kanonik)")
    print(f"        yayin basina ayri Ref_ID: medyan {g['yayin_basina_ayri_ref_id']['medyan']:.0f}, "
          f"ortalama {g['yayin_basina_ayri_ref_id']['ortalama']:.2f}, en cok {g['yayin_basina_ayri_ref_id']['en_cok']}; "
          f"Ref_ID basina ayri yayin (en cok): {g['ref_id_basina_ayri_yayin_en_cok']}")
    print(f"temiz : {len(vek)} kayit | Ref_ID ayri deger {tmz_kimlik['ayri_deger']} | hattin grup anahtari "
          f"{ozet['temiz']['hat_anahtari_ile_gruplama']['grup_sayisi']} grup "
          f"(en buyuk {ozet['temiz']['hat_anahtari_ile_gruplama']['en_buyuk_grup']})")
    print(f"Cikti : {CIKTI}  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
