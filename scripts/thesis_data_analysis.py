#!/usr/bin/env python3
"""
Tez veri-boslugu analizi — D7 + D1 + C1(opsiyon)

Calistirma:
    python3 thesis_data_analysis.py /yol/model_ready.csv
    python3 thesis_data_analysis.py /yol/model_ready.csv --out sonuc.json --txt sonuc.txt
        (--out: D7/D1/C1 sonuclarini JSON'a, --txt: ekran ciktisini metin dosyasina da yazar.
         Depodaki outputs/robustness/thesis_data_analysis.json ve .txt boyle uretilir;
         bkz. run_all.py --all)

Uretir:
    D7  DOI grup-boyutu dagilimi (tez Bolum 4.1). Grup istatistikleri DOI'si olan kayitlar
        uzerinden hesaplanir; DOI'si eksik kayitlar hicbir gruba sayilmaz.
    D1  Indirgenemez gurultu tabani -> tavan R2 / taban RMSE (tez Bolum 5.1, Tablo 5.1)
    C1  Band-gap dagilim quantile'lari (tez Bolum 5.4)

ML YOK — saf betimsel istatistik. Hicbir sayi uydurulmaz; yoksa kolon hatasi verir.

Taban RMSE iki bicimde verilir: sqrt(SS_w/n) (serbestlik derecesi duzeltmesiz) ve
sqrt(SS_w/(n-k)) (dof-duzeltmeli; tavan R2 ile ayni pooled varyanstan turer).
"""
import argparse
import contextlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# --- Kolon yapilandirmasi: gerekirse kendi adlarinla degistir ---
CONFIG = {
    "pce":      ["JV_default_PCE", "PCE", "pce", "PCE_default"],
    "doi":      ["DOI", "doi", "Ref_DOI_number", "ref_doi", "publication_doi", "group"],
    "band_gap": ["band_gap", "bandgap", "Eg", "band_gap_eV"],
    # kompozisyon oran kolonlari bu on-eklerle aranir:
    "comp_prefixes": ("A_", "B_", "X_"),
}
ROUND_DEC = 2  # recete anahtari icin oranlari/band-gap'i yuvarlama hassasiyeti


def _find(df, candidates, required=True, what=""):
    for c in candidates:
        if c in df.columns:
            return c
    if required:
        raise SystemExit(
            f"[HATA] '{what}' kolonu bulunamadi. Aranan adlar: {candidates}\n"
            f"       Mevcut kolonlardan birini CONFIG'e ekleyin.\n"
            f"       Ilk 40 kolon: {list(df.columns)[:40]}"
        )
    return None


def _comp_cols(df, prefixes):
    cols = [c for c in df.columns if c.startswith(prefixes)]
    # 'missing'/flag kolonlarini disla (band_gap_missing gibi)
    cols = [c for c in cols if not c.lower().endswith(("_missing", "_flag"))]
    return cols


class _Kopya:
    """Ekrana yazilani ayni anda bir metin dosyasina da yazar (--txt)."""

    def __init__(self, *akislar):
        self.akislar = akislar

    def write(self, s):
        for a in self.akislar:
            a.write(s)

    def flush(self):
        for a in self.akislar:
            a.flush()


def section(t):
    print("\n" + "=" * 64 + f"\n{t}\n" + "=" * 64)


def d7_group_distribution(df, doi_col):
    section("D7 — DOI GRUP-BOYUTU DAGILIMI")
    sizes = df.groupby(doi_col).size()
    n_groups = sizes.shape[0]
    n_doi = int(sizes.sum())   # gruplara giren kayit: yalnizca DOI'si olanlar (groupby NaN'i atar)
    q = sizes.quantile([.5, .75, .90, .95, .99]).round(2).to_dict()
    sings = int((sizes == 1).sum())
    print(f"Kayit sayisi              : {len(df):,}  (DOI'si olan: {n_doi:,})")
    print(f"Benzersiz DOI (grup)      : {n_groups:,}")
    print(f"Grup basina ort. kayit    : {n_doi/n_groups:.2f}")
    print(f"Medyan grup boyutu        : {sizes.median():.0f}")
    print(f"Ceyreklikler (50/75/90/95/99): {q}")
    print(f"En buyuk grup             : {int(sizes.max()):,} kayit")
    print(f"Tek-kayitlik grup (singleton): {sings:,}  (%{100*sings/n_groups:.1f})")
    top1 = 100 * sizes.sort_values(ascending=False).head(max(1, n_groups//100)).sum() / n_doi
    print(f"En buyuk %1 grubun kapsadigi kayit payi: %{top1:.1f}")
    return {
        "doi_kolonu": doi_col,
        "n_kayit": int(len(df)),
        "n_kayit_doi_olan": n_doi,
        "n_grup": int(n_groups),
        "ortalama_grup_boyutu": round(n_doi / n_groups, 3),
        "medyan_grup_boyutu": float(sizes.median()),
        "ceyreklikler": {f"p{int(round(k*100))}": float(v) for k, v in q.items()},
        "maks_grup_boyutu": int(sizes.max()),
        "n_singleton": sings,
        "pct_singleton": round(100 * sings / n_groups, 2),
        "en_buyuk_pct1_grup_kayit_payi_pct": round(float(top1), 2),
    }


def d1_noise_floor(df, pce_col, doi_col, bg_col, comp_cols):
    section("D1 — INDIRGENEMEZ GURULTU TABANI -> TAVAN R2 / TABAN RMSE")
    y = df[pce_col].astype(float)
    var_total = y.var(ddof=1)
    print(f"PCE toplam varyansi (sigma^2_tot): {var_total:.3f}  (std {np.sqrt(var_total):.3f})")
    results = {"pce_kolonu": pce_col, "var_total": round(float(var_total), 4),
               "std_total": round(float(np.sqrt(var_total)), 4), "receteler": []}

    def floor_for(keys, label, require_multi_doi, key_id):
        sub = df.dropna(subset=keys + [pce_col]).copy()
        key = sub[keys].round(ROUND_DEC).astype(str).agg("|".join, axis=1)
        sub["_k"] = key
        g = sub.groupby("_k")
        # cok-kayitli gruplar
        sizes = g.size()
        multi = sizes[sizes >= 2].index
        sub_m = sub[sub["_k"].isin(multi)]
        if require_multi_doi and doi_col is not None:
            ndoi = sub_m.groupby("_k")[doi_col].nunique()
            keep = ndoi[ndoi >= 2].index
            sub_m = sub_m[sub_m["_k"].isin(keep)]
        if sub_m.empty:
            print(f"\n[{label}] tekrarli recete bulunamadi (esle yetersiz).")
            results["receteler"].append({"id": key_id, "etiket": label, "n_recete": 0,
                                         "n_kayit": 0, "not": "tekrarli recete yok"})
            return
        gm = sub_m.groupby("_k")[pce_col]
        means = gm.transform("mean")
        resid = sub_m[pce_col].astype(float) - means
        n_rec = sub_m["_k"].nunique()
        n_obs = len(sub_m)
        ss_w = float((resid**2).sum())
        dof = max(1, n_obs - n_rec)
        var_w = ss_w / dof
        rmse_floor = np.sqrt(ss_w / n_obs)
        rmse_floor_dof = np.sqrt(var_w)  # serbestlik derecesi duzeltmeli; tavan R2 ile ayni varyans
        within_std = gm.std(ddof=1).dropna()
        r2_ceiling = 1 - var_w / var_total
        print(f"\n[{label}]  (multi-DOI={require_multi_doi})")
        print(f"  Tekrar eden recete sayisi   : {n_rec:,}  ({n_obs:,} kayit)")
        print(f"  Recete-ici PCE std (medyan)  : {within_std.median():.3f}")
        print(f"  Recete-ici PCE std (ortalama): {within_std.mean():.3f}")
        print(f"  Pooled gurultu varyansi      : {var_w:.3f}")
        print(f"  ==> Taban RMSE (indirgenemez): {rmse_floor:.3f} PCE puani")
        print(f"  ==> Taban RMSE (dof-duzeltmeli, tavan R2 ile tutarli): {rmse_floor_dof:.3f} PCE puani")
        print(f"  ==> Tavan R2 (homoskedastik varsayim): {r2_ceiling:.3f}")
        results["receteler"].append({
            "id": key_id,
            "etiket": label,
            "multi_doi_sarti": bool(require_multi_doi),
            "n_ozellik": len(keys),
            "n_recete": int(n_rec),
            "n_kayit": int(n_obs),
            "within_std_medyan": round(float(within_std.median()), 4),
            "within_std_ortalama": round(float(within_std.mean()), 4),
            "ss_w": round(ss_w, 4),
            "dof": int(dof),
            "pooled_var": round(float(var_w), 4),
            "rmse_floor_n": round(float(rmse_floor), 4),
            "rmse_floor_dof": round(float(rmse_floor_dof), 4),
            "r2_ceiling": round(float(r2_ceiling), 4),
            "var_total": round(float(var_total), 4),
        })

    # Recete tanimi gevsekten sikiya: gevsek = gurultuyu fazla sayar (tavani DUSUK
    # gosterir, alt sinir); siki (tum ozellikler) = tezin 77-ozellikli modeline uyan
    # gercek tavan kestirimi (ama esle seyrek olabilir).
    # 1) yalnizca kompozisyon (alt sinir)
    if comp_cols:
        floor_for(comp_cols, "Kompozisyon-kosullu (tavan ALT siniri)", require_multi_doi=True,
                  key_id="kompozisyon")
    # 2) kompozisyon + band gap
    if comp_cols and bg_col:
        floor_for(comp_cols + [bg_col], "Kompozisyon+band gap", require_multi_doi=True,
                  key_id="kompozisyon_band_gap")
    # 3) TUM ozellikler (en siki kosullama = gercek tavan kestirimi)
    drop = {pce_col, doi_col, "_k"}
    feat_all = [c for c in df.columns
                if c not in drop and not c.lower().endswith(("_missing", "_flag"))
                and pd.api.types.is_numeric_dtype(df[c])]
    if feat_all:
        floor_for(feat_all, f"TUM ozellikler ({len(feat_all)}) = gercek tavan kestirimi",
                  require_multi_doi=True, key_id="tum_ozellikler")
    print("\nNOT: 'Tavan R2', gurultunun veri genelinde sabit oldugu varsayimi altinda bir "
          "kestirimdir; recete tanimina ve multi-DOI sartina duyarlidir. Birden cok "
          "tanimi raporlamak en durust yaklasimdir.")
    return results


def c1_bandgap(df, bg_col):
    section("C1 (opsiyon) — BAND-GAP DAGILIM QUANTILE'LARI")
    full = df[bg_col].astype(float)
    # model_ready girdisinde band_gap medyanla doldurulmustur; gercek dagilim icin
    # eksiklik bayragiyla gozlemli alt kumeye inilmelidir (bayrak yoksa dropna yeterli).
    flag = f"{bg_col}_missing"
    n_imp = None
    if flag in df.columns:
        bg = full[df[flag] == 0].dropna()
        n_imp = int((df[flag] == 1).sum())
        print(f"Doldurulmus (imputed) kayit: {n_imp:,} (%{100*n_imp/len(df):.1f}) — asagidaki "
              f"istatistikler yalnizca gozlemli degerler uzerindendir.")
    else:
        bg = full.dropna()
        if len(bg) == len(df):
            print("[UYARI] Eksiklik bayragi yok ve kolonda NaN yok; kolon medyanla "
                  "doldurulmus olabilir — istatistikler medyana yanli cikabilir.")
    q = bg.quantile([.05, .25, .5, .75, .95]).round(3).to_dict()
    print(f"n (band_gap gozlemli)     : {len(bg):,}")
    print(f"Quantile 5/25/50/75/95    : {q}")
    print(f"Ortalama / std            : {bg.mean():.3f} / {bg.std():.3f}")
    frac_tandem = 100 * ((bg >= 1.70) & (bg <= 1.80)).mean()
    frac_wide = 100 * (bg >= 1.70).mean()
    print(f"1.70-1.80 eV (tandem penceresi) payi : %{frac_tandem:.1f}")
    print(f">=1.70 eV (genis-bant) payi          : %{frac_wide:.1f}")
    frac_wide_all = None
    if flag in df.columns:
        frac_wide_all = 100 * (full >= 1.70).mean()
        print(f">=1.70 eV payi (imputed dahil, referans): %{frac_wide_all:.1f}")
    return {
        "band_gap_kolonu": bg_col,
        "n_gozlemli": int(len(bg)),
        "n_imputed": n_imp,
        "pct_imputed": None if n_imp is None else round(100 * n_imp / len(df), 2),
        "ceyreklikler": {f"p{int(round(k*100))}": float(v) for k, v in q.items()},
        "ortalama": round(float(bg.mean()), 4),
        "std": round(float(bg.std()), 4),
        "pct_1_70_1_80_eV": round(float(frac_tandem), 2),
        "pct_ge_1_70_eV": round(float(frac_wide), 2),
        "pct_ge_1_70_eV_imputed_dahil": None if frac_wide_all is None else round(float(frac_wide_all), 2),
    }


def main():
    if len(sys.argv) < 2:
        raise SystemExit("Kullanim: python3 thesis_data_analysis.py model_ready.csv "
                         "[--out sonuc.json] [--txt sonuc.txt]")
    ap = argparse.ArgumentParser(description="Tez veri-boslugu analizi (D7 + D1 + C1)")
    ap.add_argument("csv", help="model_ready.csv yolu")
    ap.add_argument("--out", default=None, metavar="JSON",
                    help="D7/D1/C1 sonuclarini bu JSON dosyasina da yaz")
    ap.add_argument("--txt", default=None, metavar="TXT",
                    help="ekran ciktisini bu metin dosyasina da yaz")
    args = ap.parse_args()
    if not args.txt:
        analiz(args.csv, args.out)
        return
    Path(args.txt).parent.mkdir(parents=True, exist_ok=True)
    with open(args.txt, "w", encoding="utf-8") as fh, contextlib.redirect_stdout(_Kopya(sys.stdout, fh)):
        analiz(args.csv, args.out)
    print(f"Metin yazildi: {args.txt}")


def analiz(path, json_yolu=None):
    df = pd.read_csv(path)
    print(f"Yuklendi: {path}  ->  {df.shape[0]:,} satir x {df.shape[1]} kolon")
    out = {"girdi": {"dosya": path, "n_satir": int(df.shape[0]), "n_kolon": int(df.shape[1])}}

    pce = _find(df, CONFIG["pce"], True, "PCE")
    doi = _find(df, CONFIG["doi"], False, "DOI")
    bg  = _find(df, CONFIG["band_gap"], False, "band_gap")
    comp = _comp_cols(df, CONFIG["comp_prefixes"])
    print(f"Kullanilan kolonlar: PCE='{pce}', DOI='{doi}', band_gap='{bg}', "
          f"kompozisyon={len(comp)} kolon ({comp[:6]}{'...' if len(comp)>6 else ''})")

    out["girdi"].update({"pce_kolonu": pce, "doi_kolonu": doi, "band_gap_kolonu": bg,
                         "kompozisyon_kolonlari": comp})

    if doi:
        out["D7"] = d7_group_distribution(df, doi)
    else:
        section("D7"); print("DOI kolonu yok -> grup dagilimi atlandi. CONFIG['doi']'ye ekleyin.")

    out["D1"] = d1_noise_floor(df, pce, doi, bg, comp)

    if bg:
        out["C1"] = c1_bandgap(df, bg)
    else:
        section("C1"); print("band_gap kolonu yok -> atlandi.")

    if json_yolu:
        Path(json_yolu).parent.mkdir(parents=True, exist_ok=True)
        with open(json_yolu, "w", encoding="utf-8") as fh:
            json.dump(out, fh, ensure_ascii=False, indent=1)
        print(f"\nJSON yazildi: {json_yolu}")


if __name__ == "__main__":
    main()
