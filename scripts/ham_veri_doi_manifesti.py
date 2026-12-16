# -*- coding: utf-8 -*-
"""Ham veri dosyasindaki yayin listesi: DOI ve o DOI'yi tasiyan kayit sayisi.

Ham CSV bu depoda dagitilmaz (README "Veri"). Bu liste, tezde kullanilan anlik goruntunun hangi
yayinlardan olustugunu ham dosya olmadan da gosterir ve indirilen bir kopyanin ayni olup
olmadigini yayin duzeyinde karsilastirmaya yarar.

DOI dizgileri dosyadaki ham halleriyle yazilir (normalize_doi UYGULANMAZ): yazim varyantlari ayri
satirdir. DOI'si bos kayitlar ilk satirda '(eksik DOI)' olarak toplanir; sonraki satirlar kayit
sayisina gore azalan, esitlikte dosyada ilk gorulme sirasindadir.

Girdi : data/raw/Perovskite_database_content_all_data.csv
Cikti : outputs/robustness/ham_veri_doi_manifesti.csv   (DOI, kayit_sayisi)
Calistirma: python scripts/ham_veri_doi_manifesti.py    (run_all.py --all icinde de kosulur)
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from perovskite_ml.config import load_config

CIKTI = ROOT / "outputs" / "robustness" / "ham_veri_doi_manifesti.csv"


def doi_listesi(s):
    """Ham DOI kolonundan (DOI, kayit_sayisi) tablosu; toplam, kolonun uzunluguna esittir."""
    dolu = s.dropna().astype(str)
    sayim = dolu.groupby(dolu, sort=False).size()              # gruplar dosyada ilk gorulme sirasinda
    sayim = sayim.sort_values(ascending=False, kind="stable")  # esitlikte bu sira korunur
    return pd.DataFrame({"DOI": ["(eksik DOI)", *sayim.index],
                         "kayit_sayisi": [int(s.isna().sum()), *(int(v) for v in sayim)]})


def main():
    cfg = load_config(str(ROOT / "config.yaml"))
    ham = pd.read_csv(ROOT / cfg["paths"]["raw_csv"], encoding="utf-8-sig",
                      usecols=[cfg["group_col"]], low_memory=False)[cfg["group_col"]]
    L = doi_listesi(ham)
    assert int(L["kayit_sayisi"].sum()) == len(ham), "kayit sayilari ham dosyanin satir sayisina toplanmiyor"
    CIKTI.parent.mkdir(parents=True, exist_ok=True)
    L.to_csv(CIKTI, index=False, encoding="utf-8")
    print(f"ham kayit {len(ham)} | DOI'si eksik {L['kayit_sayisi'].iloc[0]} | ayri DOI dizgisi {len(L) - 1}")
    print(f"Cikti: {CIKTI.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
