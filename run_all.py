#!/usr/bin/env python3
"""Tek komutla tum pipeline'i sirayla calistirir.

Kullanim:
  python run_all.py          # cekirdek hat (01-10)
  python run_all.py --all    # + ek dogrulama/saglamlik betikleri (11-26), betimsel istatistik,
                             #   ham veri DOI listesi ve tez sekilleri (asagidaki SON listesi)
  python run_thesis_audits.py  # kok-dizin saglamlik/provenans denetimleri (ayri calistirici)

Her adim bir onceki adimin ciktilarina dayanir; bir adim basarisiz olursa
(cikis kodu != 0) calisma durur. Betikler config.yaml ve data/ yollarini
kendileri okudugundan ek arguman gerekmez. Calismayi depo kokunden baslatir.
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "scripts"

CORE = [
    "01_prepare_data.py",
    "02_build_features.py",
    "03_compare_models.py",
    "04_validation_experiments.py",
    "05_shap_analysis.py",
    "06_generate_candidates.py",
    "07_screening_utility.py",
    "08_hyperparameter_tuning.py",
    "09_descriptor_ablation.py",
    "10_conformal_uncertainty.py",
]

SUPP = [
    "11_pce_outlier_audit.py",
    "12_catboost_tuning.py",
    "13_preprocessing_and_bandgap.py",
    "14_pipeline_cv.py",
    "15_ek_denetimler.py",
    # v0.4.0 (1-C) yeniden-dogrulama betikleri
    "16_nested_dogrulama.py",
    "17_gurultu_tabani_v2.py",
    "18_group_conformal.py",
    # tez v118 ek denetimleri (Bolum 4.3, 4.4, 5.1, 5.2, 5.7)
    "19_recete_grup_ve_taban.py",
    "20_aday_model_duyarliligi.py",
    "21_blok_shap.py",
    "22_lab_grup_denetimi.py",
    "23_deney_b_carpim.py",
    # tez v127 ek denetimleri (Bolum 4.3, 4.6)
    "24_tarama_tabanlari.py",
    "25_deney_a_tohum_duyarliligi.py",
    # tez v129 ek denetimi (Bolum 3.2)
    "26_alinmayan_alan_katkisi.py",
]

# --all kosusunun son adimlari: (betik, argumanlar). Yollar depo kokune gorelidir; betik girdi
# yolunu JSON'a oldugu gibi yazdigi icin mutlak yol verilmez.
SON = [
    ("thesis_data_analysis.py", ["data/processed/model_ready_dataset.csv",
                                 "--out", "outputs/robustness/thesis_data_analysis.json",
                                 "--txt", "outputs/robustness/thesis_data_analysis.txt"]),
    ("ham_veri_doi_manifesti.py", []),
    ("thesis_figures.py", []),
    ("tez_sekilleri_ek.py", []),
]


def run(script: str, args: list[str] | None = None) -> None:
    cmd = [sys.executable, str(SCRIPTS / script)] + (args or [])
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
    run_supp = "--all" in sys.argv
    steps = CORE + (SUPP if run_supp else [])
    t0 = time.time()
    for script in steps:
        run(script)
    if run_supp:
        for script, args in SON:
            run(script, args)
    n = len(steps) + (len(SON) if run_supp else 0)
    print(
        f"\nTUM ADIMLAR BASARIYLA TAMAMLANDI "
        f"({time.time() - t0:.1f} s, {n} betik)."
    )


if __name__ == "__main__":
    main()
