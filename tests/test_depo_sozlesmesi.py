"""Depo kurallari: kaynak kod ve belgeler okunarak denetlenir (veri ve model gerekmez).

Kurallar: DOI normallestirme islevi tek yerdedir; DOI'si eksik kayitlarin etiketi her betikte
aynidir; bolme islemleri validation/splits.py uzerinden yapilir; calistiricilar depodaki butun
betikleri kapsar; surum numarasi butun belgelerde aynidir."""
import ast
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run_all
import run_thesis_audits

KAYNAK = sorted([*ROOT.glob("*.py"), *(ROOT / "scripts").glob("*.py"), *(ROOT / "src").rglob("*.py")])
AGAC = {p.relative_to(ROOT).as_posix(): ast.parse(p.read_text(encoding="utf-8-sig")) for p in KAYNAK}


def _dugumler(tur):
    return [(yol, d) for yol, agac in AGAC.items() for d in ast.walk(agac) if isinstance(d, tur)]


def _cagri_adi(d):
    return d.func.attr if isinstance(d.func, ast.Attribute) else getattr(d.func, "id", None)


def test_doi_normallestirme_tek_yerde_tanimli():
    assert [yol for yol, d in _dugumler(ast.FunctionDef) if d.name == "normalize_doi"] \
        == ["src/perovskite_ml/utils/doi.py"]


def test_doisi_eksik_kayit_etiketi_tek():
    """Kisa etiketler ('u', 'nan') bir zamanlar betikten betige degisiyordu; yalnizca 'unknown_doi' kalmali."""
    etiketler = {}
    for yol, d in _dugumler(ast.Call):
        if _cagri_adi(d) == "fillna" and d.args and isinstance(d.args[0], ast.Constant) \
                and isinstance(d.args[0].value, str):
            etiketler.setdefault(d.args[0].value, set()).add(yol)
    assert "unknown_doi" in etiketler
    # kalanlar grup anahtari disindaki metin kolonlarinin etiketleridir
    assert set(etiketler) <= {"unknown_doi", "", "(bos)", "(boş)", "unknown", "Unknown"}, etiketler


def test_bolmeler_tek_modulden_gecer():
    dogrudan = {"GroupKFold": set(), "GroupShuffleSplit": set()}
    for yol, d in _dugumler(ast.Call):
        if _cagri_adi(d) in dogrudan:
            dogrudan[_cagri_adi(d)].add(yol)
    assert dogrudan["GroupKFold"] == {"src/perovskite_ml/validation/splits.py"}
    ice_aktaran = {yol for yol, d in _dugumler(ast.ImportFrom) for a in d.names if a.name == "GroupKFold"}
    assert ice_aktaran == {"src/perovskite_ml/validation/splits.py"}
    # kalibrasyon/test ayrimi holdout icinde ikinci bir bolmedir; kendi orani ve tohumuyla kurulur
    assert dogrudan["GroupShuffleSplit"] == {"src/perovskite_ml/validation/splits.py",
                                             "scripts/10_conformal_uncertainty.py",
                                             "scripts/18_group_conformal.py"}


def test_calistiricilar_butun_betikleri_kapsar():
    hat = [*run_all.CORE, *run_all.SUPP, *(betik for betik, _ in run_all.SON)]
    assert len(hat) == len(set(hat)) and set(hat) == {p.name for p in (ROOT / "scripts").glob("*.py")}

    denetim = run_thesis_audits.AUDITS
    kok = {p.name for p in ROOT.glob("*.py")} - {"run_all.py", "run_thesis_audits.py"}
    assert len(denetim) == len(set(denetim)) and set(denetim) == kok
    # aciklama bolumu ve README ayni betikleri ayni sirada listeler
    assert re.findall(r"^  - (\w+\.py)\s*:", run_thesis_audits.__doc__, flags=re.M) == denetim
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    blok = readme.split("python run_thesis_audits.py`, aşağıdaki sırayla", 1)[1].split("```bash\n", 1)[1].split("```", 1)[0]
    assert re.findall(r"^python (\w+\.py)", blok, flags=re.M) == denetim


def test_surum_numarasi_belgelerde_ayni():
    oku = lambda ad: (ROOT / ad).read_text(encoding="utf-8")
    surum = re.search(r'^version = "([\d.]+)"', oku("pyproject.toml"), flags=re.M).group(1)
    assert re.search(r'^version: "([\d.]+)"', oku("CITATION.cff"), flags=re.M).group(1) == surum
    for kart in ("MODEL_CARD.md", "DATA_CARD.md"):
        assert re.search(r"Son güncelleme: .*?\(v([\d.]+);", oku(kart)).group(1) == surum, kart
    surumler = re.findall(r"^\*\*Sürüm v([\d.]+) \((\d+) (\w+) (\d{4})\):\*\*", oku("README.md"), flags=re.M)
    assert surumler[-1][0] == surum
    # README'deki surum tarihi CITATION.cff'teki yayin tarihidir
    aylar = ["Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran", "Temmuz", "Ağustos", "Eylül", "Ekim", "Kasım", "Aralık"]
    _, gun, ay, yil = surumler[-1]
    assert re.search(r'^date-released: "([\d-]+)"', oku("CITATION.cff"), flags=re.M).group(1) \
        == f"{yil}-{aylar.index(ay) + 1:02d}-{int(gun):02d}"


def test_readme_test_sayisi_dogru(request):
    """README'deki test sayisi, toplanan test sayisidir. Testlerin bir bolumu kosuluyorsa atlanir."""
    secenek = request.config.option
    dosyalar = {o.path.name for o in request.session.items}
    if dosyalar != {p.name for p in (ROOT / "tests").glob("test_*.py")} or secenek.keyword or secenek.markexpr:
        pytest.skip("testlerin yalnizca bir bolumu kosuluyor")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert int(re.search(r"^pytest -q\s+# (\d+) test", readme, flags=re.M).group(1)) == len(request.session.items)
