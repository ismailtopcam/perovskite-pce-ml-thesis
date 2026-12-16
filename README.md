# Perovskite PCE ML — Tekrar Üretilebilir, DOI-Grup-Ayrık ML Hattı

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20829027.svg)](https://doi.org/10.5281/zenodo.20829027)
[![CI](https://github.com/ismailtopcam/perovskite-pce-ml-thesis/actions/workflows/ci.yml/badge.svg)](https://github.com/ismailtopcam/perovskite-pce-ml-thesis/actions/workflows/ci.yml)

Perovskite Database kayıtlarından PCE tahmini için **doğrulama-metodolojisi odaklı**
bir makine öğrenmesi / yazılım mühendisliği çalışması. Vurgu, en yüksek skoru kovalamak yerine
**hedef sızıntısı denetlenmiş, kanonik DOI anahtarı düzeyinde grup-ayrık, tekrar üretilebilir** bir hat kurmak ve
mühendislik kararlarının sonuç geçerliliğini nasıl değiştirdiğini ölçmektir.

## Sonuçlar (bir bakışta)

| Başlık | Sonuç |
|---|---|
| Temiz veri | 41.485 kayıt (ham: 43.398 x 410 kolon) |
| Özellik sayısı | 77 |
| Nihai model | CatBoost (ilk 4 boosting ~eşit; salt-scikit-learn HistGBM dâhil) |
| Ana doğrulama | Kanonik-DOI-grup 5-kat GroupKFold CV (v0.4.0: grup anahtarı normalize DOI) |
| **R2 (grup-güvenli)** | **0,410 ± 0,016** |
| R2 (rastgele bölme — sızıntı şişmesi) | 0,481 (+0,071) |
| R2 (+Voc/Jsc/FF — hedef sızıntısı) | 0,937 (bu yüzden dışlandı) |
| MAE / RMSE (5 katlı GroupKFold ortalaması) | 3,12 / 4,02 PCE puanı (holdout: 3,15 / 4,10) |
| Aday uzayı / eğitimde desteklenen | 756 / 504 |
| Birincil aday listesi (katman sırası denetimli) | 378 (destek: yığın dizilimi mimari etiketiyle uyumlu eğitim kaydı ≥ 5; `outputs/candidates_full/primary_designation_katman.json`) |

Düşük görünen 0,410 bilinçli bir tercihtir: eğitimden kanonik DOI anahtarı düzeyinde ayrık
tutulan yayınlara genellemeyi ölçer; v0.4.0'da DOI yazım varyantları ana hatta
normalize edilmiştir (44 varyant grubu birleşti; sınır aşımı: 0 kayıt) ve ham-anahtar
davranışı duyarlılık katmanına taşınmıştır (tez Bölüm 5.7).
Tezde atıf yapılan sayısal değerler `outputs/` altındaki commit'li dosyalardan ya da Ek A'da adı geçen
betiklerin çıktılarından izlenebilir.
Model ve veri özeti: [MODEL_CARD.md](MODEL_CARD.md) · [DATA_CARD.md](DATA_CARD.md)

## Etkileşimli web uygulaması

Tezin veri hattı, doğrulama deneyleri ve bulguları etkileşimli olarak yayında:
**<https://tez.ismailtopcam.dev>**

- Kaynak kodu ayrı depodadır: <https://github.com/ismailtopcam/perovskite-pce-ml-app>
  (Streamlit; 10 sayfa — veri hattı gezgini, doğrulama deneyleri, canlı tahmin +
  conformal aralık + yerel SHAP, DOI gezgini, provenans).
- Uygulamanın tüm verisi ve modeli **bu depodan deterministik üretilir**
  (`tools/prepare_app_data.py`, pipeline commit'i uygulama içinde görünür); model
  artefaktı SHA-256'sı [MODEL_CARD.md](MODEL_CARD.md)'de kayıtlıdır. Yani web
  sitesindeki her sayı, buradaki commit'li çıktılarla aynı kaynaktan gelir.

## Kurulum
```bash
python -m venv .venv
# Windows:        .venv\Scripts\activate
# Linux/Mac:      source .venv/bin/activate
pip install -r requirements.txt
# Kesin sürümlerle (tekrar üretilebilirlik):  pip install -r requirements-lock.txt
```

## Veri
Veri kaynağı: **Perovskite Database** (Jacobsson vd., 2022, *Nature Energy*, DOI: 10.1038/s41560-021-00941-3).
Ham CSV bu depoda **yeniden dağıtılmaz** (`.gitignore`); özgün kaynağından indirilir:

1. https://www.perovskitedatabase.com adresinden (Download bölümü) tüm-veri CSV'sini indirin.
   Not: Projenin güncel veri erişimi **NOMAD** platformuna taşınmıştır (Download sayfası
   yönlendirir); bu çalışma aşağıda kimliği verilen tarihî CSV anlık görüntüsünü kullanır.
2. Dosyayı tam olarak şu yola yerleştirin (ad dâhil):
   ```
   data/raw/Perovskite_database_content_all_data.csv
   ```
3. Bu çalışmada kullanılan anlık görüntünün kimliği (indirdiğiniz dosyayı doğrulayın):
   - **43.398 kayıt x 410 kolon**, ~87 MB
   - SHA-256: `da66a634e9106e58ce4d012558d468bc2f19b95987f149fb9c5d208d363ea67a`
   - Kalıcı arşiv: bu tarihî anlık görüntü, kalıcı erişim için bağımsız bir Zenodo veri kaydı
     olarak da arşivlidir — DOI: [10.5281/zenodo.21643572](https://doi.org/10.5281/zenodo.21643572)
     (CC BY 4.0; atıf özgün makaleye: Jacobsson vd., 2022). DOI başına satır sayıları:
     `outputs/robustness/ham_veri_doi_manifesti.csv` (üreten betik: `scripts/ham_veri_doi_manifesti.py`)

Perovskite Database yaşayan bir veri tabanıdır; daha güncel bir anlık görüntüyle kayıt sayıları ve
türetilen sonuçlar küçük farklar gösterebilir. Tezde raporlanan tüm sayılar yukarıdaki anlık
görüntüye aittir; farklı bir kopya kullanıyorsanız önce satır sayısı ve sağlama toplamını (checksum) karşılaştırın.

## Çalıştırma sırası

Tek komut (tüm çekirdek hat):
```bash
python run_all.py               # çekirdek hat (01-10)
python run_all.py --all         # 01-26 + betimsel istatistik (thesis_data_analysis), ham veri DOI listesi (ham_veri_doi_manifesti) ve tez şekilleri (thesis_figures, tez_sekilleri_ek)
python run_thesis_audits.py     # kök-dizin sağlamlık ve provenans denetimleri (çekirdek hat çıktılarını gerektirir)
```

Ya da adım adım:
```bash
python scripts/01_prepare_data.py           # veri temizleme + kompozisyon vektörizasyonu
python scripts/02_build_features.py         # özellik matrisi (cihaz + süreç)
python scripts/03_compare_models.py         # 4+ model, DOI-grup holdout/CV
python scripts/04_validation_experiments.py # rastgele ve grup bölme, özellik kapsamı
python scripts/05_shap_analysis.py          # SHAP açıklanabilirlik
python scripts/06_generate_candidates.py    # aday uzayı + ekstrapolasyon analizi
python scripts/07_screening_utility.py      # model tabanlı önceliklendirme faydası (enrichment)
python scripts/08_hyperparameter_tuning.py  # grup-güvenli hiperparametre araması (default – tuned)
python scripts/09_descriptor_ablation.py    # fiziksel tanımlayıcı (Goldschmidt/tau) ablasyonu
python scripts/10_conformal_uncertainty.py  # tahmin belirsizliği: DOI-grup-güvenli conformal + uygulanabilirlik-alanı
```

## Ek doğrulama / sağlamlık betikleri
Çekirdek hattın (01-10) sonuçlarını stres testine tabi tutan ek doğrulama betikleri (manifest + outputs üretir):
```bash
python scripts/11_pce_outlier_audit.py      # PCE>30 denetimi + PCE<=30/<=28 duyarlılık
python scripts/12_catboost_tuning.py        # CatBoost doğrudan grup-güvenli hiperparametre araması (default – tuned)
python scripts/13_preprocessing_and_bandgap.py # ön-işleme kat-değişmezliği + band gap ablasyonu
python scripts/14_pipeline_cv.py            # ön-işleme sızıntısı: kat-içi (fold-local) scikit-learn Pipeline – global ön işleme (aynı GroupKFold)
python scripts/15_ek_denetimler.py          # eşleştirilmiş CatBoost-HistGBM testi, eğitim-holdout farkı, DummyRegressor tabanı
python scripts/16_nested_dogrulama.py       # v0.4.0 (1-C): iç-içe (nested) grup-CV + mühürlü holdout protokolü
python scripts/17_gurultu_tabani_v2.py      # v0.4.0 (1-C): gürültü tabanı — aynı-evren sınırları, yayın-ağırlıklı, reçete-tanımı duyarlılığı
python scripts/18_group_conformal.py        # v0.4.0 (1-C): group-conformal (DOI değişebilirlik birimi) + yayın-ağırlıklı kapsama
python scripts/19_recete_grup_ve_taban.py   # tez v118: reçete-grup bölmesi, D0 katlarında görülmemiş reçete hatası, reçete+DOI bileşen yapısı, gürültü tabanının aynı evrende kıyası (Bölüm 5.1, 5.2)
python scripts/20_aday_model_duyarliligi.py # tez v118: 756 adayın dört GBM ile puanlanması; Spearman ρ, ilk-k örtüşmesi, 4-model ortalaması (Bölüm 5.7, Tablo 4.8)
python scripts/21_blok_shap.py              # tez v118: değişken düzeyinde toplanmış SHAP (örnek bazında blok toplamı) + Deney C grup payları (Bölüm 4.4)
python scripts/22_lab_grup_denetimi.py      # tez v118: baş yazar vekiliyle laboratuvar düzeyi gruplama (Bölüm 5.7; üst sınır DEĞİL)
python scripts/23_deney_b_carpim.py         # tez v118: Deney B — çarpım özelliği ve cebirsel özdeşliğin kırılma kaynakları (Bölüm 4.3)
python scripts/24_tarama_tabanlari.py       # tez v127: tarama faydası için daha yalın üç sıralama (Ridge; yalnızca kompozisyonla CatBoost; mimari–ETL–HTL üçlüsünün eğitim ortalaması) aynı holdout'ta: Spearman, ilk-k zenginleştirme, DOI-kümeli bootstrap (Bölüm 4.6)
python scripts/25_deney_a_tohum_duyarliligi.py # tez v127: Deney A farkının (rastgele bölme − DOI-grup bölmesi) bölme tohumuna duyarlılığı; 10 tohum (Bölüm 4.3)
python scripts/26_alinmayan_alan_katkisi.py # tez v129: modele alınmayan altı alanın (perovskit kalınlığı, katkı maddeleri, antisolvent, biriktirme yöntemi, arka kontak, alttaş) özellik kümesine eklenmesinin DOI-grup CV başarımına etkisi; altı varyant, aynı katlar ve aynı CatBoost; duyarlılık analizi, birincil model değişmez (Bölüm 3.2)
python scripts/thesis_data_analysis.py data/processed/model_ready_dataset.csv --out outputs/robustness/thesis_data_analysis.json --txt outputs/robustness/thesis_data_analysis.txt
                                            # betimsel istatistik: DOI-grup dağılımı, gürültü tabanı (Tablo 5.1; taban RMSE hem √(SS_w/n) hem dof-düzeltmeli), band gap (ML yok); --out ile JSON, --txt ile ekran çıktısının metni
python scripts/ham_veri_doi_manifesti.py    # ham veri dosyasındaki yayın listesi: DOI dizgisi ve kayıt sayısı -> outputs/robustness/ham_veri_doi_manifesti.csv
python scripts/thesis_figures.py            # tez veri şekillerinin (4.1-4.8, 4.11, 4.13, 4.14) repo içinden yeniden üretimi -> outputs/figures/ (4.8 üç doğrulama deneyinin özeti; 4.11 kazanç eğrisi tez v126'dan itibaren burada, scripts/07'nin gains_curve.png dosyası arşiv çıktısıdır)
python scripts/tez_sekilleri_ek.py          # tez v119: Şekil 3.1 (hat şeması), 4.9 ve 4.10 (SHAP; özellik adları Tablo 4.6 ile aynı) -> outputs/figures/
                                            # Şekil numaraları tez v126'ya göredir; v125 ve öncesinde 4.9–4.14 birer küçüktü.
```

Tez gövdesinde anılan kök-dizin denetim betikleri (tamamı: `python run_thesis_audits.py`, aşağıdaki sırayla; tez Ek A aynı betikleri listeler ama sırası farklıdır; çıktıları sürüm kontrolünde):
```bash
python pce30_ustu_stack_incelemesi.py    # PCE > %30 uç kayıtların yığın dizilimi — tandem izi var mı? (Bölüm 3.4) -> outputs/robustness/pce30_ustu_stack.csv
python isik_siddeti_denetimi.py          # ölçüm aydınlatma koşulu: PCE > %30 kayıtların ışık şiddeti/kaynağı, temiz kümede 100 mW/cm² dışı ölçümler ve bunlar dışlandığında GroupKFold R² (Bölüm 3.4, 4.2, 4.7, 5.7) -> outputs/robustness/isik_siddeti_denetimi.json
python doi_grup_dogrulama_v2.py          # kanonik anahtarın kat/holdout sınır aşımı denetimi (beklenen: 0) ve ham-anahtar yazım-varyantı duyarlılığı (Bölüm 5.7) -> outputs/robustness/doi_grup_dogrulama.json
python doi_normalizasyon_duyarlilik.py   # DOI normalizasyonu duyarlılık koşusu: ham ve kanonik gruplarla aynı CatBoost, ~40 sn (Bölüm 5.7) -> outputs/robustness/doi_normalizasyon_duyarlilik.json
python kontamine_test_maesi.py           # sınır aşan kayıtlarda ek skor-şişme denetimi, ~15 sn (Bölüm 5.7) -> outputs/robustness/kontamine_test_maesi.json
python doi_makro_mae.py                  # DOI başına makro MAE özeti (Bölüm 4.7) -> outputs/robustness/doi_makro_mae.json
python htl_free_yayin_ici.py             # HTL-free etkisinin yayın-içi (paired) sınaması (Bölüm 5.3) -> outputs/robustness/htl_free_yayin_ici.json
python aday_uyumluluk_filtresi.py        # (mimari, ETL, HTL) üçlülerinin eğitim bölmesinde birlikte-görülme denetimi (Bölüm 4.5) -> outputs/candidates_full/triple_cooccurrence.csv, *_compat_N5.csv, primary_designation.json
python aday_destek_doi_sayilari.py       # aday desteğinin yayın çeşitliliği (Bölüm 4.5) -> outputs/robustness/aday_destek_doi_sayilari.json, outputs/candidates_full/triple_doi_support.csv
python aday_esik_duyarliligi.py          # destek eşiği duyarlılığı N>=1/3/10; ilk 30 örtüşmesi çeşitlendirilmemiş ve çeşitlendirilmiş listeyle ayrı ayrı (Bölüm 4.5) -> outputs/robustness/aday_esik_duyarliligi.json
python final_refit_aday_siralamasi.py    # tüm-veri refit ile aday sıralaması denetimi (Bölüm 4.5) -> outputs/robustness/final_refit_aday_siralamasi.json
python bandgapsiz_aday_siralamasi.py     # band gap'siz modelle aday sıralaması (Bölüm 5.4) -> outputs/robustness/bandgapsiz_aday_siralamasi.json
python bandgap_kestirim_temeli.py        # temiz kümede band gap değerlerinin kestirim temeli (ölçüm / kompozisyondan atama) dağılımı (Bölüm 3.2, 4.9) -> outputs/robustness/bandgap_kestirim_temeli.json
python aday_mimari_yigin_tutarliligi.py  # 'pin' etiketli kayıtlarda yığın dizilimi (n-i-p/p-i-n) tutarlılığı ve tezde anılan iki üçlünün ham kayıtları (Bölüm 4.5) -> outputs/robustness/aday_mimari_yigin_tutarliligi.json
python tarama_bootstrap.py               # Spearman ve ilk-k zenginleştirme için DOI-kümeli bootstrap %95 aralıkları (Bölüm 4.6) -> outputs/robustness/tarama_bootstrap.json
python aday_izgara_destegi.py            # aday A-site ızgara noktalarının model-hazır/eğitim kümesinde temsil sayıları; Saliba vd. (2016) reçetesi (Bölüm 3.12, 4.5) -> outputs/robustness/aday_izgara_destegi.json
python veri_baglam_denetimleri.py        # temiz kümenin yıl kapsamı, tarama yönü farkları, boyutluluk/ABX3 bayrakları, kurşunsuz B-site dağılımı, band gap ve tavlama bağlam medyanları (Bölüm 3.1, 3.3, 3.5, 3.12, 4.4, 5.4, 5.6, 5.7) -> outputs/robustness/veri_baglam_denetimleri.json
python alan_doluluk_denetimi.py          # modele alınmayan sekiz alanın (perovskit kalınlığı, biriktirme yöntemi, antisolvent, katkılar, arka kontak, alttaş, taşıyıcı katman kalınlıkları) ham ve temiz kümedeki doluluğu (Bölüm 3.2) -> outputs/robustness/alan_doluluk_denetimi.json
python tarama_yonu_denetimi.py           # hedefin tarama yönü heterojenliğinin başarıma etkisi: yalnızca ters tarama ve tarama yönü kovaryatı ile DOI-grup CV (Bölüm 5.7) -> outputs/robustness/tarama_yonu_denetimi.json
python birincil_r2_bootstrap.py          # holdout R², MAE ve RMSE için DOI-kümeli bootstrap %95 aralıkları; karşılaştırma için kayıt düzeyi aralık (Bölüm 4.2) -> outputs/robustness/birincil_r2_bootstrap.json
python kat_atamasi_denetimi.py           # GroupKFold kat atamasının ortama duyarlılığı: arşiv ve kararlı atama, kat değiştiren kayıt payı, CatBoost–HistGBM farkının atamaya ve sürüme bağlılığı, zenginleştirmenin bağ duyarlılığı (Bölüm 3.15, 4.2, 4.6) -> outputs/robustness/kat_atamasi_denetimi.json
python aday_katman_denetimli_liste.py    # katman sırası denetimli birincil aday listesi: destek, yığın dizilimi mimari etiketiyle uyumlu eğitim kayıtlarından sayılır; etiket desteği (504 aday), iki üçlü çıkarılmış (420) ve bütün üçlülere aynı ölçüt (378) tanımları; dört model örtüşmesi ve eşik duyarlılığı (Bölüm 3.12, 4.5) -> outputs/candidates_full/triple_katman_denetimi.csv, candidates_katman_bayraklari.csv, *_compat_N5_katman.csv, primary_designation_katman.json; outputs/robustness/aday_katman_denetimli_liste.json, aday_katman_celisen_kayitlar.csv
python doi_eksik_alt_kume_olcutleri.py   # DOI'si eksik 201 kaydın holdout alt küme ölçütleri: test kümesinin tamamı, DOI'si olan ve DOI'si eksik kayıtlar için R², MAE ve RMSE (Bölüm 4.1, 4.2) -> outputs/robustness/doi_eksik_alt_kume_olcutleri.json
python ref_id_denetimi.py                # ham dosyada ve temiz kümede Ref_ID ve Ref_DOI_number kolonlarının ayrı değer sayıları: Ref_ID her kayıtta farklıdır (43.398 kayıtta 43.398 değer), yayın kimliği Ref_DOI_number alanındadır (Bölüm 5.5, Tablo 2.1) -> outputs/robustness/ref_id_denetimi.json
python yinelenen_cihaz_denetimi.py       # dört ölçümü (PCE, Voc, Jsc, FF) ve yığın dizilimi birebir aynı olup farklı yayınlarda yer alan kayıtlar: kaçı holdout ve kat sınırını aşıyor, bu kayıtlar çıkarılınca holdout ölçütleri ne oluyor (Bölüm 5.7) -> outputs/robustness/yinelenen_cihaz_denetimi.json, yinelenen_cihaz_eslesmeleri.csv
```

## Kat atamaları (GroupKFold'un ortama duyarlılığı)
scikit-learn `GroupKFold`, grupları katlara dağıtırken boyuta göre sıralar. scikit-learn < 1.9 bu sıralamayı
kararsız yapar: eşit boyutlu grupların sırası kütüphane sürümüne ve işlemcinin komut setine göre değişir.
Bu veride 7.353 DOI grubunun 7.338'i boyutunu başka bir grupla paylaştığından, aynı kod ve aynı tohum farklı
ortamlarda **farklı katlar** üretir (kayıtların %76,8'i kat değiştirir). Tezdeki arşiv değeri (R² 0,410 ± 0,016;
scikit-learn 1.8.0) ile ikinci ortam değeri (0,412 ± 0,013; scikit-learn 1.9.1) arasındaki farkın tamamı buradan
gelir; arşiv ataması verildiğinde CatBoost kat skorları ikinci ortamda aynen yeniden üretilir
(`outputs/robustness/kat_atamasi_denetimi.json`).

Depo bu nedenle kat atamasını ortamdan bağımsız kılar (`src/perovskite_ml/validation/splits.py`):

- **Kayıtlı atama** (`group_kfold(...)`, varsayılan): tezde raporlanan arşiv koşularının kat ataması
  `kat_atamalari/` altında kayıtlıdır (`kayit.json` + her yapılandırma için bir `<kimlik>.txt`; sha256 denetimli).
  Betikler aynı gruplar ve kat sayısı için bu kaydı kullanır. Kayıt yoksa `GroupKFold`'a düşülür ve uyarı verilir.
- **Kararlı atama** (`group_kfold(..., atama="kararli")`): gruplar kararlı sıralanır; her ortamda aynı sonucu
  verir (scikit-learn ≥ 1.9 `GroupKFold` ile aynıdır). Tez v118 denetimleri (`scripts/19`, `22`, `23`,
  `tarama_yonu_denetimi.py`) bunu kullanır.

Arşiv ortamında (bkz. "Tam çalışma ortamı") kayıt üretme ve doğrulama:
```bash
PEROVSKITE_KAT_DOGRULA=1 python scripts/04_validation_experiments.py   # kayıtlı atama = bu ortamın GroupKFold ataması mı? Değilse durur
PEROVSKITE_KAT_KAYIT=1   python scripts/16_nested_dogrulama.py         # kaydı olmayan yapılandırmanın atamasını kat_atamalari/ altına yazar
```
(PowerShell: `$env:PEROVSKITE_KAT_DOGRULA = "1"; python ...`.) Kayıtlı 13 yapılandırma (`kat_atamalari/kayit.json`):

| Yapılandırma | Kullanan betikler | Doğrulama (arşiv çıktısı) |
|---|---|---|
| Tam veri, kanonik DOI, 5 kat (birincil) | `scripts/03`, `04`, `09`, `11`, `12`, `13`, `14`, `15`, `16` (dış katlar) | CatBoost kat R² ve Dummy tabanı aynı; `validation_experiments.csv` bayt düzeyinde aynı |
| Tam veri, kanonik DOI, 3 kat | `scripts/08`, `12` (arama) | `tuning_catboost/search_results.csv` bayt düzeyinde aynı |
| Işık şiddeti alt kümeleri (2) | `isik_siddeti_denetimi.py` | `isik_siddeti_denetimi.json` bayt düzeyinde aynı |
| PCE ≤ 30 ve ≤ 28 alt kümeleri (2) | `scripts/11` | `robustness_cv.csv` CatBoost satırları aynı |
| Ham DOI anahtarı, 5 kat | `doi_normalizasyon_duyarlilik.py` | `doi_normalizasyon_duyarlilik.json` bayt düzeyinde aynı |
| Holdout eğitim bölmesi, 5 kat | `scripts/16` (mühürlü holdout) | CatBoost 0,4145 ± 0,0257 aynı |
| Dış kat 1, 3, 4, 5'in eğitim kümeleri, 3 iç kat (4) | `scripts/16` (iç içe) | seçilen CatBoost'un iç R² değeri aynı |
| Dış kat 2'nin eğitim kümesi, 3 iç kat | `scripts/16` (iç içe) | arşiv ortamında kaydedildi; `nested_outer_folds.csv` bayt düzeyinde aynı (seçilen XGBoost, iç R² 0,4019) |

İlk on iki kayıt ikinci ortamda (Python 3.13.18) scikit-learn < 1.9 sıralama kuralı uygulanarak üretilmiş ve her biri
yukarıdaki arşiv çıktısını aynen verdiği için depoya alınmıştır. On üçüncü kayıt (dış kat 2'nin iç katları) ikinci
ortamda doğrulanamamıştı: arşivde o kat için yalnızca seçilen XGBoost'un skoru vardır ve XGBoost iki ortam arasında
aynen yeniden üretilmez (aynı katlarda 0,4125 ↔ 0,4136). Bu kayıt 12 Kasım 2026'da arşiv ortamında
`PEROVSKITE_KAT_KAYIT=1 python scripts/16_nested_dogrulama.py` ile yazılmıştır.

**Arşiv ortamında teyit (12 Kasım 2026).** `scripts/04`, `11`, `12`, `16`, `isik_siddeti_denetimi.py` ve
`doi_normalizasyon_duyarlilik.py` arşiv ortamında (Python 3.14.4, scikit-learn 1.8.0, NumPy 2.4.6)
`PEROVSKITE_KAT_DOGRULA=1` ile koşulmuştur: kayıtların tamamı o ortamın `GroupKFold` atamasıyla aynıdır ve betiklerin
çıktıları, manifestler ile `nested_results.json`'daki `elapsed_sec` alanı dışında, bayt düzeyinde aynen yeniden
üretilmiştir. `kayit.json`'daki `kaynak` alanları kayıtların üretildiği andaki durumu yazar; teyit notu aynı dosyanın
`dogrulama` alanındadır.

HistGBM ve XGBoost skorları kat ataması aynı olsa da ortama duyarlıdır (LightGBM ve Random Forest bu açıdan
sınanmamıştır); CatBoost dışındaki modellerde sayı düzeyinde yeniden üretim için "Tam çalışma ortamı" gerekir.

## DOI-grup denetim betikleri
Gruplama anahtarının (kanonik DOI) kalitesini ve v0.3.x ham-anahtar davranışına duyarlılığı ölçen bağımsız denetim betikleri (repo kökünde):
```bash
python doi_grup_dogrulama_v2.py          # DOI'siz kayıt sayımı, normalizasyon çarpışmaları, holdout/CV kat-sınırı aşımları -> outputs/robustness/doi_grup_dogrulama.json
python doi_normalizasyon_duyarlilik.py   # normalize_doi() uygulanmış gruplarla aynı CatBoost'un duyarlılık koşusu (~40 sn) -> outputs/robustness/doi_normalizasyon_duyarlilik.json
python kontamine_test_maesi.py           # sınır aşan yayınların holdout-test kayıtlarında hata analizi (~15 sn) -> outputs/robustness/kontamine_test_maesi.json
```
Bulgu özeti (v0.4.0): kanonik anahtarla kat/holdout sınırını aşan kayıt 0/41.485
(`outputs/robustness/doi_grup_dogrulama.json`). Ham anahtar (v0.3.x) duyarlılık katmanı: 44 yayın yazım
varyantıyla çift kayıtlıydı, 362 kayıt (%0,87) kat sınırını aşıyordu; GroupKFold R² ham 0,413 ± 0,006 /
kanonik 0,410 ± 0,016 (`doi_normalizasyon_duyarlilik.json`); ham koşuda sınır aşan holdout kayıtlarında ek
skor şişmesi izi yoktu (`kontamine_test_maesi.json`; kanonik anahtarla boş küme). Ana sonuçlar kanonik
gruplamayla raporlanır (tez Bölüm 3.8, 5.7).

## Testler
```bash
pytest -q     # 76 test; ham veri ve boosting kütüphaneleri gerekmez (sentetik veri ve sürüm kontrolündeki çıktılar)
```
CI (`.github/workflows/ci.yml`) her push/PR'da testleri **Python 3.10, 3.13 ve 3.14** üzerinde koşar;
güncel durum yukarıdaki CI rozetinde görünür. Kapsam: kompozisyon dönüşümü, özellik inşası
(medyan+bayrak, top-N one-hot), şema/sızıntı kontrolü, DOI-grup ayrım ayrıklığı, veri temizleme
nedenleri ve sınır dahilliği, aday uzayı kodlama sözleşmesi (756) ve **uçtan uca duman testi**
(temizleme → vektörleştirme → özellik → grup-güvenli eğitim/tahmin → koşu-manifesti;
`tests/test_smoke_pipeline.py`). v0.4.3 ile üç grup test daha eklenmiştir:

- **Sayı üreten işlevler** (`tests/test_doi.py`, `tests/test_hat_islevleri.py`): kanonik DOI anahtarı, zenginleştirme
  ve kazanç eğrisi, conformal yüzdelik, DOI-grup CV ve ızgara araması, model seçimindeki geri düşüş uyarıları.
- **Tezin başlık sayıları** (`tests/test_arsiv_sayilari.py`): holdout ölçütleri, tarama faydası, conformal yarı
  genişlikler ve aday tavanları sürüm kontrolündeki tahminlerden yeniden hesaplanır; CV ve deney değerleri arşiv
  tablolarından okunur; koşu-manifestlerindeki SHA-256 değerleri depodaki dosyalarla karşılaştırılır.
- **Depo kuralları** (`tests/test_depo_sozlesmesi.py`): DOI normalleştirme tek yerde tanımlıdır, DOI'si eksik kayıtların
  etiketi tektir, bölmeler `validation/splits.py` üzerinden yapılır, iki koşturucu depodaki bütün betikleri kapsar,
  sürüm numarası bütün belgelerde aynıdır.

**Kapsam ayrımı:** CI, paket modüllerinin birlikte çalıştığını hafif bağımlılık kümesiyle ve
eski/yeni Python sürümleriyle doğrular; tezde raporlanan sayılar ise "Tam çalışma ortamı"
bölümündeki lock ortamında, 41.485 kayıtlık gerçek koşuyla üretilmiştir. CI rozeti bu tam
koşuyu değil, uyumluluğu kanıtlar.

## Klasör yapısı
- `config.yaml` — tüm parametreler (seed, kolonlar, temizleme eşikleri)
- `src/perovskite_ml/` — paket (data, features, models, validation, explain, candidates, simulation, utils)
- `scripts/` — sırayla çalışan aşama çalıştırıcıları
- `tests/` — birim testler
- `data/`, `outputs/` — üretilen içerik (varsayılan git-dışı; tezde atıf yapılan küçük sonuç dosyaları sürüm kontrolüne dahildir)

## Tam çalışma ortamı (tekrar üretilebilirlik)
Çalışmanın kaydedildiği ortam (run-manifest'ten):
Python 3.14.4, numpy 2.4.6, pandas 3.0.3, scikit-learn 1.8.0, scipy 1.17.1, xgboost 3.2.0, lightgbm 4.6.0, catboost 1.2.10, shap 0.51.0.
Kesin sürümler `requirements-lock.txt` dosyasında; ayrıca her koşu `outputs/manifests/` altına timestamp + seed + paket sürümlerini JSON olarak yazar.

**Not:** Ana hat (01–10) ile 11–18 ve 24–26 numaralı ek betiklerin çıktıları bu lock ortamında üretilmiştir. Tez v118 ek denetimleri (19–23) ikinci bir ortamda koşulmuştur (aşağıda; manifestlerde kayıtlı sürümleri `requirements-lock-ikinci-ortam.txt` dosyasındadır). `requirements.txt`
geniş uyumluluk için alt-sınır bildirir; birebir tekrar üretim için `requirements-lock.txt` kullanın.
Seed sabitleme aynı ortam içinde determinizmi garanti eder; farklı işletim sistemi / derleyici /
kütüphane sürümü kombinasyonlarında (özellikle boosting kütüphanelerinde) binde-bir düzeyinde
küçük sayısal farklar oluşabilir.

**Manifest commit notu:** v0.4.0 ile arşivlenmiş 15 koşu-manifestindeki (`outputs/manifests/` altındaki
13 dosya ile `outputs/pipeline_cv/manifest_14_pipeline_cv.json` ve
`outputs/ek_denetimler/manifest_15_ek_denetimler.json`) `git.commit` alanı `d6ce55f` (yeniden yazım sonrası karşılığı 6eba260) ve `dirty: true`
gösterir: çıktılar 10 Ağustos 2026'da (07:53–08:34 UTC), v0.4.0 commit'ine (f2bf182, 08:45 UTC) giren
değişikliklerle birlikte o commit oluşturulmadan hemen önce üretilmiş ve aynı commit'le eklenmiştir.
Aynı koşuya ait şu çıktılar ise sürüm kontrolüne **sonradan** alınmıştır; v0.4.0 etiketinde ve onun Zenodo
arşivinde (10.5281/zenodo.21870009) bulunmazlar; ana dalda ve v0.4.1 arşivinde bulunurlar:
- `manifest_stage17_gurultu_tabani_v2.json` ve `outputs/robustness/gurultu_tabani_v2.*` (betik 17) — 17 Ekim 2026 (e2fb870);
- `manifest_stage16_nested.json`, `manifest_stage18_group_conformal.json`, `outputs/nested/*` ve
  `outputs/conformal/group_conformal_*` (betik 16 ve 18), `outputs/candidates_full/primary_designation.json`
  ve `outputs/logs/removed_records_log.csv` — 9 Kasım 2026 (o güne dek `.gitignore`'daki `outputs/*` kuralına takılmışlardı).

v0.4.0'dan sonra eklenen kök denetim betikleri ve çıktıları da v0.4.0 arşivinde yoktur; ana dalda ve v0.4.1 arşivinde bulunur:
`aday_mimari_yigin_tutarliligi.py` ve `scripts/thesis_data_analysis.py --out` (17 Ekim 2026; Tablo 5.1'in
serbestlik derecesi düzeltmeli taban RMSE sütunu bu sürümden gelir) ile `isik_siddeti_denetimi.py`, `bandgap_kestirim_temeli.py`, `tarama_bootstrap.py`, `aday_izgara_destegi.py` ve `veri_baglam_denetimleri.py` (9 Kasım 2026).

Tez v118 ek denetimleri — `scripts/19_recete_grup_ve_taban.py`, `scripts/20_aday_model_duyarliligi.py`, `scripts/21_blok_shap.py`, `scripts/22_lab_grup_denetimi.py`, `scripts/23_deney_b_carpim.py` ve kök denetimi `tarama_yonu_denetimi.py` — özet çıktıları (`outputs/robustness/`) ve manifestleriyle (`outputs/manifests/manifest_stage19`–`23_*.json`) birlikte 10 Kasım 2026'da ana dala girmiştir. Bu betikler Python 3.13.18 ortamında koşulmuştur (numpy 2.5.4, pandas 3.1.1, scikit-learn 1.9.1, scipy 1.18.1, CatBoost 1.2.10, XGBoost 3.2.0, LightGBM 4.6.0, SHAP 0.51.0); bu ortamda DOI-grup CV taban çizgisi R² = 0,412 ± 0,013'tür (tezde raporlanan 0,410 ± 0,016'dan farkın tamamı kat atamasından gelir; bkz. "Kat atamaları"). Manifestlerin `git.commit` alanı, betikler henüz commit'lenmemişken çalışılan ağacın üst commit'ini (`438c2c4`, `dirty: true`) gösterir. Kat dışı tahmin dosyası `outputs/robustness/d0_oof_tahminler.csv` (~1,6 MB) sürüm kontrolüne alınmaz; `scripts/19_recete_grup_ve_taban.py` ile yeniden üretilir. Aynı gün eklenen `birincil_r2_bootstrap.py` (holdout R², MAE ve RMSE için DOI-kümeli %95 aralıkları) model yeniden eğitmez: sürüm kontrolündeki holdout tahminlerini (`outputs/v4/best_model_holdout_predictions.csv`) kullandığı için değerleri ortam farkından etkilenmez ve nokta değeri tezdeki 0,394 ile birebir örtüşür.

Tez v127 ek denetimleri — `scripts/24_tarama_tabanlari.py`, `scripts/25_deney_a_tohum_duyarliligi.py` ve kök denetimi `alan_doluluk_denetimi.py` — özet çıktıları (`outputs/robustness/tarama_tabanlari.json`, `deney_a_tohum_duyarliligi.json` ve `.csv`, `alan_doluluk_denetimi.json`) ve manifestleriyle (`outputs/manifests/manifest_stage24_tarama_tabanlari.json`, `manifest_stage25_deney_a_tohum.json`, `manifest_alan_doluluk_denetimi.json`) birlikte 23 Kasım 2026'da ana dala girmiştir (manifestlerdeki zaman damgaları UTC'dir: 22 Kasım 2026, 23:22–23:23). Bu betikler Python 3.14.4 ortamında koşulmuştur (NumPy 2.4.6, pandas 3.0.3, scikit-learn 1.8.0, SciPy 1.17.1, CatBoost 1.2.10). Manifestlerin `git.commit` alanı, betikler henüz commit'lenmemişken çalışılan ağacın üst commit'ini (`cd64fda`, `dirty: true`) gösterir. O tarihte kök denetimleri arasında koşu manifesti yazan tek betik `alan_doluluk_denetimi.py` idi; tez v136 ve v138 ek denetimleri ile `yinelenen_cihaz_denetimi.py` (v0.4.3) de manifest yazar.

Tez v129 ek denetimi — `scripts/26_alinmayan_alan_katkisi.py` — çıktıları (`outputs/robustness/alinmayan_alan_katkisi.json` ve `.csv`) ve manifestiyle (`outputs/manifests/manifest_stage26_alinmayan_alan_katkisi.json`) birlikte 23 Kasım 2026'da eklenmiştir. Betik Python 3.14.4 ortamında koşulmuştur (NumPy 2.4.6, pandas 3.0.3, scikit-learn 1.8.0, SciPy 1.17.1, CatBoost 1.2.10). Manifestin `git.commit` alanı, betik henüz commit'lenmemişken çalışılan ağacın üst commit'ini (`48c648f`, `dirty: true`) gösterir. Bu bir duyarlılık analizidir; birincil model ve 77 özellik değişmez. Betik iki denetim yapar ve tutmazsa durur: ham ve model-hazır tablolar aynı sıradadır (41.485 satır); 77 özellikli taban varyantı arşivdeki CatBoost satırını (`outputs/v4/model_comparison_groupkfold.csv`; R² 0,4101) aynen verir.

Kat ataması kaydı (12 Kasım 2026): `kat_atamalari/` (13 arşiv yapılandırmasının kat ataması; on üçüncüsü ve kayıtların arşiv ortamındaki teyidi aynı gün eklenmiştir; bkz. "Kat atamaları"), `src/perovskite_ml/validation/splits.py` içindeki kayıt/kararlı atama mekanizması ve kök denetimi `kat_atamasi_denetimi.py` eklenmiştir. Çekirdek ve ek doğrulama betikleri (`scripts/04`, `13`, `14`, `16`) ile `doi_normalizasyon_duyarlilik.py` artık `GroupKFold`'u doğrudan çağırmaz; tez v118 denetimleri kararlı atamayı açıkça ister. Raporlanan hiçbir sayı değişmemiştir: `scripts/04` ikinci ortamda (scikit-learn 1.9.1) kayıtlı atamayla `outputs/v4/validation_experiments.csv` dosyasını bayt düzeyinde aynen üretir. `tarama_yonu_denetimi.py` çıktısına kat skorları ve taban–kovaryat eşleştirilmiş karşılaştırması eklenmiştir (eski alanlar aynıdır). `kat_atamasi_denetimi.py` Python 3.13.18 ortamında koşulmuştur; HistGBM kat skorları scikit-learn sürümüne duyarlı olduğundan CatBoost–HistGBM eşleştirilmiş farkı arşivde 0,0024 (5/5 kat, p = 0,006), bu ortamda 0,0013'tür (4/5 kat, p = 0,24).

**Sürüm v0.4.1 (23 Kasım 2026):** Bu sürüm, v0.4.0'dan sonra ana dala giren ve yukarıda sayılan eklerin tamamını tek bir etikette ve Zenodo arşivinde toplar: sürüm kontrolüne sonradan alınan betik 16–18 çıktıları, kök denetim betikleri ve çıktıları, tez v118, v127 ve v129 ek denetimleri (`scripts/19`–`26`), kat ataması kayıtları (`kat_atamalari/`), `scripts/tez_sekilleri_ek.py` ve yeniden üretilen tez şekilleri. Ana hat (01–18) bu sürüm için yeniden koşulmamıştır; 10 Ağustos 2026 koşusunun çıktıları ve manifestleri olduğu gibi durur ve tezde raporlanan değerler (CV R² 0,410 ± 0,016; holdout R² 0,394) değişmemiştir. Sürüme özgü DOI Zenodo kaydında yazılıdır; tüm sürümleri kapsayan DOI (10.5281/zenodo.20829027) en yeni sürüme çözülür.

**Kök denetimlerin lock ortamında yeniden üretimi (23 Kasım 2026):** Kök denetim betikleri koşu-manifesti yazmaz (istisnalar: `alan_doluluk_denetimi.py`, sonradan eklenen tez v136 ve v138 ek denetimleri ve `yinelenen_cihaz_denetimi.py`). `run_thesis_audits.py` 23 Kasım 2026'da lock ortamında (Python 3.14.4) baştan sona koşulmuştur; o günkü listede 20 betik vardı (`alan_doluluk_denetimi.py` listeye sonradan girmiştir). 20 betiğin 20'si hatasız bitmiş, 19'unun sürüm kontrolündeki çıktıları depodaki hâlleriyle aynı içerikle yeniden üretilmiştir (git karşılaştırması). Tek fark `outputs/robustness/kat_atamasi_denetimi.json` dosyasındadır: depodaki hâli ikinci ortamda (Python 3.13.18, scikit-learn 1.9.1) üretilmiştir; dosyanın ortam alanları ile bu ortamın `GroupKFold` atamasına ve HistGBM'ine bağlı alanları ortama göre değişir. Yeniden üretilen çıktılar depoya yazılmamıştır; depodaki dosyalar ilk koşulara aittir.

**Manifest özetleri ve satır sonları:** Koşu-manifestlerindeki `output_hashes` alanı, çıktı dosyasının koşu anında diskteki baytlarından hesaplanır. Koşular Windows'ta yapılmıştır ve metin çıktıları (CSV, JSON) çalışma ağacında CRLF satır sonu taşır; depo aynı dosyaları LF ile saklar. v0.4.1'deki 27 manifestte kayıtlı 33 özetin 25'i dosyanın CRLF'li hâline aittir: Linux/macOS klonunda ve GitHub/Zenodo zip arşivinde bu özetler, dosyanın satır sonları CRLF'ye çevrildikten sonra tutar. 23 Kasım 2026 tarihli dört manifestteki 6 özet LF'li hâle aittir ve doğrudan tutar. Kalan 2 özet depoda tutulmayan veri dosyalarına aittir (`data/processed/cleaned_dataset.csv`, `model_ready_dataset.csv`). 09, 10 ve 14 numaralı betiklerin manifestlerinde özet yoktur (sonraki koşuda yazılır). v0.4.2 üç manifest ekler (`manifest_aday_katman_denetimli_liste.json`, `manifest_doi_eksik_alt_kume_olcutleri.json`, `manifest_ref_id_denetimi.json`); bu koşular Linux'ta yapılmıştır ve manifestlerdeki 9 özet dosyaların LF'li hâline aittir, doğrudan tutar. v0.4.2'de toplam 30 manifest ve 42 özet vardır. v0.4.3 bir manifest ekler (`manifest_yinelenen_cihaz_denetimi.json`); koşu Windows'ta yapılmıştır, ama betik çıktılarını LF satır sonuyla yazar ve 2 özet doğrudan tutar. v0.4.3'te toplam 31 manifest ve 44 özet vardır; depoda tutulan dosyalara ait 42 özet her push'ta `tests/test_arsiv_sayilari.py` ile denetlenir. CRLF'li özeti hesaplamak için:
```bash
python -c "import hashlib,sys; b=open(sys.argv[1],'rb').read().replace(b'\r\n',b'\n').replace(b'\n',b'\r\n'); print(hashlib.sha256(b).hexdigest())" outputs/v4/model_comparison_holdout.csv
```

Tez v136 ek denetimleri — kök denetimleri `aday_katman_denetimli_liste.py` ve `doi_eksik_alt_kume_olcutleri.py` — çıktıları (`outputs/candidates_full/triple_katman_denetimi.csv`, `candidates_katman_bayraklari.csv`, `candidates_compat_N5_katman.csv`, `top30_compat_N5_katman.csv`, `primary_designation_katman.json`; `outputs/robustness/aday_katman_denetimli_liste.json`, `aday_katman_celisen_kayitlar.csv`, `doi_eksik_alt_kume_olcutleri.json`) ve manifestleriyle (`outputs/manifests/manifest_aday_katman_denetimli_liste.json`, `manifest_doi_eksik_alt_kume_olcutleri.json`) birlikte 14 Aralık 2026'da eklenmiştir (manifestlerdeki zaman damgaları UTC'dir: 13 Aralık 2026, 23:23). Betikler Python 3.13.18 ortamında, Linux'ta koşulmuştur (NumPy 2.5.3, pandas 3.0.5, scikit-learn 1.9.1, SciPy 1.18.1; boosting kütüphaneleri kurulu değildir). Model eğitilmez: aday puanları ve test tahminleri sürüm kontrolündeki dosyalardan okunur, bu yüzden değerler ortam farkından etkilenmez. Manifestlerin `git.commit` alanı, betikler henüz commit'lenmemişken çalışılan ağacın üst commit'ini (`4f63e50`, `dirty: true`) gösterir; özetleri dosyaların LF satır sonlu hâline aittir ve doğrudan tutar. Birincil aday listesinin ataması değişmiştir. v0.4.0–v0.4.1 listesi (`candidates_compat_N5.csv`, 504 aday; `primary_designation.json`) bir (mimari, ETL, HTL) üçlüsünün desteğini eğitim bölmesindeki kayıt sayısıyla, yani mimari etiketine göre sayar. Üç üçlüde bu kayıtların yığın dizilimi etiketle çelişir: `pin / SnO2_np / Spiro_MeOTAD` (10 kaydın 10'u), `pin / TiO2_c___TiO2_mp / Spiro_MeOTAD` (15 kaydın 15'i) ve `nip / PCBM_60 / PEDOT_PSS` (39 kaydın 38'i). Yeni listede destek, yığın dizilimi mimari etiketiyle uyumlu eğitim kayıtlarından sayılır ve aynı ölçüt 18 üçlünün hepsine uygulanır (en az 5 uyumlu kayıt): 9 üçlü, 378 aday (`candidates_compat_N5_katman.csv`; atama `primary_designation_katman.json`). Yalnızca ilk iki üçlü çıkarılırsa 420 aday kalır; çeşitlendirilmiş ilk 30 iki kuralda aynıdır. Liste, v0.4.1 listesinin sonuçları görüldükten sonra düzeltilmiştir; v0.4.0–v0.4.1 listesi arşivde değişmeden durur ve "önceki birincil liste"dir. CatBoost puanları ve tezin başlık sayıları (CV R² 0,410 ± 0,016; holdout R² 0,394; 756 aday; filtresiz tavan 17,95; birincil liste tavanı 17,93) değişmemiştir. `doi_eksik_alt_kume_olcutleri.py`, DOI'si eksik 201 kaydın tamamının düştüğü test kümesinde üç alt kümenin ölçütlerini sürüm kontrolündeki holdout tahminlerinden (`outputs/v4/best_model_holdout_predictions.csv`) hesaplar.

Tez v138 ek denetimi — kök denetimi `ref_id_denetimi.py` — çıktısı (`outputs/robustness/ref_id_denetimi.json`) ve manifestiyle (`outputs/manifests/manifest_ref_id_denetimi.json`) birlikte 14 Aralık 2026'da eklenmiştir (manifestteki zaman damgası UTC'dir: 14 Aralık 2026, 01:34). Betik Python 3.13.18 ortamında, Linux'ta koşulmuştur (NumPy 2.5.3, pandas 3.0.5). Model eğitilmez: değerler ham dosyadan sayılır ve ortam farkından etkilenmez; ham dosyanın özeti `manifest_alan_doluluk_denetimi.json` içindeki girdi özetiyle aynıdır. Manifestin `git.commit` alanı, betik henüz commit'lenmemişken çalışılan ağacın üst commit'ini (`46044e9`, `dirty: true`) gösterir. Ham dosyada `Ref_ID` kolonu 43.398 kayıtta 43.398 ayrı değer taşır (temiz kümede 41.485 kayıtta 41.485). Yayın kimliği `Ref_DOI_number` alanındadır: ham dosyada 43.112 kayıtta dolu, 7.454 kanonik DOI; bir yayının kayıt sayısı medyan 4, en çok 127'dir. `Ref_ID` grup anahtarı yapılırsa her kayıt tek başına bir grup olur. Hattın grup anahtarı kanonik `Ref_DOI_number`'dır (temiz kümede 7.353 grup). Sayım bu deponun ham dosyasına aittir; grup anahtarını `Ref_ID` olarak bildiren bir çalışmanın (tez Tablo 2.1: Gholamrezaei Sarvelat vd., 2026) anahtarı nasıl kurduğunu göstermez.

**Sürüm v0.4.2 (15 Aralık 2026):** Bu sürüm yeni bir hat koşusu değildir. v0.4.1'e, yukarıda sayılan tez v136 ve v138 ek denetimlerini ekler: üç kök denetim betiği (`aday_katman_denetimli_liste.py`, `doi_eksik_alt_kume_olcutleri.py`, `ref_id_denetimi.py`), çıktıları ve manifestleri, katman sırası denetimli birincil aday ataması (`primary_designation_katman.json`; 378 aday), bir test dosyası (toplam 41 test) ve belge düzeltmeleri. Ana hat (01–18) ve ek betikler (19–26) bu sürüm için yeniden koşulmamıştır; model, CatBoost aday puanları ve tezde raporlanan değerler (CV R² 0,410 ± 0,016; holdout R² 0,394) değişmemiştir. v0.4.0–v0.4.1 birincil listesi (`candidates_compat_N5.csv`, 504 aday; `primary_designation.json`) arşivde değişmeden durur. Sürüme özgü DOI Zenodo kaydında yazılıdır; tüm sürümleri kapsayan DOI (10.5281/zenodo.20829027) en yeni sürüme çözülür.

**Sürüm v0.4.3 (16 Aralık 2026):** Bu sürüm modeli, aday listelerini ve tezde raporlanan değerleri değiştirmez (CV R² 0,410 ± 0,016; holdout R² 0,394; 756 aday; birincil liste 378 aday); sürüm kontrolündeki çıktılar, "Küçük ekler" maddesindeki iki betiğinki dışında ilk koşularına aittir. Kodu sadeleştirir, testleri genişletir ve bir kök denetimi ekler:
- **Ortak işlevler:** DOI normalleştirme, kat ve holdout bölmesi betiklerde yinelenmez; `src/perovskite_ml/utils/doi.py` ve `src/perovskite_ml/validation/splits.py` dosyalarından gelir. DOI'si olmayan kayıtların etiketi ve rastgelelik tohumu bütün betiklerde aynıdır.
- **Uyarılar:** 3. adımın seçtiği model kurulu değilse ya da aday uzayındaki bir sütun modelin özellikleri arasında yoksa, önceden sessiz geçen geri düşüş artık uyarı verir.
- **Hat koşturucusu:** `run_all.py --all`, sürüm kontrolündeki hat çıktılarının tamamını üretir (30 betik). Ham dosyadaki yayın listesini üreten `scripts/ham_veri_doi_manifesti.py` eklenmiştir.
- **Yinelenen cihazlar:** kök denetimi `yinelenen_cihaz_denetimi.py`, ölçümleri ve yığını birebir aynı olup farklı yayınlarda yer alan kayıtları sayar ve holdout ölçütlerine etkilerini hesaplar (tez Bölüm 5.7).
- **Küçük ekler:** `aday_esik_duyarliligi.py` çeşitlendirilmiş ilk 30 örtüşmesini de yazar. `thesis_data_analysis.py` yayın başına ortalama kayıt sayısını yalnızca DOI'si olan 41.284 kayıttan hesaplar (5,62; önceki 5,64, DOI'si olmayan 201 kaydı da paya katıyordu).
- **Testler:** 41 testten 76 teste çıkılmıştır.

Sürüme özgü DOI Zenodo kaydında yazılıdır; tüm sürümleri kapsayan DOI (10.5281/zenodo.20829027) en yeni sürüme çözülür.

**Hattın ham veriden yeniden koşusu (16 Aralık 2026):** v0.4.3'ün kodu lock ortamında (Python 3.14.4, Windows) ham CSV'den ve boş bir `outputs/` klasöründen başlanarak baştan sona koşulmuştur: `run_all.py --all` (30 betik; kayıtlı kat atamaları `PEROVSKITE_KAT_DOGRULA=1` ile denetlenerek) ve `run_thesis_audits.py` (25 betik). 55 betiğin tamamı hatasız ve uyarısız bitmiş, sürüm kontrolündeki 143 çıktının tamamı üretilmiştir. Üretilen dosyalar depoya yazılmamış, depodakilerle karşılaştırılmıştır:
- **CSV, JSON ve metin çıktıları (94 dosya):** 85'i aynı içeriktedir. Farklı çıkan 9 dosya aşağıdaki tablodadır.
- **Görseller (18 dosya):** 15'i bayt düzeyinde aynıdır (5'i lock ortamındaki matplotlib 3.10.9 ile, 10'u depodaki hâllerini çizen matplotlib 3.11.2 ile). Kalan üç SHAP görselinde değerler aynıdır; yerleşim ve noktaların dikey saçılımı farklıdır.
- **Koşu-manifestleri (31 dosya):** her koşuda değişen zaman, commit, sürüm ve dosya özeti alanları dışında iki fark vardır. 09, 10 ve 14 numaralı betikler artık çıktı listesini de yazar. Betik 20'nin kaydettiği ortalama aday tavanı değişmiştir (tablonun ilk satırı).

| Farklı çıkan dosya (`outputs/` altında) | Neden | Ne değişiyor |
|---|---|---|
| `robustness/aday_tahminleri_4model.csv`, `aday_model_duyarliligi.json`, `aday_model_ortalamasi_ilk30.csv` | Betik 20'nin depodaki çıktıları ikinci ortama aittir; HistGBM ve XGBoost aday puanları ortama duyarlıdır | CatBoost ve LightGBM puanları 756 adayın hepsinde aynıdır. CatBoost'un filtresiz ilk 30 adayından 19–21'i öteki modellerin listesinde de yer alır (depoda 20–23). Filtresiz tavan 17,95–18,66 (depoda 17,95–18,74), dört model ortalamasında 18,32 (depoda 18,29) |
| `robustness/aday_katman_denetimli_liste.json`, `candidates_full/candidates_katman_bayraklari.csv`, `candidates_full/top30_compat_N5_katman.csv` | Betik 20'nin aday puanlarını okur | Birincil listenin adayları ve sırası aynıdır. Çeşitlendirilmiş ilk 10 adayın (tez Tablo 4.8) dört model ortalamaları 0,1 puandan az değişir. Dört modelin ilk 10'unda ortak aday 8 yerine 7'dir (yedisi de önceki sekizin içindedir), ilk 30'unda 18 yerine 20'dir |
| `robustness/kat_atamasi_denetimi.json` | Depodaki çıktı ikinci ortama aittir | Ortam alanları, o ortamın `GroupKFold` ataması ve HistGBM kat değerleri |
| `nested/nested_results.json` | Koşu süresi | `elapsed_sec` |
| `v4/model_comparison_groupkfold.csv` | Kayan nokta yuvarlaması | Random Forest satırında R² ortalaması ve standart sapması 10⁻¹⁶ düzeyinde |

Not: Depo geçmişi 17 Ekim 2026'da yalnızca commit üst verisi (yazar kimliği, mesaj sonundaki araç satırları) için yeniden yazılmıştır; ağaç içerikleri ve dosya özetleri değişmemiştir. Manifestler yeniden yazımdan önceki commit kimliğini (d6ce55f) kaydeder; bunun yeni karşılığı 6eba260, tezin atıf yaptığı v0.4.0 sürümünün eski kimliği f65ed93, yeni kimliği f2bf182'dir.

Not: v0.4.2'nin sekiz commit'i 15 Aralık 2026'da, etiket atılmadan önce, yalnızca commit üst verisi (bulut oturumunun committer kimliği) için yeniden yazılmıştır. Yazar alanı, ileti, tarih, ağaç içerikleri ve dosya özetleri değişmemiştir. `manifest_ref_id_denetimi.json` dosyasının kaydettiği `46044e9` kimliğinin yeni karşılığı `65a2c18` commit'idir. GitHub'daki PR 1'in son commit'i (`aba6fb0`, CI koşu 61) yeniden yazımdan sonra `697630f` commit'ine karşılık gelir.

## Lisans ve atıf

Bu deponun **MIT lisansı yalnızca kodu kapsar**. Perovskite Database verisi kendi
lisansına tabidir (**CC BY 4.0** — atıf zorunlu: Jacobsson vd., 2022, *Nature Energy*;
ayrıntı: [DATA_CARD.md](DATA_CARD.md)). Ham veri bu depoda yeniden dağıtılmaz.
Bu çalışmaya atıf için `CITATION.cff` dosyasına bakın.

## Yazılım mühendisliği katmanları
- **Veri-doğrulama / şema** (`validation/schema.py`): hat çalışmadan önce veri sözleşmesini denetler; **model-ready içinde ölçüm-sonrası (sızıntı) kolonu kalmışsa hattı durdurur** (Breck vd., 2019 operasyonel hâli).
- **Run-manifest** (`utils/manifest.py`): her aşama için timestamp, seed, paket sürümleri, satır/özellik sayıları ve çıktı listesini JSON olarak yazar (Sculley vd., 2015 — provenans/tekrar üretilebilirlik).
- **Testler** (`tests/`): kompozisyon vektörizasyonu, özellik inşası, **şema/sızıntı kontrolü**, **DOI-grup ayrım ayrıklığı**, **aday uzayı sayısı (756)**, **tezin başlık sayıları**, **depo kuralları**.
- **Paketleme**: `pyproject.toml` (`pip install -e .`, `pytest`).
