# Veri Kartı — Perovskite Database Anlık Görüntüsü

*Biçim: Gebru vd. (2021) "Datasheets for Datasets" uyarlaması.*
*Son güncelleme: Aralık 2026 (v0.4.3; veri anlık görüntüsü ve kanonik DOI gruplaması v0.4.0'daki gibidir, değişmemiştir) · İsmailTopçam_Tez_2026 ile uyumlu.*

## Kaynak ve lisans

- **Kaynak:** The Perovskite Database Project — <https://www.perovskitedatabase.com>
  (Jacobsson, T. J., vd. (2022). An open-access database and analysis tool for
  perovskite solar cells based on the FAIR data principles. *Nature Energy*, 7, 107–115.
  DOI: 10.1038/s41560-021-00941-3)
- **Veri lisansı:** CC BY 4.0 — kullanım ve türetme serbesttir, **atıf zorunludur**.
- **Yeniden dağıtım kararı:** ham CSV bu depoda yeniden dağıtılmaz (`.gitignore`);
  kullanıcı özgün kaynaktan indirir, README'deki SHA-256 ile doğrular. Web
  uygulamasında gösterilen kayıt-düzeyi alanlar CC BY 4.0 atfıyla sunulur.
- **Önemli ayrım:** bu deponun MIT lisansı **yalnızca kodu** kapsar; veri kümesinin
  lisans ve kullanım koşullarını kapsamaz.

## Anlık görüntü kimliği

| Alan | Değer |
|---|---|
| Boyut | 43.398 kayıt × 410 kolon (~87 MB) |
| SHA-256 | `da66a634e9106e58ce4d012558d468bc2f19b95987f149fb9c5d208d363ea67a` |
| Not | Veri tabanı yaşayan bir kaynaktır; farklı bir anlık görüntü kayıt sayılarını ve türetilen tüm sonuçları değiştirebilir. Tezdeki her sayı yukarıdaki görüntüye aittir. |

## Temizleme kararları (tez Bölüm 3.4; kayıt-düzeyi log: `outputs/logs/removed_records_log.csv`)

| Neden | Kayıt |
|---|---|
| PCE sayısal değil / eksik | 1.002 |
| Modül kaydı (tek hücre değil) | 344 |
| Katsayı sayısal değil | 291 |
| İyon–katsayı sayısı uyuşmuyor | 141 |
| İyon/katsayı bilgisi eksik | 130 |
| PCE aralık dışı (0–35; sınırlar dâhil) | 5 |
| **Toplam elenen** | **1.913** → temiz küme **41.485** |

## Eksiklik ve doldurma (medyan + eksiklik bayrağı)

- Band gap: %23,9 · Tavlama süresi: %11,5 · Tavlama sıcaklığı: %8,9.
- Doldurma istatistikleri kat-değişmezidir (band gap medyanı 5 katın 5'inde 1,6 eV — tez Bölüm 3.7/4.9 çevresi, `outputs/robustness/fold_invariance.csv`).

## Bilinen aykırılıklar ve tuhaflıklar

- **PCE > 30 olan 8 kayıt** (4 yayından; sertifikasız; medyan alan 0,1 cm²): düşük
  ışık şiddetinde, iç mekân aydınlatması altında ölçülmüştür (0,03–0,31 mW/cm²;
  floresan lamba ya da beyaz LED). Ölçüm hatası değildir; standart test koşulunun
  dışındadır (tez Bölüm 3.4; `isik_siddeti_denetimi.py`). Yığın dizilimlerinde tandem
  izi yoktur (`pce30_ustu_stack_incelemesi.py`). Dışlanmaları ana sonucu değiştirmez
  (tez Bölüm 4.2).
- **DOI anahtarı (v0.4.0'da çözüldü):** grup anahtarı kanonik DOI'dir (küçük harf,
  ön ek/sondaki noktalama temizliği). v0.3.x ham anahtarında 44 yayın büyük/küçük-harf
  varyantıyla çift kayıtlıydı (362 kayıt, %0,87 kat-sınırı aşımı; tez Bölüm 5.7);
  kanonik anahtarla kat/holdout sınırını aşan kayıt 0/41.485
  (`outputs/robustness/doi_grup_dogrulama.json`). Ham-anahtar davranışı duyarlılık
  katmanında korunur (`outputs/robustness/doi_normalizasyon_duyarlilik.json`:
  raw_groups 7.397 / normalized_groups 7.353).
- **Farklı yayınlarda yinelenen cihazlar:** temiz kümede PCE, Voc, Jsc, FF ve yığın dizilimi birebir
  aynı olup en az iki ayrı DOI'de yer alan 118 değer demeti (243 kayıt, 141 yayın) vardır; 75'inde baş
  yazar da aynıdır. Kanonik DOI bu kayıtları ayrı gruplara koyar: 49 holdout kaydının eğitimde eşi
  bulunur (%0,6). Aynı değerler aynı cihazı kanıtlamaz; başarıma etkisi ihmal edilebilir düzeydedir
  (`yinelenen_cihaz_denetimi.py`; `outputs/robustness/yinelenen_cihaz_denetimi.json`).
- **Çözücü 'unknown' / 'Unknown':** boş bırakılan 279 kayıt ile 'Unknown' yazılmış
  1.044 kayıt iki ayrı kategoridir — belgelenmiş bilinçli karar (tez Bölüm 5.7).

## Temsil yanlılıkları (modelin öğrendiği dağılım)

- Yayın başına kayıt sağa çarpık: medyan 4, p95 14, maks 127; DOI'siz 201 kayıt tek
  yapay grupta (7.353 grup: 7.352 kanonik DOI + 1 bilinmeyen-DOI grubu) — DOI-grup-güvenli bölmenin gerekçesi.
- Cihaz yığını yoğunlaşması: n-i-p mimari, TiO₂ tabanlı ETL ve Spiro-MeOTAD baskın;
  HTL-free 2.494 kayıt (645 yayın; medyan PCE 8,0 — genel 12,77).
- Tek-eklemli rejim baskın; gözlemli band gap p95 = 1,75 eV, ≥1,70 eV payı %6,2.
- Özdeş reçeteler yayınlar arasında ~2,6–3,0 puanlık PCE saçılımı taşır (etiket
  gürültüsü; tez Tablo 5.1) — her modelin pratik başarım tavanını sınırlar.

## Bağlantılar

- Model kartı: [MODEL_CARD.md](MODEL_CARD.md)
- Etkileşimli keşif: <https://tez.ismailtopcam.dev> (Veri Hattı ve DOI Gezgini sayfaları)
