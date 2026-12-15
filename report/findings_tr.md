# Rapor ve slaytlar için bulgular

Teknik rapor ve slaytlar için gereken her şey burada: ne yaptık, bütün
rakamlar, hangi grafik nereye konacak ve dürüstçe söylememiz gerekenler.
Bütün rakamlar `results/` klasöründeki dosyalardan geliyor; her rakamın
yanında dosyası yazıyor. (İngilizce sürümü: `report/findings.md`.)

**Bütün sonuçlar aşama 1'e ait:** 5 ESSA günü (eğitim 09-01, 02, 03;
doğrulama 09-06; test 09-07) ve bir günlük Marmara kaydı. Aşama 2 (28 gün)
çalıştırılmadı. Raporda ve slaytlarda her rakamın yanına "aşama 1" yazın.

Her adımın ayrıntılı geçmişi, başarısız denemeler dahil, `PROGRESS.md`
dosyasında (en yeni kayıt en üstte, İngilizce).

Kısaltmalar: **FAR** = yanlış alarm oranı (false alarm rate). **AE** =
autoencoder. **cumres** = birikimli residual girdisi (bölüm 4.3).

---

## 1. Araştırma sorusu ve kısa cevap

**Soru.** Bir LSTM autoencoder'ın yakalayabildiği en yavaş konum sapması
nedir ve alarm vermesi kaç saniye sürer?

**Kısa cevap (aşama 1, test günü 09-07):**

- *Simple saldırı* (sadece konum kayıyor): birikimli dead reckoning
  residual'ı üzerinde çalışan LSTM autoencoder, **2 m/s'lik sapmayı
  uçuşların %99,7'sinde, saldırı başladıktan medyan 280 s sonra**
  yakalıyor; yanlış alarm oranı %3,2. 1 m/s güvenilir şekilde yakalanmıyor
  (%10,5).
- Fizik baseline'ı (5 dakikalık residual toplamı) **aynı sınıra** ulaşıyor:
  2 m/s'de %99,4, medyan 270 s, yanlış alarm oranı %1,3. LSTM onunla aynı
  seviyede; onu geçmiyor.
- *Smart saldırı* (konum, hız ve yön tutarlı): **50 m/s'ye kadar hiçbir
  hızda hiçbir dedektör yakalayamıyor.** Yakalama oranı yanlış alarm
  oranına eşit.
- Ham hareket özellikleriyle çalışan LSTM autoencoder, 50 m/s'yi bile
  yanlış alarm oranının üstünde yakalayamadı.
  **Girdinin nasıl hazırlandığı, ağ seçiminden daha belirleyici çıktı.**
- Marmara'da (başka bölge, yeniden eğitim yok, aynı eşikler) yanlış alarm
  oranı %19,5'e (fizik toplamı) ve %38,1'e (LSTM) çıkıyor; görebildiğimiz
  kadarıyla bunun ana sebebi, Marmara trafiğinin üç kat daha sık dönmesi.

---

## 2. İlgili çalışmalar (planlama notlarından)

- arXiv 2510.08333: OpenSky verisinde xLSTM ve transformer karşılaştırması.
  Kademeli saldırıları tek bir sabit hızda ekliyor (mesaj başına 82 ft,
  1,9 knot ya da 1 derece). Biz ise sapma hızını tarayıp yakalamanın nerede
  bozulduğunu ölçüyoruz.
- Habler ve ark.: uçuş takip verisinde LSTM autoencoder.
- Chevrot ve ark. 2021, arXiv 2109.04247: denoising autoencoder.
- **"İlk" ya da "daha önce hiç yapılmamış" yazmayın.** Literatür taraması
  hızlı yapıldı. "Tek sabit hız kullanan [2510.08333]'ün aksine, biz
  ... tarıyoruz" gibi yazın.
- Bu açıklamalar planlama notlarımızdan geliyor. Kaynak göstermeden önce her
  makaleyi (yazarlar, yıl, saldırı hızları) kontrol edin.

---

## 3. Veri

### Kaynaklar

| Set | Kullanım | Kaynak |
|---|---|---|
| ESSA | eğitim / doğrulama / test | Zenodo 6379014 (Spinielli, CC BY 4.0), OpenSky durum vektörleri, Stockholm Arlanda'ya gelen ve giden uçuşlar, Eylül 2021, gün başına bir dosya |
| Marmara | başka bölgede test | OpenSky API'den canlı olarak bizim kaydettiğimiz veri (40-42 K, 27-31 D), yaklaşık 10 s'de bir sorgu, 2026-12-15'te tek ve kesintisiz oturum, 06:27-12:10 UTC (5,7 saat, 2.003 sorgu, en uzun boşluk 27 s), 113.561 satır |

### ESSA'yı incelerken bulduklarımız (`results/inspect/`)

- Her uçak için saniyede bir satır. 09-01'de 2,05 milyon satır ve 310
  uçuş var; aşama 1'deki beş günün her biri 1,76-2,11 milyon satır.
- Birimler havacılık birimleri: irtifa feet, hız knot, dikey hız ft/dk.
  API (Marmara) metre ve m/s veriyor, bu yüzden ESSA SI birimlerine
  çevriliyor.
- Uçuş kimliği icao24 + callsign + firstseen olmalı (sadece icao24 +
  callsign bazı uçuşları birleştiriyor: 09-01'de 310 yerine 295).
- Bütün satırların %18'i (yerdekiler dahil) bir önceki konumu tekrar
  ediyor (yeni mesaj gelmemiş).
- Sadece havalimanı çevresi değil, uçuşların tamamı var: Arlanda'ya medyan
  uzaklık 457 km, %99'luk değer yaklaşık 3900 km. Satırların %14'ü yerde.
- İrtifa hataları: 20 saniye içinde 11.887 -> 1.768 -> 11.887 m gibi tek
  noktalık hatalar; aynı anda dikey hız düz uçuş gösteriyor (ilk eğitim
  başarısız olduktan sonra bulundu, bkz. bölüm 7).

### Temizleme adımları (`src/preprocess.py`, tablo: `results/preprocess/summary.csv`)

İki kaynak da ortak sütunlara ve SI birimlerine çevrildikten sonra aynı
adımlardan geçiyor.

| Adım | Neden | 09-01'de kalan satır |
|---|---|---|
| ham | | 2.054.693 |
| yerdeki satırları at | taksiyi değil uçuşu modelliyoruz | 1.767.970 |
| eksik değerleri at | | 1.760.237 |
| -500..15.000 m dışındaki irtifayı, 350 m/s üstündeki hızı at | fiziksel olarak imkânsız | 1.759.877 |
| tekrarlanan konumları at (aynı konum zamanı; ESSA zamanı yüklenirken API'deki gibi tam saniyeye yuvarlanıyor) | yeni mesaj yok | 1.558.657 |
| 10 saniyede bir konum bırak | Marmara ile aynı zamanlama gürültüsü (Marmara ~10 s'de bir sorgulandı) | 168.506 |
| irtifa hatalarını at (5 noktalık medyandan 300 m'den fazla sapan) | tek noktalık hatalı irtifalar | 168.341 |
| konum sıçramalarını at (400 m/s'den hızlı görünen) | tek noktalık hatalı konumlar | 168.335 |
| 60 s'den uzun boşluklarda uçuşu böl, 10 s'lik ızgaraya interpole et, 5 dakikadan kısa parçaları at | modeller için düzenli girdi | 397 parça, 466.8 saat |
| önceki bölümde de görünen uçuşları at (gece yarısını aşanlar) | hiçbir uçuş iki bölümde olmasın | 4 test parçası atıldı |

Yön (track) sin/cos üzerinden interpole ediliyor (359° ile 1°'nin
ortalaması 180° değil 0° olmalı). Mesafeler WGS84 elipsoidi ve irtifa ile
hesaplanıyor: 6371 km'lik bir küreyle 09-01'deki ortalama uçuş yönü
residual'ı -0,60 m/s çıkıyor (uçuşların daha alçak olduğu Arlanda
çevresinde -0,35 m/s); bu, en yavaş sapmamız olan 1 m/s'ye yakın. WGS84 ile
0,01 m/s.

**Bölümlere göre sonuç:**

| Bölüm | Günler | Parça | Saat |
|---|---|---|---|
| Eğitim | 09-01, 02, 03 | 1.253 | 1.419,7 |
| Doğrulama | 09-06 | 400 | 465,7 |
| Test | 09-07 | 370 | 404,8 |
| Marmara | 2026-12-15 | 825 | 237,2 |

**Birimlerin doğru olduğunun kontrolü** (temizlenmiş veri, 09-01):
konumdan hesaplanan hız / raporlanan hız, medyan 1,000 (%1-99: 0,92-1,08);
konumdan hesaplanan yön ile raporlanan yön arasındaki fark, medyan 0,06°.

**Grafikler:** `results/preprocess/tracks_essa_20210901.png` (her gün için
bir tane ve `tracks_marmara.png`): temizlenmiş uçuşların haritası.

---

## 4. Yöntem

### 4.1 Günlere göre bölme

Eğitim, doğrulama ve test farklı günler; böylece bir uçuş asla iki bölüme
düşmüyor (pencere bazında bölmek veri sızıntısı yaratırdı). Ölçekleyici
sadece eğitim günlerinden hesaplanıyor. Eşikler ve model seçimi sadece
doğrulama gününü kullanıyor.

### 4.2 Saldırılar (`src/attacks.py`)

- Uçuş yönünün sağına doğru yanal sapma: 1, 2, 5, 10, 20 ve 50 m/s. Her
  10 s'lik adım hız x 10 m ekliyor (ilk adım yarısı kadar), yani kayma
  doğrusal büyüyor.
- **Simple:** sadece enlem/boylam değişiyor; raporlanan hız ve yön gerçek
  kalıyor. Konum ile hız birbirini tutmuyor.
- **Smart:** sapma hızı raporlanan hıza da ekleniyor; böylece konum, hız
  ve yön tamamen tutarlı (fiziksel olarak geçerli bir uçuş).
- Uygulama: konumlar adım adım metre cinsinden değiştiriliyor (adımın
  ortalama sapma hızı x 10 s) ve WGS84 elipsoidi üzerinde yeniden
  kuruluyor. İlk sürüm kendi içinde tutarlı değildi ve smart saldırıyı fizik
  kontrolüne sızdırıyordu; kod incelemesi bunu yakaladı (bkz. bölüm 7).
- Her test vakası: bir uçuştan 30 temiz nokta (5 dk) + 90 saldırılı nokta
  (15 dk); rastgele başlangıç (seed 0), her hız ve tür için aynı başlangıç;
  ayrıca aynı 20 dakikanın saldırısız bir kopyası. 313 test vakası (20
  dakikadan uzun uçuşlar).
- Kontrol: son kayma / (hız x saldırı süresi) medyan 0,985. 313 uçuşun
  21'inde 0,8'in altında (en düşük 0,10), çünkü uçak dönünce sapmanın yönü
  de onunla dönüyor. Grafik: `results/attacks/example.png`.

### 4.3 Dedektörler

Hepsi her nokta için, o noktada biten 30 noktalık (5 dk) pencereden bir
skor hesaplıyor.

| Dedektör | Öğreniyor mu? | Girdi | Skor |
|---|---|---|---|
| Fizik, tek adım | hayır | konum + raporlanan hız | son adımın dead reckoning residual'ı: \|konum değişimi - ortalama raporlanan hız x 10 s\| |
| Fizik, 5 dk toplamı | hayır | aynı | 5 dakikadaki 30 adım residual'ı vektör olarak toplanıyor, sonra uzunluğu |
| Dense AE, ham özellikler | evet | nokta başına 6 özellik: d_east, d_north, hız, yönün sin/cos'u, d_alt | pencerenin yeniden kurma MSE'si |
| LSTM AE, ham özellikler | evet | aynı | aynı |
| Dense AE, birikimli residual | evet | nokta başına 2 özellik: dead reckoning residual'ı, uçuş yönünde ve yana doğru olarak ayrılıyor (pencerenin son noktasındaki yöne göre), pencere başından itibaren kümülatif toplam | aynı |
| LSTM AE, birikimli residual | evet | aynı | aynı |

Hiçbir modele ham enlem/boylam verilmiyor; böylece Stockholm yakınında
eğitilen model Marmara'da da kullanılabiliyor.

**Neden LSTM:** sapma zamanla biriken bir şey. Birikimli residual'da sapma,
30 nokta boyunca düz yükselen bir çizgi. LSTM pencereyi zaman sırasıyla
okuyor ve bu şekli tanıyabiliyor; Dense AE ise sırasız 60 sayı görüyor.
Sonuçlar bunu doğruluyor: 2 m/s'de LSTM %99,7, Dense AE %9,6 yakalıyor
(aynı girdi, test günü).

**Mimariler (`src/models.py`):**

- Dense AE: pencereyi düzleştir -> Linear(hidden) -> ReLU -> Linear(latent)
  -> Linear(hidden) -> ReLU -> Linear(pencere x özellik).
- LSTM AE: LSTM encoder(hidden) -> son gizli durum -> Linear(latent) -> 30
  kez tekrarla -> LSTM decoder(hidden) -> Linear(özellik).

### 4.4 Hiperparametreler ve eğitim

| | Ham özellik turu (`src/train.py`) | Birikimli residual turu (`src/train_cumres.py`) |
|---|---|---|
| Pencere | 30 nokta (5 dk) | 30 nokta (5 dk) |
| Eğitim penceresi adımı (stride) | 5 (87.883 pencere) | 10 (44.229 pencere) |
| Doğrulama pencereleri (loss) | 31.294 | 15.745 |
| Loss / optimizer | MSE / Adam, lr 1e-3 | MSE / Adam, lr 1e-3 |
| Batch | 512 | 256 |
| Epoch | en fazla 40, early stopping patience 5 | 12 |
| Saklanan ağırlıklar | en iyi doğrulama loss'u | en iyi doğrulama loss'u |
| Denenen ayarlar | dense h128/z16, h256/z32; lstm h64/z16, h128/z32 | dense h64/z8, h128/z16; lstm h64/z8, h128/z16 |
| Seçim kuralı (sadece doğrulama) | en düşük doğrulama loss'u | 09-06'ya eklenen saldırılarda en yüksek ortalama yakalama oranı |
| Seçilen | dense h256/z32, lstm h128/z32 | dense h64/z8, lstm h64/z8 |
| Seed | 0 | 0 |

Temizlemeden kaçmış hata içeren 68 eğitim parçası (adım residual'ı > 1 km
ya da 10 s'de > 300 m irtifa değişimi) sadece eğitimden çıkarıldı;
doğrulama ve testte duruyorlar.

Ayarlar ve loss'lar: `results/models/settings.csv`,
`results/models_cumres/settings.csv`.

Seçim için doğrulama saldırı vakaları: aynı saldırılar 09-06'ya eklendi
(seed 1); 400 parçanın 353'ü yeterince uzun.

Donanım ve süre: bir NVIDIA RTX 3060 Laptop GPU (6 GB). Ayar başına eğitim
süresi: ham turda dense 13-14 s, LSTM 28-86 s; birikimli residual turunda
4-12 s.

**09-06'da seçim, birikimli residual** (`results/models_cumres/settings.csv`, `val_summary.csv`):

| Ayar | Parametre | Doğr. loss | Doğr. FAR | Ort. yakalama | Simple 2 m/s |
|---|---|---|---|---|---|
| dense h64/z8 | 8.900 | 0,181 | %3,1 | 0,365 | %12,7 |
| dense h128/z16 | 19.788 | 0,126 | %3,7 | 0,364 | %7,4 |
| **lstm h64/z8** | 37.002 | 0,556 | %4,0 | **0,444** | **%99,2** |
| lstm h128/z16 | 144.658 | 0,563 | %3,4 | 0,428 | %87,0 |

**Loss eğrileri:** `results/models/loss_curves.png` (ham),
`results/models_cumres/loss_curves.png` (birikimli residual). Not: iki
turda da LSTM loss'u son epoch'ta hâlâ düşüyordu (tam yakınsamadı).
Birikimli residual LSTM'inin doğrulama loss'u 0,556, eğitim loss'u 0,20;
çünkü doğrulamada 09-06'nın hatalı 20 parçası duruyor. Onlar çıkarılınca
doğrulama loss'u 0,244 (aynı kuralla eğitim günleri: 0,199; medyanlar 0,137
ve 0,128).

### 4.5 Değerlendirme kuralları (`src/evaluate.py`)

- **Eşik:** sadece doğrulama gününden belirleniyor. Temiz uçuşlar test
  vakaları gibi 20 dakikalık parçalara bölünüyor; eşik, parçaların %5'inin
  alarm vereceği skor. Aynı eşik test gününde ve Marmara'da kullanılıyor.
- **Yakalandı:** saldırı başladıktan sonraki 15 dakikada herhangi bir alarm.
- **Gecikme:** ilk sahte konumdan ilk alarma kadar geçen saniye.
- **Yanlış alarm oranı (FAR):** saldırısız kopyalardan aynı 15 dakikada
  alarm verenlerin payı.
- Saldırı türü ve hıza göre **F1**: saldırılı vakalar pozitif, aynı
  uçuşların temiz kopyaları negatif.
- Eşikler (`results/physics/thresholds.csv`, `results/models/thresholds.csv`,
  `results/models_cumres/chosen.json`): fizik tek adım 289,2 m, fizik
  toplamı 533,6 m, ham dense 0,0238, ham LSTM 0,1306, cumres dense 0,729,
  cumres LSTM 1,153 (ölçeklenmiş özellikler üzerinde MSE).

---

## 5. Sonuçlar (aşama 1, test günü 09-07)

### Ana grafik

**`results/compare/detection_vs_rate.png`**: sapma hızına göre yakalama
oranı; simple ve smart saldırı, altı dedektör. Araştırma sorusunu bu grafik
cevaplıyor.

İkinci grafik: `results/compare/delay_vs_rate.png` (medyan gecikme, simple
saldırı, en az %50'nin yakalandığı hızlar).

### Ana tablo (`results/compare/table_simple.csv`)

Simple saldırı: 15 dakika içinde yakalanan uçuş yüzdesi / medyan gecikme
(gecikme, en az yarısının yakalandığı yerlerde gösteriliyor).

| Hız | Fizik tek adım | Fizik 5 dk toplamı | Dense ham | LSTM ham | Dense cumres | LSTM cumres |
|---|---|---|---|---|---|---|
| 1 m/s | %4,5 | %5,8 | %3,8 | %4,2 | %3,8 | %10,5 |
| 2 m/s | %4,5 | %99,4 / 270 s | %3,8 | %4,2 | %9,6 | **%99,7 / 280 s** |
| 5 m/s | %4,8 | %100 / 110 s | %3,8 | %4,2 | %100 / 200 s | %100 / 140 s |
| 10 m/s | %5,8 | %100 / 50 s | %3,8 | %4,2 | %100 / 50 s | %100 / 50 s |
| 20 m/s | %27,8 | %100 / 30 s | %3,8 | %4,2 | %100 / 20 s | %100 / 20 s |
| 50 m/s | %100 / 10 s | %100 / 10 s | %23,0 | %4,5 | %100 / 10 s | %100 / 10 s |
| **FAR** | %4,5 | %1,3 | %3,8 | %4,2 | %2,9 | %3,2 |

Her satırın F1 değeri: `results/compare/summary.csv`. Örnek: LSTM cumres
F1 2 m/s'de 0,983, 1 m/s'de 0,185; fizik toplamı 2 m/s'de 0,990.

**Smart saldırı:** her dedektör, her hızda kendi yanlış alarm oranında
kalıyor, en fazla bir vaka farkla (fizik toplamı %1,3, LSTM cumres
%2,9-3,2, ham Dense %3,8-4,2, ...). Tablodaki smart "gecikmeleri" gerçek
yakalama değil, yanlış alarmların zamanları.

### Nasıl okunmalı

1. LSTM'in güvenilir şekilde yakaladığı en yavaş sapma 2 m/s; medyan
   280 s (4 dk 40 s) sonra. 5 m/s'de 140 s, 10 m/s'de 50 s gerekiyor.
2. Fizik 5 dk toplamı aynı sınıra ve benzer gecikmelere, daha düşük yanlış
   alarm oranıyla ulaşıyor. **LSTM onu geçmiyor.** LSTM'in 1 m/s'deki
   üstünlüğü (%10,5'e karşı %5,8) daha yüksek bir FAR ile geliyor (%3,2'ye
   karşı %1,3), yani gerçek bir avantaj değil.
3. Ham hareket özellikleri başarısız: saldırı, yaklaşık 2000 m'lik bir
   adımda 10-20 m'lik bir değişiklik; bu, autoencoder'ın yeniden kurma
   hatasının altında kalıyor (09-06'da adım başına RMS: dense doğu 53 m /
   kuzey 72 m, LSTM 69 / 85 m). Birikimli residual, saldırıyı girdinin ana
   sinyali haline getiriyor.
4. Aynı girdiyle LSTM ve Dense: 2 m/s'de %99,7'ye karşı %9,6. Yavaş biriken
   bir sapmada zaman sırası önemli.
5. Smart sapmayı hiçbiri göremiyor: fiziksel olarak geçerli, sadece hafif
   bir rota değişikliği gibi görünen bir uçuş üretiyor (50 m/s sapma ve
   200 m/s yer hızında yaklaşık 14°).

---

## 6. Marmara: başka bölge, yeniden eğitim yok (`results/marmara/`)

Aynı modeller, ESSA doğrulama gününden gelen aynı eşikler, aynı saldırılar
(seed 2). 825 parçanın 307'si yeterince uzun.

| Dedektör | FAR ESSA 09-07 | FAR Marmara | Marmara'da simple 2 m/s |
|---|---|---|---|
| Fizik tek adım | %4,5 | %14,3 | %13,7 |
| Fizik 5 dk toplamı | %1,3 | %19,5 | %100 |
| Dense cumres | %2,9 | %34,5 | %55,7 |
| LSTM cumres | %3,2 | %38,1 | %100 |

Tam tablo: `results/marmara/essa_vs_marmara.csv`. Grafik:
`results/marmara/detection_vs_rate.png`.

**Dedektörler yeniden kalibrasyon olmadan başka bölgeye taşınamıyor.**
%14-38'lik yanlış alarm oranlarıyla Marmara'daki yakalama oranları büyük
ölçüde yanlış alarm; bunları daha iyi yakalama olarak sunmayın.

**Neden** (`results/marmara/far_diagnosis.csv`, temiz vakalar):

| | ESSA 09-07 | Marmara |
|---|---|---|
| 10 s'de 3°'den fazla dönen adımlar | %4,4 | %14,0 |
| 3000 m altındaki noktalar | %11 | %38 |
| Yana doğru residual medyanı, düz uçuş | 1,8 m | 2,3 m |
| Yana doğru residual medyanı, dönüşte | 14,1 m | 38,0 m |

Düz uçuşta iki bölgenin gürültüsü aynı, yani sebep kayıt yöntemi değil
(ESSA'nın zamanlamasını bilerek Marmara'ya eşitledik). Marmara trafiği
(daha alçak, daha çok dönüş; muhtemelen İstanbul yaklaşmaları) üç kat daha sık
dönüyor; uzun bir dönüşte residual hep aynı tarafta kalıyor ve bir sapma
gibi birikiyor. Muhtemel sebep: konum ve hızın biraz farklı anlarda
ölçülmesi; bunu doğrulamadık. Marmara'ya göre eşik ayarlamadık (test
verisi).

---

## 7. Hata analizi

### 7.1 Başarısız ilk eğitim (ham özellikler)

- İlk çalıştırma: iki autoencoder da simple 50 m/s dahil her saldırıda
  yanlış alarm oranında kaldı. LSTM doğrulama loss'u 0,278, dense 0,009.
- Teşhis: LSTM'in hatasının neredeyse tamamı tek bir özellikteydi, irtifa
  değişimi (0,184; diğerleri en fazla 0,03). ESSA'da tek noktalık irtifa
  hataları vardı (10 s'de 11,8 km'ye kadar; kontrol edilen üç günde 85
  (09-01), 82 (09-06) ve 67 (09-07) parçada 300 m'den büyük adım). Sıçrama
  filtresi sadece yatay sıçramalara bakıyordu.
- Düzeltme: irtifa hatası filtresi (bölüm 3). Sonrasında günde 8-19 parçada
  hâlâ adım başına 300 m'den fazla irtifa değişimi var; bunlar sadece
  eğitimden çıkarıldı.
- İkinci çalıştırma (düzeltmeden sonra): hâlâ zayıf (bölüm 5'teki ham
  sütunlar). Sebep: saldırı sinyali ham özelliklerde çok küçük (bkz. 5,
  madde 3). Bu, birikimli residual girdisine götürdü.

### 7.2 Eğitimden önce kod incelemesi düzeltmeleri

Gerçek veri üzerinde yapılan bir incelemede bulundu, hiçbir model
eğitilmeden önce düzeltildi (ayrıntılar `PROGRESS.md`'de):

1. Smart saldırı kendi içinde tutarlı değildi (ilk adım, hızın
   açıklayabileceğinin iki katı kayıyordu): fizik kontrolü smart 50 m/s'yi
   uçuşların %94-100'ünde buluyordu. Düzeltmeden sonra: tam olarak yanlış
   alarm oranı.
2. WGS84 yerine küre: yaklaşık -0,6 m/s'lik sahte uçuş yönü hatası (bölüm 3).
3. ESSA (1 s, saniyenin altında zamanlama) Marmara'dan (tam saniye, ~10 s)
   daha pürüzsüzdü: ESSA, Marmara'ya uyacak şekilde seyreltildi.
4. Gece yarısını aşan uçuşlar iki bölümdeydi: sonraki bölümden atıldı.

### 7.3 Temiz test uçuşlarındaki yanlış alarmlar (`results/error_analysis/`)

İlk alarmın penceresinin kategorisi (`false_alarm_categories.csv`):

| | LSTM cumres | Fizik toplamı |
|---|---|---|
| dönüş | 7 | 1 |
| hatalı veri (glitch) | 2 | 2 |
| tırmanış/alçalış | 0 | 1 |
| diğer | 1 | 0 |
| toplam (313'te) | 10 | 4 |

- LSTM dönüşlere fizik toplamından çok daha duyarlı. 7 dönüş alarmının 6'sı
  Arlanda'ya alçalma sırasında (1,6-5,6 km irtifa, 10 s'de 13-26°); biri
  seyir irtifasında (10 km, 10 s'de 10,5°). Marmara'daki FAR artışıyla aynı
  sebep: iki ayrı analiz aynı sonuca varıyor.
- 2 glitch alarmı, iki dedektörde de aynı iki uçuş (adım residual'ı
  ~1,3 km): temizlemeden kaçmış kötü veri, testte bilerek bırakıldı.
- LSTM'in "diğer" alarmı: Atlantik'in batısında (boylam -65), muhtemelen
  alıcı kapsamasının kenarında, 12 km'de uçan ve konumu gürültülü bir uçuş.
- Grafikler: `false_alarms_cumres_lstm_h64_z8.png`,
  `false_alarms_physics_sum.png` (alarm noktası işaretli harita, eşikli
  skor, yön, irtifa).

### 7.4 1 m/s neden kaçıyor

**Grafik: `results/error_analysis/score_histogram.png`.** Simple 1 m/s'de
vaka başına en yüksek skor, temiz uçuşlarla neredeyse tamamen üst üste
biniyor; 2 m/s ise eşiğin üstünde ayrı bir tepe oluşturuyor. 1 m/s,
5 dakikada yana doğru yaklaşık 300 m birikim yaratıyor; temiz uçuşlar zaten
yaklaşık 190 m'ye ulaşıyor (09-06'da %95'lik değer). Yakalama sınırı,
sinyalin gürültüden ayrıldığı yerde.

### 7.5 Kaçan 2 m/s saldırıları

LSTM 313'ten 1'ini, fizik toplamı 2'sini kaçırdı: hepsi aynı uçak; yavaş
(8-59 m/s), yaklaşık 400 m irtifada, Stockholm üzerinde daireler çiziyor
(Arlanda'nın yaklaşık 33 km güneyi, Bromma havalimanına yaklaşık 8 km;
tescil kodu gibi bir callsign; muhtemelen hafif bir uçak ya da helikopter,
doğrulanmadı). Sapma hep uçuş yönünün sağına doğru; uçak daire çizince
sapmanın yönü de dönüyor ve 5 dakikada kısmen kendini götürüyor.
Grafikler: `missed_2ms_cumres_lstm_h64_z8.png`, `missed_2ms_physics_sum.png`.

Saldırı sırasında dönen uçuşlar (son kayma %80'in altında, n = 21):
2 m/s'de LSTM %95,2, diğerleri %100; fizik %90,5, diğerleri %100
(`turning_vs_other.csv`).

---

## 8. Dürüstçe söylememiz gerekenler

Bunlar raporda olmalı; ilgili oldukları yerde slaytlarda da kalmalı.

1. **Smart saldırıyı dedektörlerimizin hiçbiri yakalamıyor.** Hata değil:
   fiziksel olarak tutarlı bir uçuş. Sadece ADS-B mesajlarını okuyan hiçbir
   yöntem onu hafif bir rota değişikliğinden ayıramaz. Dışarıdan bir
   referans gerekir (bölüm 9).
2. **LSTM fizik baseline'ını geçmiyor.** Fizik 5 dk toplamıyla aynı seviyede
   (2 m/s sınırı, benzer gecikme), daha yüksek bir yanlış alarm oranıyla.
3. **Test gününe iki kez bakıldı.** Önce ham özellikli modeller 09-07'de
   test edildi; birikimli residual turu o sonucu gördükten sonra geldi.
   Ayarları sadece 09-06'da seçildi ve 09-07'de bir kez, sonradan hiçbir
   değişiklik yapılmadan çalıştırıldı; ama yeni girdi fikri ilk test
   sonucundan sonra ortaya çıktı.
4. **İyileştirme, fizik residual'ını girdi olarak kullanıyor.** LSTM'in iyi
   sonucu elle tasarlanmış bir fizik özelliğine dayanıyor; ham özellikli
   LSTM başarısız oldu.
5. **Yanlış alarm oranları aynı değil, benzer.** Bütün eşikler 09-06'da %5'i
   hedefliyor, ama test FAR'ları farklı (%1,3-4,5).
6. **Yeniden kalibrasyon olmadan Marmara'ya taşınamıyor** (FAR %14,3-38,1).
7. **Az veri:** sadece aşama 1, tek test günü (313 vaka), tek Marmara günü.
   313 vakada 1 vaka 0,3 yüzde puanı.
8. **LSTM tam yakınsamadı** (loss son epoch'ta hâlâ düşüyordu); her turda
   sadece 4 ayar denendi.
9. **Doğrulanmamış açıklamalar** (dönüşlerde konum ile hız arasındaki
   zamanlama farkı; daire çizen uçağın hafif uçak ya da helikopter olması)
   hipotez.
10. **Gerçek saldırılar** bizim sentetik saldırılarımızdan farklı olabilir
    (sabit hız, hep sağa, temiz bir izden başlıyor).

---

## 9. Kısıtlar ve gelecek çalışmalar

- Aşama 2'yi çalıştırmak (28 gün; veri zaten indi, sadece
  `src/common.py`'deki gün listeleri değişiyor). Eşikler ve ayarlar sabit
  kalıyor.
- Dönüşü hesaba katan bir dead reckoning (bir sonraki konumu tahmin ederken
  dönüş hızını kullanmak), hem dönüş kaynaklı yanlış alarmları hem de
  Marmara FAR'ını düşürmeli.
- Kullanıma almadan önce her bölge için temiz bir kalibrasyon günü.
- Smart saldırı, ADS-B mesajının dışından bilgi gerektiriyor:
  multilaterasyon (birkaç alıcıdaki varış zamanı farkları), radar, rüzgar
  (burun yönü ile gidiş yönü arasındaki fark rüzgarla uyuşmalı) ya da
  dosyalanmış uçuş planı.
- Daha uzun eğitim, daha fazla ayar, başka sapma şekilleri (değişen hız,
  sola, uçuş yönünde).

---

## 10. Notlandırma kontrol listesi

| Notlandırmada istenen | Nerede |
|---|---|
| Veri analizi ve temizleme | bölüm 3, `results/inspect/`, `results/preprocess/summary.csv`, `tracks_*.png` |
| Hiperparametreler | bölüm 4.4, `results/models*/settings.csv`, `scaler.json` |
| Loss eğrileri | `results/models/loss_curves.png`, `results/models_cumres/loss_curves.png` |
| Hata analizi | bölüm 7, `results/error_analysis/` |
| LSTM'i seçme sebebi | bölüm 4.3 ("Neden LSTM"), 2 m/s'de LSTM ile Dense |
| Tekrar üretilebilir repo | bölüm 13, `README.md` |

---

## 11. Önerilen slaytlar (en fazla 10, sıra dersin belirlediği gibi)

| Slayt | İçerik | Grafik / tablo |
|---|---|---|
| 1 | Başlık, isimler, öğrenci numaraları, görev dağılımı | YAPILACAK: isimler ve numaralar |
| 2 | Problem: GPS sahteciliği, yavaş sapmayı görmek zor; araştırma sorusu | `results/attacks/example.png` |
| 3 | İlgili çalışmalar: 2510.08333 (tek sabit hız), Habler (LSTM AE), Chevrot (DAE) | metin |
| 4 | Boşluk: sapma hızlarını taramak, yakalama gecikmesi | metin |
| 5 | Çözümümüz: veri (ESSA + Marmara), temizleme, günlere göre bölme, saldırılar | temizleme tablosu (bölüm 3), `tracks_essa_20210901.png` |
| 6 | Dedektörler: fizik, ham AE, birikimli residual AE; neden LSTM | dedektör tablosu (4.3), `results/models_cumres/loss_curves.png` |
| 7 | Ana sonuç: sapma hızına göre yakalama, gecikme | `results/compare/detection_vs_rate.png`, ana tablo |
| 8 | Hata analizi + Marmara: dönüşler, 1 m/s'nin üst üste binmesi, dürüst sınırlar | `score_histogram.png`, Marmara FAR tablosu |
| 9-10 | Demo | YAPILACAK: demo henüz yok |

---

## 12. Grafik ve tablo listesi

| Dosya | Ne gösteriyor |
|---|---|
| `results/inspect/essa_20210901.txt`, `essa_20210901_extra.txt` | ham veriye ilk bakış |
| `results/preprocess/summary.csv` | her temizleme adımından sonra kalan satırlar, gün başına |
| `results/preprocess/tracks_*.png` | temizlenmiş uçuşların haritası |
| `results/attacks/example.png` | simple ve smart sapmalı bir uçuş |
| `results/attacks/offset_check.csv` | her saldırılı vakanın son kayması |
| `results/physics/summary.csv`, `thresholds.csv` | fizik sonuçları |
| `results/features/cumres_check.csv` | 09-06'da birikimli residual: temiz ve saldırılar |
| `results/models/loss_curves.png`, `settings.csv`, `summary.csv`, `train_log.txt` | ham özellik turu |
| `results/models_cumres/loss_curves.png`, `settings.csv`, `val_summary.csv`, `summary.csv`, `chosen.json` | birikimli residual turu |
| `results/compare/detection_vs_rate.png` | **ana grafik** |
| `results/compare/delay_vs_rate.png` | yakalama gecikmesi |
| `results/compare/summary.csv`, `table_simple.csv` | bütün metrikler, rapor tablosu |
| `results/marmara/*` | Marmara sonuçları, grafiği ve FAR teşhisi |
| `results/error_analysis/*` | yanlış alarmlar, kaçan saldırılar, skor histogramı |

---

## 13. Tekrar üretme

Kurulum için `README.md`'ye bakın. Proje klasöründen, bu sırayla:

```
python scripts/download_essa.py          # ESSA günleri -> data/essa/
python src/preprocess.py                 # temizleme, 10 s ızgara -> data/processed/
python src/attacks.py                    # test ve doğrulama saldırı vakaları
python src/physics.py                    # fizik baseline'ı
python src/train.py                      # ham özellikli autoencoder'lar (ilk tur)
python src/train_cumres.py select        # birikimli residual: eğit, 09-06'da seç
python src/train_cumres.py test          # seçilen modeller, bir kez, 09-07'de
python src/compare.py                    # ana grafik ve tablo
python src/marmara.py                    # Marmara testi (data/marmara/ gerekli)
python src/error_analysis.py             # hata analizi
```

Marmara kaydı repo'da yok (ham veri commit edilmiyor);
`scripts/record_marmara.py` bir OpenSky hesabıyla yeni veri kaydediyor.
Model ağırlıkları (`checkpoints/`) da commit edilmiyor; eğitim komutları
onları yeniden üretiyor (seed 0; GPU sonuçları biraz farklı çıkabilir).
