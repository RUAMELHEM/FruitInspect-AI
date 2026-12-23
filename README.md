# FruitInspect AI

Elma, muz ve portakalın görünür yüzey kalitesini inceleyen yerel bir uygulama. React ve FastAPI arayüzü, üç kamera akışını YOLOv8n ve FruitQualityNet ile değerlendirir.

[Deney raporu](docs/deneyler/RAPOR.md) · [PDF](docs/deneyler/FruitInspect_Rapor.pdf) · [Sonuç tabloları](docs/deneyler/) · [Proje rehberi](docs/PROJE.md)

## Bulgular

Yedi mimari çeşidiyle on eğitim ve beş görüntü ölçeği deneyi yapıldı. Tek karede YOLOv8n ve ConvNeXt-Tiny ile elde edilen sonuçlar aşağıdadır.

| Veri bölümü | Yakalanan kusur | Kesinlik | Yakalama |
|---|---:|---:|---:|
| Doğrulama | 671 / 937 | %80,26 | %71,61 |
| Ayrılmış test | 487 / 1.007 | %74,81 | %48,36 |

Testte kaçan 520 kusurun 481’i tespitte eşleşmedi. En yoğun üç elma fotoğrafı 358 kusurlu kutu içeriyordu. Ölçüm kutu bazında yapıldı. Üç fiziksel kamerayla üretim hattı performansı henüz ölçülmedi.

**Canlı uygulama** YOLOv8n ve ResNet18 kullanır. ConvNeXt-Tiny için karar eşiklerinin ayrıca belirlenmesi gerekir.

## Neden 640 piksel?

Test sonrasında doğrulama görüntüleriyle yapılan yeni koşuda 640 piksel en yüksek kusur F1 değerini verdi. İki ölçek birlikte dokuz ek kusur yakaladı ve 377 ek yanlış alarm üretti. Bu koşunun 640 piksel referansı 672 doğru kusurdur. Önceki kayıtla bir elma farkının nedeni kesinleşmedi.

![Beş çıkarım yönteminin doğrulamada yakalama ve kesinlik karşılaştırması](docs/deneyler/comparison.png)

## Uygulama

![FruitInspect AI genel bakış ekranı](docs/fruitinspect-ai.png)

## GitHub üzerinden kurulum

Bu depo kaynak kodunu içerir. Çıkarım için aşağıdaki yerel deney dosyalarını aynı dizin yapısıyla sağlamanız gerekir. Eğitim betikleri ve mimari kodu scripts klasöründedir.

- weights/species.pt veya runs/species/weights/best.pt
- runs/quality_only/best.pt
- runs/species/results.csv ve runs/quality_only/metrics.csv
- reports/calibration/config.json

 Genel nesne kontrolü için aşağıdaki komut, Ultralytics YOLOv8s ağırlığını indirir. PowerShell ile proje kökünde çalıştırın. Ardından aşağıdaki Python ve web kurulum adımlarını uygulayın.

~~~powershell
New-Item -ItemType Directory -Force weights | Out-Null
if (!(Test-Path weights/yolov8s.pt)) {
    curl.exe -fL https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8s.pt -o weights/yolov8s.pt
}
if ((Get-FileHash weights/yolov8s.pt).Hash -ne '1F47A78BF100391C2A140B7AC73A1CAAE18C32779BE7D310658112F7AC9AA78A') { throw 'Dosya doğrulanamadı' }
~~~

weights/species.pt yerel YOLO ağırlığının bilgisayara özgü yolları temizlenmiş kopyasıdır. Ham görüntüler, kamera kayıtları, SQLite geçmişi, deney ağırlıkları ve ham deney kayıtları paylaşılmamıştır. Aşağıdaki veri hazırlama ve deney notlarında bunlara yapılan başvurular yerel çalışma ortamı içindir. Uygulama eğitim yapmadan açılır.

## Çalıştırma

İlk kurulumda önce aşağıdaki npm derlemesini tamamlayın. Proje klasöründe FruitInspect.cmd dosyasını çalıştırın veya PowerShell ile aşağıdaki komutu kullanın.

~~~powershell
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8177
~~~

[Uygulamayı açın](http://127.0.0.1:8177). Model bağlı göstergesi için ilk yüklemeyi bekleyin. Kapatmak için terminalde Ctrl+C kullanın. Tek sunucu işlemi kullanın. Başka bir bilgisayarda Python 3.11 ve Node.js 26 ile aşağıdaki adımları proje kökünde uygulayın.

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
.\.venv\Scripts\python.exe -m pip install -r requirements-ui.txt
Set-Location web
npm.cmd ci
npm.cmd run build
Set-Location ..
.\FruitInspect.cmd
~~~

NVIDIA bulunmuyorsa torch ve torchvision kurulumunda cu121 yerine cpu kullanın. Sunucu uygun cihazı otomatik seçer. Başka bir bilgisayara taşırken backend, web/dist, scripts, reports/calibration/config.json, runs/species/weights/best.pt, runs/species/results.csv, runs/quality_only/best.pt ve runs/quality_only/metrics.csv gerekli. Çıkarım sırasında eğitim verisi veya dış servis gerekmez. Web kaynakları değiştiğinde web dizininde npm.cmd run build komutunu tekrarlayın.

## Sunum akışı

1. Model Bilgileri ekranında çalışan cihazı ve doğrulama ölçümlerini gösterin. YOLOv8n meyveyi tespit eder. FruitQualityNet tek adayın görünür yüzeyini değerlendirir.
2. Görüntü Analizi ekranına tek meyve içeren JPG, PNG veya WebP bırakın. En fazla 12 MB ve 20 megapiksel kabul edilir. Analizden sonra orijinal görüntüyle kutuları karşılaştırın. Kutu meyveyi çevreler. Kusur olasılığı, kapladığı alanı ölçmez. Sağlıklı kararı yalnızca görünen yüzey içindir.
3. Canlı Kamera ekranında kaynak seçin ve izin verin. Sol, ön ve sağ için üç ayrı kamera seçilebilir. Önce izin verin. Cihazları yeniden atamak için durdurun ve seçimleri değiştirin. Aynı ürüne yöneltin. Eksik açıda sağlam kararı verilmez. Kimlik tutarlıysa tek açıdaki kararlı kusur yeterlidir. Mevcut kararlılık kuralı 3 saniye içinde son 5 kareyi değerlendirir. Ürünü sabit tutun. Ürün değiştiğinde Yeni ürün düğmesine basın ve 5 yeni kare bekleyin. Kaydet düğmesi sonraki incelemeyi kaydeder. FPS tarayıcı, aktarım ve çıkarım dahil işlenen kare hızıdır. Sayaçlar sadece o oturumda kaydedilen kararları sayar.
4. Geçmişte satıra basarak ayrıntıyı açın. Arama, tarih ve durum filtresi CSV çıktısına da uygulanır. İstatistiklerde hasarlı oranı yalnızca sağlıklı ve hasarlı olarak kaydedilen incelemelerden hesaplanır.
5. Ayarlardan İngilizceye geçilebilir ve sonraki kayıtlar için önizleme kapatılabilir.

## Mimari ve sınırlar

React, TypeScript, Manrope, Lucide, Recharts ve CSS kaynakları web/src içindedir. Ana görsel şeffaf bir ürün renderıdır. FastAPI katmanı backend/app.py içinde scripts/inspector.py ve scripts/fusion.py kullanır. Yerel SQLite dosyası inspections.sqlite3 oluşturulur. Dosya adları, analizler ve isteğe bağlı en fazla 640 piksellik JPEG önizlemeleri saklanır. Tam kare kamera akışı kaydedilmez. Modelde segmentasyon, iç çürüme ölçümü veya ürün takibi yoktur. Birden fazla meyvede kutular gösterilir, birleşik kalite kararı verilmez. Sistem kullanıcı yetkilendirmesi olmayan yerel bir prototiptir. İnternete açık çalıştırmayın.

## Test

~~~powershell
python scripts/test_fusion.py
$env:FRUIT_DB='reports/ui_test.sqlite3'
python -m uvicorn backend.app:app --port 8176
~~~

İkinci terminalde web klasöründen npm.cmd test çalıştırın. Chrome ve reports/calibration/split.csv içindeki doğrulama örneği gereklidir. Playwright sanal kamera kullanır ve yalnız test veritabanına yazar. Normal kullanım için yeni terminal açın. Fiziksel kamera ve bağımsız saha doğrulaması ayrıca gereklidir.

---

## Veri hazırlama geçmişi

### İlk bölümleme

- İlk sürüm data/detection/data.yaml ile tanımlandı. Son deneyler için aşağıdaki ikinci sürüme bakın. Sınıf numaraları 0–5 sırasıyla Fresh Apple, Fresh Banana, Fresh Orange, Rotten Apple, Rotten Banana ve Rotten Orange. 4619 eğitim, 920 doğrulama, 902 test görüntüsü ve toplam 18858 kutu var.
- Sınıflandırma için data/classification kullanılır. 1057 orijinal ve 8456 türev eğitimde, 225 orijinal doğrulamada, 229 orijinal testte. Klasör adları sınıfı belirtir.
- data/review altındaki 24 görüntünün sınıfı ve kutuları elle doğrulanmalı. Alt klasör adları kaynak bölümü gösterir. Yeniden dahil ederken reports/manifest.csv içindeki split değerini kullanın.
- data/initial ilk deneme kopyasıdır. Eğitim ve değerlendirmeye dahil etmeyin.
- docs tasarım belgelerini, scripts/legacy ve reports/legacy eski denetimleri içerir. Eski issues raporları çokgenleri hatalı sayabilir.

## Hazırlama ve doğrulama

Python 3.11, numpy ve opencv-python kullanıldı. Proje kökünde python scripts/prepare.py çalıştırıldığında C:/fruit ve kullanıcı profilindeki Downloads/archive/dataset okunur. İkinci iç içe dataset kopyası taranmaz. Betik mevcut farklı dosyaların üzerine yazmaz. Kaynaklar değiştiğinde yeni bir çıktı dizininde çalışın. python scripts/verify.py dosya özetlerini, grup ayrımını ve kutuları sınar.

reports/manifest.csv kaynak yolu, SHA-256, algısal özet, grup, eski ve yeni bölüm, işlem, çokgen sayısı ve çıktı yolunu içerir. Çokgenler eksenlere paralel en küçük kapsayan kutuya dönüştürüldü. Boş etiketler incelemeye ayrıldı. Roboflow kaynak künyesi C:/fruit/data.yaml içinde bulunur.

İki veri kümesi birlikte gruplandı. Normalize edilmiş kaynak adı aynı olan veya 64 bit pHash Hamming uzaklığı en fazla 4 olan görüntüler aynı grupta tutuldu. Grup ve sınıf dengesi gözetilerek yaklaşık %70/15/15 hedeflendi. Değerlendirme için dönüştürülmüş PNG sürümleri dışlandı. YOLO kaynağında dönüşüm geçmişi tam bilinmiyor. Gruplama benzer ama farklı görüntüleri birleştirebilir veya farklı açılardaki aynı ürünü kaçırabilir. Önceden eğitilmiş modeller bu yeni test örneklerini görmüş olabilir. Yeni bölümlemeyi eski sonuçlarla doğrudan karşılaştırmayın.

## İkinci kalite kontrolü

YOLO için ikinci sürüm data/detection/data_v2.yaml kullanır. 4588 eğitim görüntüsü, 920 doğrulama ve 902 test görüntüsü vardır. [Bölüm sayıları](docs/deneyler/bolumler.csv) ve [ölçüm yöntemi](docs/deneyler/RAPOR.md) birlikte okunmalıdır.

## Meyve dışı nesne filtresi

Dağıtıma weights/yolov8s.pt dosyasını da ekleyin. scripts/fruit_guard.py, genel nesne modeli ile aynı türde ve IoU en az 0,35 olan bir doğrulama arar. Genel doğrulama yoksa özel modelin güveni en az 0,75 olmalı ve örtüşen kişi veya yüksek güvenli başka nesne bulunmamalıdır. Filtrelenmiş adaylar ekranda meyve olarak gösterilmez. Canlı akışta aynı türde üç ardışık kareden sonra kutu görünür, karar beş kareye dayanır. Filtre öncesindeki doğrulama metrikleri eski deneylere aittir. Daha önce doğru eşleşmiş 504 örneğin 467’si filtreyi geçti. Bu sonuç bağımsız doğruluk ölçümü değildir. Sunucu açıkken python scripts/test_guard_api.py ile örnek görselleri kayıt oluşturmadan sınayın.

Üç kamera testi için test sunucusu 8176 portunda çalışırken proje kökünde python scripts/test_live.py ve web klasöründe node triple.mjs komutlarını çalıştırın. Bunlar karar kurallarını ve üç bağımsız tarayıcı akışını sınar. Kullanılan üç elma görseli aynı ürünün farklı açıları değildir. Fiziksel saha testi ayrıca gerekir.
