# FruitInspect AI deney raporu

## 01  Araştırma sorusu ve veri

Elma, muz ve portakal görüntülerinde görünür kusurlar hangi aşamada kaçıyor? Çalışma, tür ve kaliteyi tek ağda tahmin eden bir başlangıç modeliyle iki aşamalı bir yaklaşımı karşılaştırıyor. Dört tespit ve altı kalite eğitimi yapıldı. Bunlar yedi mimari çeşidine karşılık geliyor. Hazır nesne filtresi ve kısa kurulum testi bu sayıya dahil edilmedi.

### Veri hazırlama

6.465 görüntünün 24’ünde etiket dosyası boştu. İkinci incelemede 31 eğitim görüntüsü daha ayrıldı. 142 çokgen kapsayıcı dikdörtgene çevrildi. Bu dönüşüm şekil bilgisini kaybettirir. Modelin ürettiği kutu, çürümenin alanını ölçmez.

| Bölüm | Görüntü | Meyve kutusu | Ek özgün fotoğraf |
|---|---:|---:|---:|
| Eğitim | 4.588 | 11.727 | 1.057 |
| Doğrulama | 920 | 3.427 | 225 |
| Test | 902 | 3.652 | 229 |

Aynı dosyalar SHA-256 ile denetlendi. Kaynak adı ve 64 bitlik algısal özette en çok dört bit fark koşuluyla benzer görüntüler gruplandı. Ayrılan 902 test görüntüsünün kayıtlı grup ve dosya özetleri eğitim ve doğrulamayla kesişmedi. Fiziksel ürün kimliği bulunmadığı için aynı ürünün başka pozlarını bütünüyle dışlamak mümkün değil.

### Ölçüm birimi

Her etiketli kutu bir gözlemdir. Bir karede çok sayıda kutu bulunabilir. Yoğun sahnelerin toplam orana etkisi daha büyüktür. İkinci arşivin 229 test fotoğrafı, 902 görüntülük tespit testine katılmadı. İç çürüme, gıda güvenliği ve bant kapasitesi incelenmedi.

## 02  Tespit ve muz hataları

Altı sınıflı YOLOv8n tür ile kaliteyi birlikte öğrendi. Doğrulamada mAP50 %74,9 ve mAP50–95 %57,2 oldu. Sabit 0,25 güven ve 0,50 IoU ile 200 çürük muzun 57’si doğru bulundu. Tek kutulu karelerde 45/45, iki kutulu karelerde 2/4, en az üç kutulu karelerde 10/151 doğru sonuç alındı.

### Dört tespit eğitimi

| Eğitim | Görev | Tur | Temel gözlem |
|---|---|---:|---|
| YOLOv8n ilk | Altı sınıf | 49 | 57/200 doğru çürük muz |
| YOLOv8n tür | Üç tür | 50 | 74/200 muz olarak bulundu |
| YOLOv8n V3 | Üç tür | 50 | 82/200 muz olarak bulundu |
| YOLOv8s | Üç tür | 50 | 62/200 muz olarak bulundu |

Son üç satırda meyve türü doğruysa kalite kararı beklenmiyor. İlk satırda ikisi de doğru olmalı. Bu yüzden 57’den 82’ye geçişi aynı görevde bir iyileşme gibi yorumlamak hatalı olur.

### İşe yaramayan iki yaklaşım

İlk modelin güven eşiğini 0,25’ten 0,10’a indirmek doğru çürük muz sayısını 57’den 84’e, yanlış alarmı 67’den 213’e çıkardı. Eşik düşürmek yakalamayı artırdı ancak ek alarmlar da oluştu.

V3 için 49 şüpheli görüntü deney listesinden çıkarıldı ve 72 yatay çevrilmiş görüntü eklendi. Çevrimiçi dönüşümler de değiştiği için etkiler ayrıştırılamıyor. Daha büyük YOLOv8s, tüm muzlarda 694 doğru eşleşmeye ulaşsa da çürük muz alt grubunda 62 eşleşmede kaldı. Tek bir ortalama, alt grup başarısını gizleyebilir.

## 03  Altı kalite eğitimi

Ağlar 12.784 eğitim örneğiyle eğitildi. Doğrulamadaki 3.427 etiketli kutu için aşağıdaki sonuçlar elde edildi. Ek 225 fotoğraf ayrı değerlendirildi. Kutulara %10 pay eklendi, görüntüler 320 × 320 boyutuna getirilip RGB ve ImageNet normalizasyonuyla işlendi.

| Ağ | Doğruluk | Makro F1 | Yakalama | Kaçan | Yanlış alarm |
|---|---:|---:|---:|---:|---:|
| ResNet18 | %94,19 | %92,46 | %84,63 | 144 | 55 |
| ResNet18 çok görevli | %94,63 | %92,96 | %83,99 | 150 | 34 |
| MobileNetV3 Large | %94,22 | %92,41 | %82,92 | 160 | 38 |
| EfficientNet-B0 | %94,13 | %92,60 | %88,79 | 105 | 96 |
| ResNet50 | %95,01 | %93,45 | %84,42 | 146 | 25 |
| ConvNeXt-Tiny | %95,42 | %94,16 | %89,65 | 97 | 60 |

### Seçim ve sınırlamalar

Ağırlıklı çapraz entropi, AdamW, 16 örneklik gruplar ve en fazla 18 tur kullanıldı. İlk üç turda son sınıflandırma katmanları eğitildi. Sonra omurganın son bölümü de güncellendi. Altı tur iyileşme olmazsa eğitim durdu. Seçim ölçütü en yüksek makro F1, eşitlikte kusur yakalama oranıydı.

ConvNeXt-Tiny, ResNet18’e göre 47 ek kusur buldu ve beş ek yanlış alarm verdi. ResNet50 en az yanlış alarmı verdi. Çok görevli deneyde tür kaybı 0,30 katsayısıyla eklendi. MobileNetV3 eğitimine dördüncü turdan sonra kayıtlı ağırlıklarla devam edildi ve AdamW durumu yeniden başlatıldı. Tek eğitim koşusundan istatistiksel üstünlük çıkarılamaz.

## 04  İki aşama birlikte ölçüldüğünde

Tespit kutuları güven sırasıyla aynı türdeki kullanılmamış gerçek kutulara atandı. Güven en az 0,25 ve kesişim alanının birleşim alanına oranı en az 0,50 olmalıydı. Kalite sınıfı en yüksek ham skorla seçildi. Nesne filtresi, kararsızlık eşikleri ve kamera birleştirme bu ölçüme dahil edilmedi.

| Tespit | Kalite | Doğru kusur | Kesinlik | Yakalama |
|---|---|---:|---:|---:|
| YOLOv8n | ResNet18 | 651 | %78,06 | %69,48 |
| YOLOv8n | Çok görevli | 643 | %79,98 | %68,62 |
| YOLOv8n V3 | ResNet18 | 648 | %76,15 | %69,16 |
| YOLOv8n V3 | Çok görevli | 637 | %79,23 | %67,98 |
| YOLOv8s | ResNet18 | 639 | %79,58 | %68,20 |
| YOLOv8s | Çok görevli | 634 | %83,64 | %67,66 |
| YOLOv8n | ConvNeXt-Tiny | 671 | %80,26 | %71,61 |
| YOLOv8n V3 | ConvNeXt-Tiny | 670 | %77,64 | %71,50 |
| YOLOv8s | ConvNeXt-Tiny | 659 | %80,86 | %70,33 |

### Seçim gerekçesi

937 kusurlu kutu içinde en fazla kusuru bulan YOLOv8n ve ConvNeXt-Tiny test için seçildi. V3 ile bir kutu fark var. Çürük muzlarda V3 ve ConvNeXt-Tiny 75/200, standart sürüm 66/200 buldu. Genel sıralama muz sıralamasını yansıtmıyor.

Kesinlik, doğru kusur sayısının kusur tahminlerine oranıdır. Yakalama, doğru kusur sayısının gerçek kusurlara oranıdır. F1 bu iki değerin harmonik ortalamasıdır. Makro F1 iki sınıfın F1 değerlerini eşit ağırlıkla ortalar.

## 05  Ayrılmış test ve hata analizi

Seçilen YOLOv8n ve ConvNeXt-Tiny birleşimi 902 test görüntüsünde değerlendirildi. 1.007 kusurlu kutunun 526’sı tespitte eşleşti. Kalite ağı bunların 39’unu sağlam saydı. Sonuçta 487 doğru kusur ve 164 yanlış alarm oluştu.

| Tür | Kusur | Eşleşen | Doğru | Kesinlik | Yakalama |
|---|---:|---:|---:|---:|---:|
| Elma | 534 | 188 | 167 | %86,08 | %31,27 |
| Muz | 195 | 99 | 94 | %48,45 | %48,21 |
| Portakal | 278 | 239 | 226 | %85,93 | %81,29 |
| Toplam | 1.007 | 526 | 487 | %74,81 | %48,36 |

### Doğrulamada %71,61 olan yakalama neden değişti?

En az üç kutulu doğrulama sahnelerinde 359 kusurlu elmanın 304’ü tespitte eşleşti. Testte aynı kategoride 12 fotoğrafta 385 kusurlu elmanın 40’ı eşleşti. Üç fotoğraf tek başına 358 kusurlu elma etiketi içeriyor. Tek kutulu test görüntülerinde ise 113 kusurlu elmanın 112’si eşleşti. Bunlar kalite kararı öncesindeki sayılardır.

Sahne yoğunluğu ile hata birlikte değişiyor. Boyut, örtüşme, çekim koşulları ve etiketleme farkları ayrı ayrı kontrol edilmedi. Zor görüntüler testten çıkarılmadı. Toplam 520 kaybın 481’i doğru tür ve konum eşleşmesi kurulamadan gerçekleşti.

### Açıklanabilirlik

Grad-CAM için son özellik haritasında kusur skorunun gradyanları ortalandı. Üç doğrulama örneğinden portakal sağlam tahmin edildi. Her harita kendi içinde ölçeklendi. Sıcak renkler pozitif katkıyı gösterir ve hasar yüzdesi olarak kullanılamaz.

## 06  Başarısız ölçek deneyleri

Test sonuçlarını gördükten sonra doğrulama kümesinde beş çıkarım düzeni karşılaştırıldı. Bu keşif çalışması yeni test başarısı göstermez. Görüntüler 640 × 640 piksel. Dört adet 400 × 400 parça 160 piksel örtüşüyor. İç kesim sınırından üç pikselden yakın kutular elendi. Parça ve birleşik tahminlerde aynı türün çakışan kutuları 0,55 IoU ile bastırıldı.

| Yöntem | Doğru | Yanlış alarm | Kesinlik | Yakalama | F1 |
|---|---:|---:|---:|---:|---:|
| 640 | 672 | 165 | %80,29 | %71,72 | %75,76 |
| 1280 | 384 | 455 | %45,77 | %40,98 | %43,24 |
| Dört parça | 183 | 90 | %67,03 | %19,53 | %30,25 |
| 640 ve parçalar | 678 | 193 | %77,84 | %72,36 | %75,00 |
| 640 ve 1280 | 681 | 542 | %55,68 | %72,68 | %63,06 |

### Karar

640 en yüksek kusur F1 değerini verdi. İki ölçeği birleştirmek dokuz ek kusura karşılık 377 ek yanlış alarm üretti. Kalabalık sahnelerde 356 yerine 367 kusur bulundu, yanlış alarm 96’dan 174’e çıktı. Tespit adımı 920 fotoğrafta yaklaşık 18, 39 ve 54 saniye sürdü. Bunlar sırasıyla 640, 1280 ve dört parçanın tek koşuluk süreleridir. Kamera gecikmesini ölçmez.

Önceki değerlendirmede saklanan tahminlerle 671, yeniden çıkarımda 672 doğru kusur vardı. Bir elma farkının kesin nedeni doğrulanmadı. Karşılaştırmalar her deneyin kendi referansıyla yapıldı. Büyütme yeni optik ayrıntı eklemez. Parçalama büyük meyveleri kesebilir. Bu etkilerin payları ayrı ölçülmedi.

## 07  Uygulama ve saha planı

### Kamera ve karar kuralları

Canlı uygulama YOLOv8n ve ResNet18 kullanıyor. Genel YOLOv8s filtresi, kişinin muz olarak algılanması gibi hataları azaltmak için eklendi. Önceden doğru eşleşen 504 örneğin 467’si filtreden geçti. Bu deney 37 doğru eşleşmenin kaybını gösterir. Meyvesiz sahnelerdeki yanlış alarm sıklığını ölçmez.

Kalibrasyonda 411 örnekle sıcaklık 1,2806 olarak ayarlandı. 93 kontrol örneğinde negatif log olabilirlik 0,1111’den 0,1009’a indi. Kusur olasılığı 0,10 veya altındaysa sağlam, 0,51 veya üstündeyse kusurlu, arada ise kararsız kararı verildi. 35 kusurlunun ikisi yanlışlıkla sağlam, ikisi kararsız sayıldı. %5,71 yanlış sağlam oranıyla %2 hedefine ulaşılamadı. Bu küçük kontrol grubu aynı doğrulama havuzundan geldi.

### Neden canlı ağ değiştirilmedi?

ConvNeXt-Tiny için ayrıca kalibrasyon ve gecikme ölçümü gerekiyor. Üç tarayıcı akışı yazılım mantığını sınadı. Aynı meyvenin üç fiziksel açıdan gerçek üretim koşullarında incelendiği bir saha deneyi yapılmadı. Kararsız örnekler operatöre yönlendirilmeli.

### Sonraki deney

Yeni partilerde her fiziksel ürüne tek kimlik verilmeli. Aynı ürünün bütün açıları aynı bölüme atanmalı. Ölçek ve eşikler saha testinden önce sabitlenmeli. Tek ürün ve yoğun sahneler ayrı raporlanmalı. Yanlış sağlam, gereksiz ret, kararsızlık ve karar süresinin yüzde 95’lik değeri ürün bazında ölçülmeli.

### Deney kayıtları

Projedeki docs/deneyler klasöründe bolumler.csv, quality_comparison.csv, pipeline.csv, valid.csv, test.csv, density.csv ve comparison.csv yer alır. Eğitim ve değerlendirme kodları scripts klasöründedir. Ham görüntüler, kamera geçmişi ve ağırlıklar bu rapora eklenmedi.
