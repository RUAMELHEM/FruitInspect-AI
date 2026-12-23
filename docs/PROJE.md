# Proje rehberi

## Nereden başlamalı?

[Deney raporu](deneyler/RAPOR.md) araştırma sorusunu, yöntemleri, sonuçları ve sınırlamaları içerir. [PDF sürümü](deneyler/FruitInspect_Rapor.pdf) yazdırma için düzenlendi. Kurulum ve çalıştırma adımları [ana sayfada](../README.md) yer alır.

| Dizin | İçerik |
|---|---|
| backend | FastAPI, SQLite geçmişi ve kamera istekleri |
| web/src | React arayüzü ve Model Bilgileri ekranı |
| scripts | Veri hazırlama, eğitim, değerlendirme ve karar kuralları |
| docs/deneyler | Paylaşılan rapor, tablo ve grafikler |
| docs/sunum | Yerel PowerPoint, sunum PDF’i ve konuşma rehberi |
| data ve weights | Yerel veri ve model ağırlıkları |
| runs ve reports | Yerel eğitim kayıtları, tahminler ve ara çıktılar |

## Bulgular nasıl denetlenir?

- [Bölüm sayıları](deneyler/bolumler.csv) görüntü ve kutuları ayrı sayar.
- [Kalite tablosu](deneyler/quality_comparison.csv) tek görevli beş ağı, [eğitim grafiği](deneyler/quality_progress.png) tur bazında performansı gösterir.
- [ResNet18 deneyleri](deneyler/pipeline.csv) tek ve çok görevli kalite ağlarını kapsar. [ConvNeXt-Tiny doğrulaması](deneyler/valid.csv) aynı üç tespit ağıyla yapılmıştır.
- [Test sonuçları](deneyler/test.csv) ile [sahne yoğunluğu](deneyler/density.csv) birlikte okunmalıdır. matched sütunu kalite kararından önceki eşleşme sayısıdır.
- [Ölçek deneyi](deneyler/comparison.csv) doğrulama verisinde yapıldı. Yanlış alarm sayısı predicted_defects sütunundan tp çıkarılarak bulunur.

## Yeniden üretim

Aşağıdaki deneyler için yerel veri, eğitilmiş ağırlıklar ve CUDA gerekir. GitHub’daki özet tabloları incelemek için eğitim gerekmez. Deney sırası kayıtları açıklamak içindir. Testi yeni seçimler yapmak için tekrar tekrar kullanmayın.

1. Veri hazırlama ve kontrol için scripts/prepare.py, scripts/verify.py ve scripts/quality.py kullanıldı. Eğitim verisi değiştiğinde önce eski çalışmayı arşivleyin.
2. scripts/roi.py kalite kırpmalarını hazırlar. scripts/train_quality.py iki ResNet18 deneyini, scripts/compare_quality.py dört ek mimariyi çalıştırır. Ön eğitimli TorchVision ağırlıklarının weights içinde bulunması gerekir.
3. scripts/final_eval.py valid, saklanan YOLO tahminlerini kullanır. scripts/final_eval.py test, doğrulamada en fazla kusuru yakalayan adayı değerlendirir. scripts/quality_breakdown.py yoğunluk tablosunu ve web/src/benchmark.ts dosyasını üretir.
4. scripts/scale_eval.py yerelde reports/scales içindeki mevcut tahminleri tekrar kullanır. Veri veya ağırlıklar değişirse bu önbelleği ayrı bir dizine arşivleyin. scripts/plot_scales.py ve scripts/quality_progress.py grafik üretir. scripts/quality_cam.py üç doğrulama örneğinde Grad-CAM hesaplar.
5. Rapor PDF’ini Windows üzerinde Segoe UI ve ReportLab ile yeniden üretmek için proje kökünde python docs/deneyler/render.py çalıştırın. Paylaşılan tablolar ve grafikler deneylerin sabit kopyalarıdır.
