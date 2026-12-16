# Türk Dizileri ile Makine Öğrenmesi (BMM4111 Dönem Ödevi)

Tek veri kümesi, üç problem:

| Görev | Hedef | Modeller |
|---|---|---|
| Sınıflandırma | Dizi Drama türünü içeriyor mu? (ikili) | Baseline, Random Forest, ANN (MLP) |
| Regresyon | IMDb puanı | Baseline, Ridge, Random Forest |
| Kümeleme | Hedefsiz, doğal gruplar | K-Means (k=3) |

## Veri kaynağı
**Turkish TV Series** (IMDb'den derlenmiş, 2128 dizi, 103 sütun), Kaggle, yazar: Emre Okcular.
Kaggle bağlantısı: `https://www.kaggle.com/datasets/emreokcular/turkish-tv-series`

Veri dosyası bu depoya **eklenmemiştir** (lisans nedeniyle). Kaggle'dan indirip `turkish_tvseries.csv` adıyla `data/` klasörüne koyun.

## Çalıştırma
**Google Colab:** `BMM4111_ML_Odev.ipynb` dosyasını Colab'de açın, `Runtime > Run all` deyin. Dosya bulunamazsa açılan pencereden `turkish_tvseries.csv` yüklenir.
**Colab Linki:** [https://colab.research.google.com/drive/15pWaJs6Kj6P9MWc-iTJzkquBEzdzxUzE?usp=sharing](https://colab.research.google.com/drive/1hK2WR8xcwOahRpVFKDMBZ9QKPRSjJnYJ#scrollTo=5e1-brTJz6JW)

**Yerelde:**
```bash
pip install -r requirements.txt
mkdir data   # turkish_tvseries.csv dosyasını buraya koyun
jupyter notebook BMM4111_ML_Odev.ipynb
```

## Yöntem özeti
- Ön işleme (medyan doldurma, log dönüşümü, ölçekleme, one-hot) `Pipeline` içinde; yalnız eğitim verisinden öğrenilir.
- Eğitim/test bölmesi %80/%20, `random_state=42`; sınıflandırmada `stratify`.
- Model ve ayar seçimi yalnız eğitim kümesinde 5-katlı çapraz doğrulama ile; test yalnız son değerlendirmede.
- Bir görevin hedefi (ve türevi) diğer görevlerde özellik olarak kullanılmaz.
- `outputs/` klasöründe sonuç tabloları ve grafikler bulunur.
