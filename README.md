# AIFinanceModels

Türkçe finans/sosyal metin duygu analizi için üç model: **SVM** (TF-IDF + LinearSVC), **çift yönlü LSTM** (TensorFlow) ve **XLM-RoBERTa** (Hugging Face). Ortak ön işleme tek sefer çalışır; modeller `processed/` altındaki pickle ve CSV çıktılarını paylaşır.

Lisans: [MIT](LICENSE).

## Gereksinimler

- Python 3.10+ önerilir
- **Not:** `tensorflow` ve `torch` aynı ortamda kurulabilir ancak disk ve kurulum süresi büyüktür. Yalnızca LSTM için TensorFlow, yalnızca XLM-RoBERTa için PyTorch kurmak isterseniz bağımlılıkları ihtiyaca göre `requirements.txt` içinden daraltabilirsiniz.

## Kurulum

```powershell
cd AIFinanceModels
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Gemini ile veri/etiketleme betikleri (`veriCek/py Dosyaları/`) için:

```powershell
pip install -r requirements-vericek.txt
```

API anahtarı: `.env.example` dosyasını `.env` olarak kopyalayın veya ortam değişkeni tanımlayın:

- `GEMINI_API_KEY` veya `GOOGLE_API_KEY`

## Veri klasör yapısı

Excel ve CSV dosyaları repoda tutulmaz (`.gitignore`). Kendi verinizi şu yapıya yerleştirin:

| Amaç | Konum |
|------|--------|
| Etiketli eğitim Excel’leri | `veriCek/Eğitim Verisi/Etiketli Eğitim Verisi/XLSX/` |
| Etiketsiz (tahmin) Excel | `veriCek/Ham Veriler/2024-2025(Birleşik Yorumlanacak Veri).xlsx` (dosya adı `preprocessing.py` ile uyumlu olmalı) |
| CSV → Excel dönüşümü (isteğe bağlı) | Girdi: `veriCek/etiketli_csv/`, çıktı: `veriCek/etiketli_excel/` |

Kolon beklentisi: etiketli veride `text` ve `sentiment`; etiketsizde en az `text` (`preprocessing.py` içindeki `TEXT_COL` / `LABEL_COL` ile değiştirilebilir).

Özel yol için ortam değişkenleri:

- `LABELED_DIR` — etiketli Excel klasörü
- `UNLABELED_FILE` — etiketsiz Excel dosyasının tam yolu

## Çalıştırma sırası

1. `python preprocessing.py` — `processed/splits.pkl`, `processed/unlabeled_clean.csv` üretir.
2. Modeller (sıra serbest, birbirinden bağımsız çalıştırılabilir):
   - `python svm_model.py`
   - `python lstm_model.py`
   - `python xlm_roberta_model.py`
3. `python report_script.py` — kök dizinde `model_karsilastirma_raporu.pdf` oluşturur.
4. İsteğe bağlı: `python cleanup.py` — rapor sonrası ara dosyaları temizler (betik içindeki kurallara göre).

## Yardımcı betikler

- `veriCek/py Dosyaları/csv_to_excel.py` — CSV’leri Excel’e çevirir; `--input` / `--output` ile klasör verilebilir (varsayılanlar repo içi `veriCek/etiketli_csv` ve `veriCek/etiketli_excel`).
- `veriCek/py Dosyaları/process_batch.py`, `check_models.py` — Gemini API (anahtar zorunlu).

## Çıktılar (yerel, commitlenmez)

- `processed/` — split pickle, model ara çıktıları
- `tahminler/` — örnek tahmin CSV’leri
- `model_karsilastirma_raporu.pdf`

Sanal ortamı proje içinde `sanal_ortam` gibi klasörlere koymayın; depo kökünde `.venv` kullanın.
