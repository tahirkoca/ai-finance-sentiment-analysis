# AI Financial Sentiment Analysis

**EN:** Compare **SVM** (TF-IDF + LinearSVC), **bidirectional LSTM** (TensorFlow), and **XLM-RoBERTa** (Hugging Face) on **Turkish** finance- and social-style text. One shared preprocessing step feeds all models; artifacts live under `processed/`.

**TR:** Türkçe finans ve sosyal medya metinlerinde **duygu analizi** için üç model karşılaştırması: **SVM**, **çift yönlü LSTM** ve **XLM-RoBERTa**. Ön işleme bir kez çalışır; çıktılar `processed/` altında paylaşılır.

License / Lisans: [MIT](LICENSE)

---

### Dil seçimi · Language

| [Türkçe](#türkçe) | [English](#english) |
|-------------------|---------------------|

---

## Türkçe

### Özet

Bu repo, etiketli Excel verisinden başlayarak train/validation/test bölmeleri üretir, üç farklı model eğitir/değerlendirir ve isteğe bağlı PDF karşılaştırma raporu oluşturur. Ham veri ve API anahtarları repoda yoktur; `.gitignore` ile yerelde tutulur.

### Kullanılan kütüphaneler

| Kütüphane | Ana kullanım |
|-----------|----------------|
| [pandas](https://pandas.pydata.org/) | Excel/CSV, veri birleştirme |
| [NumPy](https://numpy.org/) | Sayısal dizi işlemleri |
| [scikit-learn](https://scikit-learn.org/) | TF-IDF, LinearSVC, metrikler, bölme |
| [OpenPyXL](https://openpyxl.readthedocs.io/) | Excel okuma/yazma |
| [Matplotlib](https://matplotlib.org/) / [Seaborn](https://seaborn.pydata.org/) | Grafikler, karmaşıklık matrisi |
| [TensorFlow](https://www.tensorflow.org/) | LSTM sınıflandırıcı |
| [PyTorch](https://pytorch.org/) | Transformer modeli için tensör backend |
| [Hugging Face Transformers](https://huggingface.co/docs/transformers) | XLM-RoBERTa tokenizer ve sınıflandırma |
| [tqdm](https://tqdm.github.io/) | İlerleme çubukları |

**İsteğe bağlı (veriCek betikleri):** [google-generativeai](https://github.com/google-gemini/generative-ai-python) (Gemini API).

### Gereksinimler

- Python 3.10+ önerilir.
- `tensorflow` ve `torch` aynı ortamda kurulabilir; disk ve kurulum süresi büyüktür. Yalnızca LSTM veya yalnızca transformer denemek için `requirements.txt` içinden ilgili satırları geçici olarak çıkarabilirsiniz.

### Kurulum

```powershell
cd AIFinanceModels
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Gemini ile etiketleme/yardımcı betikler:

```powershell
pip install -r requirements-vericek.txt
```

API anahtarı: `.env.example` dosyasını `.env` olarak kopyalayın veya ortam değişkeni kullanın: `GEMINI_API_KEY` veya `GOOGLE_API_KEY`.

### Veri yerleşimi

| Amaç | Konum |
|------|--------|
| Etiketli eğitim Excel’leri | `veriCek/Eğitim Verisi/Etiketli Eğitim Verisi/XLSX/` |
| Etiketsiz tahmin Excel’i | `veriCek/Ham Veriler/2024-2025(Birleşik Yorumlanacak Veri).xlsx` (adı `preprocessing.py` ile uyumlu olmalı) |
| CSV → Excel (isteğe bağlı) | Girdi: `veriCek/etiketli_csv/`, çıktı: `veriCek/etiketli_excel/` |

Kolonlar: etiketli veride `text`, `sentiment`; etiketsizde en az `text` (`preprocessing.py` içinde `TEXT_COL` / `LABEL_COL` ile değiştirilebilir). Özel yol: `LABELED_DIR`, `UNLABELED_FILE` ortam değişkenleri.

### Çalıştırma sırası

1. `python preprocessing.py` → `processed/splits.pkl`, `processed/unlabeled_clean.csv`
2. Modeller (sıra serbest): `svm_model.py`, `lstm_model.py`, `xlm_roberta_model.py`
3. `python report_script.py` → `model_karsilastirma_raporu.pdf`
4. İsteğe bağlı: `python cleanup.py`

### Yardımcı betikler

- `veriCek/py Dosyaları/csv_to_excel.py` — `--input` / `--output`
- `veriCek/py Dosyaları/process_batch.py`, `check_models.py` — Gemini (anahtar zorunlu)

### Yerel üretilen dosyalar

Pipeline çalıştıkça oluşur: `processed/`, `tahminler/`, `model_karsilastirma_raporu.pdf`. Repoda yer almazlar (bkz. [`.gitignore`](.gitignore)). Sanal ortamı tercihen kökte `.venv` ile tutun; proje içine gömülü `sanal_ortam` klasörü kullanmayın.

---

## English

### Overview

This repository prepares train/validation/test splits from labeled Excel files, trains or fine-tunes three sentiment classifiers, and can build a comparison PDF report. Raw spreadsheets and secrets are not tracked; use `.gitignore` and local paths or environment overrides.

### Libraries

| Library | Role |
|---------|------|
| [pandas](https://pandas.pydata.org/) | Excel/CSV I/O and tabular prep |
| [NumPy](https://numpy.org/) | Numerical arrays |
| [scikit-learn](https://scikit-learn.org/) | TF-IDF, LinearSVC, metrics, splitting |
| [OpenPyXL](https://openpyxl.readthedocs.io/) | Excel read/write |
| [Matplotlib](https://matplotlib.org/) / [Seaborn](https://seaborn.pydata.org/) | Plots and confusion matrices |
| [TensorFlow](https://www.tensorflow.org/) | Bidirectional LSTM classifier |
| [PyTorch](https://pytorch.org/) | Backend for the transformer run |
| [Hugging Face Transformers](https://huggingface.co/docs/transformers) | XLM-RoBERTa tokenizer and heads |
| [tqdm](https://tqdm.github.io/) | Progress bars |

**Optional (`veriCek/` helpers):** [google-generativeai](https://github.com/google-gemini/generative-ai-python) for Gemini.

### Requirements

- Python 3.10+ recommended.
- Installing both **TensorFlow** and **PyTorch** is convenient but heavy; trim `requirements.txt` if you only need LSTM or only the transformer path.

### Setup

```powershell
cd AIFinanceModels
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Optional Gemini tooling:

```powershell
pip install -r requirements-vericek.txt
```

Set `GEMINI_API_KEY` or `GOOGLE_API_KEY` (see `.env.example`).

### Data layout

| Purpose | Path |
|---------|------|
| Labeled training workbooks | `veriCek/Eğitim Verisi/Etiketli Eğitim Verisi/XLSX/` |
| Unlabeled inference workbook | `veriCek/Ham Veriler/2024-2025(Birleşik Yorumlanacak Veri).xlsx` (must match `preprocessing.py`) |
| Optional CSV → Excel | Input: `veriCek/etiketli_csv/`, output: `veriCek/etiketli_excel/` |

Expected columns: labeled data uses `text` and `sentiment`; unlabeled needs at least `text` (configurable via `TEXT_COL` / `LABEL_COL`). Override paths with `LABELED_DIR` and `UNLABELED_FILE` if needed.

### Run order

1. `python preprocessing.py` → `processed/splits.pkl`, `processed/unlabeled_clean.csv`
2. Models (any order): `svm_model.py`, `lstm_model.py`, `xlm_roberta_model.py`
3. `python report_script.py` → `model_karsilastirma_raporu.pdf`
4. Optional: `python cleanup.py`

### Helper scripts

- `veriCek/py Dosyaları/csv_to_excel.py` — `--input` / `--output`
- `veriCek/py Dosyaları/process_batch.py`, `check_models.py` — Gemini (API key required)

### Locally generated files

Created when you run the pipeline: `processed/`, `tahminler/`, `model_karsilastirma_raporu.pdf`. They are excluded from the repo (see [`.gitignore`](.gitignore)). Prefer a root-level `.venv` rather than embedding a venv under `veriCek/`.
