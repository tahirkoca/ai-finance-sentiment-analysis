# ============================================================
# 00_preprocessing.py
# Ortak veri hazırlığı — Bir kez çalıştır, çıktıları kaydet
# Diğer tüm modeller bu dosyanın çıktısını kullanır
# ============================================================

import pandas as pd
import numpy as np
import re, os, pickle
from pathlib import Path
from sklearn.model_selection import train_test_split

SEED     = 42
np.random.seed(SEED)

REPO_ROOT = Path(__file__).resolve().parent


def _path_from_env(name: str, default: Path) -> str:
    v = os.environ.get(name)
    return v if v else str(default)


# ── Klasör/Dosya yolları — varsayılanlar repo köküne göredir; LABELED_DIR / UNLABELED_FILE ortam değişkeni ile ezilebilir
LABELED_DIR = _path_from_env(
    "LABELED_DIR",
    REPO_ROOT / "veriCek" / "Eğitim Verisi" / "Etiketli Eğitim Verisi" / "XLSX",
)
UNLABELED_FILE = _path_from_env(
    "UNLABELED_FILE",
    REPO_ROOT
    / "veriCek"
    / "Ham Veriler"
    / "2024-2025(Birleşik Yorumlanacak Veri).xlsx",
)
OUT_DIR     = "processed"
os.makedirs(OUT_DIR, exist_ok=True)

# ── Kolon isimleri — kendi dosyanla eşleştir ───────────────
TEXT_COL  = "text"         # tweet metni kolonu
LABEL_COL = "sentiment"    # etiket kolonu (sadece etiketli veri için)

# ── Etiket haritası ────────────────────────────────────────
LABEL_MAP = {"olumsuz": 0, "nötr": 1, "olumlu": 2}

# ── Türkçe stopword ────────────────────────────────────────
TR_STOPWORDS = {
    "ve","ile","bu","bir","da","de","mi","mu","mü","ama",
    "için","gibi","kadar","daha","çok","en","hem","ya",
    "ki","ne","o","bu","şu","ben","sen","biz","siz",
    "olan","var","yok","ise"
}

# ── Temizleme fonksiyonu ───────────────────────────────────
def clean_tweet(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+",         " ", text)
    text = re.sub(r"@\w+",                   " ", text)
    text = re.sub(r"#(\w+)",              r"\1", text)
    text = re.sub(r"[^\w\sğüşıöçĞÜŞİÖÇ]", " ", text)
    text = re.sub(r"\d+",                    " ", text)
    text = re.sub(r"\s+",                    " ", text).strip()
    tokens = [w for w in text.split()
              if w not in TR_STOPWORDS and len(w) > 1]
    return " ".join(tokens)

# ── Excel dosyalarını klasörden oku ve birleştir ────────────
def load_excels(klasor: str, zorunlu_kolon: str) -> pd.DataFrame:
    dosyalar = sorted([
        f for f in os.listdir(klasor)
        if f.endswith((".xlsx", ".xls")) and not f.startswith("._") and not f.startswith("~$")
    ])
    if not dosyalar:
        raise FileNotFoundError(f"'{klasor}' klasöründe Excel dosyası bulunamadı!")

    parcalar = []
    for dosya in dosyalar:
        yol = os.path.join(klasor, dosya)
        df  = pd.read_excel(yol)
        # Kolon adı kontrolü
        if zorunlu_kolon not in df.columns:
            mevcut = list(df.columns)
            raise ValueError(
                f"'{dosya}' dosyasında '{zorunlu_kolon}' kolonu yok!\n"
                f"  Mevcut kolonlar: {mevcut}\n"
                f"  → TEXT_COL / LABEL_COL değerlerini güncelle."
            )
        parcalar.append(df)
        print(f"  ✅ {dosya:<35} {len(df):>7,} satır")

    birlesik = pd.concat(parcalar, ignore_index=True)
    print(f"  {'─'*50}")
    print(f"  📦 Toplam: {len(birlesik):,} satır ({len(dosyalar)} dosya)\n")
    return birlesik

# ── Veri yükleme ───────────────────────────────────────────
print("📂 Etiketli veriler yükleniyor...")
df_lab = load_excels(LABELED_DIR, TEXT_COL)

print("📂 Etiketsiz veriler yükleniyor...")
# Etiketsiz veriyi artık tek bir dosyadan okuyoruz
df_unlab = pd.read_excel(UNLABELED_FILE)
if TEXT_COL not in df_unlab.columns:
    raise ValueError(f"'{UNLABELED_FILE}' dosyasında '{TEXT_COL}' kolonu yok!")
print(f"  ✅ {os.path.basename(UNLABELED_FILE):<35} {len(df_unlab):>7,} satır")

# Kolon isimlerini standartlaştır
df_lab   = df_lab.rename(columns={TEXT_COL: "text", LABEL_COL: "label"})
df_unlab = df_unlab.rename(columns={TEXT_COL: "text"})

# ── Etiket dağılımı ────────────────────────────────────────
print("\n📊 Etiket dağılımı:")
print(df_lab["label"].value_counts())

# ── Temizleme ──────────────────────────────────────────────
print("\n🧹 Temizleniyor...")
df_lab["clean_text"]   = df_lab["text"].apply(clean_tweet)
df_unlab["clean_text"] = df_unlab["text"].apply(clean_tweet)

# Boş satırları düşür
df_lab   = df_lab[df_lab["clean_text"].str.strip() != ""]
df_unlab = df_unlab[df_unlab["clean_text"].str.strip() != ""]

# Etiket encode
df_lab["label_enc"] = df_lab["label"].str.lower().map(LABEL_MAP)
df_lab.dropna(subset=["label_enc"], inplace=True)
df_lab["label_enc"] = df_lab["label_enc"].astype(int)

# ── Train / Val / Test bölme (%80 / %10 / %10) ────────────
print("\n✂️  Veri bölünüyor...")
X = df_lab["clean_text"].values
y = df_lab["label_enc"].values

X_tr, X_tmp, y_tr, y_tmp = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y)
X_val, X_te, y_val, y_te = train_test_split(
    X_tmp, y_tmp, test_size=0.5, random_state=SEED, stratify=y_tmp)

print(f"  Train : {len(X_tr):,}")
print(f"  Val   : {len(X_val):,}")
print(f"  Test  : {len(X_te):,}")

# ── Kaydet ─────────────────────────────────────────────────
print("\n💾 Kaydediliyor...")

# Split verileri
splits = {
    "X_tr": X_tr, "X_val": X_val, "X_te": X_te,
    "y_tr": y_tr, "y_val": y_val, "y_te": y_te,
}
with open(f"{OUT_DIR}/splits.pkl", "wb") as f:
    pickle.dump(splits, f)

# Etiketsiz veri (clean_text kolonu)
df_unlab[["text","clean_text"]].to_csv(
    f"{OUT_DIR}/unlabeled_clean.csv", index=False)

print(f"  ✅ {OUT_DIR}/splits.pkl")
print(f"  ✅ {OUT_DIR}/unlabeled_clean.csv")
print("\n🎉 Ön işleme tamamlandı. Sıradaki adım: 01_svm.py")
