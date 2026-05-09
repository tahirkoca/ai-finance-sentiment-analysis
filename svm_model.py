# ============================================================
# 01_svm.py
# SVM Modeli — TF-IDF + LinearSVC
# Önce: 00_preprocessing.py çalıştırılmış olmalı
# ============================================================

import pickle, os
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, f1_score)
import matplotlib.pyplot as plt
import seaborn as sns
import time

SEED    = 42
OUT_DIR = "processed"
os.makedirs(f"{OUT_DIR}/svm", exist_ok=True)

CLASS_NAMES = ["Olumsuz", "Nötr", "Olumlu"]

# ── Veriyi yükle ───────────────────────────────────────────
print("📂 Split verisi yükleniyor...")
with open(f"{OUT_DIR}/splits.pkl", "rb") as f:
    splits = pickle.load(f)

X_tr, X_val, X_te = splits["X_tr"], splits["X_val"], splits["X_te"]
y_tr, y_val, y_te = splits["y_tr"], splits["y_val"], splits["y_te"]
print(f"  Train: {len(X_tr):,} | Val: {len(X_val):,} | Test: {len(X_te):,}")

# ── TF-IDF ─────────────────────────────────────────────────
print("\n🔢 TF-IDF hesaplanıyor...")
t0 = time.time()
tfidf = TfidfVectorizer(
    ngram_range=(1, 2),
    max_features=100_000,
    sublinear_tf=True,
    min_df=2
)
X_tr_tfidf  = tfidf.fit_transform(X_tr)
X_val_tfidf = tfidf.transform(X_val)
X_te_tfidf  = tfidf.transform(X_te)
print(f"  ✅ TF-IDF tamamlandı ({time.time()-t0:.1f}s)")

# ── Model eğitimi ──────────────────────────────────────────
print("\n🚀 SVM eğitiliyor...")
t1 = time.time()
svm = LinearSVC(C=1.0, max_iter=2000, random_state=SEED)
svm.fit(X_tr_tfidf, y_tr)
train_duration = round((time.time() - t1) / 60, 2)
print(f"  ✅ Eğitim tamamlandı ({train_duration} dk)")

# ── Değerlendirme ──────────────────────────────────────────
y_pred_val = svm.predict(X_val_tfidf)
y_pred_te  = svm.predict(X_te_tfidf)

val_acc  = accuracy_score(y_val, y_pred_val)
test_acc = accuracy_score(y_te,  y_pred_te)
f1_mac   = f1_score(y_te, y_pred_te, average="macro")
f1_wei   = f1_score(y_te, y_pred_te, average="weighted")
rep      = classification_report(y_te, y_pred_te, output_dict=True)

print(f"\n📈 Val  Accuracy : {val_acc:.4f}")
print(f"📈 Test Accuracy : {test_acc:.4f}")
print(f"📈 F1-Macro      : {f1_mac:.4f}")
print(f"📈 F1-Weighted   : {f1_wei:.4f}")
print("\n📋 Classification Report:")
print(classification_report(y_te, y_pred_te, target_names=CLASS_NAMES))

# ── Confusion Matrix ───────────────────────────────────────
fig, ax = plt.subplots(figsize=(6, 5))
cm = confusion_matrix(y_te, y_pred_te)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
ax.set_title(f"SVM — Confusion Matrix\nAcc: {test_acc:.4f}", fontweight="bold")
ax.set_ylabel("Gerçek"); ax.set_xlabel("Tahmin")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/svm/confusion_matrix.png", dpi=150)
print(f"  ✅ {OUT_DIR}/svm/confusion_matrix.png")

# ── Etiketsiz veri tahmini ─────────────────────────────────
print("\n🔮 Etiketsiz veri tahmin ediliyor...")
INV_LABEL = {0: "olumsuz", 1: "nötr", 2: "olumlu"}
df_unlab  = pd.read_csv(f"{OUT_DIR}/unlabeled_clean.csv")
t2 = time.time()
X_unlab_tfidf        = tfidf.transform(df_unlab["clean_text"].values)
preds_unlab          = svm.predict(X_unlab_tfidf)
unlabeled_duration   = round((time.time() - t2) / 60, 2)
df_unlab["pred_enc"] = preds_unlab
df_unlab["pred_label"] = [INV_LABEL[p] for p in preds_unlab]
df_unlab.to_csv(f"{OUT_DIR}/svm/unlabeled_predictions.csv", index=False)
print(f"  ✅ Tahmin tamamlandı ({unlabeled_duration} dk)")
print(df_unlab["pred_label"].value_counts())

# ── Sonuçları kaydet ───────────────────────────────────────
results = {
    "model"             : "SVM",
    "val_accuracy"      : val_acc,
    "test_accuracy"     : test_acc,
    "f1_macro"          : f1_mac,
    "f1_weighted"       : f1_wei,
    "f1_olumsuz"        : rep["0"]["f1-score"],
    "f1_nötr"           : rep["1"]["f1-score"],
    "f1_olumlu"         : rep["2"]["f1-score"],
    "precision_macro"   : rep["macro avg"]["precision"],
    "recall_macro"      : rep["macro avg"]["recall"],
    "train_duration_dk" : train_duration,
    "unlabeled_duration_dk": unlabeled_duration,
    "y_pred_te"         : y_pred_te,
    "preds_unlab"       : preds_unlab,
}
with open(f"{OUT_DIR}/svm/results.pkl", "wb") as f:
    pickle.dump(results, f)

print(f"\n💾 Sonuçlar kaydedildi → {OUT_DIR}/svm/results.pkl")
print("🎉 SVM tamamlandı. Sıradaki adım: 02_lstm.py")
