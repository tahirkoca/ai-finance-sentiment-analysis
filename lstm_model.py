# ============================================================
# 02_lstm.py
# Bidirectional LSTM Modeli
# Önce: 00_preprocessing.py çalıştırılmış olmalı
# ============================================================

import pickle, os, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (Embedding, LSTM, Dense, Dropout,
                                     Bidirectional, SpatialDropout1D)
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, f1_score)

SEED       = 42
MAX_LEN    = 64
BATCH_SIZE = 32
EPOCHS     = 15
OUT_DIR    = "processed"
os.makedirs(f"{OUT_DIR}/lstm", exist_ok=True)

np.random.seed(SEED)
tf.random.set_seed(SEED)

CLASS_NAMES = ["Olumsuz", "Nötr", "Olumlu"]
INV_LABEL   = {0: "olumsuz", 1: "nötr", 2: "olumlu"}

# ── Veriyi yükle ───────────────────────────────────────────
print("📂 Split verisi yükleniyor...")
with open(f"{OUT_DIR}/splits.pkl", "rb") as f:
    splits = pickle.load(f)

X_tr, X_val, X_te = splits["X_tr"], splits["X_val"], splits["X_te"]
y_tr, y_val, y_te = splits["y_tr"], splits["y_val"], splits["y_te"]
print(f"  Train: {len(X_tr):,} | Val: {len(X_val):,} | Test: {len(X_te):,}")

# ── Tokenizer ──────────────────────────────────────────────
print("\n🔢 Tokenizer hazırlanıyor...")
tok = Tokenizer(num_words=50_000, oov_token="<OOV>")
tok.fit_on_texts(X_tr)
vocab_size = min(len(tok.word_index) + 1, 50_000)
print(f"  Vocab boyutu: {vocab_size:,}")

def encode(texts):
    seq = tok.texts_to_sequences(texts)
    return pad_sequences(seq, maxlen=MAX_LEN, padding="post", truncating="post")

X_tr_seq  = encode(X_tr)
X_val_seq = encode(X_val)
X_te_seq  = encode(X_te)

# ── Model mimarisi ─────────────────────────────────────────
print("\n🏗️  Model oluşturuluyor...")
model = Sequential([
    Embedding(vocab_size, 128, input_length=MAX_LEN),
    SpatialDropout1D(0.3),
    Bidirectional(LSTM(128, return_sequences=True,
                       dropout=0.2, recurrent_dropout=0.2)),
    Bidirectional(LSTM(64,  dropout=0.2, recurrent_dropout=0.2)),
    Dense(64,  activation="relu"),
    Dropout(0.4),
    Dense(32,  activation="relu"),
    Dense(3,   activation="softmax")
])
model.compile(optimizer="adam",
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])
model.summary()

# ── Eğitim ─────────────────────────────────────────────────
print("\n🚀 LSTM eğitiliyor...")
t0 = time.time()
callbacks = [
    EarlyStopping(patience=3, restore_best_weights=True, monitor="val_accuracy"),
    ReduceLROnPlateau(patience=2, factor=0.5, monitor="val_loss")
]
history = model.fit(
    X_tr_seq, y_tr,
    validation_data=(X_val_seq, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=callbacks,
    verbose=1
)
train_duration = round((time.time() - t0) / 60, 2)
print(f"  ✅ Eğitim tamamlandı ({train_duration} dk)")

# ── Değerlendirme ──────────────────────────────────────────
y_pred_val = np.argmax(model.predict(X_val_seq), axis=1)
y_pred_te  = np.argmax(model.predict(X_te_seq),  axis=1)

val_acc = accuracy_score(y_val, y_pred_val)
test_acc= accuracy_score(y_te,  y_pred_te)
f1_mac  = f1_score(y_te, y_pred_te, average="macro")
f1_wei  = f1_score(y_te, y_pred_te, average="weighted")
rep     = classification_report(y_te, y_pred_te, output_dict=True)

print(f"\n📈 Val  Accuracy : {val_acc:.4f}")
print(f"📈 Test Accuracy : {test_acc:.4f}")
print(f"📈 F1-Macro      : {f1_mac:.4f}")
print(f"📈 F1-Weighted   : {f1_wei:.4f}")
print("\n📋 Classification Report:")
print(classification_report(y_te, y_pred_te, target_names=CLASS_NAMES))

# ── Confusion Matrix ───────────────────────────────────────
fig, ax = plt.subplots(figsize=(6, 5))
cm = confusion_matrix(y_te, y_pred_te)
sns.heatmap(cm, annot=True, fmt="d", cmap="Oranges",
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
ax.set_title(f"LSTM — Confusion Matrix\nAcc: {test_acc:.4f}", fontweight="bold")
ax.set_ylabel("Gerçek"); ax.set_xlabel("Tahmin")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/lstm/confusion_matrix.png", dpi=150)

# ── Eğitim Geçmişi ─────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.plot(history.history["accuracy"],     label="Train", marker="o")
ax1.plot(history.history["val_accuracy"], label="Val",   marker="o")
ax1.set_title("LSTM — Accuracy", fontweight="bold")
ax1.set_xlabel("Epoch"); ax1.set_ylabel("Accuracy")
ax1.legend(); ax1.yaxis.grid(True, linestyle="--", alpha=0.6)

ax2.plot(history.history["loss"],     label="Train", marker="o")
ax2.plot(history.history["val_loss"], label="Val",   marker="o")
ax2.set_title("LSTM — Loss", fontweight="bold")
ax2.set_xlabel("Epoch"); ax2.set_ylabel("Loss")
ax2.legend(); ax2.yaxis.grid(True, linestyle="--", alpha=0.6)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/lstm/training_history.png", dpi=150)
print(f"  ✅ Grafikler kaydedildi")

# ── Etiketsiz veri tahmini ─────────────────────────────────
print("\n🔮 Etiketsiz veri tahmin ediliyor...")
df_unlab = pd.read_csv(f"{OUT_DIR}/unlabeled_clean.csv")
t1 = time.time()
X_unlab_seq          = encode(df_unlab["clean_text"].values)
preds_unlab          = np.argmax(
    model.predict(X_unlab_seq, batch_size=256), axis=1)
unlabeled_duration   = round((time.time() - t1) / 60, 2)
df_unlab["pred_enc"] = preds_unlab
df_unlab["pred_label"] = [INV_LABEL[p] for p in preds_unlab]
df_unlab.to_csv(f"{OUT_DIR}/lstm/unlabeled_predictions.csv", index=False)
print(f"  ✅ Tahmin tamamlandı ({unlabeled_duration} dk)")
print(df_unlab["pred_label"].value_counts())

# ── Sonuçları kaydet ───────────────────────────────────────
results = {
    "model"                : "LSTM",
    "val_accuracy"         : val_acc,
    "test_accuracy"        : test_acc,
    "f1_macro"             : f1_mac,
    "f1_weighted"          : f1_wei,
    "f1_olumsuz"           : rep["0"]["f1-score"],
    "f1_nötr"              : rep["1"]["f1-score"],
    "f1_olumlu"            : rep["2"]["f1-score"],
    "precision_macro"      : rep["macro avg"]["precision"],
    "recall_macro"         : rep["macro avg"]["recall"],
    "train_duration_dk"    : train_duration,
    "unlabeled_duration_dk": unlabeled_duration,
    "y_pred_te"            : y_pred_te,
    "preds_unlab"          : preds_unlab,
    "history"              : history.history,
}
with open(f"{OUT_DIR}/lstm/results.pkl", "wb") as f:
    pickle.dump(results, f)

model.save(f"{OUT_DIR}/lstm/lstm_model.h5")
print(f"\n💾 Sonuçlar kaydedildi → {OUT_DIR}/lstm/results.pkl")
print(f"💾 Model kaydedildi   → {OUT_DIR}/lstm/lstm_model.h5")
print("🎉 LSTM tamamlandı. Sıradaki adım: 03_xlm_roberta.py")
