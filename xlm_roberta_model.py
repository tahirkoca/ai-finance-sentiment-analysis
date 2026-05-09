# ============================================================
# 03_xlm_roberta.py
# XLM-RoBERTa Modeli
# Önce: 00_preprocessing.py çalıştırılmış olmalı
# ============================================================

import pickle, os, time
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns

from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          TrainingArguments, Trainer, DataCollatorWithPadding)
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, f1_score)

SEED       = 42
MAX_LEN    = 64
BATCH_SIZE = 32
EPOCHS     = 4
BERT_MODEL = "cardiffnlp/twitter-xlm-roberta-base-sentiment"
OUT_DIR    = "processed"
os.makedirs(f"{OUT_DIR}/xlm_roberta", exist_ok=True)

np.random.seed(SEED)
torch.manual_seed(SEED)

CLASS_NAMES = ["Olumsuz", "Nötr", "Olumlu"]
INV_LABEL   = {0: "olumsuz", 1: "nötr", 2: "olumlu"}

# ── GPU kontrolü ───────────────────────────────────────────
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🖥️  Cihaz: {device.upper()}")
if device == "cuda":
    print(f"   GPU: {torch.cuda.get_device_name(0)}")
else:
    print("   ⚠️  GPU bulunamadı! Eğitim çok yavaş olacak.")

# ── Veriyi yükle ───────────────────────────────────────────
print("\n📂 Split verisi yükleniyor...")
with open(f"{OUT_DIR}/splits.pkl", "rb") as f:
    splits = pickle.load(f)

X_tr, X_val, X_te = splits["X_tr"], splits["X_val"], splits["X_te"]
y_tr, y_val, y_te = splits["y_tr"], splits["y_val"], splits["y_te"]
print(f"  Train: {len(X_tr):,} | Val: {len(X_val):,} | Test: {len(X_te):,}")

# ── Tokenizer ──────────────────────────────────────────────
print(f"\n🔢 Tokenizer yükleniyor: {BERT_MODEL}")
bert_tok = AutoTokenizer.from_pretrained(BERT_MODEL)

def tokenize(texts):
    return bert_tok(list(texts), max_length=MAX_LEN,
                    truncation=True, padding=True)

print("  Tokenize ediliyor...")
enc_tr  = tokenize(X_tr)
enc_val = tokenize(X_val)
enc_te  = tokenize(X_te)

# ── Dataset sınıfı ─────────────────────────────────────────
class TweetDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels=None):
        self.encodings = encodings
        self.labels    = labels
    def __len__(self):
        return len(self.encodings["input_ids"])
    def __getitem__(self, i):
        item = {k: torch.tensor(v[i]) for k, v in self.encodings.items()}
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[i])
        return item

ds_tr  = TweetDataset(enc_tr,  list(y_tr))
ds_val = TweetDataset(enc_val, list(y_val))
ds_te  = TweetDataset(enc_te,  list(y_te))

# ── Metrikler ──────────────────────────────────────────────
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1_macro": f1_score(labels, preds, average="macro"),
    }

# ── Model ──────────────────────────────────────────────────
print(f"\n🏗️  Model yükleniyor: {BERT_MODEL}")
model = AutoModelForSequenceClassification.from_pretrained(
    BERT_MODEL, num_labels=3, ignore_mismatched_sizes=True)

# ── Eğitim ─────────────────────────────────────────────────
print("\n🚀 XLM-RoBERTa eğitiliyor...")
t0 = time.time()

args = TrainingArguments(
    output_dir                  = f"{OUT_DIR}/xlm_roberta/checkpoints",
    num_train_epochs            = EPOCHS,
    per_device_train_batch_size = BATCH_SIZE,
    per_device_eval_batch_size  = 64,
    learning_rate               = 2e-5,
    weight_decay                = 0.01,
    warmup_ratio                = 0.1,
    evaluation_strategy         = "epoch",
    save_strategy               = "epoch",
    load_best_model_at_end      = True,
    metric_for_best_model       = "f1_macro",
    logging_steps               = 100,
    seed                        = SEED,
    fp16                        = (device == "cuda"),
    dataloader_num_workers      = 0,
    gradient_accumulation_steps = 2,
)

trainer = Trainer(
    model           = model,
    args            = args,
    train_dataset   = ds_tr,
    eval_dataset    = ds_val,
    compute_metrics = compute_metrics,
    data_collator   = DataCollatorWithPadding(bert_tok),
)
trainer.train()
train_duration = round((time.time() - t0) / 60, 2)
print(f"  ✅ Eğitim tamamlandı ({train_duration} dk)")

# ── Değerlendirme ──────────────────────────────────────────
val_out = trainer.predict(ds_val)
te_out  = trainer.predict(ds_te)

y_pred_val = np.argmax(val_out.predictions, axis=-1)
y_pred_te  = np.argmax(te_out.predictions,  axis=-1)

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
sns.heatmap(cm, annot=True, fmt="d", cmap="Greens",
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
ax.set_title(f"XLM-RoBERTa — Confusion Matrix\nAcc: {test_acc:.4f}",
             fontweight="bold")
ax.set_ylabel("Gerçek"); ax.set_xlabel("Tahmin")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/xlm_roberta/confusion_matrix.png", dpi=150)
print(f"  ✅ Confusion matrix kaydedildi")

# ── Etiketsiz veri tahmini ─────────────────────────────────
print("\n🔮 Etiketsiz veri tahmin ediliyor...")
df_unlab = pd.read_csv(f"{OUT_DIR}/unlabeled_clean.csv")
texts    = df_unlab["clean_text"].values

model.to(device).eval()
all_preds = []
t1 = time.time()
for i in range(0, len(texts), 128):
    batch = list(texts[i:i+128])
    enc   = bert_tok(batch, max_length=MAX_LEN, truncation=True,
                     padding=True, return_tensors="pt").to(device)
    with torch.no_grad():
        logits = model(**enc).logits
    all_preds.extend(torch.argmax(logits, dim=1).cpu().numpy())
    if i % 10000 == 0:
        print(f"  {i:,} / {len(texts):,} işlendi...")

preds_unlab            = np.array(all_preds)
unlabeled_duration     = round((time.time() - t1) / 60, 2)
df_unlab["pred_enc"]   = preds_unlab
df_unlab["pred_label"] = [INV_LABEL[p] for p in preds_unlab]
df_unlab.to_csv(f"{OUT_DIR}/xlm_roberta/unlabeled_predictions.csv", index=False)
print(f"  ✅ Tahmin tamamlandı ({unlabeled_duration} dk)")
print(df_unlab["pred_label"].value_counts())

# ── Sonuçları kaydet ───────────────────────────────────────
results = {
    "model"                : "XLM-RoBERTa",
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
}
with open(f"{OUT_DIR}/xlm_roberta/results.pkl", "wb") as f:
    pickle.dump(results, f)

trainer.save_model(f"{OUT_DIR}/xlm_roberta/model")
print(f"\n💾 Sonuçlar kaydedildi → {OUT_DIR}/xlm_roberta/results.pkl")
print(f"💾 Model kaydedildi   → {OUT_DIR}/xlm_roberta/model/")
print("🎉 XLM-RoBERTa tamamlandı. Sıradaki adım: 04_report.py")
