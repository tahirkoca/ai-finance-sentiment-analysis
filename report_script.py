# ============================================================
# 04_report.py
# Karşılaştırma Raporu — PDF çıktısı
# Önce: 01, 02, 03 tamamlanmış olmalı
# ============================================================

import pickle, os, datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.metrics import (confusion_matrix, accuracy_score,
                             classification_report)

OUT_DIR     = "processed"
CLASS_NAMES = ["Olumsuz", "Nötr", "Olumlu"]
COLORS      = {"SVM": "#4C72B0", "LSTM": "#DD8452", "XLM-RoBERTa": "#55A868"}
INV_LABEL   = {0: "olumsuz", 1: "nötr", 2: "olumlu"}

# ── Sonuçları yükle ────────────────────────────────────────
print("📂 Model sonuçları yükleniyor...")

def load(path):
    with open(path, "rb") as f:
        return pickle.load(f)

svm_res  = load(f"{OUT_DIR}/svm/results.pkl")
lstm_res = load(f"{OUT_DIR}/lstm/results.pkl")
xlm_res  = load(f"{OUT_DIR}/xlm_roberta/results.pkl")
all_res  = [svm_res, lstm_res, xlm_res]

with open(f"{OUT_DIR}/splits.pkl", "rb") as f:
    splits = pickle.load(f)
y_te = splits["y_te"]

print("  ✅ SVM, LSTM, XLM-RoBERTa sonuçları yüklendi")

# ── Karşılaştırma tablosu ──────────────────────────────────
METRICS = ["test_accuracy","f1_macro","f1_weighted",
           "precision_macro","recall_macro",
           "f1_olumsuz","f1_nötr","f1_olumlu",
           "train_duration_dk","unlabeled_duration_dk"]

rows = []
for r in all_res:
    rows.append({
        "Model"              : r["model"],
        "Accuracy"           : r["test_accuracy"],
        "F1-Macro"           : r["f1_macro"],
        "F1-Weighted"        : r["f1_weighted"],
        "Precision-Macro"    : r["precision_macro"],
        "Recall-Macro"       : r["recall_macro"],
        "F1-Olumsuz"         : r["f1_olumsuz"],
        "F1-Nötr"            : r["f1_nötr"],
        "F1-Olumlu"          : r["f1_olumlu"],
        "Eğitim (dk)"        : r["train_duration_dk"],
        "Tahmin (dk)"        : r["unlabeled_duration_dk"],
    })
comp = pd.DataFrame(rows).set_index("Model")
best = comp["F1-Macro"].idxmax()

print("\n" + "="*65)
print("  KARŞILAŞTIRMA TABLOSU")
print("="*65)
print(comp.round(4).to_string())
print(f"\n🏆 En iyi model (F1-Macro): {best}")

# ═══════════════════════════════════════════════════════════
#  GRAFİKLER
# ═══════════════════════════════════════════════════════════

# ── G1: Kapak ──────────────────────────────────────────────
def fig_cover():
    fig = plt.figure(figsize=(12, 8))
    fig.patch.set_facecolor("#1A252F")
    ax = fig.add_subplot(111); ax.axis("off")
    kw = dict(ha="center", transform=ax.transAxes)
    ax.text(0.5, 0.82, "Türkçe Twitter Duygu Analizi",
            fontsize=22, fontweight="bold", color="white", **kw)
    ax.text(0.5, 0.70, "Model Karşılaştırma Raporu",
            fontsize=16, color="#AED6F1", **kw)
    ax.text(0.5, 0.58, "SVM  |  Bidirectional LSTM  |  XLM-RoBERTa",
            fontsize=13, color="#85C1E9", **kw)
    ax.text(0.5, 0.44, f"🏆  En İyi Model: {best}",
            fontsize=15, fontweight="bold", color="#F9E79F", **kw)
    ax.text(0.5, 0.30, "Amaç: Twitter Verisiyle Yatırım Davranışı Analizi",
            fontsize=11, color="#BDC3C7", style="italic", **kw)
    ax.text(0.5, 0.18, f"Oluşturulma: {datetime.datetime.now().strftime('%d.%m.%Y %H:%M')}",
            fontsize=10, color="#BDC3C7", **kw)
    return fig

# ── G2: Özet Tablo ─────────────────────────────────────────
def fig_table():
    fig, ax = plt.subplots(figsize=(16, 3.5))
    ax.axis("off")
    cols     = list(comp.columns)
    tbl_data = comp.round(4).reset_index().values.tolist()
    tbl = ax.table(cellText=tbl_data, colLabels=["Model"] + cols,
                   loc="center", cellLoc="center")
    tbl.auto_set_font_size(False); tbl.set_fontsize(8.5); tbl.scale(1, 2.2)
    for j in range(len(cols) + 1):
        tbl[0, j].set_facecolor("#2C3E50")
        tbl[0, j].set_text_props(color="white", fontweight="bold")
    best_row = list(comp.index).index(best) + 1
    for j in range(len(cols) + 1):
        tbl[best_row, j].set_facecolor("#D5F5E3")
    ax.set_title("Model Karşılaştırma Tablosu  (🟢 En iyi F1-Macro)",
                 fontsize=13, fontweight="bold", pad=15)
    plt.tight_layout()
    return fig

# ── G3: Genel Metrik Bar ───────────────────────────────────
def fig_metrics():
    fig, ax = plt.subplots(figsize=(13, 5))
    metrics = ["Accuracy","F1-Macro","F1-Weighted","Precision-Macro","Recall-Macro"]
    x = np.arange(len(metrics)); w = 0.22
    for i, (mdl, row) in enumerate(comp.iterrows()):
        ax.bar(x + i*w, [row[m] for m in metrics], w,
               label=mdl, color=list(COLORS.values())[i],
               edgecolor="black", linewidth=0.5)
    ax.set_xticks(x + w); ax.set_xticklabels(metrics, fontsize=11)
    ax.set_ylim(0, 1.08); ax.set_ylabel("Skor", fontsize=12)
    ax.set_title("Genel Metrik Karşılaştırması", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11); ax.yaxis.grid(True, linestyle="--", alpha=0.6)
    ax.set_axisbelow(True)
    plt.tight_layout(); return fig

# ── G4: Sınıf Bazlı F1 ────────────────────────────────────
def fig_class_f1():
    fig, ax = plt.subplots(figsize=(10, 5))
    metrics = ["F1-Olumsuz","F1-Nötr","F1-Olumlu"]
    x = np.arange(len(metrics)); w = 0.22
    for i, (mdl, row) in enumerate(comp.iterrows()):
        ax.bar(x + i*w, [row[m] for m in metrics], w,
               label=mdl, color=list(COLORS.values())[i],
               edgecolor="black", linewidth=0.5)
    ax.set_xticks(x + w)
    ax.set_xticklabels(["F1 — Olumsuz","F1 — Nötr","F1 — Olumlu"], fontsize=11)
    ax.set_ylim(0, 1.08); ax.set_ylabel("F1 Skoru", fontsize=12)
    ax.set_title("Sınıf Bazlı F1 Karşılaştırması", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11); ax.yaxis.grid(True, linestyle="--", alpha=0.6)
    ax.set_axisbelow(True)
    plt.tight_layout(); return fig

# ── G5: Radar Chart ────────────────────────────────────────
def fig_radar():
    metrics = ["Accuracy","F1-Macro","F1-Weighted","Precision-Macro","Recall-Macro"]
    N = len(metrics)
    angles = [n / float(N) * 2 * np.pi for n in range(N)] + \
             [0 / float(N) * 2 * np.pi]
    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
    for i, (mdl, row) in enumerate(comp.iterrows()):
        vals = [row[m] for m in metrics] + [row[metrics[0]]]
        ax.plot(angles, vals, "o-", linewidth=2,
                label=mdl, color=list(COLORS.values())[i])
        ax.fill(angles, vals, alpha=0.10, color=list(COLORS.values())[i])
    ax.set_xticks(angles[:-1]); ax.set_xticklabels(metrics, fontsize=10)
    ax.set_ylim(0, 1)
    ax.set_title("Radar — Genel Performans", fontsize=14,
                 fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))
    plt.tight_layout(); return fig

# ── G6: Confusion Matrix'ler ───────────────────────────────
def fig_confusion():
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    cmaps = ["Blues", "Oranges", "Greens"]
    for ax, r, cmap in zip(axes, all_res, cmaps):
        cm = confusion_matrix(y_te, r["y_pred_te"])
        sns.heatmap(cm, annot=True, fmt="d", cmap=cmap,
                    xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                    ax=ax, linewidths=0.5)
        ax.set_title(f"{r['model']}\nAcc: {r['test_accuracy']:.4f}",
                     fontsize=13, fontweight="bold")
        ax.set_ylabel("Gerçek"); ax.set_xlabel("Tahmin")
    fig.suptitle("Confusion Matrix Karşılaştırması",
                 fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout(); return fig

# ── G7: LSTM Eğitim Geçmişi ───────────────────────────────
def fig_lstm_history():
    h = lstm_res["history"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(h["accuracy"],     label="Train", marker="o")
    ax1.plot(h["val_accuracy"], label="Val",   marker="o")
    ax1.set_title("LSTM — Accuracy", fontweight="bold")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Accuracy")
    ax1.legend(); ax1.yaxis.grid(True, linestyle="--", alpha=0.6)
    ax2.plot(h["loss"],     label="Train", marker="o")
    ax2.plot(h["val_loss"], label="Val",   marker="o")
    ax2.set_title("LSTM — Loss", fontweight="bold")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Loss")
    ax2.legend(); ax2.yaxis.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout(); return fig

# ── G8: Süre Karşılaştırması ───────────────────────────────
def fig_duration():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    models = [r["model"] for r in all_res]
    colors = list(COLORS.values())

    egitim = [r["train_duration_dk"] for r in all_res]
    tahmin = [r["unlabeled_duration_dk"] for r in all_res]

    axes[0].bar(models, egitim, color=colors, edgecolor="black", linewidth=0.5)
    axes[0].set_title("Eğitim Süresi (dk)", fontweight="bold")
    axes[0].set_ylabel("Dakika"); axes[0].yaxis.grid(True, linestyle="--", alpha=0.6)
    for i, v in enumerate(egitim):
        axes[0].text(i, v + 0.5, f"{v} dk", ha="center", fontsize=10)

    axes[1].bar(models, tahmin, color=colors, edgecolor="black", linewidth=0.5)
    axes[1].set_title("Etiketsiz Veri Tahmin Süresi (dk)", fontweight="bold")
    axes[1].set_ylabel("Dakika"); axes[1].yaxis.grid(True, linestyle="--", alpha=0.6)
    for i, v in enumerate(tahmin):
        axes[1].text(i, v + 0.1, f"{v} dk", ha="center", fontsize=10)

    plt.tight_layout(); return fig

# ── G9: Yatırım Duygu Sayfası ─────────────────────────────
def fig_investment():
    best_res = next(r for r in all_res if r["model"] == best)
    preds    = best_res["preds_unlab"]
    total    = len(preds)
    pos_r    = (preds == 2).sum() / total
    neg_r    = (preds == 0).sum() / total
    neu_r    = (preds == 1).sum() / total
    score    = pos_r - neg_r

    renk  = ("#27AE60" if score >  0.15 else
             "#E74C3C" if score < -0.15 else "#F39C12")
    yorum = ("🟢 OLUMLU — Yatırımcı güveni yüksek" if score >  0.15 else
             "🔴 OLUMSUZ — Yatırımcı güveni düşük"  if score < -0.15 else
             "🟡 NÖTR — Kararsız piyasa ortamı")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Sol: pasta grafik
    ax1 = axes[0]
    wedge_colors = ["#E74C3C","#95A5A6","#27AE60"]
    ax1.pie([neg_r, neu_r, pos_r],
            labels=["Olumsuz","Nötr","Olumlu"],
            colors=wedge_colors, autopct="%1.1f%%",
            startangle=90, textprops={"fontsize": 12})
    ax1.set_title(f"Duygu Dağılımı\n({best} modeli ile)",
                  fontsize=13, fontweight="bold")

    # Sağ: metin özeti
    ax2 = axes[1]; ax2.axis("off")
    kw = dict(ha="center", transform=ax2.transAxes)
    ax2.text(0.5, 0.88, "Yatırım Duygu Analizi",
             fontsize=15, fontweight="bold", **kw)
    ax2.text(0.5, 0.72, f"Duygu Skoru (Pozitif − Negatif):",
             fontsize=12, color="gray", **kw)
    ax2.text(0.5, 0.57, f"{score:+.4f}",
             fontsize=26, fontweight="bold", color=renk, **kw)
    ax2.text(0.5, 0.40, yorum,
             fontsize=13, **kw)
    ax2.text(0.5, 0.22,
             f"Olumlu: {pos_r:.1%}   Nötr: {neu_r:.1%}   Olumsuz: {neg_r:.1%}",
             fontsize=11, color="gray", **kw)
    ax2.text(0.5, 0.08, f"Toplam analiz edilen tweet: {total:,}",
             fontsize=10, color="gray", **kw)

    plt.tight_layout(); return fig

# ═══════════════════════════════════════════════════════════
#  PDF OLUŞTUR
# ═══════════════════════════════════════════════════════════
output_path = "model_karsilastirma_raporu.pdf"
print(f"\n📄 PDF oluşturuluyor → {output_path}")

with PdfPages(output_path) as pdf:
    for fn, label in [
        (fig_cover,        "Kapak"),
        (fig_table,        "Özet Tablo"),
        (fig_metrics,      "Genel Metrik Bar"),
        (fig_class_f1,     "Sınıf Bazlı F1"),
        (fig_radar,        "Radar Chart"),
        (fig_confusion,    "Confusion Matrix"),
        (fig_lstm_history, "LSTM Eğitim Geçmişi"),
        (fig_duration,     "Süre Karşılaştırması"),
        (fig_investment,   "Yatırım Duygu Analizi"),
    ]:
        print(f"  ✏️  {label} ekleniyor...")
        fig = fn()
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

print(f"\n✅ Rapor hazır → {output_path}")
print("🎉 Tüm pipeline tamamlandı!")
