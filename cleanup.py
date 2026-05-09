# ============================================================
# 05_cleanup.py
# Rapor oluştuktan sonra gereksiz dosyaları temizler
# Saklanacaklar: PDF raporu + unlabeled tahminler + modeller
# ============================================================

import os, shutil

OUT_DIR = "processed"

# ── Ne silinir, ne saklanır ────────────────────────────────
#
#  ✅ SAKLANIR:
#    - model_karsilastirma_raporu.pdf
#    - processed/svm/unlabeled_predictions.csv
#    - processed/lstm/unlabeled_predictions.csv
#    - processed/xlm_roberta/unlabeled_predictions.csv
#
#  🗑️  SİLİNİR:
#    - processed/ içindeki her şey (tahminler hariç)

SAKLANACAKLAR = {
    f"{OUT_DIR}/svm/unlabeled_predictions.csv",
    f"{OUT_DIR}/lstm/unlabeled_predictions.csv",
    f"{OUT_DIR}/xlm_roberta/unlabeled_predictions.csv",
}

# ── Tahminleri geçici olarak dışarı taşı ──────────────────
print("📦 Tahmin dosyaları geçici olarak taşınıyor...")
import tempfile, shutil as sh

tmp = tempfile.mkdtemp()
for p in SAKLANACAKLAR:
    if os.path.exists(p):
        model_adi = p.split("/")[1]          # svm / lstm / xlm_roberta
        yeni_ad   = f"{model_adi}_unlabeled_predictions.csv"
        sh.copy2(p, os.path.join(tmp, yeni_ad))
        print(f"  📋 Taşındı: {p}")

# ── processed/ klasörünü tamamen sil ──────────────────────
print(f"\n🗑️  '{OUT_DIR}/' klasörü siliniyor...")
toplam_kazanim = 0
if os.path.exists(OUT_DIR):
    toplam_kazanim = sum(
        os.path.getsize(os.path.join(dp, f))
        for dp, _, files in os.walk(OUT_DIR)
        for f in files
    ) / (1024 * 1024)
    sh.rmtree(OUT_DIR)
    print(f"  ✅ Silindi ({toplam_kazanim:.0f} MB kazanıldı)")

# ── Tahminleri geri getir ──────────────────────────────────
print(f"\n📂 Tahmin dosyaları geri yükleniyor...")
os.makedirs("tahminler", exist_ok=True)
for dosya in os.listdir(tmp):
    sh.move(os.path.join(tmp, dosya), os.path.join("tahminler", dosya))
    print(f"  ✅ tahminler/{dosya}")
sh.rmtree(tmp)

print(f"\n✅ Temizlik tamamlandı. ~{toplam_kazanim:.0f} MB kazanıldı.")

# ── Kalan dosyalar ─────────────────────────────────────────
print("\n📁 Diskte kalan dosyalar:")
for f in sorted(os.listdir("tahminler")):
    mb = os.path.getsize(f"tahminler/{f}") / (1024 * 1024)
    print(f"  ✅ tahminler/{f}  ({mb:.1f} MB)")
if os.path.exists("model_karsilastirma_raporu.pdf"):
    mb = os.path.getsize("model_karsilastirma_raporu.pdf") / (1024 * 1024)
    print(f"  ✅ model_karsilastirma_raporu.pdf  ({mb:.1f} MB)")

print("\n🎉 Her şey temiz!")
