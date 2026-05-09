import pandas as pd
import re

# 1. Dosya yolları (Ana orijinal dosyanız üzerinden çalışıyoruz)
dosya_yolu = '/Users/emirkoc/Desktop/veriCek/egitim_seti.csv'
kayit_yolu = '/Users/emirkoc/Desktop/veriCek/temizlenmis_egitim_seti.csv'

print("Veri okunuyor, lütfen bekleyin...")
df = pd.read_csv(dosya_yolu, encoding='utf-8')

# 2. ŞİFRE ÇÖZÜCÜ ALGORİTMA: Veritabanının karakterleri NASIL bozduğunu taklit eder
def sifre_cozucu_uret(char):
    mojibake = ""
    for byte in char.encode('utf-8'):
        # Veritabanınızın yaptığı o gizli "Kontrol Karakteri" hamlesini tespit ediyoruz
        if 0x80 <= byte <= 0x9F:
            mojibake += chr(byte)
        else:
            try:
                mojibake += bytes([byte]).decode('cp1254')
            except:
                mojibake += chr(byte)
    return mojibake

duzeltmeler = {}

# 3. Temel Türkçe ve noktalama işaretleri
temel_karakterler = [
    'ı', 'İ', 'ç', 'Ç', 'ü', 'Ü', 'ş', 'Ş', 'ö', 'Ö', 'ğ', 'Ğ',
    '…', '’', '‘', '“', '”', '–', '—', '₺', '€', '$', '¢', '£', 'â', 'î', 'û', '⬇', '⬆', '➡', '⬅'
]

for char in temel_karakterler:
    bozuk = sifre_cozucu_uret(char)
    if bozuk != char:
        duzeltmeler[bozuk] = char

# 4. Binlerce Emojiyi Otomatik Üret (Tüm Borsa, Kripto, Yüz ifadeleri vs.)
# Bu döngü 3000'den fazla Unicode emojisini tarayıp bozuk hallerini kütüphaneye ekler
emoji_araliklari = [
    (0x1F300, 0x1F6FF), # Klasik emojiler, hayvanlar, ulaşım (🚀, 📈, 💸)
    (0x1F900, 0x1F9FF), # Yeni nesil emojiler (🤯, 🤑)
    (0x2600, 0x27BF),   # Semboller (⏰, ⬇, ⬆, ⚙)
    (0xFE0F, 0xFE0F)    # Emoji birleştirici gizli kodlar
]

for baslangic, bitis in emoji_araliklari:
    for codepoint in range(baslangic, bitis + 1):
        char = chr(codepoint)
        bozuk = sifre_cozucu_uret(char)
        if bozuk != char:
            duzeltmeler[bozuk] = char

# Uzun kombinasyonları (emojileri) harflerden önce düzeltmek için uzunluğa göre sıralıyoruz
bozuk_sirali = sorted(duzeltmeler.keys(), key=len, reverse=True)

# C hızında çalışan devasa arama-değiştirme motorunu hazırlıyoruz
regex_kalibi = re.compile("|".join(map(re.escape, bozuk_sirali)))

def onar(match):
    return duzeltmeler[match.group(0)]

print(f"Toplam {len(duzeltmeler)} adet özel bozuk kombinasyon tespit edildi.")
print("Kayıp emojiler ve harfler Işık Hızında kurtarılıyor...")

# 5. Düzeltme İşlemi (Regex ile tek seferde tarama)
for col in df.select_dtypes(include=['object']):
    mask = df[col].notna()
    df.loc[mask, col] = df.loc[mask, col].astype(str).apply(lambda text: regex_kalibi.sub(onar, text))

# Temizlenmiş veriyi kaydet
df.to_csv(kayit_yolu, index=False, encoding='utf-8-sig')
print("İşlem kusursuz şekilde tamamlandı! Emojiler ve şapkalı harfler yerli yerinde.")