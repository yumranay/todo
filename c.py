import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.fft import fft
import scipy.stats as stats  # ANOVA testi için eklendi
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, roc_curve, auc
import warnings
import joblib

warnings.filterwarnings('ignore')

dosyalar = {
    'tahta.csv': 'Tahta (Sert)',
    'bos_sise_2.csv': 'Bos Sise (Sacici)',
    'yari_dolu_sise.csv': 'Yari Dolu Sise (Kirici)', 
    'kuru_sunger.csv': 'Kuru Sunger (Yutucu)',
    'demir_ic.csv': 'Metal Tabak (Parabolik)',
    'folyo_duz.csv': 'Kirisik Folyo (Dagitici)',
    'plastik_huni.csv': 'Plastik Huni (Konik)'
}
# Pencere boyutu büyütüldü (Daha iyi FFT çözünürlüğü için)
pencere_boyutu = 100 
# Veri sayısını korumak için kaydırma adımı eklendi (Overlapping)
adim_miktari = 50    

ham_pencereler = []
etiketler = []

print("1. Veriler okunuyor ve Zaman Serisi Pencereleme (Windowing) uygulaniyor...")
for dosya, etiket in dosyalar.items():
    if not os.path.exists(dosya):
        continue
    with open(dosya, 'r', encoding='utf-8', errors='ignore') as f:
        icerik = f.read().replace('<', '')
    
    import re
    matches = re.findall(r'(\d+),(\d{2}:\d{2}:\d{2}\.\d+|\d{2}:\d{2}\.\d+),([\d\.]+),([\d\.]+)', icerik)
    df = pd.DataFrame(matches, columns=['Tur', 'Zaman', 'Sicaklik', 'Mesafe'])
    df['Mesafe'] = df['Mesafe'].astype(float)
    df['Tur'] = df['Tur'].astype(int)
    
    for tur in df['Tur'].unique():
        tur_verisi = df[df['Tur'] == tur]['Mesafe'].values
        
        # --- DEĞİŞEN KISIM: range fonksiyonuna adım miktarı eklendi ---
        for i in range(0, len(tur_verisi) - pencere_boyutu + 1, adim_miktari):
            ham_pencereler.append(tur_verisi[i:i+pencere_boyutu])
            etiketler.append(etiket)

print("2. Feature Extraction (Ozellik Cikarimi) Yapiliyor...")

# 'Baskın Frekans' listeye 6. özellik olarak eklendi
ozellik_isimleri = ['Ortalama Mesafe', 'Standart Sapma (Pürüzlülük)', 'Menzil (Max-Min)', 
                    'Sıçrama Oranı (Jitter)', 'Ortalama Frekans Enerjisi', 'Baskın Frekans (Dominant)']

X = []
for p in ham_pencereler:
    ort = np.mean(p)
    std = np.std(p)
    rng = np.max(p) - np.min(p)
    zc = np.mean(np.abs(np.diff(p)))
    
    # --- YENİ FFT HESAPLAMASI ---
    # Sinyalin frekans spektrumunu alıyoruz
    fft_spectrum = np.abs(fft(p)[:len(p)//2])
    
    # 1. Spektrumun genel ortalaması (Mevcut kullandığın)
    fft_mean = np.mean(fft_spectrum)
    
    # 2. YENİ: En yüksek enerjili frekans bandının indeksi (Materyalin karakteristik tınlaması)
    baskin_frekans = np.argmax(fft_spectrum) 
    
    # Tüm 6 özelliği X listesine ekliyoruz
    X.append([ort, std, rng, zc, fft_mean, baskin_frekans])

X = np.array(X)
y = np.array(etiketler)
siniflar = np.unique(y)

# ROC Eğrisi için etiketleri binarize et (One-Hot Encoding formatı)
y_bin = label_binarize(y, classes=siniflar)
n_classes = len(siniflar)

X_train, X_test, y_train, y_test, y_train_bin, y_test_bin = train_test_split(
    X, y, y_bin, test_size=0.20, random_state=42, stratify=y)

print("3. Veri Olceklendirme (Scaling) Yapiliyor...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
X_scaled_full = scaler.transform(X) # Tüm veriyi CV için ölçeklendiriyoruz

# Çapraz Doğrulama (Cross-Validation) Ayarı
cv_kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# --- MODELLER VE HİPERPARAMETRE OPTİMİZASYONU (GridSearch) ---
print("\n4. Modeller Icin En Iyi Parametreler Bulunuyor (GridSearchCV) - Lutfen Bekleyin...")

modeller = {
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, max_depth=15),
    
    # SVM için GridSearch (probability=True ROC eğrisi için şarttır)
    'SVM': GridSearchCV(SVC(probability=True, random_state=42), 
                        param_grid={'C': [0.1, 1, 10, 50], 'gamma': ['scale', 'auto', 0.1, 1], 'kernel': ['rbf', 'linear']}, 
                        cv=3, n_jobs=-1),
                        
    # KNN için GridSearch
    'KNN': GridSearchCV(KNeighborsClassifier(), 
                        param_grid={'n_neighbors': [3, 5, 7, 9, 11], 'weights': ['uniform', 'distance']}, 
                        cv=3, n_jobs=-1)
}

model_performanslari = []
roc_verileri = {}

# Grafik hazırlıkları (ROC Eğrisi için)
plt.figure(figsize=(10, 8))
renkler = {'Random Forest': 'purple', 'SVM': 'red', 'KNN': 'orange'}

for isim, model in modeller.items():
    print(f"\n=> {isim} Egitiliyor...")
    model.fit(X_train_scaled, y_train)
    
    # GridSearch kullandıysak en iyi modeli seç
    best_model = model.best_estimator_ if hasattr(model, 'best_estimator_') else model
    
    # Tahminler ve Olasılıklar
    y_pred = best_model.predict(X_test_scaled)
    y_score = best_model.predict_proba(X_test_scaled)
    
    # Skor Hesaplamaları
    test_acc = accuracy_score(y_test, y_pred)
    cv_skor = cross_val_score(best_model, X_scaled_full, y, cv=cv_kfold, scoring='accuracy').mean()
    
    # --- MACRO-AVERAGE ROC HESAPLAMASI ---
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], y_score[:, i])
    
    # Tüm sınıflar için benzersiz false positive rate'leri birleştir
    all_fpr = np.unique(np.concatenate([fpr[i] for i in range(n_classes)]))
    mean_tpr = np.zeros_like(all_fpr)
    
    for i in range(n_classes):
        mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
    
    mean_tpr /= n_classes
    fpr_macro = all_fpr
    tpr_macro = mean_tpr
    auc_macro = auc(fpr_macro, tpr_macro)
    
    # ROC Çizimi
    plt.plot(fpr_macro, tpr_macro, label=f'{isim} (AUC = {auc_macro:.2f})', color=renkler[isim], linewidth=2.5)

    model_performanslari.append({
        'Model': isim,
        'Test Doğruluğu (%)': round(test_acc * 100, 2),
        '5-Fold CV Ortalaması (%)': round(cv_skor * 100, 2),
        'ROC AUC Skoru': round(auc_macro, 3)
    })
    
    # --- Raporlar ve Matrisler ---
    print(f"{'='*50}")
    print(f"--- {isim} MODEL SONUCLARI ---")
    if hasattr(model, 'best_params_'):
        print(f"Kullanilan En Iyi Parametreler: {model.best_params_}")
    print(f"Test Doğruluğu: %{test_acc*100:.2f}")
    print(classification_report(y_test, y_pred, zero_division=0))
    
    cm = confusion_matrix(y_test, y_pred, labels=siniflar)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=siniflar, yticklabels=siniflar)
    plt.title(f"{isim} - Karmaşıklık Matrisi", fontsize=15)
    plt.xlabel('Tahmin Edilen Sınıf', fontsize=12)
    plt.ylabel('Gerçek Sınıf', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(f"{isim.replace(' ', '_')}_matrix.png")
    plt.close()

# --- ROC Eğrisi Finalize Edip Kaydetme ---
plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Rastgele Tahmin')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate (Yanlış Pozitif Oranı)', fontsize=12)
plt.ylabel('True Positive Rate (Doğru Pozitif Oranı)', fontsize=12)
plt.title('Modellerin ROC-AUC Kıyaslaması (Çoklu Sınıf - Macro Average)', fontsize=14, fontweight='bold')
plt.legend(loc="lower right", fontsize=12)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("ROC_Egrisi_Kiyaslama.png", dpi=300)
plt.close()

# ---------------- 5. Modeller Arası Genel Kıyaslama Tablosu ----------------
df_kiyaslama = pd.DataFrame(model_performanslari)
print(f"\n{'='*70}")
print("🏆 MODELLERİN GENEL KIYASLAMASI (TEZ/SUNUM İÇİN) 🏆")
print(f"{'='*70}")
print(df_kiyaslama.to_string(index=False))

# Modeller Arası Kıyaslama Grafiği (Test vs CV)
plt.figure(figsize=(10, 6))
df_melted = df_kiyaslama.melt(id_vars='Model', value_vars=['Test Doğruluğu (%)', '5-Fold CV Ortalaması (%)'], 
                              var_name='Metrik', value_name='Skor (%)')

ax = sns.barplot(data=df_melted, x='Model', y='Skor (%)', hue='Metrik', palette='mako')
plt.title('Makine Öğrenmesi Modelleri Kıyaslaması (Test vs Cross-Validation)', fontsize=14, fontweight='bold')
plt.ylim(0, 105)

for p in ax.patches:
    yukseklik = p.get_height()
    if yukseklik > 0:
        ax.annotate(f"%{p.get_height():.1f}", 
                    (p.get_x() + p.get_width() / 2., p.get_height()), 
                    ha = 'center', va = 'center', 
                    xytext = (0, 9), 
                    textcoords = 'offset points',
                    fontweight='bold')
plt.legend(loc='lower right')
plt.tight_layout()
plt.savefig("Modeller_Kiyaslama_Grafigi.png", dpi=300)
plt.close()

# ---------------- 6. Random Forest Özellik Önem Derecesi ----------------
rf_model_trained = modeller['Random Forest']
onem_dereceleri = rf_model_trained.feature_importances_ * 100

plt.figure(figsize=(10, 6))
sns.barplot(x=onem_dereceleri, y=ozellik_isimleri, palette='viridis')
plt.title('Random Forest - Özellik Önem Dereceleri (Feature Importance)')
plt.xlabel('Modele Katkı Yüzdesi (%)')
plt.ylabel('Çıkarılan Özellik (Feature)')
plt.tight_layout()
plt.savefig('feature_selection_onemi.png', dpi=300)
plt.close()

# ---------------- 7. İstatistiksel Kanıt: ANOVA Testi ve Kutu Grafiği ----------------
print(f"\n{'='*70}")
print("🔬 İSTATİSTİKSEL KANIT: ANOVA TESTİ 🔬")
print(f"{'='*70}")

# Jitter (Sıçrama Oranı) özelliği X array'inde 3. indekste bulunuyor
df_anova = pd.DataFrame({
    'Etiket': y,
    'Jitter (Sıçrama Oranı)': X[:, 3]
})

# Her bir sınıfın Jitter verilerini bir listeye ayırma
siniflar_listesi = df_anova['Etiket'].unique()
veri_gruplari = [df_anova[df_anova['Etiket'] == sinif]['Jitter (Sıçrama Oranı)'] for sinif in siniflar_listesi]

# ANOVA testinin uygulanması
f_istatistigi, p_degeri = stats.f_oneway(*veri_gruplari)

print(f"F-İstatistiği: {f_istatistigi:.4f}")
print(f"P-Değeri: {p_degeri:.4e}")

if p_degeri < 0.05:
    print(">> SONUÇ: p < 0.05! Sınıfların akustik sıçrama (Jitter) değerleri arasında istatistiksel olarak ANLAMLI bir fark vardır. Hipotez KANITLANDI!")
else:
    print(">> SONUÇ: Sınıflar arasında istatistiksel olarak anlamlı bir fark bulunamadı.")

# Jüri İçin Görsel Kanıt (Boxplot)
plt.figure(figsize=(12, 6))
sns.boxplot(x='Etiket', y='Jitter (Sıçrama Oranı)', data=df_anova, palette='Set2')
plt.title('Materyal Türlerine Göre Akustik Sıçrama (Jitter) Dağılımı - ANOVA', fontsize=14, fontweight='bold')
plt.xlabel('Materyal Sınıfı', fontsize=12)
plt.ylabel('Jitter (Sıçrama Oranı)', fontsize=12)
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('anova_kanit_grafigi.png', dpi=300)
plt.close()
print("✅ ANOVA Kutu Grafiği 'anova_kanit_grafigi.png' olarak kaydedildi.")

# -------------------------------------------------------------------------
print("\n5. Egitilen Model Diske Kaydediliyor...")
joblib.dump(rf_model_trained, 'otonom_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
print(">> TEBRİKLER! 'otonom_model.pkl' hazir. Artik canli sisteme gecebiliriz!")