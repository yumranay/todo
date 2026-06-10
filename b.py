import serial
import numpy as np
import joblib
import os
import time
from scipy.fft import fft

print("[SİSTEM] Modeller yükleniyor...")
try:
    model = joblib.load('otonom_model.pkl')
    scaler = joblib.load('scaler.pkl')
    print("[SİSTEM] Model ve Scaler başarıyla yüklendi!")
except Exception as e:
    print(f"\n[HATA] Dosyalar yüklenirken sorun oluştu: {e}")
    exit()

PORT = "COM8"
BAUD = 250000 # Doğru hız ayarlandı!

pencere_boyutu = 100
cope_atilacak_veri = 15
hedef_toplam = pencere_boyutu + cope_atilacak_veri
pencere = []

try:
    # SENİN KODUNDAKİ KUSURSUZ BAĞLANTI AYARLARI
    ser = serial.Serial()
    ser.port = PORT
    ser.baudrate = BAUD
    ser.setDTR(False) # NodeMCU'nun kilitlenmesini engeller
    ser.setRTS(False) # NodeMCU'nun kilitlenmesini engeller
    ser.open()
    
    time.sleep(2)
    print(f"\n[BAĞLANTI] {PORT} portu {BAUD} baud hızında açıldı. Sensörden veri bekleniyor...\n")
    
    while True:
        line = ser.readline().decode('utf-8', errors='ignore').strip()
        if line:
            veri = line.split(',')
            
            # Veri formatı [Tur, Sicaklik, Mesafe] olduğu için uzunluk en az 3 olmalı
            if len(veri) == 3:
                try:
                    mesafe = float(veri[2])
                    pencere.append(mesafe)
                except ValueError:
                    continue
                    
            # Hedef pencere (115 adet) dolduğunda
            if len(pencere) == hedef_toplam:
                # İlk 15 kirli veriyi çöpe at
                temiz_veri = pencere[cope_atilacak_veri:]
                
                # 6 Akustik Özelliği Çıkar
                ort = np.mean(temiz_veri)
                std = np.std(temiz_veri)
                rng = np.max(temiz_veri) - np.min(temiz_veri)
                zc = np.mean(np.abs(np.diff(temiz_veri)))
                
                fft_spectrum = np.abs(fft(temiz_veri)[:len(temiz_veri)//2])
                fft_mean = np.mean(fft_spectrum)
                baskin_frekans = np.argmax(fft_spectrum)
                
                X_canli = np.array([[ort, std, rng, zc, fft_mean, baskin_frekans]])
                
                # Modeli ve Scaler'ı çalıştır
                X_canli_scaled = scaler.transform(X_canli)
                tahmin = model.predict(X_canli_scaled)[0]
                
                # Terminali temizle ve otonom kararı göster
                os.system('cls' if os.name == 'nt' else 'clear')
                print(f"\n[🤖] TESPİT EDİLEN NESNE: >>> {tahmin.upper()} <<<")
                
                # Servo Karar Mekanizması
                if "Tahta" in tahmin:
                    print("[AKSIYON] Doğal Nesne. Bekleniyor...")
                    ser.write(b'0\n')
                else:
                    print("[AKSIYON] Atık Tespit Edildi! Toplama Servosu Tetikleniyor...")
                    ser.write(b'1\n')
                
                # Yeni tespit için pencereyi sıfırla ve mekanik gecikme (1 sn) ekle
                pencere = []
                time.sleep(1)
                
except serial.SerialException as e:
    print(f"\n[BAĞLANTI HATASI] {e}")
except KeyboardInterrupt:
    print("\n[SİSTEM] Kullanıcı tarafından durduruldu.")
finally:
    if 'ser' in locals() and ser.is_open:
        ser.close()
        print("[SİSTEM] Seri port kapatıldı.")