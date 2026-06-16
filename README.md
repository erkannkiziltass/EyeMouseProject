# 👁 Göz ile Fare Kontrol Sistemi

Webcam üzerinden iris tabanlı göz takibi ile fare imlecini hareket ettiren, tek göz kırpma (wink) ile tıklama yapan Python uygulaması.

## 🎯 Özellikler

- **Gözle Fare Hareketi**: MediaPipe iris landmark'ları ile gerçek zamanlı imleç kontrolü
- **Göz Kırpma ile Tıklama**:
  - Sol göz kırpma (wink) → Sol tıklama
  - Sağ göz kırpma (wink) → Sağ tıklama
- **Gelişmiş Kalibrasyon**:
  - 16 nokta (4×4 grid) sabit bakış kalibrasyonu
  - 2. derece polinom + kafa pozisyonu regresyonu (Ridge)
  - Aykırı değer filtreleme
  - Kalibrasyon sonrası doğrulama aşaması
- **Model Gerektirmez**: CNN eğitimi opsiyonel; varsayılan geometrik takip hemen çalışır
- **Kontrol Paneli GUI**: Hassasiyet, yumuşaklık ve diğer ayarlar

## 📋 Gereksinimler

- Python 3.8+
- Webcam
- Windows 10/11

## 🚀 Kurulum

```bash
cd EyeMouseProject
pip install -r requirements.txt
```

## 📖 Kullanım

### 1. Uygulamayı Başlatın

```bash
python src/eye_mouse_controller.py
```

### 2. Kalibrasyon (Zorunlu — İlk Kullanım)

1. Kontrol panelinde **🎯 Kalibrasyon** butonuna tıklayın
2. Başınızı sabit tutun, sadece gözlerinizle hareket edin
3. Ekrandaki 16 noktaya sırayla bakın (~30 saniye)
4. Doğrulama aşamasında test noktalarına bakın
5. Kalibrasyon otomatik kaydedilir (`calibration_data.json`)

**Kalibrasyon İpuçları:**
- Yüzünüze doğrudan ışık gelsin
- Gözlük takıyorsanız kalibrasyon sırasında da takılı kalsın
- Monitör ile yüzünüz arası mesafeyi kullanım boyunca sabit tutun
- Kötü sonuç alırsanız kalibrasyonu tekrarlayın

### 3. Fare Kontrolü

1. **▶ Başlat** butonuna tıklayın
2. **🖱 Fare Hareketi Aktif** kutucuğunu işaretleyin
3. **👁 Göz Kırpma Tıklama** kutucuğunu işaretleyin
4. İlk ~1.5 saniye gözlerinizi açık tutun (EAR otomatik kalibrasyonu)

## 🔧 Ayarlar

| Ayar | Açıklama | Varsayılan |
|------|----------|------------|
| Hassasiyet | Fare hareket çarpanı | 1.0x |
| Yumuşaklık | EMA smoothing (düşük = daha stabil) | 0.08 |
| Min. Hareket | Minimum fare hareketi (piksel) | 5 |

## 📁 Proje Yapısı

```
EyeMouseProject/
├── src/
│   ├── config.py                  # Merkezi ayarlar
│   ├── gaze_estimator.py          # Iris tabanlı gaze takibi
│   ├── blink_detector.py          # Tek göz wink tespiti
│   ├── calibration.py             # Gelişmiş kalibrasyon
│   ├── eye_mouse_controller.py    # Ana uygulama + GUI
│   ├── model.py                   # (Opsiyonel) GazeNet CNN
│   └── train.py                   # (Opsiyonel) Model eğitimi
├── calibration_data.json          # Kayıtlı kalibrasyon
└── requirements.txt
```

## ⌨ Kısayol Tuşları (Debug Penceresinde)

| Tuş | İşlev |
|-----|-------|
| `M` | Fare kontrolünü aç/kapat |
| `C` | Tıklama kontrolünü aç/kapat |
| `Q` | Uygulamayı kapat |

## ⚠ Güvenlik

- **FAILSAFE**: Fareyi ekranın sol üst köşesine taşıyarak acil durdurma
- **ESC**: Kalibrasyon sırasında iptal

## 📊 Teknik Detaylar

### Gaze Takibi
- MediaPipe Face Mesh (refine_landmarks=True) ile iris merkezi tespiti
- Iris pozisyonu göz köşelerine göre normalize edilir (gx, gy)
- Kafa yaw/pitch telafisi uygulanır

### Kalibrasyon
- Özellik vektörü: `[1, gx, gy, gx², gy², gx·gy, yaw, pitch, yaw², pitch², yaw·pitch]`
- Ridge regresyon ile ekran X/Y eşlemesi
- MAD tabanlı outlier filtreleme
- 4 noktalı doğrulama testi

### Göz Kırpma
- Göz başına EAR (Eye Aspect Ratio) hesabı
- Kişisel EAR eşiği otomatik kalibrasyonu
- Tek göz kapalı + diğer açık = wink → tıklama
