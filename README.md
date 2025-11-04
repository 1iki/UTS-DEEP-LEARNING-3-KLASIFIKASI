# 🎯 Klasifikasi Employment Status dengan Deep Learning

Proyek machine learning untuk mengklasifikasikan status pekerjaan menggunakan **PyTorch Deep Learning**.

## 📁 File Struktur

```
├── customer.csv                              # Dataset customer
├── PrediksiMatriks.py                        # Script utama (PyTorch)
├── employment_classification_results.png     # Visualisasi hasil
├── HASIL_ANALISIS.md                         # Laporan lengkap
└── README.md                                 # File ini
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn torch torchvision
```

### 2. Run Model

```bash
python PrediksiMatriks.py
```

## 📊 Dataset

- **Source**: customer.csv
- **Records**: 9,134
- **Features**: Coverage, Education, Gender, MaritalStatus, State
- **Target**: Employment Status (Binary Classification)

## 🧠 Model

- **Framework**: PyTorch
- **Architecture**: Deep Neural Network (4 layers)
- **Input**: 5 features
- **Output**: Binary (Bekerja / Tidak Bekerja)
- **Parameters**: 3,233

## 📈 Hasil

| Metric | Score |
|--------|-------|
| **Accuracy** | 69.29% |
| **Precision** | 71.40% |
| **Recall** | 84.74% |
| **F1-Score** | 77.50% |

### Confusion Matrix

```
                Predicted
                Tidak   Bekerja
Actual  Tidak    300      387
        Bekerja  174      966
```

## 💡 Key Insights

✅ **Strengths**:
- High recall (84.74%) - sangat baik mendeteksi orang yang bekerja
- Reasonable accuracy (69.29%) dengan hanya 5 fitur
- Model stabil dan tidak overfitting

⚠️ **Limitations**:
- Low specificity (43.67%) - kurang baik mendeteksi yang tidak bekerja
- Class imbalance mempengaruhi performa
- High false positive rate

## 📊 Visualisasi

Program menghasilkan `employment_classification_results.png` yang berisi:
1. **Confusion Matrix** - Heatmap hasil prediksi
2. **Training Loss** - Loss curve selama training
3. **Training Accuracy** - Accuracy curve selama training

## 🔧 Technical Details

### Model Architecture

```
Input (5) → Dense(64) + BatchNorm + ReLU + Dropout(0.3)
         → Dense(32) + BatchNorm + ReLU + Dropout(0.3)
         → Dense(16) + BatchNorm + ReLU + Dropout(0.2)
         → Dense(1) + Sigmoid → Output
```

### Training Configuration

- **Loss**: Binary Cross Entropy
- **Optimizer**: Adam (lr=0.001)
- **Batch Size**: 64
- **Epochs**: 100
- **Train/Test Split**: 80/20

## 📖 Dokumentasi Lengkap

Lihat `HASIL_ANALISIS.md` untuk:
- Analisis mendalam
- Interpretasi hasil
- Diskusi confusion matrix
- Rekomendasi improvement

## 🎓 Cara Kerja

1. **Load Data**: Baca dataset customer.csv
2. **Preprocessing**: 
   - Label encoding fitur kategorikal
   - Binary classification (Employed vs Non-employed)
   - StandardScaler normalization
3. **Split Data**: 80% training, 20% testing
4. **Training**: Train deep neural network selama 100 epochs
5. **Evaluation**: Hitung metrics dan confusion matrix
6. **Visualization**: Generate plots dan save results

## 🚀 Improvement Ideas

1. **Handle class imbalance**: Weighted loss atau SMOTE
2. **Add more features**: Income, MonthlyPremiumAuto, etc.
3. **Hyperparameter tuning**: Grid search untuk optimal parameters
4. **Threshold optimization**: Adjust prediction threshold
5. **Ensemble methods**: Combine multiple models

## 📝 Requirements

```
pandas>=1.5.0
numpy>=1.24.0
matplotlib>=3.7.0
seaborn>=0.12.0
scikit-learn>=1.3.0
torch>=2.0.0
torchvision>=0.15.0
```

## 🤝 Kontributor

Dibuat dengan PyTorch dan ❤️

---

**Happy Modeling! 🚀**
