# Laporan Hasil Klasifikasi Employment Status dengan Deep Learning

## 📊 Executive Summary

Proyek ini mengimplementasikan model Deep Learning menggunakan **PyTorch** untuk mengklasifikasikan status pekerjaan (Employment Status) berdasarkan data customer. Model berhasil mencapai **akurasi 69.29%** dalam memprediksi apakah seseorang bekerja atau tidak.

---

## 🎯 Tujuan Proyek

Mengklasifikasikan apakah seseorang bekerja (Employed) atau tidak bekerja (Unemployed/Medical Leave/Disabled/Retired) berdasarkan fitur:
- **Coverage**: Tipe asuransi
- **Education**: Tingkat pendidikan
- **Gender**: Jenis kelamin
- **MaritalStatus**: Status pernikahan
- **State**: Negara bagian tempat tinggal

---

## 📈 Dataset

- **Total Data**: 9,134 records
- **Fitur Input**: 5 fitur kategorikal
- **Target**: Employment Status (Binary Classification)
  - Class 0: Tidak Bekerja (3,436 records - 37.62%)
  - Class 1: Bekerja (5,698 records - 62.38%)

### Distribusi Employment Status Original:
- Employed: 5,698 (62.38%)
- Unemployed: 2,317 (25.37%)
- Medical Leave: 432 (4.73%)
- Disabled: 405 (4.43%)
- Retired: 282 (3.09%)

---

## 🔧 Metodologi

### 1. Data Preprocessing
- Label encoding untuk fitur kategorikal
- Konversi multi-class menjadi binary classification
- Standardization menggunakan StandardScaler
- Train-Test Split: **80:20**

### 2. Arsitektur Model (Deep Neural Network)

```
Input Layer (5 features)
    ↓
Dense Layer (64 neurons) + BatchNorm + ReLU + Dropout(0.3)
    ↓
Dense Layer (32 neurons) + BatchNorm + ReLU + Dropout(0.3)
    ↓
Dense Layer (16 neurons) + BatchNorm + ReLU + Dropout(0.2)
    ↓
Output Layer (1 neuron) + Sigmoid
```

**Total Parameters**: 3,233

### 3. Training Configuration
- **Loss Function**: Binary Cross Entropy (BCE)
- **Optimizer**: Adam (learning rate = 0.001)
- **Batch Size**: 64
- **Epochs**: 100

---

## 📊 Hasil Evaluasi

### Performance Metrics

| Metric | Value |
|--------|-------|
| **Accuracy** | **69.29%** |
| **Precision** | 71.40% |
| **Recall (Sensitivity)** | 84.74% |
| **Specificity** | 43.67% |
| **F1-Score** | 77.50% |

### Confusion Matrix

|                | Predicted: Tidak Bekerja | Predicted: Bekerja |
|----------------|--------------------------|-------------------|
| **Actual: Tidak Bekerja** | 300 (TN) | 387 (FP) |
| **Actual: Bekerja** | 174 (FN) | 966 (TP) |

### Classification Report

| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| **Tidak Bekerja (0)** | 0.63 | 0.44 | 0.52 | 687 |
| **Bekerja (1)** | 0.71 | 0.85 | 0.77 | 1,140 |
| **Accuracy** | - | - | **0.69** | 1,827 |
| **Macro Avg** | 0.67 | 0.64 | 0.65 | 1,827 |
| **Weighted Avg** | 0.68 | 0.69 | 0.68 | 1,827 |

---

## 💡 Diskusi dan Interpretasi Hasil

### 1. Performa Model

Model mencapai **akurasi 69.29%**, yang menunjukkan bahwa model dapat membedakan antara orang yang bekerja dan tidak bekerja dengan cukup baik berdasarkan 5 fitur yang digunakan.

### 2. Analisis Confusion Matrix

#### ✅ Prediksi yang Benar:
- **True Positive (TP = 966)**: Model berhasil mengidentifikasi 966 orang yang bekerja dengan benar
- **True Negative (TN = 300)**: Model berhasil mengidentifikasi 300 orang yang tidak bekerja dengan benar

#### ❌ Kesalahan Prediksi:
- **False Positive (FP = 387)**: Model salah memprediksi 387 orang yang sebenarnya tidak bekerja sebagai bekerja
  - *Implikasi*: Model cenderung overpredicting kelas "Bekerja"
- **False Negative (FN = 174)**: Model salah memprediksi 174 orang yang sebenarnya bekerja sebagai tidak bekerja

### 3. Sensitivity vs Specificity Trade-off

- **Sensitivity (84.74%)** - Tinggi ✅
  - Model sangat baik dalam mendeteksi orang yang **BEKERJA**
  - Dari semua orang yang bekerja, 84.74% berhasil terdeteksi
  
- **Specificity (43.67%)** - Rendah ⚠️
  - Model kurang baik dalam mendeteksi orang yang **TIDAK BEKERJA**
  - Dari semua orang yang tidak bekerja, hanya 43.67% yang berhasil terdeteksi
  - Ini menjelaskan tingginya False Positive (387)

**Penyebab**: 
- Dataset tidak seimbang (62% bekerja vs 38% tidak bekerja)
- Model cenderung bias terhadap kelas mayoritas (Employed)

### 4. Analisis Fitur

Fitur yang digunakan memberikan informasi yang relevan:

1. **Coverage (Tipe Asuransi)**
   - Orang yang bekerja mungkin memiliki coverage lebih baik (Premium/Extended)
   - Orang yang tidak bekerja cenderung memiliki Basic coverage

2. **Education (Tingkat Pendidikan)**
   - Tingkat pendidikan berkorelasi dengan status pekerjaan
   - Bachelor/Master lebih mungkin employed

3. **MaritalStatus (Status Pernikahan)**
   - Status pernikahan dapat mengindikasikan stabilitas finansial
   - Married individuals mungkin lebih likely employed

4. **Gender (Jenis Kelamin)**
   - Mungkin ada perbedaan distribusi employment antar gender

5. **State (Negara Bagian)**
   - Kondisi ekonomi regional mempengaruhi employment rate

### 5. Kelebihan Model

✅ **Akurasi yang reasonable** (69.29%) untuk klasifikasi dengan 5 fitur saja  
✅ **High Recall (84.74%)** - Sangat baik mendeteksi orang yang bekerja  
✅ **Arsitektur sederhana** namun efektif (3,233 parameters)  
✅ **Regularization yang baik** dengan BatchNorm dan Dropout mencegah overfitting  
✅ **Training stabil** - Loss dan accuracy konvergen dengan baik  

### 6. Keterbatasan Model

⚠️ **Low Specificity (43.67%)** - Kurang baik mendeteksi orang yang tidak bekerja  
⚠️ **High False Positive** (387) - Banyak prediksi salah untuk kelas "Bekerja"  
⚠️ **Class Imbalance** - Dataset tidak seimbang mempengaruhi performa  
⚠️ **Fitur terbatas** - Hanya 5 fitur kategorikal, bisa ditambah fitur numerik (income, dll)  

---

## 🚀 Rekomendasi untuk Improvement

### 1. Handling Class Imbalance
```python
# Gunakan weighted loss atau oversampling
class_weights = torch.tensor([1.0, 0.6])  # Berikan weight lebih ke minority class
criterion = nn.BCELoss(weight=class_weights)

# Atau gunakan SMOTE untuk oversampling
from imblearn.over_sampling import SMOTE
smote = SMOTE(random_state=42)
X_train, y_train = smote.fit_resample(X_train, y_train)
```

### 2. Feature Engineering
- Tambahkan fitur numerik: `Income`, `MonthlyPremiumAuto`, `CustomerLifetimeValue`
- Feature interaction: `Education × State`, `Gender × MaritalStatus`
- One-Hot Encoding sebagai alternatif Label Encoding

### 3. Hyperparameter Tuning
- Learning rate scheduling (ReduceLROnPlateau)
- Experiment dengan dropout rates berbeda
- Coba batch size yang lebih besar/kecil
- Cross-validation untuk model selection

### 4. Model Architecture
- Experiment dengan jumlah layers dan neurons berbeda
- Coba activation function lain (LeakyReLU, ELU)
- Ensemble methods (combine multiple models)

### 5. Threshold Optimization
```python
# Adjust prediction threshold untuk balance sensitivity/specificity
threshold = 0.4  # Lower threshold untuk improve specificity
predicted = (outputs >= threshold).float()
```

### 6. Advanced Techniques
- **Focal Loss** untuk handling imbalanced data
- **Attention mechanism** untuk belajar fitur importance
- **Cross-validation** untuk robust evaluation
- **Feature selection** dengan feature importance analysis

---

## 📝 Kesimpulan

1. **Model berhasil** mengklasifikasikan employment status dengan akurasi **69.29%** menggunakan Deep Learning PyTorch

2. **Fitur yang digunakan** (Coverage, Education, Gender, MaritalStatus, State) terbukti **informatif** untuk prediksi employment status

3. Model memiliki **Sensitivity tinggi (84.74%)** - sangat baik mendeteksi orang yang bekerja, namun **Specificity rendah (43.67%)** - kurang baik mendeteksi yang tidak bekerja

4. **Class imbalance** adalah tantangan utama yang mempengaruhi performa model

5. Model dapat **diimprove** dengan:
   - Handling class imbalance
   - Feature engineering lebih lanjut
   - Hyperparameter tuning
   - Ensemble methods

6. Model ini **siap digunakan** untuk prediksi awal employment status, terutama jika prioritas adalah **mendeteksi orang yang bekerja** (high recall)

---

## 📁 File Output

- `PrediksiMatriks.py` - Script lengkap untuk training dan evaluasi
- `employment_classification_results.png` - Visualisasi Confusion Matrix dan Training History
- `HASIL_ANALISIS.md` - Laporan lengkap ini

---

## 🔍 Cara Menjalankan

```bash
# Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn torch torchvision

# Run the model
python PrediksiMatriks.py
```

---

**Dibuat dengan**: PyTorch, scikit-learn, Pandas, NumPy, Matplotlib, Seaborn  
**Tanggal**: November 4, 2025  
**Model**: Deep Neural Network dengan Binary Cross Entropy Loss  
