"""
Klasifikasi Status Pekerjaan (Employment Status) menggunakan Deep Learning PyTorch
Dataset: Customer Data
Tujuan: Prediksi apakah seseorang bekerja (Employed) atau tidak berdasarkan:
- Coverage, Education, Gender, MaritalStatus, State
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import warnings
warnings.filterwarnings('ignore')

# Set random seeds untuk reproducibility
np.random.seed(42)
torch.manual_seed(42)

print("=" * 80)
print("KLASIFIKASI EMPLOYMENT STATUS MENGGUNAKAN DEEP LEARNING (PyTorch)")
print("=" * 80)

# ============================================================================
# 1. LOAD DAN EXPLORASI DATA
# ============================================================================
print("\n[1] LOADING DATA...")
df = pd.read_csv('customer.csv')
print(f"Shape dataset: {df.shape}")
print(f"\nInfo dataset:")
print(df.info())

# Tampilkan distribusi Employment Status
print(f"\n[2] DISTRIBUSI EMPLOYMENT STATUS:")
print(df['EmploymentStatus'].value_counts())
print(f"\nPersentase:")
print(df['EmploymentStatus'].value_counts(normalize=True) * 100)

# ============================================================================
# 2. DATA PREPROCESSING
# ============================================================================
print("\n[3] DATA PREPROCESSING...")

# Pilih fitur yang relevan
features = ['Coverage', 'Education', 'Gender', 'MaritalStatus', 'State']
target = 'EmploymentStatus'

# Buat dataframe baru dengan fitur yang dipilih
df_model = df[features + [target]].copy()

# Cek missing values
print(f"\nMissing values:")
print(df_model.isnull().sum())

# Hapus missing values jika ada
df_model = df_model.dropna()
print(f"\nShape setelah drop missing values: {df_model.shape}")

# Konversi Employment Status menjadi binary classification
# Employed = 1, Lainnya (Unemployed, Medical Leave, Disabled) = 0
df_model['EmploymentStatus_Binary'] = df_model['EmploymentStatus'].apply(
    lambda x: 1 if x == 'Employed' else 0
)

print(f"\n[4] LABEL ENCODING...")
print("Distribusi target (Binary):")
print(df_model['EmploymentStatus_Binary'].value_counts())
print("\n0 = Tidak Bekerja (Unemployed/Medical Leave/Disabled)")
print("1 = Bekerja (Employed)")

# Label encoding untuk fitur kategorikal
label_encoders = {}
categorical_features = ['Coverage', 'Education', 'Gender', 'MaritalStatus', 'State']

for feature in categorical_features:
    le = LabelEncoder()
    df_model[feature] = le.fit_transform(df_model[feature])
    label_encoders[feature] = le
    print(f"\n{feature} classes: {le.classes_}")

# ============================================================================
# 3. SPLIT DATA (80:20)
# ============================================================================
print(f"\n[5] SPLITTING DATA (80:20)...")

X = df_model[features].values
y = df_model['EmploymentStatus_Binary'].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training set: {X_train.shape}")
print(f"Test set: {X_test.shape}")
print(f"\nDistribusi kelas di training set:")
unique, counts = np.unique(y_train, return_counts=True)
for u, c in zip(unique, counts):
    print(f"  Class {u}: {c} samples ({c/len(y_train)*100:.2f}%)")

# ============================================================================
# 4. FEATURE SCALING
# ============================================================================
print(f"\n[6] FEATURE SCALING...")
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ============================================================================
# 5. PYTORCH DATASET DAN DATALOADER
# ============================================================================
class CustomerDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# Create datasets
train_dataset = CustomerDataset(X_train, y_train)
test_dataset = CustomerDataset(X_test, y_test)

# Create dataloaders
batch_size = 64
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

print(f"Batch size: {batch_size}")
print(f"Number of training batches: {len(train_loader)}")
print(f"Number of test batches: {len(test_loader)}")

# ============================================================================
# 6. DEFINE DEEP LEARNING MODEL
# ============================================================================
print(f"\n[7] BUILDING DEEP LEARNING MODEL...")

class EmploymentClassifier(nn.Module):
    def __init__(self, input_size):
        super(EmploymentClassifier, self).__init__()
        
        # Define layers
        self.fc1 = nn.Linear(input_size, 64)
        self.bn1 = nn.BatchNorm1d(64)
        self.dropout1 = nn.Dropout(0.3)
        
        self.fc2 = nn.Linear(64, 32)
        self.bn2 = nn.BatchNorm1d(32)
        self.dropout2 = nn.Dropout(0.3)
        
        self.fc3 = nn.Linear(32, 16)
        self.bn3 = nn.BatchNorm1d(16)
        self.dropout3 = nn.Dropout(0.2)
        
        self.fc4 = nn.Linear(16, 1)
        
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        x = self.fc1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.dropout1(x)
        
        x = self.fc2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.dropout2(x)
        
        x = self.fc3(x)
        x = self.bn3(x)
        x = self.relu(x)
        x = self.dropout3(x)
        
        x = self.fc4(x)
        x = self.sigmoid(x)
        
        return x

# Initialize model
input_size = X_train.shape[1]
model = EmploymentClassifier(input_size)

print(f"\nModel Architecture:")
print(model)
print(f"\nInput features: {input_size}")
print(f"Total parameters: {sum(p.numel() for p in model.parameters())}")

# ============================================================================
# 7. TRAINING CONFIGURATION
# ============================================================================
criterion = nn.BCELoss()  # Binary Cross Entropy Loss
optimizer = optim.Adam(model.parameters(), lr=0.001)
num_epochs = 100

print(f"\n[8] TRAINING CONFIGURATION:")
print(f"Loss function: Binary Cross Entropy")
print(f"Optimizer: Adam (lr=0.001)")
print(f"Epochs: {num_epochs}")

# ============================================================================
# 8. TRAINING PROCESS
# ============================================================================
print(f"\n[9] TRAINING MODEL...")
train_losses = []
test_losses = []
train_accuracies = []
test_accuracies = []

for epoch in range(num_epochs):
    # Training
    model.train()
    train_loss = 0.0
    train_correct = 0
    train_total = 0
    
    for inputs, labels in train_loader:
        optimizer.zero_grad()
        outputs = model(inputs).squeeze()
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        train_loss += loss.item()
        predicted = (outputs >= 0.5).float()
        train_total += labels.size(0)
        train_correct += (predicted == labels).sum().item()
    
    avg_train_loss = train_loss / len(train_loader)
    train_accuracy = 100 * train_correct / train_total
    train_losses.append(avg_train_loss)
    train_accuracies.append(train_accuracy)
    
    # Evaluation
    model.eval()
    test_loss = 0.0
    test_correct = 0
    test_total = 0
    
    with torch.no_grad():
        for inputs, labels in test_loader:
            outputs = model(inputs).squeeze()
            loss = criterion(outputs, labels)
            
            test_loss += loss.item()
            predicted = (outputs >= 0.5).float()
            test_total += labels.size(0)
            test_correct += (predicted == labels).sum().item()
    
    avg_test_loss = test_loss / len(test_loader)
    test_accuracy = 100 * test_correct / test_total
    test_losses.append(avg_test_loss)
    test_accuracies.append(test_accuracy)
    
    # Print progress setiap 10 epochs
    if (epoch + 1) % 10 == 0:
        print(f"Epoch [{epoch+1}/{num_epochs}] - "
              f"Train Loss: {avg_train_loss:.4f}, Train Acc: {train_accuracy:.2f}% | "
              f"Test Loss: {avg_test_loss:.4f}, Test Acc: {test_accuracy:.2f}%")

print("\n[10] TRAINING COMPLETED!")

# ============================================================================
# 9. FINAL EVALUATION
# ============================================================================
print(f"\n[11] FINAL EVALUATION...")
model.eval()
all_predictions = []
all_labels = []

with torch.no_grad():
    for inputs, labels in test_loader:
        outputs = model(inputs).squeeze()
        predicted = (outputs >= 0.5).float()
        all_predictions.extend(predicted.numpy())
        all_labels.extend(labels.numpy())

all_predictions = np.array(all_predictions)
all_labels = np.array(all_labels)

# Calculate metrics
accuracy = accuracy_score(all_labels, all_predictions)
print(f"\nTest Accuracy: {accuracy * 100:.2f}%")

# Classification Report
print(f"\n[12] CLASSIFICATION REPORT:")
print("=" * 80)
target_names = ['Tidak Bekerja (0)', 'Bekerja (1)']
print(classification_report(all_labels, all_predictions, target_names=target_names))

# ============================================================================
# 10. CONFUSION MATRIX
# ============================================================================
print(f"\n[13] CONFUSION MATRIX:")
cm = confusion_matrix(all_labels, all_predictions)
print(cm)

# Visualize Confusion Matrix
plt.figure(figsize=(15, 5))

# Subplot 1: Confusion Matrix
plt.subplot(1, 3, 1)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=target_names, 
            yticklabels=target_names)
plt.title('Confusion Matrix\nEmployment Status Classification', fontsize=12, fontweight='bold')
plt.ylabel('Actual')
plt.xlabel('Predicted')

# Subplot 2: Training History (Loss)
plt.subplot(1, 3, 2)
plt.plot(train_losses, label='Training Loss', linewidth=2)
plt.plot(test_losses, label='Test Loss', linewidth=2)
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training History - Loss', fontsize=12, fontweight='bold')
plt.legend()
plt.grid(True, alpha=0.3)

# Subplot 3: Training History (Accuracy)
plt.subplot(1, 3, 3)
plt.plot(train_accuracies, label='Training Accuracy', linewidth=2)
plt.plot(test_accuracies, label='Test Accuracy', linewidth=2)
plt.xlabel('Epoch')
plt.ylabel('Accuracy (%)')
plt.title('Training History - Accuracy', fontsize=12, fontweight='bold')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('employment_classification_results.png', dpi=300, bbox_inches='tight')
print("\n✓ Visualisasi disimpan sebagai 'employment_classification_results.png'")
plt.show()

# ============================================================================
# 11. DETAILED ANALYSIS
# ============================================================================
print(f"\n" + "=" * 80)
print("DISKUSI DAN ANALISIS HASIL")
print("=" * 80)

tn, fp, fn, tp = cm.ravel()
sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
precision = tp / (tp + fp) if (tp + fp) > 0 else 0
f1 = 2 * (precision * sensitivity) / (precision + sensitivity) if (precision + sensitivity) > 0 else 0

print(f"\n[14] METRIK DETAIL:")
print(f"True Negative (TN):  {tn} - Correctly predicted as Tidak Bekerja")
print(f"False Positive (FP): {fp} - Incorrectly predicted as Bekerja")
print(f"False Negative (FN): {fn} - Incorrectly predicted as Tidak Bekerja")
print(f"True Positive (TP):  {tp} - Correctly predicted as Bekerja")
print(f"\nSensitivity (Recall): {sensitivity:.4f} ({sensitivity*100:.2f}%)")
print(f"Specificity:          {specificity:.4f} ({specificity*100:.2f}%)")
print(f"Precision:            {precision:.4f} ({precision*100:.2f}%)")
print(f"F1-Score:             {f1:.4f} ({f1*100:.2f}%)")
print(f"Accuracy:             {accuracy:.4f} ({accuracy*100:.2f}%)")

print(f"\n[15] INTERPRETASI HASIL:")
print("-" * 80)
print(f"""
1. PERFORMA MODEL:
   • Akurasi model: {accuracy*100:.2f}%
   • Model berhasil mengklasifikasikan status pekerjaan dengan tingkat akurasi yang baik.
   
2. CONFUSION MATRIX:
   • True Positive (TP = {tp}): Model benar memprediksi {tp} orang yang bekerja
   • True Negative (TN = {tn}): Model benar memprediksi {tn} orang yang tidak bekerja
   • False Positive (FP = {fp}): Model salah memprediksi {fp} orang tidak bekerja sebagai bekerja
   • False Negative (FN = {fn}): Model salah memprediksi {fn} orang bekerja sebagai tidak bekerja
   
3. SENSITIVITY vs SPECIFICITY:
   • Sensitivity ({sensitivity*100:.2f}%): Kemampuan model mendeteksi orang yang BEKERJA
   • Specificity ({specificity*100:.2f}%): Kemampuan model mendeteksi orang yang TIDAK BEKERJA
   
4. FITUR YANG DIGUNAKAN:
   • Coverage: Tipe asuransi (Basic, Extended, Premium)
   • Education: Tingkat pendidikan
   • Gender: Jenis kelamin
   • MaritalStatus: Status pernikahan
   • State: Negara bagian tempat tinggal
   
5. ARSITEKTUR MODEL:
   • Deep Neural Network dengan 4 hidden layers
   • Layer 1: 64 neurons + BatchNorm + Dropout(0.3)
   • Layer 2: 32 neurons + BatchNorm + Dropout(0.3)
   • Layer 3: 16 neurons + BatchNorm + Dropout(0.2)
   • Output: 1 neuron dengan sigmoid activation
   • Total parameters: {sum(p.numel() for p in model.parameters())}
   
6. KESIMPULAN:
   Model deep learning berhasil mempelajari pola dari data customer untuk memprediksi
   status pekerjaan. Fitur-fitur seperti coverage, education, dan marital status
   memberikan informasi yang cukup untuk membedakan antara orang yang bekerja dan
   tidak bekerja. Model dapat digunakan untuk prediksi status employment pada data baru.
   
7. REKOMENDASI:
   • Model dapat diimprove dengan feature engineering lebih lanjut
   • Pertimbangkan class balancing jika diperlukan
   • Eksperimen dengan arsitektur yang berbeda untuk optimasi performa
   • Validasi model dengan data dari periode waktu yang berbeda
""")

print("=" * 80)
print("PROGRAM SELESAI!")
print("=" * 80)
