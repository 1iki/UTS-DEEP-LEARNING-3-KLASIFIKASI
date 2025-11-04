"""
Generator Laporan PDF untuk Klasifikasi Employment Status
Menggunakan ReportLab untuk membuat laporan profesional
"""

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter, A4
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, PageBreak, Image
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
import pandas as pd
from datetime import datetime

print("=" * 80)
print("GENERATING PDF REPORT - Employment Status Classification")
print("=" * 80)

# ============================================================================
# PDF CONFIGURATION
# ============================================================================
pdf_filename = "Laporan_Klasifikasi_Employment_Status.pdf"
doc = SimpleDocTemplate(pdf_filename, pagesize=A4,
                        rightMargin=72, leftMargin=72,
                        topMargin=72, bottomMargin=18)

# Container untuk elemen PDF
elements = []

# Styles
styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name='Justify', alignment=TA_JUSTIFY, fontSize=10, leading=14))
styles.add(ParagraphStyle(name='Center', alignment=TA_CENTER, fontSize=12, leading=16))
styles.add(ParagraphStyle(name='TitleCustom', alignment=TA_CENTER, fontSize=18, 
                         leading=22, textColor=colors.HexColor('#1f4788'), spaceAfter=20, fontName='Helvetica-Bold'))
styles.add(ParagraphStyle(name='Heading1Custom', alignment=TA_LEFT, fontSize=14, 
                         leading=18, textColor=colors.HexColor('#1f4788'), spaceAfter=12, spaceBefore=12, fontName='Helvetica-Bold'))
styles.add(ParagraphStyle(name='Heading2Custom', alignment=TA_LEFT, fontSize=12, 
                         leading=16, textColor=colors.HexColor('#2563eb'), spaceAfter=10, spaceBefore=10, fontName='Helvetica-Bold'))

# ============================================================================
# COVER PAGE
# ============================================================================
print("\n[1] Creating cover page...")

# Spacer untuk positioning
elements.append(Spacer(1, 2*inch))

# Title
title = Paragraph("<b>LAPORAN KLASIFIKASI</b><br/><b>EMPLOYMENT STATUS</b><br/><b>MENGGUNAKAN DEEP LEARNING</b>", 
                 ParagraphStyle(name='CoverTitle', alignment=TA_CENTER, fontSize=22, 
                              leading=28, textColor=colors.HexColor('#1f4788'), fontName='Helvetica-Bold'))
elements.append(title)
elements.append(Spacer(1, 0.3*inch))

# Subtitle
subtitle = Paragraph("Prediksi Status Pekerjaan Customer<br/>Berdasarkan Fitur Coverage, Education, Gender, Marital Status, dan State", 
                    ParagraphStyle(name='Subtitle', alignment=TA_CENTER, fontSize=12, 
                                 leading=16, textColor=colors.grey, fontName='Helvetica'))
elements.append(subtitle)
elements.append(Spacer(1, 0.5*inch))

# Technology badge
tech = Paragraph("<b>Framework:</b> PyTorch Deep Learning", 
                ParagraphStyle(name='Tech', alignment=TA_CENTER, fontSize=11, 
                             leading=14, textColor=colors.HexColor('#059669'), fontName='Helvetica-Bold'))
elements.append(tech)
elements.append(Spacer(1, 1*inch))

# Metadata table
metadata = [
    ['Dataset', 'customer.csv (9,134 records)'],
    ['Model', 'Deep Neural Network'],
    ['Akurasi', '69.29%'],
    ['Framework', 'PyTorch 2.0+'],
    ['Tanggal', datetime.now().strftime('%d %B %Y')]
]
metadata_table = Table(metadata, colWidths=[2*inch, 3*inch])
metadata_table.setStyle(TableStyle([
    ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#e0e7ff')),
    ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
    ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
    ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
    ('FONTNAME', (1, 0), (1, -1), 'Helvetica'),
    ('FONTSIZE', (0, 0), (-1, -1), 10),
    ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
    ('ROWBACKGROUNDS', (1, 0), (1, -1), [colors.white, colors.HexColor('#f9fafb')]),
]))
elements.append(metadata_table)

elements.append(PageBreak())

# ============================================================================
# 1. PENDAHULUAN
# ============================================================================
print("[2] Adding introduction section...")

elements.append(Paragraph("1. PENDAHULUAN", styles['Heading1Custom']))
elements.append(Spacer(1, 0.1*inch))

intro_text = """
Laporan ini menyajikan hasil analisis klasifikasi status pekerjaan (Employment Status) menggunakan 
metode Deep Learning dengan framework PyTorch. Tujuan dari proyek ini adalah untuk memprediksi 
apakah seorang customer bekerja (Employed) atau tidak bekerja (Unemployed, Medical Leave, Disabled, 
atau Retired) berdasarkan lima fitur utama: Coverage (tipe asuransi), Education (tingkat pendidikan), 
Gender (jenis kelamin), MaritalStatus (status pernikahan), dan State (negara bagian).
<br/><br/>
Klasifikasi employment status memiliki aplikasi praktis yang luas dalam berbagai industri, terutama 
di sektor asuransi dan finansial, untuk risk assessment, customer segmentation, dan product recommendation. 
Model yang akurat dapat membantu perusahaan dalam membuat keputusan bisnis yang lebih informed.
"""
elements.append(Paragraph(intro_text, styles['Justify']))
elements.append(Spacer(1, 0.2*inch))

# Tujuan
elements.append(Paragraph("1.1 Tujuan Penelitian", styles['Heading2Custom']))
tujuan_list = """
1. Membangun model klasifikasi Deep Learning untuk memprediksi employment status<br/>
2. Menggunakan split data 80:20 untuk training dan testing<br/>
3. Mengevaluasi performa model menggunakan confusion matrix dan metrics terkait<br/>
4. Menganalisis dan mendiskusikan hasil prediksi secara mendalam<br/>
5. Memberikan rekomendasi untuk improvement model
"""
elements.append(Paragraph(tujuan_list, styles['Justify']))
elements.append(Spacer(1, 0.2*inch))

# ============================================================================
# 2. METODOLOGI
# ============================================================================
print("[3] Adding methodology section...")

elements.append(Paragraph("2. METODOLOGI", styles['Heading1Custom']))
elements.append(Spacer(1, 0.1*inch))

# 2.1 Dataset
elements.append(Paragraph("2.1 Dataset dan Preprocessing", styles['Heading2Custom']))
dataset_text = """
Dataset yang digunakan adalah data customer dengan total 9,134 records. Dari dataset ini, kami 
menggunakan 5 fitur kategorikal sebagai input dan 1 target variable (EmploymentStatus). 
Preprocessing yang dilakukan meliputi:
"""
elements.append(Paragraph(dataset_text, styles['Justify']))
elements.append(Spacer(1, 0.1*inch))

# Dataset info table
dataset_info = [
    ['Aspek', 'Detail'],
    ['Total Records', '9,134'],
    ['Fitur Input', 'Coverage, Education, Gender, MaritalStatus, State'],
    ['Target Variable', 'EmploymentStatus (Binary: Bekerja/Tidak Bekerja)'],
    ['Missing Values', 'Tidak ada (0)'],
    ['Encoding', 'Label Encoding untuk semua fitur kategorikal'],
    ['Scaling', 'StandardScaler (mean=0, std=1)'],
]
dataset_table = Table(dataset_info, colWidths=[2*inch, 4*inch])
dataset_table.setStyle(TableStyle([
    ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1f4788')),
    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
    ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
    ('FONTSIZE', (0, 0), (-1, -1), 9),
    ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
    ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f9fafb')]),
]))
elements.append(dataset_table)
elements.append(Spacer(1, 0.2*inch))

# Class distribution
elements.append(Paragraph("2.2 Distribusi Kelas", styles['Heading2Custom']))
dist_text = """
Target variable dikonversi menjadi binary classification: <b>1 = Employed</b> dan <b>0 = Non-employed</b> 
(termasuk Unemployed, Medical Leave, Disabled, dan Retired).
"""
elements.append(Paragraph(dist_text, styles['Justify']))
elements.append(Spacer(1, 0.1*inch))

dist_data = [
    ['Kelas', 'Jumlah', 'Persentase'],
    ['Bekerja (1)', '5,698', '62.38%'],
    ['Tidak Bekerja (0)', '3,436', '37.62%'],
    ['Total', '9,134', '100%'],
]
dist_table = Table(dist_data, colWidths=[2*inch, 1.5*inch, 1.5*inch])
dist_table.setStyle(TableStyle([
    ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2563eb')),
    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
    ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
    ('FONTSIZE', (0, 0), (-1, -1), 9),
    ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
    ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#dbeafe')]),
]))
elements.append(dist_table)
elements.append(Spacer(1, 0.2*inch))

# 2.3 Split Data
elements.append(Paragraph("2.3 Split Data", styles['Heading2Custom']))
split_text = """
Data dibagi menjadi training set dan testing set dengan rasio <b>80:20</b> menggunakan stratified split 
untuk mempertahankan distribusi kelas yang sama pada kedua set.
"""
elements.append(Paragraph(split_text, styles['Justify']))
elements.append(Spacer(1, 0.1*inch))

split_data = [
    ['Set', 'Jumlah Data', 'Persentase'],
    ['Training Set', '7,307', '80%'],
    ['Testing Set', '1,827', '20%'],
]
split_table = Table(split_data, colWidths=[2*inch, 2*inch, 2*inch])
split_table.setStyle(TableStyle([
    ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#059669')),
    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
    ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
    ('FONTSIZE', (0, 0), (-1, -1), 9),
    ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
    ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#d1fae5')]),
]))
elements.append(split_table)
elements.append(Spacer(1, 0.2*inch))

elements.append(PageBreak())

# 2.4 Arsitektur Model
elements.append(Paragraph("2.4 Arsitektur Deep Learning Model", styles['Heading2Custom']))
arch_text = """
Model yang digunakan adalah Deep Neural Network dengan arsitektur sebagai berikut:
"""
elements.append(Paragraph(arch_text, styles['Justify']))
elements.append(Spacer(1, 0.1*inch))

arch_data = [
    ['Layer', 'Konfigurasi', 'Output Shape', 'Parameters'],
    ['Input', '5 features', '(batch, 5)', '-'],
    ['Dense 1', '64 neurons + BatchNorm + ReLU', '(batch, 64)', '448'],
    ['Dropout 1', 'p=0.3', '(batch, 64)', '0'],
    ['Dense 2', '32 neurons + BatchNorm + ReLU', '(batch, 32)', '2,144'],
    ['Dropout 2', 'p=0.3', '(batch, 32)', '0'],
    ['Dense 3', '16 neurons + BatchNorm + ReLU', '(batch, 16)', '560'],
    ['Dropout 3', 'p=0.2', '(batch, 16)', '0'],
    ['Output', '1 neuron + Sigmoid', '(batch, 1)', '17'],
    ['Total', '', '', '3,233'],
]
arch_table = Table(arch_data, colWidths=[1.3*inch, 2.2*inch, 1.5*inch, 1*inch])
arch_table.setStyle(TableStyle([
    ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#7c3aed')),
    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
    ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
    ('FONTNAME', (0, -1), (-1, -1), 'Helvetica-Bold'),
    ('FONTSIZE', (0, 0), (-1, -1), 8),
    ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
    ('ROWBACKGROUNDS', (0, 1), (-1, -2), [colors.white, colors.HexColor('#ede9fe')]),
    ('BACKGROUND', (0, -1), (-1, -1), colors.HexColor('#ddd6fe')),
]))
elements.append(arch_table)
elements.append(Spacer(1, 0.2*inch))

# Training config
elements.append(Paragraph("2.5 Konfigurasi Training", styles['Heading2Custom']))
train_data = [
    ['Parameter', 'Value'],
    ['Loss Function', 'Binary Cross Entropy (BCE)'],
    ['Optimizer', 'Adam'],
    ['Learning Rate', '0.001'],
    ['Batch Size', '64'],
    ['Epochs', '100'],
    ['Regularization', 'BatchNorm + Dropout (0.2-0.3)'],
]
train_table = Table(train_data, colWidths=[2.5*inch, 3.5*inch])
train_table.setStyle(TableStyle([
    ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#dc2626')),
    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
    ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
    ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
    ('FONTSIZE', (0, 0), (-1, -1), 9),
    ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
    ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#fee2e2')]),
]))
elements.append(train_table)

elements.append(PageBreak())

# ============================================================================
# 3. HASIL DAN EVALUASI
# ============================================================================
print("[4] Adding results and evaluation section...")

elements.append(Paragraph("3. HASIL DAN EVALUASI", styles['Heading1Custom']))
elements.append(Spacer(1, 0.1*inch))

# 3.1 Performance Metrics
elements.append(Paragraph("3.1 Performance Metrics", styles['Heading2Custom']))
perf_text = """
Model dievaluasi menggunakan berbagai metrics untuk mengukur performa klasifikasi. 
Berikut adalah hasil evaluasi pada testing set:
"""
elements.append(Paragraph(perf_text, styles['Justify']))
elements.append(Spacer(1, 0.1*inch))

metrics_data = [
    ['Metric', 'Score', 'Interpretasi'],
    ['Accuracy', '69.29%', 'Akurasi keseluruhan model'],
    ['Precision', '71.40%', 'Ketepatan prediksi positif'],
    ['Recall (Sensitivity)', '84.74%', 'Kemampuan deteksi kelas positif'],
    ['Specificity', '43.67%', 'Kemampuan deteksi kelas negatif'],
    ['F1-Score', '77.50%', 'Harmonic mean precision & recall'],
]
metrics_table = Table(metrics_data, colWidths=[2*inch, 1.5*inch, 2.5*inch])
metrics_table.setStyle(TableStyle([
    ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#0891b2')),
    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
    ('ALIGN', (0, 0), (1, -1), 'LEFT'),
    ('ALIGN', (1, 0), (1, -1), 'CENTER'),
    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
    ('FONTSIZE', (0, 0), (-1, -1), 9),
    ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
    ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#cffafe')]),
]))
elements.append(metrics_table)
elements.append(Spacer(1, 0.2*inch))

# 3.2 Confusion Matrix
elements.append(Paragraph("3.2 Confusion Matrix", styles['Heading2Custom']))
cm_text = """
Confusion matrix memberikan gambaran detail tentang performa klasifikasi model pada setiap kelas:
"""
elements.append(Paragraph(cm_text, styles['Justify']))
elements.append(Spacer(1, 0.1*inch))

cm_data = [
    ['', 'Predicted: Tidak Bekerja', 'Predicted: Bekerja', 'Total'],
    ['Actual: Tidak Bekerja', '300 (TN)', '387 (FP)', '687'],
    ['Actual: Bekerja', '174 (FN)', '966 (TP)', '1,140'],
    ['Total', '474', '1,353', '1,827'],
]
cm_table = Table(cm_data, colWidths=[1.8*inch, 1.8*inch, 1.8*inch, 1*inch])
cm_table.setStyle(TableStyle([
    ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#6366f1')),
    ('BACKGROUND', (0, 1), (0, -1), colors.HexColor('#a5b4fc')),
    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
    ('TEXTCOLOR', (0, 1), (0, -1), colors.black),
    ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
    ('FONTNAME', (0, 1), (0, -1), 'Helvetica-Bold'),
    ('FONTSIZE', (0, 0), (-1, -1), 9),
    ('GRID', (0, 0), (-1, -1), 1, colors.grey),
    ('BACKGROUND', (1, 1), (1, 1), colors.HexColor('#dcfce7')),  # TN - green
    ('BACKGROUND', (2, 1), (2, 1), colors.HexColor('#fee2e2')),  # FP - red
    ('BACKGROUND', (1, 2), (1, 2), colors.HexColor('#fef3c7')),  # FN - yellow
    ('BACKGROUND', (2, 2), (2, 2), colors.HexColor('#dcfce7')),  # TP - green
]))
elements.append(cm_table)
elements.append(Spacer(1, 0.15*inch))

# Penjelasan CM
cm_explain = """
<b>Keterangan:</b><br/>
• <b>True Negative (TN = 300):</b> Model benar memprediksi 300 orang yang tidak bekerja<br/>
• <b>False Positive (FP = 387):</b> Model salah memprediksi 387 orang tidak bekerja sebagai bekerja<br/>
• <b>False Negative (FN = 174):</b> Model salah memprediksi 174 orang bekerja sebagai tidak bekerja<br/>
• <b>True Positive (TP = 966):</b> Model benar memprediksi 966 orang yang bekerja
"""
elements.append(Paragraph(cm_explain, styles['Justify']))
elements.append(Spacer(1, 0.2*inch))

# 3.3 Classification Report
elements.append(Paragraph("3.3 Classification Report Detail", styles['Heading2Custom']))
classif_data = [
    ['Class', 'Precision', 'Recall', 'F1-Score', 'Support'],
    ['Tidak Bekerja (0)', '0.63', '0.44', '0.52', '687'],
    ['Bekerja (1)', '0.71', '0.85', '0.77', '1,140'],
    ['Weighted Avg', '0.68', '0.69', '0.68', '1,827'],
]
classif_table = Table(classif_data, colWidths=[1.8*inch, 1.2*inch, 1.2*inch, 1.2*inch, 1*inch])
classif_table.setStyle(TableStyle([
    ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#15803d')),
    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
    ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
    ('FONTNAME', (0, -1), (-1, -1), 'Helvetica-Bold'),
    ('FONTSIZE', (0, 0), (-1, -1), 9),
    ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
    ('ROWBACKGROUNDS', (0, 1), (-1, -2), [colors.white, colors.HexColor('#dcfce7')]),
    ('BACKGROUND', (0, -1), (-1, -1), colors.HexColor('#bbf7d0')),
]))
elements.append(classif_table)

elements.append(PageBreak())

# ============================================================================
# 4. VISUALISASI
# ============================================================================
print("[5] Adding visualization...")

elements.append(Paragraph("4. VISUALISASI HASIL", styles['Heading1Custom']))
elements.append(Spacer(1, 0.1*inch))

viz_text = """
Berikut adalah visualisasi hasil klasifikasi yang mencakup confusion matrix heatmap, 
training loss curve, dan training accuracy curve:
"""
elements.append(Paragraph(viz_text, styles['Justify']))
elements.append(Spacer(1, 0.2*inch))

# Add image
try:
    img = Image('employment_classification_results.png', width=6.5*inch, height=2.2*inch)
    elements.append(img)
    elements.append(Spacer(1, 0.1*inch))
    caption = Paragraph("<i>Gambar 1: (Kiri) Confusion Matrix Heatmap, (Tengah) Training Loss History, (Kanan) Training Accuracy History</i>", 
                       ParagraphStyle(name='Caption', alignment=TA_CENTER, fontSize=9, 
                                    textColor=colors.grey, fontName='Helvetica-Oblique'))
    elements.append(caption)
except:
    elements.append(Paragraph("⚠ Visualisasi tidak dapat ditambahkan. File gambar tidak ditemukan.", 
                             styles['Normal']))

elements.append(PageBreak())

# ============================================================================
# 5. DISKUSI
# ============================================================================
print("[6] Adding discussion section...")

elements.append(Paragraph("5. DISKUSI DAN ANALISIS", styles['Heading1Custom']))
elements.append(Spacer(1, 0.1*inch))

# 5.1 Performa Model
elements.append(Paragraph("5.1 Analisis Performa Model", styles['Heading2Custom']))
perf_discuss = """
Model Deep Learning yang dikembangkan mencapai <b>akurasi 69.29%</b> pada testing set. 
Hasil ini menunjukkan bahwa model mampu mengklasifikasikan status pekerjaan dengan cukup baik 
berdasarkan lima fitur kategorikal yang digunakan (Coverage, Education, Gender, MaritalStatus, dan State).
<br/><br/>
<b>Kekuatan Model:</b><br/>
• Model memiliki <b>recall yang sangat tinggi (84.74%)</b>, yang berarti model sangat baik dalam 
mendeteksi orang yang bekerja. Dari semua orang yang sebenarnya bekerja, model berhasil 
mengidentifikasi 84.74% dengan benar.<br/>
• <b>Precision 71.40%</b> menunjukkan bahwa ketika model memprediksi seseorang bekerja, 
ada probabilitas 71.40% bahwa prediksi tersebut benar.<br/>
• <b>F1-Score 77.50%</b> memberikan keseimbangan antara precision dan recall yang cukup baik.
<br/><br/>
<b>Keterbatasan Model:</b><br/>
• <b>Specificity rendah (43.67%)</b> adalah kelemahan utama model. Ini berarti model kurang efektif 
dalam mengidentifikasi orang yang tidak bekerja. Hanya 43.67% dari orang yang tidak bekerja 
yang berhasil diidentifikasi dengan benar.<br/>
• <b>High False Positive (387)</b> menunjukkan model cenderung over-predict kelas "Bekerja", 
yang merupakan konsekuensi dari class imbalance dalam dataset.
"""
elements.append(Paragraph(perf_discuss, styles['Justify']))
elements.append(Spacer(1, 0.2*inch))

# 5.2 Confusion Matrix Analysis
elements.append(Paragraph("5.2 Analisis Confusion Matrix", styles['Heading2Custom']))
cm_discuss = """
Dari confusion matrix, kita dapat mengobservasi beberapa pola penting:
<br/><br/>
<b>1. True Positives (TP = 966):</b> Nilai ini tinggi, menunjukkan model sangat baik dalam 
mengidentifikasi orang yang bekerja. Ini adalah hasil yang diinginkan untuk kelas mayoritas.
<br/><br/>
<b>2. True Negatives (TN = 300):</b> Nilai ini relatif rendah dibanding ukuran kelas (687 total). 
Ini mengindikasikan model struggle untuk mengidentifikasi kelas minoritas dengan benar.
<br/><br/>
<b>3. False Positives (FP = 387):</b> Ini adalah kesalahan paling signifikan. Model salah 
memprediksi 387 orang yang tidak bekerja sebagai bekerja. Dalam konteks bisnis, ini bisa 
berarti salah mengkategorikan risk profile customer.
<br/><br/>
<b>4. False Negatives (FN = 174):</b> Lebih rendah dari FP, menunjukkan model lebih jarang 
miss orang yang bekerja. Namun, 174 misclassification tetap perlu diperhatikan.
"""
elements.append(Paragraph(cm_discuss, styles['Justify']))
elements.append(Spacer(1, 0.2*inch))

elements.append(PageBreak())

# 5.3 Sensitivity vs Specificity Trade-off
elements.append(Paragraph("5.3 Trade-off: Sensitivity vs Specificity", styles['Heading2Custom']))
tradeoff = """
Model menunjukkan <b>trade-off yang signifikan</b> antara sensitivity (84.74%) dan specificity (43.67%). 
Ini adalah fenomena umum dalam machine learning, terutama pada dataset yang tidak seimbang.
<br/><br/>
<b>Penyebab Utama:</b><br/>
• <b>Class Imbalance:</b> Dataset memiliki 62.38% Employed vs 37.62% Non-employed. Model cenderung 
bias ke kelas mayoritas karena dilatih dengan lebih banyak contoh dari kelas tersebut.<br/>
• <b>Optimization Objective:</b> Binary Cross Entropy loss secara implisit memberikan weight 
lebih pada kelas mayoritas jika tidak ada balancing mechanism.
<br/><br/>
<b>Implikasi Praktis:</b><br/>
Model ini lebih cocok untuk aplikasi di mana <b>minimizing false negatives</b> adalah prioritas - 
yaitu, lebih penting untuk memastikan kita tidak miss orang yang bekerja. Namun, jika aplikasi 
membutuhkan balanced performance pada kedua kelas, model perlu di-improve.
"""
elements.append(Paragraph(tradeoff, styles['Justify']))
elements.append(Spacer(1, 0.2*inch))

# 5.4 Feature Analysis
elements.append(Paragraph("5.4 Analisis Fitur", styles['Heading2Custom']))
feature_analysis = """
Lima fitur yang digunakan memberikan informasi yang relevan untuk prediksi employment status:
<br/><br/>
<b>1. Coverage (Tipe Asuransi):</b> Orang yang bekerja cenderung memiliki coverage yang lebih 
komprehensif (Extended/Premium) karena financial stability lebih baik. Sebaliknya, unemployed 
cenderung memiliki Basic coverage.
<br/><br/>
<b>2. Education (Tingkat Pendidikan):</b> Tingkat pendidikan berkorelasi kuat dengan employment 
status. Higher education (Bachelor/Master/Doctor) meningkatkan probability employed.
<br/><br/>
<b>3. MaritalStatus:</b> Status pernikahan dapat mengindikasikan tanggung jawab finansial dan 
stabilitas. Married individuals mungkin lebih likely employed.
<br/><br/>
<b>4. Gender:</b> Meskipun sensitif, gender demographics dapat memiliki pola employment yang 
berbeda berdasarkan regional economic conditions.
<br/><br/>
<b>5. State (Lokasi Geografis):</b> Kondisi ekonomi regional, job market, dan cost of living 
berbeda antar state, mempengaruhi employment rate.
"""
elements.append(Paragraph(feature_analysis, styles['Justify']))
elements.append(Spacer(1, 0.2*inch))

# 5.5 Model Architecture
elements.append(Paragraph("5.5 Efektivitas Arsitektur Model", styles['Heading2Custom']))
arch_analysis = """
Arsitektur Deep Neural Network dengan 4 layers (64→32→16→1) terbukti cukup efektif untuk 
problem ini. Beberapa aspek positif:
<br/><br/>
<b>• Regularization:</b> Penggunaan BatchNormalization dan Dropout (0.2-0.3) berhasil 
mencegah overfitting. Training dan testing accuracy konvergen dengan baik.<br/>
<b>• Parameter Efficiency:</b> Dengan hanya 3,233 parameters, model cukup lightweight dan 
tidak overfit pada training data.<br/>
<b>• Activation Functions:</b> ReLU activation dan Sigmoid output sesuai untuk binary classification.
<br/><br/>
<b>Training Convergence:</b> Model konvergen dengan smooth setelah 100 epochs tanpa signs of 
overfitting atau underfitting, menunjukkan learning rate dan optimizer configuration yang baik.
"""
elements.append(Paragraph(arch_analysis, styles['Justify']))

elements.append(PageBreak())

# ============================================================================
# 6. KESIMPULAN DAN REKOMENDASI
# ============================================================================
print("[7] Adding conclusion and recommendations...")

elements.append(Paragraph("6. KESIMPULAN DAN REKOMENDASI", styles['Heading1Custom']))
elements.append(Spacer(1, 0.1*inch))

# 6.1 Kesimpulan
elements.append(Paragraph("6.1 Kesimpulan", styles['Heading2Custom']))
conclusion = """
Berdasarkan hasil analisis dan evaluasi yang telah dilakukan, dapat disimpulkan bahwa:
<br/><br/>
<b>1. Model Performance:</b> Model Deep Learning PyTorch yang dikembangkan berhasil mencapai 
akurasi 69.29% dalam mengklasifikasikan employment status berdasarkan lima fitur kategorikal. 
Hasil ini cukup promising mengingat keterbatasan fitur yang digunakan.
<br/><br/>
<b>2. Strengths:</b> Model memiliki recall yang sangat baik (84.74%) untuk kelas "Bekerja", 
menunjukkan kemampuan strong dalam mendeteksi orang yang employed. F1-score 77.50% 
menunjukkan balance yang reasonable antara precision dan recall untuk kelas mayoritas.
<br/><br/>
<b>3. Limitations:</b> Specificity yang rendah (43.67%) mengindikasikan model kurang efektif 
dalam mengidentifikasi orang yang tidak bekerja, dengan 387 false positives menjadi concern utama.
<br/><br/>
<b>4. Practical Applicability:</b> Model ini cocok digunakan untuk screening awal employment 
status, terutama untuk aplikasi di mana prioritas adalah minimize false negatives (tidak boleh 
miss orang yang bekerja). Namun, untuk aplikasi yang membutuhkan balanced performance, 
improvement diperlukan.
<br/><br/>
<b>5. Metodologi:</b> Pendekatan yang digunakan - split 80:20, confusion matrix evaluation, 
dan comprehensive metrics analysis - memberikan insight yang mendalam tentang model behavior 
dan performa pada different scenarios.
"""
elements.append(Paragraph(conclusion, styles['Justify']))
elements.append(Spacer(1, 0.2*inch))

# 6.2 Rekomendasi
elements.append(Paragraph("6.2 Rekomendasi untuk Improvement", styles['Heading2Custom']))
recommendations = """
Untuk meningkatkan performa model, berikut adalah rekomendasi yang dapat diimplementasikan:
"""
elements.append(Paragraph(recommendations, styles['Justify']))
elements.append(Spacer(1, 0.1*inch))

# Recommendations table
rec_data = [
    ['No', 'Rekomendasi', 'Expected Impact', 'Priority'],
    ['1', 'Handle class imbalance dengan weighted loss atau SMOTE oversampling', 
     'Improve specificity, reduce FP', 'High'],
    ['2', 'Feature engineering: tambahkan fitur numerik (Income, MonthlyPremiumAuto, CustomerLifetimeValue)', 
     'Increase overall accuracy', 'High'],
    ['3', 'Hyperparameter tuning: learning rate scheduling, different dropout rates', 
     'Fine-tune performance', 'Medium'],
    ['4', 'Threshold optimization: adjust dari 0.5 ke nilai optimal untuk balance sensitivity/specificity', 
     'Better precision-recall balance', 'High'],
    ['5', 'Ensemble methods: combine multiple models (DNN + RF + XGBoost)', 
     'Robust predictions', 'Medium'],
    ['6', 'Cross-validation: implement k-fold CV untuk robust evaluation', 
     'More reliable metrics', 'Medium'],
    ['7', 'Feature importance analysis: understand which features contribute most', 
     'Better interpretability', 'Low'],
]
rec_table = Table(rec_data, colWidths=[0.5*inch, 3*inch, 1.5*inch, 0.8*inch])
rec_table.setStyle(TableStyle([
    ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#ea580c')),
    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
    ('ALIGN', (0, 0), (0, -1), 'CENTER'),
    ('VALIGN', (0, 0), (-1, -1), 'TOP'),
    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
    ('FONTSIZE', (0, 0), (-1, -1), 8),
    ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
    ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#ffedd5')]),
]))
elements.append(rec_table)
elements.append(Spacer(1, 0.2*inch))

# 6.3 Future Work
elements.append(Paragraph("6.3 Future Work", styles['Heading2Custom']))
future_work = """
<b>1. Model Deployment:</b> Deploy model sebagai API service untuk real-time prediction.<br/>
<b>2. A/B Testing:</b> Test model performance di production environment dengan actual business metrics.<br/>
<b>3. Monitoring:</b> Implement model monitoring untuk detect data drift dan performance degradation.<br/>
<b>4. Explainability:</b> Develop interpretation tools (SHAP, LIME) untuk explain individual predictions.<br/>
<b>5. Multi-class Classification:</b> Extend model untuk classify specific employment categories 
(Employed, Unemployed, Medical Leave, Disabled, Retired) instead of binary.
"""
elements.append(Paragraph(future_work, styles['Justify']))

elements.append(PageBreak())

# ============================================================================
# 7. APPENDIX
# ============================================================================
print("[8] Adding appendix...")

elements.append(Paragraph("7. APPENDIX", styles['Heading1Custom']))
elements.append(Spacer(1, 0.1*inch))

# Technical details
elements.append(Paragraph("7.1 Technical Specifications", styles['Heading2Custom']))
tech_data = [
    ['Component', 'Specification'],
    ['Programming Language', 'Python 3.12+'],
    ['Deep Learning Framework', 'PyTorch 2.0+'],
    ['Data Processing', 'Pandas, NumPy'],
    ['Visualization', 'Matplotlib, Seaborn'],
    ['Machine Learning', 'scikit-learn'],
    ['Development Environment', 'VS Code + Codespaces'],
    ['Hardware', 'CPU-based training'],
]
tech_table = Table(tech_data, colWidths=[2.5*inch, 3.5*inch])
tech_table.setStyle(TableStyle([
    ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#4b5563')),
    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
    ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
    ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
    ('FONTSIZE', (0, 0), (-1, -1), 9),
    ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
    ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f3f4f6')]),
]))
elements.append(tech_table)
elements.append(Spacer(1, 0.2*inch))

# Code snippet
elements.append(Paragraph("7.2 Model Training Code (Simplified)", styles['Heading2Custom']))
code_text = """
<font name="Courier" size="8">
# Define model<br/>
class EmploymentClassifier(nn.Module):<br/>
&nbsp;&nbsp;&nbsp;&nbsp;def __init__(self, input_size):<br/>
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;super().__init__()<br/>
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;self.fc1 = nn.Linear(input_size, 64)<br/>
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;self.bn1 = nn.BatchNorm1d(64)<br/>
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;self.dropout1 = nn.Dropout(0.3)<br/>
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# ... more layers ...<br/>
<br/>
# Training loop<br/>
for epoch in range(100):<br/>
&nbsp;&nbsp;&nbsp;&nbsp;model.train()<br/>
&nbsp;&nbsp;&nbsp;&nbsp;for inputs, labels in train_loader:<br/>
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;optimizer.zero_grad()<br/>
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;outputs = model(inputs)<br/>
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;loss = criterion(outputs, labels)<br/>
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;loss.backward()<br/>
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;optimizer.step()
</font>
"""
elements.append(Paragraph(code_text, styles['Normal']))
elements.append(Spacer(1, 0.2*inch))

# References
elements.append(Paragraph("7.3 References", styles['Heading2Custom']))
references = """
1. Goodfellow, I., Bengio, Y., & Courville, A. (2016). Deep Learning. MIT Press.<br/>
2. PyTorch Documentation. https://pytorch.org/docs/<br/>
3. Scikit-learn: Machine Learning in Python. Pedregosa et al., JMLR 12, pp. 2825-2830, 2011.<br/>
4. Powers, D. M. (2011). Evaluation: from precision, recall and F-measure to ROC, informedness, markedness and correlation.<br/>
5. He, K., Zhang, X., Ren, S., & Sun, J. (2015). Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification.
"""
elements.append(Paragraph(references, styles['Justify']))

# Footer
elements.append(Spacer(1, 1*inch))
footer = Paragraph(
    "<i>--- End of Report ---</i><br/><br/>"
    "<b>Laporan dibuat secara otomatis oleh sistem analisis Deep Learning</b><br/>"
    f"Generated on: {datetime.now().strftime('%d %B %Y, %H:%M:%S')}<br/>"
    "Framework: PyTorch | Language: Python 3.12+",
    ParagraphStyle(name='Footer', alignment=TA_CENTER, fontSize=9, 
                  textColor=colors.grey, fontName='Helvetica-Oblique')
)
elements.append(footer)

# ============================================================================
# BUILD PDF
# ============================================================================
print("\n[9] Building PDF document...")
doc.build(elements)

print(f"\n{'='*80}")
print(f"✓ PDF Report berhasil dibuat: {pdf_filename}")
print(f"{'='*80}")
print(f"\nFile size: ", end="")

import os
file_size = os.path.getsize(pdf_filename)
if file_size < 1024:
    print(f"{file_size} bytes")
elif file_size < 1024*1024:
    print(f"{file_size/1024:.2f} KB")
else:
    print(f"{file_size/(1024*1024):.2f} MB")

print(f"\nLokasi: {os.path.abspath(pdf_filename)}")
print("\n✓ Report generation completed successfully!")
print("="*80)
