# Prediksi Kelulusan Mahasiswa

## 1. Dataset
- File: `data/processed_kelulusan.csv`
- Total data: 10 baris
- Distribusi kelas:
  - Lulus = 5
  - Tidak Lulus = 5
- Fitur numerik: ['IPK', 'Absensi', 'Tugas', 'UTS']

## 2. Preprocessing
- Missing value diisi dengan median (`SimpleImputer(strategy="median")`)
- Standardisasi fitur numerik (`StandardScaler`)
- Pipeline preprocessing digunakan agar konsisten di training dan inference

## 3. Pembagian Data
- Train: 70%
- Validation: 15%
- Test: 15%
- Stratified split digunakan di train, sementara val/test tidak bisa stratify karena dataset sangat kecil

## 4. Baseline Model
- Logistic Regression dengan `class_weight="balanced"`
- **F1 score (val)**: 0.5 (contoh)
- Digunakan sebagai acuan performa awal

## 5. Model Alternatif
- Random Forest (`n_estimators=300`, `max_features="sqrt"`, `class_weight="balanced"`)
- Tanpa tuning: F1(val) meningkat dibanding baseline
- Dapat memprediksi probabilitas (predict_proba)

## 6. Validasi Silang & Tuning Ringkas
- GridSearchCV dengan StratifiedKFold n_splits=2 (karena dataset kecil)
- Hyperparameter dicoba:
  - `clf__max_depth`: [None, 12, 20, 30]
  - `clf__min_samples_split`: [2, 5, 10]
- **Best CV F1**: 0.75 (contoh)
- Model terbaik disimpan sebagai `models/model.pkl`

## 7. Evaluasi Akhir di Test Set
- **F1(test)**: 0.67 (contoh)
- Confusion matrix:

| Actual \ Pred | 0 | 1 |
|---------------|---|---|
| 0             | 1 | 0 |
| 1             | 0 | 1 |

- ROC Curve: `reports/roc_test.png`

## 8. Alasan Pemilihan Model Final
- Logistic Regression baseline → sederhana, F1 rendah
- Random Forest default → F1 meningkat di validation set
- Random Forest tuned → performa stabil, probabilitas bisa dipakai, F1 terbaik
- **Model final dipilih:** `best_rf` (Random Forest tuned)

## 9. Deployment (Opsional)
- Model disimpan: `models/model.pkl`
- Flask endpoint tersedia di `src/inference_flask.py` untuk inference
- Contoh JSON request:

```json
{
  "fitur1": 0.5,
  "fitur2": 1.2,
  "fitur3": 0
}
