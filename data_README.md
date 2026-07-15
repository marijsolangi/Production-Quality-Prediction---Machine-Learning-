# Data Directory

## Dataset: Bosch Production Line Performance

**Source:** [Kaggle Competition](https://www.kaggle.com/c/bosch-production-line-performance)  
**Size:** ~14.3 GB total (numeric + categorical + date files)  
**Records:** 1,184,687 training samples  
**Features:** 968 numeric, 2,140 categorical, 1,156 date features  
**Target:** `Response` (0 = good part, 1 = defective part)  
**Class Balance:** ~0.58% defective (extremely imbalanced)

### Files to Download

1. `train_numeric.csv` — Numeric measurements + Response column (~2.3 GB)
2. `test_numeric.csv` — Test set numeric features (~2.3 GB)
3. `train_categorical.csv` — Categorical features (~2.3 GB)
4. `train_date.csv` — Timestamp features (~2.3 GB)

> **Note:** For this project, we use only the numeric dataset to keep scope manageable. The pipeline is designed to scale to the full dataset given more compute.

### Download Instructions

1. Create a Kaggle account at https://www.kaggle.com
2. Go to the competition page: https://www.kaggle.com/c/bosch-production-line-performance/data
3. Accept the competition rules
4. Download the files listed above
5. Place them in `data/raw/`

### Alternative: Smaller Dataset

If the Bosch dataset is too large, use the **SECOM Manufacturing Data** from UCI:
- **Source:** https://archive.ics.uci.edu/ml/datasets/SECOM
- **Size:** 1,567 rows × 590 features
- **Same problem:** Imbalanced defect classification
- Same techniques apply — just change the file path in the notebooks

### Data Structure

Feature naming convention: `L{line}_S{station}_F{feature_number}`
- Example: `L3_S36_F3939` = Line 3, Station 36, Feature 3939
- Date features: `L{line}_S{station}_D{feature_number}` (timestamp for corresponding F column)

### Preprocessed Data

After running the notebooks, processed data will be saved here:
- `data/processed/train_clean.csv` — Cleaned training data
- `data/processed/test_clean.csv` — Cleaned test data
- `data/processed/features_selected.pkl` — Selected feature names
- `data/processed/scaler.pkl` — Fitted StandardScaler
