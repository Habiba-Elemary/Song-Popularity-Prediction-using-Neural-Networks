# 🎵 Song Popularity Prediction using Neural Networks (PyTorch)

This project aims to predict **song popularity** based on a variety of audio and metadata features using a **deep learning regression model** implemented in **PyTorch**.  
The model is trained on the provided `songs_train.csv` dataset and evaluated using **Mean Squared Error (MSE)** both locally and on Kaggle.

---

## 📂 Project Structure

├── songs_train.csv
├── songs_test.csv
├── artifacts/
│ ├── best_model.pt
│ ├── input_scaler.joblib
├── submissions/
│ ├── submission_v2.csv
├── main.ipynb # Jupyter Notebook for full workflow
└── README.md


---

## ⚙️ Workflow Overview

### 1. Data Loading
- Datasets are loaded using pandas.
- Basic structure and target statistics are displayed.

### 2. Target Transformation
- Skewness of the target variable (`track_popularity`) is checked.
- If `abs(skew) > 1`, a **log1p transform** is applied to stabilize the distribution.

### 3. Feature Cleaning
- Constant columns are dropped.
- Features are split into **numeric** and **categorical** types.
- Low-cardinality categorical columns are label-encoded.
- High-cardinality categorical columns are **frequency encoded**.

### 4. Feature Scaling
- All numeric and encoded features are standardized using **StandardScaler**.
- Scaler is saved to `artifacts/input_scaler.joblib`.

### 5. Data Splitting
- Data is split into **training (80%)** and **validation (20%)** sets.

### 6. Model Architecture
The neural network (`FeedforwardNet`) consists of:
- Fully connected layers with dimensions: 256 → 128 → 64 → 1  
- **ReLU** activations  
- **Batch Normalization** layers for stability  
- **Dropout (0.3)** for regularization  

The final layer outputs a single continuous value representing predicted popularity.

### 7. Training
- Loss Function: `Mean Squared Error (MSELoss)`
- Optimizer: `Adam` with weight decay for regularization
- Epochs: **60**
- Batch size: **256**
- DataLoaders use memory pinning for GPU efficiency.
- Learning rate scheduler (`ReduceLROnPlateau`) adjusts LR when validation MSE plateaus.

### 8. Evaluation
- Validation performance is tracked using `sklearn.metrics.mean_squared_error`.
- The best model (lowest MSE) is saved as `artifacts/best_model.pt`.

### 9. Submission
- The trained model generates predictions for `songs_test.csv`.
- If a log transform was applied earlier, predictions are reverted using `expm1`.
- The final submission file is saved as:

---

## 🧠 Key Highlights
- Combines **frequency encoding** and **label encoding** to handle mixed categorical data.
- Uses **batch normalization** and **dropout** for stable and regularized learning.
- Incorporates **scikit-learn MSE** to align local validation with Kaggle leaderboard metrics.
- Achieved a **Kaggle public score of ~699 MSE**.

---

## 💡 Requirements

```bash
pip install torch torchvision torchaudio
pip install pandas numpy scikit-learn seaborn matplotlib joblib
