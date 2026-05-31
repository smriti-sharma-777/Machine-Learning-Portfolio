---
jupyter:
  colab:
  kernelspec:
    display_name: Python 3
    name: python3
  language_info:
    name: python
  nbformat: 4
  nbformat_minor: 0
---

::: {.cell .markdown}
\#Visa Neural Network
:::

::: {.cell .code id="a367af00"}
``` python
# IMPORTING NECESSARY LIBRARIES

import pandas as pd
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
import zipfile
import os
import kagglehub

# Libraries for Preprocessing and Splitting
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Libraries for Imbalance Handling (Our Testing Focus - Imbalance and Fraud Detection Testing)
from imblearn.over_sampling import SMOTE

# Libraries for Model Building
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout

# Libraries for Evaluation (The Testing Focus - Imbalance and Fraud Detection Testing)
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_curve

# Import EarlyStopping for model training
from tensorflow.keras.callbacks import EarlyStopping

# Setting random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)
```
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\",\"height\":547}" id="08458a49" outputId="0191afd7-9b67-4014-ca28-3699e3a2441c"}
``` python
# LOADING THE DATASET VIA MANUAL UPLOAD
# Dataset - https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud/data

from google.colab import files

print("Please upload the 'creditcard.csv' file:")
uploaded = files.upload()

# Getting the name of the uploaded file
file_name = list(uploaded.keys())[0]

if file_name != 'creditcard.csv':
    print(f"Warning: Uploaded file is '{file_name}'. Renaming to 'creditcard.csv' for consistency.")
    os.rename(file_name, 'creditcard.csv')
    file_name = 'creditcard.csv'

print(f"\nSuccessfully uploaded '{file_name}'.")

# Loading into pandas
try:
    data = pd.read_csv(file_name)
    print("Dataset loaded into pandas DataFrame.")
    print(data.head())
except Exception as e:
    print(f"Error loading CSV into pandas: {e}")
```
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\"}" id="7bfff51d" outputId="74e8f569-540a-4004-c27b-9035a732b2e3"}
``` python
# TRAIN-TEST SPLITTING OF DATA
# Splitting the 'raw, unscaled' data FIRST to prevent data leakage.

# Defining features (X) and target (y) from the original dataframe
X = data.drop('Class', axis=1)
y = data['Class']

# Splitting *before* any scaling or resampling
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Original shape: {X.shape}")
print(f"Training shape: {X_train.shape}")
print(f"Test shape: {X_test.shape}")
print(f"\nFraud cases in test set: {y_test.sum()} (out of {len(y_test)})")
print("Data successfully split into train and test sets.")
```
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\"}" id="650e8d04" outputId="d3597607-c79f-4b4c-ab78-b53e106670d6"}
``` python
# PREPROCESSING OF DATA
# Scaling the data, following the correct procedure to avoid leakage.
# Scaling only the 'Time' and 'Amount' columns.

scaler = StandardScaler()
cols_to_scale = ['Time', 'Amount']

# Making copies to avoid 'SettingWithCopyWarning'
X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()

# 1. FITTING the scaler ONLY on the training data
scaler.fit(X_train[cols_to_scale])

# 2. TRANSFORMING both train and test data
X_train_scaled[cols_to_scale] = scaler.transform(X_train[cols_to_scale])
X_test_scaled[cols_to_scale] = scaler.transform(X_test[cols_to_scale])

print("\n'Time' and 'Amount' columns scaled correctly.")
print("Scaler was fit on training data and used to transform test data.")
print("\nTraining Data Head (after scaling):")
print(X_train_scaled.head())
```
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\"}" id="6a79a83c" outputId="f3b5158e-ce2a-44fc-fced-61839c9a7628"}
``` python
# IMBALANCE HANDLING using SMOTE
# Applying SMOTE only to the training data (X_train_scaled, y_train)

print("\nApplying SMOTE to the (scaled) training data...")
smote = SMOTE(random_state=42)

# Using the SCALED training data
X_train_resampled, y_train_resampled = smote.fit_resample(X_train_scaled, y_train)

print("--- Before SMOTE (Training Set) ---")
print(y_train.value_counts())

print("\n--- After SMOTE (Training Set) ---")
print(y_train_resampled.value_counts())
print("Training data is now balanced.")
```
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\",\"height\":377}" id="c53eb5cc" outputId="893e2c12-d15e-42a1-9b2b-5ce7a0a4e212"}
``` python
# MODEL DEFINITION - USING NEURAL NETWORK
from tensorflow.keras import regularizers

model = Sequential()
model.add(Dense(32, activation='relu', input_shape=(X_train_resampled.shape[1],), kernel_regularizer=regularizers.l2(0.001)))
model.add(Dropout(0.3))
model.add(Dense(24, activation='relu', kernel_regularizer=regularizers.l2(0.001)))
model.add(Dropout(0.3))
model.add(Dense(16, activation='relu', kernel_regularizer=regularizers.l2(0.001)))
model.add(Dense(1, activation='sigmoid'))

METRICS = [
      keras.metrics.TruePositives(name='tp'),
      keras.metrics.FalsePositives(name='fp'),
      keras.metrics.TrueNegatives(name='tn'),
      keras.metrics.FalseNegatives(name='fn'),
      keras.metrics.BinaryAccuracy(name='accuracy'),
      keras.metrics.Precision(name='precision'),
      keras.metrics.Recall(name='recall'),
      keras.metrics.AUC(name='auc'),
      keras.metrics.AUC(name='prc', curve='PR'), # Precision-Recall Curve
]

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss='binary_crossentropy',
    metrics=METRICS
)

model.summary()
```
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\"}" id="46b64856" outputId="e3ee26c0-6e15-44da-e502-58b75acfd19c"}
``` python
# MODEL TRAINING
# Training on the RESAMPLED data
# Validating on the original, IMBALANCED, SCALED test data

EPOCHS = 15
BATCH_SIZE = 2048

print("\nStarting model training...")
history = model.fit(
    X_train_resampled,
    y_train_resampled,
    batch_size=BATCH_SIZE,
    epochs=EPOCHS,
    # Using the SCALED test set for validation
    validation_data=(X_test_scaled, y_test),
    callbacks=[EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)],
    verbose=1
)

print("Model training complete.")
```
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\",\"height\":1000}" id="44f4c49c" outputId="18bb47a2-f80d-4718-aea5-6fdcf2eff46b"}
``` python
# RESULTS & TESTING FOCUS EVALUATION
print("\n--- Model Evaluation on Imbalanced (Scaled) Test Set ---")

# 1. Making predictions on the SCALED test set
y_pred_prob = model.predict(X_test_scaled)
y_pred = (y_pred_prob > 0.5).astype(int)

# 2. Classification Report (Precision, Recall, F1-Score)
print("\n*** Classification Report ***")
report = classification_report(y_test, y_pred, target_names=['Class 0 (Legit)', 'Class 1 (Fraud)'])
print(report)

# 3. Confusion Matrix
print("\nConfusion Matrix")
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Predicted 0', 'Predicted 1'],
            yticklabels=['Actual 0', 'Actual 1'])
plt.title('Confusion Matrix')
plt.ylabel('Actual Class')
plt.xlabel('Predicted Class')
plt.show()

# 4. Plotting Training History (PRC)
print("\n*** Training History (Precision-Recall Curve) ***")
plt.figure(figsize=(12, 5))

# Plotting PRC
plt.subplot(1, 2, 1)
plt.plot(history.history['val_prc'], label='Validation AUPRC')
plt.plot(history.history['prc'], label='Train AUPRC')
plt.title('Area Under Precision-Recall Curve')
plt.xlabel('Epoch')
plt.ylabel('AUPRC')
plt.legend()

# Plotting Loss
plt.subplot(1, 2, 2)
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.plot(history.history['loss'], label='Train Loss')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.tight_layout()
plt.show()
```
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\",\"height\":1000}" id="11xoI7Knl2E-" outputId="c2487026-0521-42bb-8048-5d1f1f828eed"}
``` python
# THRESHOLD TUNING & PRECISION-RECALL CURVE

from sklearn.metrics import precision_recall_curve

print("--- Tuning Decision Threshold ---")

# 1. Getting precision, recall, and thresholds
precision, recall, thresholds = precision_recall_curve(y_test, y_pred_prob)

# 2. Plotting Precision and Recall vs. Threshold
plt.figure(figsize=(10, 6))
plt.plot(thresholds, precision[:-1], label="Precision", linewidth=2)
plt.plot(thresholds, recall[:-1], label="Recall", linewidth=2)
plt.title('Precision and Recall vs. Decision Threshold')
plt.xlabel('Threshold')
plt.ylabel('Score')
plt.legend()
plt.grid(True)
plt.show()

f1_scores = 2 * (precision[:-1] * recall[:-1]) / (precision[:-1] + recall[:-1] + 1e-9)

# Finding the threshold that maximizes this F1
best_f1 = np.max(f1_scores)
best_threshold = thresholds[np.argmax(f1_scores)]

print(f"\nBest F1-Score: {best_f1:.4f}")
print(f"Optimal Threshold (for F1-Score): {best_threshold:.4f}")

# 4. Applying this new threshold to our predictions
y_pred_new = (y_pred_prob > best_threshold).astype(int)

print("\n*** New Classification Report (Optimal F1) ***")
print(classification_report(y_test, y_pred_new, target_names=['Class 0 (Legit)', 'Class 1 (Fraud)']))

print("\n*** New Confusion Matrix (Optimal F1) ***")
cm_new = confusion_matrix(y_test, y_pred_new)
plt.figure(figsize=(8, 6))
sns.heatmap(cm_new, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Predicted 0', 'Predicted 1'],
            yticklabels=['Actual 0', 'Actual 1'])
plt.title('Confusion Matrix (Optimal F1-Score Threshold)')
plt.ylabel('Actual Class')
plt.xlabel('Predicted Class')
plt.show()
```
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\"}" id="bbbb35c2" outputId="22a448f8-2bfa-490c-ef69-06172a658733"}
``` python
import keras_tuner as kt

print("keras_tuner imported.")
```
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\"}" id="339c1d04" outputId="6163955d-5b53-4f4d-a190-24ec600ccf1b"}
``` python
from tensorflow.keras import regularizers

def build_tunable_model(hp):
    model = Sequential()

    # Tune the number of hidden layers
    num_layers = hp.Int('num_layers', min_value=1, max_value=3, step=1)

    for i in range(num_layers):
        model.add(Dense(
            units=hp.Choice(f'units_layer_{i}', values=[16, 24, 32, 64]),
            activation='relu',
            kernel_regularizer=regularizers.l2(hp.Choice(f'l2_layer_{i}', values=[1e-4, 1e-3, 1e-2]))
        ))
        model.add(Dropout(hp.Float(f'dropout_layer_{i}', min_value=0.1, max_value=0.5, step=0.1)))

    # Output layer
    model.add(Dense(1, activation='sigmoid'))

    # Tune the learning rate for the optimizer
    hp_learning_rate = hp.Choice('learning_rate', values=[1e-4, 1e-3, 1e-2])

    # Define metrics for compilation
    METRICS = [
        keras.metrics.TruePositives(name='tp'),
        keras.metrics.FalsePositives(name='fp'),
        keras.metrics.TrueNegatives(name='tn'),
        keras.metrics.FalseNegatives(name='fn'),
        keras.metrics.BinaryAccuracy(name='accuracy'),
        keras.metrics.Precision(name='precision'),
        keras.metrics.Recall(name='recall'),
        keras.metrics.AUC(name='auc'),
        keras.metrics.AUC(name='prc', curve='PR'), # Precision-Recall Curve
    ]

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=hp_learning_rate),
        loss='binary_crossentropy',
        metrics=METRICS
    )

    return model

print("build_tunable_model function defined.")
```
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\"}" id="4850bbd2" outputId="ce7840ef-f525-4ed5-9e20-2067586d04bc"}
``` python
tuner = kt.RandomSearch(
    build_tunable_model,
    objective=kt.Objective('val_prc', direction='max'),
    max_trials=10, # Number of different hyperparameter combinations to try
    executions_per_trial=1, # Number of models to train for each trial. Increase for more robust results.
    directory='keras_tuner_dir',
    project_name='fraud_detection_nn_tuning',
    overwrite=True
)

print("Keras Tuner RandomSearch object instantiated.")
```
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\"}" id="13833d4c" outputId="8262219d-ee1c-4522-c0e4-43c11f72a1c0"}
``` python
early_stopping_callback = EarlyStopping(monitor='val_prc', patience=5, restore_best_weights=True, mode='max')

print("Starting hyperparameter search...")
tuner.search(
    X_train_resampled,
    y_train_resampled,
    epochs=EPOCHS, # Use the same EPOCHS as before, EarlyStopping will manage actual epochs
    batch_size=BATCH_SIZE,
    validation_data=(X_test_scaled, y_test),
    callbacks=[early_stopping_callback],
    verbose=1
)

print("Hyperparameter search complete.")
```
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\"}" id="MPhZkWR5xyVv" outputId="342a7942-9069-45ef-95aa-6912c4d8d486"}
``` python
# BENCHMARK - XGBOOST MODEL
import xgboost as xgb

print("--- Starting Benchmark: XGBoost ---")

# 1. HANDLE IMBALANCE: scale_pos_weight
# This is the XGBoost alternative to SMOTE.
# It's the ratio of negative cases (Legit) to positive cases (Fraud).
# We use the original y_train counts for this.
counts = y_train.value_counts()
scale_pos_weight_value = counts[0] / counts[1]

print(f"Calculated scale_pos_weight: {scale_pos_weight_value:.2f}")
print("This tells XGBoost to treat 1 'Fraud' sample as equal to ~583 'Legit' samples.")

# 2. DEFINE THE MODEL
# We train on the SCALED, but NOT resampled, training data (X_train_scaled)
xgb_model = xgb.XGBClassifier(
    objective='binary:logistic',  # For binary classification
    eval_metric='aucpr',          # Evaluate using Area Under PR Curve
    scale_pos_weight=scale_pos_weight_value, # Our imbalance parameter
    use_label_encoder=False,
    n_estimators=100,             # Number of trees (can be tuned)
    learning_rate=0.1,            # Learning rate (can be tuned)
    max_depth=5,                  # Max tree depth (can be tuned)
    random_state=42,
    n_jobs=-1                     # Use all CPU cores
)

# 3. TRAIN THE MODEL
print("\nTraining XGBoost model...")
xgb_model.fit(
    X_train_scaled,  # Original, scaled training data
    y_train,         # Original, imbalanced labels
    verbose=True
)

print("XGBoost training complete.")
```
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\",\"height\":1000}" id="DotcXSYEx4kN" outputId="59a5c905-30b4-4cce-ec88-af86aefc62ce"}
``` python
# EVALUATING XGBOOST MODEL
print("\n--- XGBoost Model Evaluation ---")

# 1. Getting the probabilities (for PR curve and tuning)
# Getting the probability of the positive class (Class 1)
y_pred_prob_xgb = xgb_model.predict_proba(X_test_scaled)[:, 1]

# 2. Getting default 0.5 threshold predictions
y_pred_xgb_default = xgb_model.predict(X_test_scaled)

print("\n*** Classification Report (Default 0.5 Threshold) ***")
print(classification_report(y_test, y_pred_xgb_default, target_names=['Class 0 (Legit)', 'Class 1 (Fraud)']))

print("\n*** Confusion Matrix (Default 0.5 Threshold) ***")
cm_xgb_default = confusion_matrix(y_test, y_pred_xgb_default)
sns.heatmap(cm_xgb_default, annot=True, fmt='d', cmap='Greens')
plt.title('XGBoost Confusion Matrix (Default 0.5)')
plt.show()

# --- Threshold Tuning ---

# 3. Getting precision, recall, and thresholds
precision_xgb, recall_xgb, thresholds_xgb = precision_recall_curve(y_test, y_pred_prob_xgb)

# 4. Plotting Precision and Recall vs. Threshold
plt.figure(figsize=(10, 6))
plt.plot(thresholds_xgb, precision_xgb[:-1], label="Precision", linewidth=2)
plt.plot(thresholds_xgb, recall_xgb[:-1], label="Recall", linewidth=2)
plt.title('XGBoost: Precision and Recall vs. Decision Threshold')
plt.xlabel('Threshold')
plt.ylabel('Score')
plt.legend()
plt.grid(True)
plt.show()

# 5. Finding and applying the best F1-Score threshold
f1_scores_xgb = 2 * (precision_xgb[:-1] * recall_xgb[:-1]) / (precision_xgb[:-1] + recall_xgb[:-1] + 1e-9)
best_f1_xgb = np.max(f1_scores_xgb)
best_threshold_xgb = thresholds_xgb[np.argmax(f1_scores_xgb)]

print(f"\nXGBoost Best F1-Score: {best_f1_xgb:.4f}")
print(f"XGBoost Optimal Threshold (for F1-Score): {best_threshold_xgb:.4f}")

# 6. Applying this new threshold
y_pred_xgb_tuned = (y_pred_prob_xgb > best_threshold_xgb).astype(int)

print("\n*** New Classification Report (Optimal F1) ***")
print(classification_report(y_test, y_pred_xgb_tuned, target_names=['Class 0 (Legit)', 'Class 1 (Fraud)']))

print("\n*** New Confusion Matrix (Optimal F1) ***")
cm_xgb_tuned = confusion_matrix(y_test, y_pred_xgb_tuned)
plt.figure(figsize=(8, 6))
sns.heatmap(cm_xgb_tuned, annot=True, fmt='d', cmap='Greens')
plt.title('XGBoost Confusion Matrix (Optimal F1-Score Threshold)')
plt.ylabel('Actual Class')
plt.xlabel('Predicted Class')
plt.show()
```
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\"}" id="bp24BCKcx5Jf" outputId="d9495695-dd7b-496b-ca53-c4c93adfd4a7"}
``` python
# ROBUSTNESS - CROSS-VALIDATING THE XGBOOST MODEL
from sklearn.model_selection import StratifiedKFold, cross_val_score
import numpy as np
import xgboost as xgb

print("--- Task 2: Implementing Cross-Validation ---")
print("Confirming the robustness of our XGBoost model...")

# 1. Defining our model
xgb_model_cv = xgb.XGBClassifier(
    objective='binary:logistic',
    eval_metric='aucpr',
    scale_pos_weight=(y_train.value_counts()[0] / y_train.value_counts()[1]),
    use_label_encoder=False,
    n_estimators=100,
    learning_rate=0.1,
    max_depth=5,
    random_state=42,
    n_jobs=-1
)

# 2. Defining our Cross-Validation strategy
# Five splits is a robust standard.
cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# 3. Running the cross-validation
# Using the original X_train_scaled and y_train
print("Running 5-Fold Stratified Cross-Validation on XGBoost...")
print("This may take a minute or two...")

# We score for 'f1' as it's our key business-agnostic metric
scores = cross_val_score(
    xgb_model_cv,
    X_train_scaled,
    y_train,
    cv=cv_strategy,
    scoring='f1',
    n_jobs=-1
)

print("Cross-Validation complete.")

# 4. Getting the robust, final scores
print("\n--- Cross-Validation Results ---")
print(f"Individual F1-Scores for each fold: {scores}")
print(f"Average F1-Score: {np.mean(scores):.4f}")
print(f"Std. Deviation of F1-Score: {np.std(scores):.4f}")
```
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\"}" id="tQIsy-D9zBTd" outputId="473b5e08-4176-40e4-dece-44e1ec271ffb"}
``` python
print("\n--- Cost-Sensitive Threshold Optimization ---")

# 1. Defining our business costs
# These are HYPOTHETICAL for the case study
COST_FN = 850  # Avg. $ lost from a missed fraud
COST_FP = 20   # Avg. $ lost from a blocked good customer (support/churn)

# 2. Getting the CM components for *every* threshold
# We use the results from precision_recall_curve
# We need TP, FP, FN
# Note: y_test.sum() is the total number of real frauds (98)
total_positives = y_test.sum()

# FN = Total Frauds - Frauds We Caught (TP)
# TP = recall * total_positives
tps = recall_xgb[:-1] * total_positives
fns = total_positives - tps

# FP = TP / Precision - TP
# (We need to handle precision=0 to avoid dividing by zero)
precision_xgb_safe = np.where(precision_xgb[:-1] == 0, 1e-9, precision_xgb[:-1])
fps = (tps / precision_xgb_safe) - tps

# 3. Calculate total cost for each threshold
total_cost = (fns * COST_FN) + (fps * COST_FP)

# 4. Find the threshold that MINIMIZES total cost
best_cost_index = np.argmin(total_cost)
best_threshold_cost = thresholds_xgb[best_cost_index]
minimum_cost = total_cost[best_cost_index]
f1_at_min_cost = f1_scores_xgb[best_cost_index]

print(f"Optimal Threshold (F1-Score): {best_threshold_xgb:.4f} (F1={best_f1_xgb:.4f})")
print(f"Optimal Threshold (Min. Cost): {best_threshold_cost:.4f} (F1={f1_at_min_cost:.4f})")
print(f"Total test set fraud value: {total_positives * COST_FN:,.2f}")
print(f"Minimum possible financial loss: ${minimum_cost:,.2f}")
```
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\"}" id="AqVKMx5d0Rwv" outputId="d91beda1-209f-4455-d56d-e88a88a41f6e"}
``` python
print("\n--- Cost-Sensitive Threshold Optimization (Indian Context) ---")

# 1. Defining our business costs
# These are HYPOTHETICAL for our case study, in Indian Rupees
COST_FN = 15000  # Avg. ₹ lost from a missed fraud
COST_FP = 500    # Avg. ₹ lost from a blocked good customer

# 2. Getting the CM components for every threshold
# This logic is universal and unchanged
total_positives = y_test.sum()
tps = recall_xgb[:-1] * total_positives
fns = total_positives - tps
precision_xgb_safe = np.where(precision_xgb[:-1] == 0, 1e-9, precision_xgb[:-1])
fps = (tps / precision_xgb_safe) - tps

# 3. Calculating total cost for each threshold
# This logic is universal and unchanged
total_cost = (fns * COST_FN) + (fps * COST_FP)

# 4. Find the threshold that MINIMIZES total cost
best_cost_index = np.argmin(total_cost)
best_threshold_cost = thresholds_xgb[best_cost_index]
minimum_cost = total_cost[best_cost_index]
f1_at_min_cost = f1_scores_xgb[best_cost_index]

# 5. Printing results
print(f"\nOptimal Threshold (F1-Score): {best_threshold_xgb:.4f} (F1={best_f1_xgb:.4f})")
print(f"Optimal Threshold (Min. Cost): {best_threshold_cost:.4f} (F1={f1_at_min_cost:.4f})")

total_value_at_risk = total_positives * COST_FN
print(f"Total test set fraud value at risk: ₹{total_value_at_risk:,.2f}")
print(f"Minimum possible financial loss (with optimal threshold): ₹{minimum_cost:,.2f}")
```
:::
