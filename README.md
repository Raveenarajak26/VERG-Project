import os, zipfile, glob, random, warnings, datetime
import numpy as np
import librosa, soundfile as sf
from collections import Counter

warnings.filterwarnings("ignore", category=UserWarning)
random.seed(42); np.random.seed(42)

# Sklearn / TF
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_class_weight

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Dropout, BatchNormalization, Bidirectional, Masking
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# ===========================
# 1) DATA PATHS (RAVDESS ONLY)
# ===========================
from google.colab import drive
drive.mount('/content/drive')

ZIP_PATHS = ["/content/drive/MyDrive/Ravdess.zip", "/content/drive/MyDrive/RAVDESS.zip"]
FOLDER_PATHS = ["/content/drive/MyDrive/RAVDESS", "/content/ravdess"]

extract_path = "/content/ravdess"
os.makedirs(extract_path, exist_ok=True)

zip_found = next((zp for zp in ZIP_PATHS if os.path.exists(zp)), None)
folder_found = next((fp for fp in FOLDER_PATHS if os.path.exists(fp)), None)

if folder_found is None and zip_found is not None:
    print("Unzipping RAVDESS...")
    with zipfile.ZipFile(zip_found, 'r') as zf:
        zf.extractall(extract_path)
    dataset_root = extract_path
elif folder_found is not None:
    dataset_root = folder_found
else:
    raise FileNotFoundError("RAVDESS dataset not found. Place it at /content/drive/MyDrive/RAVDESS or Ravdess.zip")

print("Dataset root:", dataset_root)

# ===========================
# 2) UTILS: AUGMENTATION
# ===========================
def aug_pitch(y, sr):
    return librosa.effects.pitch_shift(y, sr=sr, n_steps=random.choice([-2, -1, 1, 2]))

def aug_stretch(y):
    rate = random.choice([0.85, 0.9, 1.1, 1.15])
    try:
        y2 = librosa.effects.time_stretch(y, rate)
        if len(y2) > len(y): y2 = y2[:len(y)]
        else: y2 = np.pad(y2, (0, len(y)-len(y2)))
        return y2
    except:
        return y

def aug_noise(y, scale=0.004):
    noise = np.random.randn(len(y)) * scale
    return y + noise

def aug_shift(y):
    shift = int(random.uniform(-0.15, 0.15) * len(y))
    return np.roll(y, shift)

def aug_volume(y):
    return y * random.uniform(0.8, 1.25)

AUG_FUNCS = [aug_pitch, aug_stretch, aug_noise, aug_shift, aug_volume]

# ===========================
# 3) LABEL PARSER (COMBINED)
# ===========================
EMO_MAP = {
    "01":"neutral", "02":"calm", "03":"happy", "04":"sad",
    "05":"angry", "06":"fearful", "07":"disgust", "08":"surprised"
}

def parse_combined_label(fname):
    base = os.path.basename(fname)
    parts = base.split('-')
    if len(parts) >= 7:
        emotion_code = parts[2]
        actor_id = int(parts[6].split('.')[0])
        emotion = EMO_MAP.get(emotion_code)
        gender = 'male' if actor_id % 2 != 0 else 'female'
        if emotion and gender:
            return f"{emotion}_{gender}"
    return None

audio_files = glob.glob(os.path.join(dataset_root, "**/*.wav"), recursive=True)
print("Original files count:", len(audio_files))

n_aug = len(AUG_FUNCS)  # = 5 augmentation methods
original_count = len(audio_files)
augmented_count = original_count * n_aug
total_after_augmentation = original_count + augmented_count

print("Original samples:", original_count)
print("Augmented samples:", augmented_count)
print("Total samples after augmentation:", total_after_augmentation)

all_samples = []   # इसमें original + augmented दोनों जाएंगे

for file in audio_files:
    y, sr = librosa.load(file, sr=None)
    all_samples.append(y)  # original

    for func in AUG_FUNCS:
        y_aug = func(y, sr) if func == aug_pitch else func(y)
        all_samples.append(y_aug)

print("Total samples (original + augmented):", len(all_samples))

# ===========================
# 4) SPEC-AUGMENT (MFCC MASKING)
# ===========================
def spec_augment_mfcc(mfcc, max_mask_pct=0.10, n_freq_masks=2, n_time_masks=2, p=0.5):
    if random.random() > p:
        return mfcc
    mfcc = mfcc.copy()
    n_mfcc, n_frames = mfcc.shape
    for _ in range(random.randint(1, n_freq_masks)):
        f = random.randint(1, max(1, int(n_mfcc * max_mask_pct)))
        f0 = random.randint(0, max(0, n_mfcc - f))
        mfcc[f0:f0+f, :] = 0.0
    for _ in range(random.randint(1, n_time_masks)):
        t = random.randint(1, max(1, int(n_frames * max_mask_pct)))
        t0 = random.randint(0, max(0, n_frames - t))
        mfcc[:, t0:t0+t] = 0.0
    return mfcc

# ===========================
# 5) FEATURE ENGINEERING
# ===========================
SR = 22050
DURATION = 3.0
OFFSET = 0.5

def features_for_rf(y, sr):
    if len(y) < sr:
        y = np.pad(y, (0, sr - len(y)))
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_delta = np.mean(librosa.feature.delta(mfcc), axis=1)
    mfcc_delta2 = np.mean(librosa.feature.delta(mfcc, order=2), axis=1)
    chroma = np.mean(librosa.feature.chroma_stft(y=y, sr=sr), axis=1)
    mel = np.mean(librosa.feature.melspectrogram(y=y, sr=sr), axis=1)
    contrast = np.mean(librosa.feature.spectral_contrast(y=y, sr=sr), axis=1)
    y_harm = librosa.effects.harmonic(y) if len(y) > 512 else y
    tonnetz = np.mean(librosa.feature.tonnetz(y=y_harm, sr=sr), axis=1)
    zcr = np.array([np.mean(librosa.feature.zero_crossing_rate(y))])
    rms = np.array([np.mean(librosa.feature.rms(y=y))])
    sc = np.array([np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))])
    rolloff = np.array([np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr))])
    bw = np.array([np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr))])
    vec = np.concatenate([mfcc_mean, mfcc_delta, mfcc_delta2,
                          chroma, mel, contrast, tonnetz,
                          zcr, rms, sc, rolloff, bw], axis=0)
    return vec.astype(np.float32)

def features_for_lstm(y, sr, n_mfcc=40, max_len=130):
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    mfcc = spec_augment_mfcc(mfcc, max_mask_pct=0.12, n_freq_masks=2, n_time_masks=2, p=0.5)
    mfcc = mfcc.T
    std = mfcc.std() + 1e-6
    mfcc = (mfcc - mfcc.mean()) / std
    if len(mfcc) > max_len:
        mfcc = mfcc[:max_len]
    else:
        mfcc = np.pad(mfcc, ((0, max_len - len(mfcc)), (0, 0)))
    return mfcc.astype(np.float32)

# ===========================
# 6) LOAD + AUGMENT + EXTRACT
# ===========================
ALL_WAVS = sorted(glob.glob(os.path.join(dataset_root, "**/*.wav"), recursive=True))
ALL_WAVS = [p for p in ALL_WAVS if parse_combined_label(p) is not None]

print("Total wav files detected:", len(ALL_WAVS))
assert 1000 <= len(ALL_WAVS) <= 2000, "Dataset should be ~1440 files for RAVDESS emotions."

X_rf, X_seq, y_labels = [], [], []

def load_audio_3sec(path, duration=DURATION, offset=OFFSET, target_sr=SR):
    y, sr = librosa.load(path, sr=target_sr, duration=duration, offset=offset)
    y, _ = librosa.effects.trim(y, top_db=30)
    target_len = int(duration * target_sr)
    if len(y) > target_len: y = y[:target_len]
    if len(y) < target_len: y = np.pad(y, (0, target_len - len(y)))
    return y, target_sr

AUG_PER_FILE = 3

for fp in ALL_WAVS:
    combined_label = parse_combined_label(fp)
    if combined_label is None: continue

    y, sr = load_audio_3sec(fp)
    if len(y) < 200:
        continue
    X_rf.append(features_for_rf(y, sr))
    X_seq.append(features_for_lstm(y, sr))
    y_labels.append(combined_label)

    for _ in range(AUG_PER_FILE):
        aug = random.choice(AUG_FUNCS)
        y_aug = aug(y.copy()) if aug != aug_pitch else aug(y.copy(), sr)
        X_rf.append(features_for_rf(y_aug, sr))
        X_seq.append(features_for_lstm(y_aug, sr))
        y_labels.append(combined_label)

X_rf = np.array(X_rf, dtype=np.float32)
X_seq = np.array(X_seq, dtype=np.float32)
y_labels = np.array(y_labels)

print("Shapes -> X_rf:", X_rf.shape, "X_seq:", X_seq.shape, "labels:", y_labels.shape)
print("Class distribution:", Counter(y_labels))

# ===========================
# 7) ENCODING + SPLITS (Train/Valid/Test)
# ===========================
le = LabelEncoder()
y_enc = le.fit_transform(y_labels)

X_rf_tr, X_rf_temp, X_seq_tr, X_seq_temp, y_tr, y_temp = train_test_split(
    X_rf, X_seq, y_enc, test_size=0.30, random_state=42, stratify=y_enc
)
X_rf_va, X_rf_te, X_seq_va, X_seq_te, y_va, y_te = train_test_split(
    X_rf_temp, X_seq_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
)

print("Train/Valid/Test:", X_rf_tr.shape, X_rf_va.shape, X_rf_te.shape)

scaler = StandardScaler()
X_rf_tr = scaler.fit_transform(X_rf_tr)
X_rf_va = scaler.transform(X_rf_va)
X_rf_te = scaler.transform(X_rf_te)

# ===========================
# 8) RANDOM FOREST (tuned)
# ===========================
rf = RandomForestClassifier(
    n_estimators=1200,
    max_depth=None,
    max_features="sqrt",
    min_samples_split=2,
    min_samples_leaf=1,
    class_weight="balanced_subsample",
    n_jobs=-1,
    random_state=42
)
rf.fit(X_rf_tr, y_tr)
va_proba_rf = rf.predict_proba(X_rf_va)
te_proba_rf = rf.predict_proba(X_rf_te)

# ===========================
# 9) LSTM (Deeper BiLSTM + BN + Dropout)
# ===========================
num_classes = len(le.classes_)
max_len = X_seq_tr.shape[1]
n_feat = X_seq_tr.shape[2]

def make_lstm():
    model = Sequential()
    model.add(Masking(mask_value=0.0, input_shape=(max_len, n_feat)))
    model.add(Bidirectional(LSTM(256, return_sequences=True)))
    model.add(Dropout(0.4))
    model.add(BatchNormalization())
    model.add(Bidirectional(LSTM(128, return_sequences=True)))
    model.add(Dropout(0.35))
    model.add(BatchNormalization())
    model.add(Bidirectional(LSTM(64)))
    model.add(Dense(128, activation='relu'))
    model.add(Dropout(0.3))
    model.add(Dense(num_classes, activation='softmax'))
    model.compile(
        loss='sparse_categorical_crossentropy',
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        metrics=['accuracy']
    )
    return model

cw = compute_class_weight(class_weight="balanced", classes=np.unique(y_tr), y=y_tr)
class_weights = {i: w for i, w in enumerate(cw)}

callbacks = [
    EarlyStopping(monitor="val_accuracy", patience=12, mode="max", restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, verbose=1, min_lr=1e-5),
    ModelCheckpoint("/content/best_lstm.keras", monitor="val_accuracy", save_best_only=True, mode="max", verbose=1)
]

lstm = make_lstm()
history = lstm.fit(
    X_seq_tr, y_tr,
    validation_data=(X_seq_va, y_va),
    epochs=80,
    batch_size=32,
    class_weight=class_weights,
    callbacks=callbacks,
    verbose=1
)

lstm.load_weights("/content/best_lstm.keras")
va_proba_lstm = lstm.predict(X_seq_va, verbose=0)
te_proba_lstm = lstm.predict(X_seq_te, verbose=0)

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from sklearn.preprocessing import label_binarize
import matplotlib.pyplot as plt
import numpy as np

# -----------------------------
# Predictions
# -----------------------------
rf_pred = np.argmax(te_proba_rf, axis=1)

# Binarize labels for ROC
y_te_bin = label_binarize(y_te, classes=range(len(le.classes_)))

# -----------------------------
# Figure with 2 subplots
# -----------------------------
fig, axes = plt.subplots(1, 2, figsize=(18,7))

# ---- Confusion Matrix ----
cm_rf = confusion_matrix(y_te, rf_pred)
disp_rf = ConfusionMatrixDisplay(confusion_matrix=cm_rf, display_labels=le.classes_)
disp_rf.plot(ax=axes[0], cmap=plt.cm.Blues, values_format='d')
axes[0].set_title("Random Forest - Confusion Matrix")
plt.setp(axes[0].xaxis.get_majorticklabels(), rotation=45, ha='right')  # Rotate x labels

# ---- ROC Curve ----
for i in range(len(le.classes_)):
    fpr, tpr, _ = roc_curve(y_te_bin[:, i], te_proba_rf[:, i])
    roc_auc = auc(fpr, tpr)
    axes[1].plot(fpr, tpr, label=f"{le.classes_[i]} (AUC={roc_auc:.2f})")

axes[1].plot([0,1], [0,1], linestyle="--", color="gray")
axes[1].set_title("Random Forest - ROC Curve (One-vs-Rest)")
axes[1].set_xlabel("False Positive Rate")
axes[1].set_ylabel("True Positive Rate")
axes[1].legend(loc="lower right", fontsize=8)
axes[1].grid(True)

plt.tight_layout()
plt.show()

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

# LSTM predictions
lstm_pred = np.argmax(te_proba_lstm, axis=1)

# Confusion Matrix
cm_lstm = confusion_matrix(y_te, lstm_pred)

plt.figure(figsize=(12,10))
sns.heatmap(cm_lstm, annot=True, fmt='d', cmap='Oranges', xticklabels=le.classes_, yticklabels=le.classes_, cbar=True)
plt.xlabel('Predicted Label', fontsize=12)
plt.ylabel('True Label', fontsize=12)
plt.title('LSTM - Confusion Matrix', fontsize=14)
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()
plt.show()

import matplotlib.pyplot as plt

# 1) Accuracy Plot
plt.figure(figsize=(6,4))
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.title('LSTM Training vs Validation Accuracy')
plt.legend()
plt.grid(True)
plt.show()

# 2) Loss Plot
plt.figure(figsize=(6,4))
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.title('LSTM Training vs Validation Loss')
plt.legend()
plt.grid(True)
plt.show()

import numpy as np
import matplotlib.pyplot as plt

# Predicted classes
y_te_pred = np.argmax(te_proba_lstm, axis=1)

# Accuracy per sample (1 if correct, 0 if wrong)
sample_acc = (y_te_pred == y_te).astype(float)

plt.figure(figsize=(10,4))
plt.plot(sample_acc, marker='o', linestyle='', alpha=0.6)
plt.title("Test Set Accuracy per Sample")
plt.xlabel("Test Sample Index")
plt.ylabel("Accuracy (1=Correct, 0=Wrong)")
plt.grid(True)
plt.show()

import tensorflow as tf

# Convert labels to int32
y_te_tf = tf.convert_to_tensor(y_te, dtype=tf.int32)
te_loss_per_sample = tf.keras.losses.sparse_categorical_crossentropy(y_te_tf, te_proba_lstm)

plt.figure(figsize=(10,4))
plt.plot(te_loss_per_sample, marker='o', linestyle='', alpha=0.6)
plt.title("Test Set Loss per Sample")
plt.xlabel("Test Sample Index")
plt.ylabel("Loss")
plt.grid(True)
plt.show()

# ===========================
# 10) STACKING + FINAL MATRIX
# ===========================
stack_tr = np.hstack([va_proba_rf, va_proba_lstm])
stack_te = np.hstack([te_proba_rf, te_proba_lstm])

meta = LogisticRegression(max_iter=2000, multi_class="auto")
meta.fit(stack_tr, y_va)
stack_pred = meta.predict(stack_te)

print("\n[STACK] Test Accuracy:", accuracy_score(y_te, stack_pred))
print("\n[STACK] Classification Report:\n",
      classification_report(y_te, stack_pred, target_names=le.classes_))

# Confusion Matrix
cm = confusion_matrix(y_te, stack_pred)

# Use label encoder classes directly (no manual mapping!)
class_names = le.classes_

plt.figure(figsize=(16, 14))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names)
plt.title('Combined Emotion & Gender Confusion Matrix')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.xticks(rotation=90)
plt.yticks(rotation=0)
plt.show()

print("\n[STACK] Test Accuracy:", accuracy_score(y_te, stack_pred))

import matplotlib.pyplot as plt
import numpy as np

# ==== data ====
labels = df_metrics["Class"]
accuracy = df_metrics["Accuracy"]
sensitivity = df_metrics["Sensitivity (Recall)"]
specificity = df_metrics["Specificity"]

x = np.arange(len(labels))
width = 0.25

# ==== plotting ====
fig, ax = plt.subplots(figsize=(16, 6))

ax.bar(x - width, accuracy,    width, label='Accuracy',             alpha=0.8)
ax.bar(x,         sensitivity, width, label='Sensitivity (Recall)', alpha=0.8)
ax.bar(x + width, specificity, width, label='Specificity',          alpha=0.8)

# x-ticks/labels
ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=45, ha='right')
ax.tick_params(axis='x', pad=25)           # push tick labels outside

# axes labels & title
ax.set_ylabel("Score")
ax.set_ylim(0, 1.05)
ax.set_title("Per-Class Accuracy, Sensitivity and Specificity")

# ==== legend outside (right) ====
ax.legend(
    loc='center left',           # anchor relative to axes
    bbox_to_anchor=(1.02, 0.5),  # a bit outside on the right
    borderaxespad=0.0,
    frameon=True
)

# spacing: room for x labels (bottom) and legend (right)
fig.subplots_adjust(bottom=0.30, right=0.80)

ax.grid(axis='y', linestyle='--', alpha=0.7)
plt.show()

import pandas as pd

# 1) copy + tidy
table = (
    df_metrics
      .rename(columns={
          "Class": "Class",
          "Accuracy": "Accuracy",
          "Sensitivity (Recall)": "Sensitivity (Recall)",
          "Specificity": "Specificity"
      })
      .copy()
)

# 2) rounding
for col in ["Accuracy", "Sensitivity (Recall)", "Specificity"]:
    table[col] = table[col].astype(float).round(3)

# 3) optional sorting (by class name or accuracy)
# table = table.sort_values("Class")
# table = table.sort_values("Accuracy", ascending=False)

# 4) show as pretty text table
print(table.to_string(index=False))

# 5) save files
table.to_csv("per_class_metrics.csv", index=False, encoding="utf-8")
table.to_excel("per_class_metrics.xlsx", index=False)
print("\nSaved: per_class_metrics.csv  |  per_class_metrics.xlsx")

from sklearn.metrics import confusion_matrix, accuracy_score, recall_score
import numpy as np

def overall_metrics(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    # Overall Accuracy
    acc = accuracy_score(y_true, y_pred)
    # Macro Sensitivity (Recall)
    sensitivity = recall_score(y_true, y_pred, average='macro')
    # Macro Specificity
    specificity_per_class = []
    for i in range(len(cm)):
        tn = cm.sum() - (cm[i,:].sum() + cm[:,i].sum() - cm[i,i])
        fp = cm[:,i].sum() - cm[i,i]
        specificity_per_class.append(tn / (tn + fp))
    specificity = np.mean(specificity_per_class)
    return acc, sensitivity, specificity

# -----------------------
# Random Forest
# -----------------------
rf_pred = np.argmax(te_proba_rf, axis=1)
rf_acc, rf_sens, rf_spec = overall_metrics(y_te, rf_pred)
print(f"Random Forest -> Accuracy: {rf_acc:.3f}, Sensitivity: {rf_sens:.3f}, Specificity: {rf_spec:.3f}")

# -----------------------
# LSTM
# -----------------------
lstm_pred = np.argmax(te_proba_lstm, axis=1)
lstm_acc, lstm_sens, lstm_spec = overall_metrics(y_te, lstm_pred)
print(f"LSTM -> Accuracy: {lstm_acc:.3f}, Sensitivity: {lstm_sens:.3f}, Specificity: {lstm_spec:.3f}")

# -----------------------
# Stacking
# -----------------------
stack_pred = meta.predict(stack_te)
stack_acc, stack_sens, stack_spec = overall_metrics(y_te, stack_pred)
print(f"Stacking -> Accuracy: {stack_acc:.3f}, Sensitivity: {stack_sens:.3f}, Specificity: {stack_spec:.3f}")

import matplotlib.pyplot as plt
import numpy as np

# Models and metrics
models = ['Random Forest', 'LSTM', 'Stacking']
accuracy = [rf_acc, lstm_acc, stack_acc]
sensitivity = [rf_sens, lstm_sens, stack_sens]
specificity = [rf_spec, lstm_spec, stack_spec]

x = np.arange(len(models))
width = 0.25

plt.figure(figsize=(10,6))
plt.bar(x - width, accuracy, width, label='Accuracy', color='skyblue')
plt.bar(x, sensitivity, width, label='Sensitivity', color='lightgreen')
plt.bar(x + width, specificity, width, label='Specificity', color='salmon')

plt.xticks(x, models)
plt.ylabel('Score')
plt.ylim(0, 1.05)
plt.title('Comparison of RF, LSTM, and Stacking Models')
plt.legend()
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.show()

import matplotlib.pyplot as plt

# Original samples per class (without augmentation)
original_samples = len(ALL_WAVS)  # 1440
# Augmented samples (3 per original)
augmented_samples = original_samples * AUG_PER_FILE  # 4320
# Total samples after augmentation
total_samples = len(X_rf)  # 5760

categories = ['Original Samples', 'Augmented Samples', 'Total Samples']
counts = [original_samples, augmented_samples, total_samples]

plt.figure(figsize=(8,5))
bars = plt.bar(categories, counts, color=['skyblue', 'lightgreen', 'salmon'])
plt.title("RAVDESS Dataset: Original vs Augmented Samples")
plt.ylabel("Number of Samples")

# Display counts on top of bars
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 50, int(yval), ha='center', va='bottom', fontsize=10)

plt.ylim(0, total_samples*1.1)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.show()

import matplotlib.pyplot as plt
from collections import Counter

# 1) Extract only emotion (ignore gender)
emotions = [label.split('_')[0] for label in y_labels]

# 2) Count occurrences
emotion_counts = Counter(emotions)

# 3) Sort emotions in descending order of count
emotions_sorted = [e for e, c in sorted(emotion_counts.items(), key=lambda x: x[1], reverse=True)]
counts = [emotion_counts[e] for e in emotions_sorted]

# 4) Plot
fig, ax = plt.subplots(figsize=(10, 6), dpi=150)
bars = ax.barh(emotions_sorted, counts)  # No color set — keeping default

# Show largest bar at the top
ax.invert_yaxis()

# 5) Add comma-separated labels
ax.bar_label(bars, labels=[f"{c:,}" for c in counts], padding=4, fontsize=11)

# 6) Title, axis labels, grid, margin
ax.set_title("RAVDESS – Sample Count (after Augmentation)", fontsize=14, pad=10)
ax.set_xlabel("Number of Samples", fontsize=12)
ax.grid(axis='x', linestyle='--', alpha=0.5)
ax.margins(x=0.03)

# 7) Clean spines
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.tight_layout()
plt.show()
