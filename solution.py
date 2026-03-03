import os
import json
import re
import warnings
import pickle
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import librosa
import soundfile as sf
import whisper
import torch
from scipy.stats import pearsonr
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV
from sklearn.svm import SVR
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

BASE_DIR = Path(r"e:/Companies/SHL/Assessment/new")
DATASET_DIR = BASE_DIR / "dataset"
AUDIO_TRAIN_DIR = DATASET_DIR / "audios" / "train"
AUDIO_TEST_DIR = DATASET_DIR / "audios" / "test"
CSV_DIR = DATASET_DIR / "csvs"
OUTPUT_DIR = BASE_DIR / "output"
CACHE_DIR = BASE_DIR / "cache"

OUTPUT_DIR.mkdir(exist_ok=True)
CACHE_DIR.mkdir(exist_ok=True)

WHISPER_MODEL = "small"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Using {DEVICE}")

print("Loading data...")

train_df = pd.read_csv(CSV_DIR / "train.csv")
test_df = pd.read_csv(CSV_DIR / "test.csv")

print(f"Train: {len(train_df)} samples, Test: {len(test_df)} samples")

TRANSCRIPTION_CACHE = CACHE_DIR / "transcriptions.json"


def transcribe_all_audio(audio_dir, filenames, cache_path, split_name):
    """Transcribe all audio files using Whisper, with caching."""
    
    if cache_path.exists():
        with open(cache_path, "r", encoding="utf-8") as f:
            cached = json.load(f)
    else:
        cached = {}
    
    to_transcribe = []
    for fname in filenames:
        wav_path = audio_dir / f"{fname}.wav"
        if fname not in cached and wav_path.exists():
            to_transcribe.append(fname)
    
    if not to_transcribe:
        return cached
    
    model = whisper.load_model(WHISPER_MODEL, device=DEVICE)
    
    for i, fname in enumerate(to_transcribe):
        wav_path = audio_dir / f"{fname}.wav"
        if not wav_path.exists():
            print(f"Skipping {fname}, file not found")
            cached[fname] = {"text": "", "segments": [], "language": "en"}
            continue
        
        try:
            result = model.transcribe(
                str(wav_path),
                language="en",
                fp16=(DEVICE == "cuda"),
            )
            cached[fname] = {
                "text": result.get("text", ""),
                "segments": [
                    {
                        "start": s["start"],
                        "end": s["end"],
                        "text": s["text"],
                        "avg_logprob": s.get("avg_logprob", 0),
                        "no_speech_prob": s.get("no_speech_prob", 0),
                    }
                    for s in result.get("segments", [])
                ],
                "language": result.get("language", "en"),
            }
        except Exception as e:
            print(f"Error transcribing {fname}: {e}")
            cached[fname] = {"text": "", "segments": [], "language": "en"}
        
        if (i + 1) % 25 == 0 or (i + 1) == len(to_transcribe):
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump(cached, f, ensure_ascii=False, indent=2)
    
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(cached, f, ensure_ascii=False, indent=2)
    
    del model
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    
    return cached


print("Transcribing audio files...")
all_filenames = list(train_df["filename"]) + list(test_df["filename"])
all_audio_dirs = {}
for fname in train_df["filename"]:
    all_audio_dirs[fname] = AUDIO_TRAIN_DIR
for fname in test_df["filename"]:
    all_audio_dirs[fname] = AUDIO_TEST_DIR

train_transcriptions = transcribe_all_audio(
    AUDIO_TRAIN_DIR, list(train_df["filename"]), TRANSCRIPTION_CACHE, "train"
)

test_transcriptions = transcribe_all_audio(
    AUDIO_TEST_DIR, list(test_df["filename"]), TRANSCRIPTION_CACHE, "test"
)

all_transcriptions = {**train_transcriptions, **test_transcriptions}


FILLER_WORDS = {
    "um", "uh", "uhm", "erm", "ah", "hmm", "hm", "like", "you know",
    "i mean", "sort of", "kind of", "basically", "actually", "literally",
    "right", "okay", "so", "well",
}

SUBORDINATE_CONJUNCTIONS = {
    "because", "although", "though", "while", "whereas", "since",
    "unless", "until", "after", "before", "if", "when", "whenever",
    "wherever", "whether", "that", "which", "who", "whom", "whose",
}

COMPLEX_WORDS_MARKERS = {
    "furthermore", "moreover", "nevertheless", "consequently", "therefore",
    "however", "nonetheless", "additionally", "subsequently", "accordingly",
    "alternatively", "specifically", "particularly", "significantly",
}


def extract_text_features(fname, transcriptions):
    """Extract rich text-based grammar features from Whisper transcription."""
    
    info = transcriptions.get(fname, {"text": "", "segments": []})
    text = info.get("text", "") or ""
    segments = info.get("segments", [])
    
    features = {}
    
    words = text.split()
    word_count = len(words)
    features["word_count"] = word_count
    
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    sent_count = max(len(sentences), 1)
    features["sentence_count"] = sent_count
    
    if word_count > 0:
        features["avg_word_length"] = np.mean([len(w) for w in words])
        features["avg_sentence_length"] = word_count / sent_count
        unique_words = set(w.lower() for w in words)
        features["unique_word_count"] = len(unique_words)
        features["type_token_ratio"] = len(unique_words) / word_count
        features["long_word_ratio"] = sum(1 for w in words if len(w) > 6) / word_count
        features["short_word_ratio"] = sum(1 for w in words if len(w) <= 3) / word_count
    else:
        features["avg_word_length"] = 0
        features["avg_sentence_length"] = 0
        features["unique_word_count"] = 0
        features["type_token_ratio"] = 0
        features["long_word_ratio"] = 0
        features["short_word_ratio"] = 0
    
    features["comma_count"] = text.count(",")
    features["period_count"] = text.count(".")
    features["question_count"] = text.count("?")
    features["exclamation_count"] = text.count("!")
    features["total_punctuation"] = sum(1 for c in text if c in ",.!?;:-")
    features["punct_per_word"] = features["total_punctuation"] / max(word_count, 1)
    
    text_lower = text.lower()
    words_lower = [w.lower().strip(",.!?;:-'\"") for w in words]
    words_clean = [w for w in words_lower if w]
    
    filler_count = 0
    for fw in FILLER_WORDS:
        if " " in fw:
            filler_count += text_lower.count(fw)
        else:
            filler_count += words_clean.count(fw)
    features["filler_word_count"] = filler_count
    features["filler_word_ratio"] = filler_count / max(word_count, 1)
    
    subord_count = sum(1 for w in words_clean if w in SUBORDINATE_CONJUNCTIONS)
    features["subordinate_conjunction_count"] = subord_count
    features["subordinate_conjunction_ratio"] = subord_count / max(word_count, 1)
    
    complex_count = sum(1 for w in words_clean if w in COMPLEX_WORDS_MARKERS)
    features["complex_word_count"] = complex_count
    
    if len(words_clean) >= 2:
        bigrams = list(zip(words_clean[:-1], words_clean[1:]))
        bigram_counts = Counter(bigrams)
        repeated_bigrams = sum(1 for c in bigram_counts.values() if c > 1)
        features["repeated_bigram_ratio"] = repeated_bigrams / max(len(bigrams), 1)
    else:
        features["repeated_bigram_ratio"] = 0
    
    if len(words_clean) >= 3:
        trigrams = list(zip(words_clean[:-2], words_clean[1:-1], words_clean[2:]))
        trigram_counts = Counter(trigrams)
        repeated_trigrams = sum(1 for c in trigram_counts.values() if c > 1)
        features["repeated_trigram_ratio"] = repeated_trigrams / max(len(trigrams), 1)
    else:
        features["repeated_trigram_ratio"] = 0
    
    if sentences:
        sent_lengths = [len(s.split()) for s in sentences]
        features["max_sentence_length"] = max(sent_lengths)
        features["min_sentence_length"] = min(sent_lengths)
        features["sentence_length_std"] = np.std(sent_lengths) if len(sent_lengths) > 1 else 0
    else:
        features["max_sentence_length"] = 0
        features["min_sentence_length"] = 0
        features["sentence_length_std"] = 0
    
    if segments:
        avg_logprobs = [s.get("avg_logprob", 0) for s in segments]
        no_speech_probs = [s.get("no_speech_prob", 0) for s in segments]
        features["whisper_avg_logprob_mean"] = np.mean(avg_logprobs)
        features["whisper_avg_logprob_std"] = np.std(avg_logprobs) if len(avg_logprobs) > 1 else 0
        features["whisper_no_speech_prob_mean"] = np.mean(no_speech_probs)
        features["whisper_no_speech_prob_max"] = max(no_speech_probs)
        features["whisper_segment_count"] = len(segments)
        
        seg_durations = [s["end"] - s["start"] for s in segments]
        features["whisper_seg_duration_mean"] = np.mean(seg_durations)
        features["whisper_seg_duration_std"] = np.std(seg_durations) if len(seg_durations) > 1 else 0
        
        if len(segments) > 1:
            gaps = [segments[i+1]["start"] - segments[i]["end"] for i in range(len(segments)-1)]
            features["whisper_gap_mean"] = np.mean(gaps)
            features["whisper_gap_max"] = max(gaps)
            features["whisper_gap_count"] = sum(1 for g in gaps if g > 0.5)
        else:
            features["whisper_gap_mean"] = 0
            features["whisper_gap_max"] = 0
            features["whisper_gap_count"] = 0
    else:
        features["whisper_avg_logprob_mean"] = -1
        features["whisper_avg_logprob_std"] = 0
        features["whisper_no_speech_prob_mean"] = 0.5
        features["whisper_no_speech_prob_max"] = 1
        features["whisper_segment_count"] = 0
        features["whisper_seg_duration_mean"] = 0
        features["whisper_seg_duration_std"] = 0
        features["whisper_gap_mean"] = 0
        features["whisper_gap_max"] = 0
        features["whisper_gap_count"] = 0
    
    return features


def extract_acoustic_features(audio_path):
    """Extract acoustic/prosodic features from audio using librosa."""
    
    features = {}
    
    try:
        y, sr = librosa.load(str(audio_path), sr=16000)
        duration = len(y) / sr
        features["duration"] = duration
        
        rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=512)[0]
        features["rms_mean"] = np.mean(rms)
        features["rms_std"] = np.std(rms)
        features["rms_max"] = np.max(rms)
        features["rms_min"] = np.min(rms)
        
        silence_threshold = np.percentile(rms, 15)
        is_speech = rms > silence_threshold
        speech_ratio = np.mean(is_speech)
        features["speech_ratio"] = speech_ratio
        
        silence_regions = np.diff(is_speech.astype(int))
        pause_count = np.sum(silence_regions == -1)
        features["pause_count"] = pause_count
        features["pauses_per_second"] = pause_count / max(duration, 0.1)
        
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        for i in range(13):
            features[f"mfcc_{i}_mean"] = np.mean(mfccs[i])
            features[f"mfcc_{i}_std"] = np.std(mfccs[i])
        
        delta_mfccs = librosa.feature.delta(mfccs)
        for i in range(13):
            features[f"delta_mfcc_{i}_mean"] = np.mean(delta_mfccs[i])
            features[f"delta_mfcc_{i}_std"] = np.std(delta_mfccs[i])
        
        f0, voiced_flag, voiced_probs = librosa.pyin(
            y, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C7"),
            sr=sr
        )
        f0_valid = f0[~np.isnan(f0)] if f0 is not None else np.array([])
        if len(f0_valid) > 0:
            features["f0_mean"] = np.mean(f0_valid)
            features["f0_std"] = np.std(f0_valid)
            features["f0_max"] = np.max(f0_valid)
            features["f0_min"] = np.min(f0_valid)
            features["f0_range"] = np.max(f0_valid) - np.min(f0_valid)
            features["voiced_fraction"] = len(f0_valid) / max(len(f0), 1)
        else:
            features["f0_mean"] = 0
            features["f0_std"] = 0
            features["f0_max"] = 0
            features["f0_min"] = 0
            features["f0_range"] = 0
            features["voiced_fraction"] = 0
        
        spec_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        features["spectral_centroid_mean"] = np.mean(spec_centroid)
        features["spectral_centroid_std"] = np.std(spec_centroid)
        
        spec_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
        features["spectral_bandwidth_mean"] = np.mean(spec_bandwidth)
        features["spectral_bandwidth_std"] = np.std(spec_bandwidth)
        
        spec_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
        features["spectral_rolloff_mean"] = np.mean(spec_rolloff)
        features["spectral_rolloff_std"] = np.std(spec_rolloff)
        
        zcr = librosa.feature.zero_crossing_rate(y=y)[0]
        features["zcr_mean"] = np.mean(zcr)
        features["zcr_std"] = np.std(zcr)
        
        onset_env = librosa.onset.onset_strength(y=y, sr=sr)
        tempo = librosa.feature.tempo(onset_envelope=onset_env, sr=sr)
        features["tempo"] = tempo[0] if len(tempo) > 0 else 0
        
    except Exception as e:
        print(f"Error on {audio_path}: {e}")
        feature_names = [
            "duration", "rms_mean", "rms_std", "rms_max", "rms_min",
            "speech_ratio", "pause_count", "pauses_per_second",
        ]
        feature_names += [f"mfcc_{i}_mean" for i in range(13)]
        feature_names += [f"mfcc_{i}_std" for i in range(13)]
        feature_names += [f"delta_mfcc_{i}_mean" for i in range(13)]
        feature_names += [f"delta_mfcc_{i}_std" for i in range(13)]
        feature_names += [
            "f0_mean", "f0_std", "f0_max", "f0_min", "f0_range", "voiced_fraction",
            "spectral_centroid_mean", "spectral_centroid_std",
            "spectral_bandwidth_mean", "spectral_bandwidth_std",
            "spectral_rolloff_mean", "spectral_rolloff_std",
            "zcr_mean", "zcr_std", "tempo",
        ]
        features = {k: 0 for k in feature_names}
    
    return features


def extract_all_features(filenames, audio_dir, transcriptions, split_name):
    """Extract combined text + acoustic features for all files."""
    
    all_features = []
    
    for i, fname in enumerate(filenames):
        text_feats = extract_text_features(fname, transcriptions)
        
        wav_path = audio_dir / f"{fname}.wav"
        acoustic_feats = extract_acoustic_features(wav_path)
        
        word_count = text_feats.get("word_count", 0)
        duration = acoustic_feats.get("duration", 1)
        text_feats["speaking_rate"] = word_count / max(duration, 0.1)
        
        combined = {**text_feats, **acoustic_feats}
        combined["filename"] = fname
        all_features.append(combined)
    
    return pd.DataFrame(all_features)


print("Extracting features...")
train_features_df = extract_all_features(
    list(train_df["filename"]), AUDIO_TRAIN_DIR, all_transcriptions, "train"
)

test_features_df = extract_all_features(
    list(test_df["filename"]), AUDIO_TEST_DIR, all_transcriptions, "test"
)

train_features_df = train_features_df.merge(train_df, on="filename", how="left")

FEATURES_CACHE = CACHE_DIR / "features.pkl"
with open(FEATURES_CACHE, "wb") as f:
    pickle.dump({"train": train_features_df, "test": test_features_df}, f)

feature_cols = [c for c in train_features_df.columns if c not in ("filename", "label")]
X_train = train_features_df[feature_cols].values.astype(np.float64)
y_train = train_features_df["label"].values
X_test = test_features_df[feature_cols].values.astype(np.float64)

X_train = np.nan_to_num(X_train, nan=0.0, posinf=0.0, neginf=0.0)
X_test = np.nan_to_num(X_test, nan=0.0, posinf=0.0, neginf=0.0)


print("Training models...")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

kf = KFold(n_splits=5, shuffle=True, random_state=42)

fold_results = []
oof_predictions = np.zeros(len(y_train))

print("Fitting Ridge regression...")
ridge_oof = np.zeros(len(y_train))
ridge_test_preds = np.zeros(len(X_test))

for fold_idx, (tr_idx, val_idx) in enumerate(kf.split(X_train_scaled)):
    X_tr, X_val = X_train_scaled[tr_idx], X_train_scaled[val_idx]
    y_tr, y_val = y_train[tr_idx], y_train[val_idx]
    
    ridge = RidgeCV(alphas=np.logspace(-3, 3, 50))
    ridge.fit(X_tr, y_tr)
    
    val_pred = ridge.predict(X_val)
    ridge_oof[val_idx] = val_pred
    ridge_test_preds += ridge.predict(X_test_scaled) / 5
    
    fold_pearson = pearsonr(y_val, val_pred)[0]
    fold_rmse = np.sqrt(mean_squared_error(y_val, val_pred))
    print(f"  Fold {fold_idx+1} - r={fold_pearson:.4f}, rmse={fold_rmse:.4f}")

ridge_pearson = pearsonr(y_train, ridge_oof)[0]
ridge_rmse = np.sqrt(mean_squared_error(y_train, ridge_oof))
print(f"Ridge OOF: r={ridge_pearson:.4f}, rmse={ridge_rmse:.4f}")

print("Fitting SVR...")
svr_oof = np.zeros(len(y_train))
svr_test_preds = np.zeros(len(X_test))

for fold_idx, (tr_idx, val_idx) in enumerate(kf.split(X_train_scaled)):
    X_tr, X_val = X_train_scaled[tr_idx], X_train_scaled[val_idx]
    y_tr, y_val = y_train[tr_idx], y_train[val_idx]
    
    svr = SVR(kernel="rbf", C=1.0, epsilon=0.1, gamma="scale")
    svr.fit(X_tr, y_tr)
    
    val_pred = svr.predict(X_val)
    svr_oof[val_idx] = val_pred
    svr_test_preds += svr.predict(X_test_scaled) / 5
    
    fold_pearson = pearsonr(y_val, val_pred)[0]
    fold_rmse = np.sqrt(mean_squared_error(y_val, val_pred))
    print(f"  Fold {fold_idx+1} - r={fold_pearson:.4f}, rmse={fold_rmse:.4f}")

svr_pearson = pearsonr(y_train, svr_oof)[0]
svr_rmse = np.sqrt(mean_squared_error(y_train, svr_oof))
print(f"SVR OOF: r={svr_pearson:.4f}, rmse={svr_rmse:.4f}")

best_w, best_pearson, best_rmse = 0.5, 0, 999

for w in np.arange(0.0, 1.05, 0.05):
    ens = w * ridge_oof + (1 - w) * svr_oof
    r = pearsonr(y_train, ens)[0]
    rmse = np.sqrt(mean_squared_error(y_train, ens))
    if r > best_pearson:
        best_w = w
        best_pearson = r
        best_rmse = rmse

oof_predictions = best_w * ridge_oof + (1 - best_w) * svr_oof
test_predictions = best_w * ridge_test_preds + (1 - best_w) * svr_test_preds

test_predictions = np.clip(test_predictions, 0, 5)
oof_predictions = np.clip(oof_predictions, 0, 5)


final_train_rmse = np.sqrt(mean_squared_error(y_train, oof_predictions))
final_train_pearson = pearsonr(y_train, oof_predictions)[0]
print(f"Training RMSE: {final_train_rmse:.4f}")
print(f"Training Pearson r: {final_train_pearson:.4f}")

ridge_full = RidgeCV(alphas=np.logspace(-3, 3, 50))
ridge_full.fit(X_train_scaled, y_train)
svr_full = SVR(kernel="rbf", C=1.0, epsilon=0.1, gamma="scale")
svr_full.fit(X_train_scaled, y_train)

insample_pred = best_w * ridge_full.predict(X_train_scaled) + (1 - best_w) * svr_full.predict(X_train_scaled)
insample_pred = np.clip(insample_pred, 0, 5)
insample_rmse = np.sqrt(mean_squared_error(y_train, insample_pred))


print("Saving submission...")

submission_df = pd.DataFrame({
    "filename": test_df["filename"],
    "label": test_predictions
})
submission_path = BASE_DIR / "submission.csv"
submission_df.to_csv(submission_path, index=False)
print(f"Saved {submission_path}")


print("Generating plots...")

sns.set_style("whitegrid")
sns.set_palette("husl")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].hist(y_train, bins=20, color="steelblue", edgecolor="white", alpha=0.8)
axes[0].set_xlabel("Grammar Score", fontsize=12)
axes[0].set_ylabel("Count", fontsize=12)
axes[0].set_title("Training Label Distribution", fontsize=14, fontweight="bold")
axes[0].axvline(y_train.mean(), color="red", linestyle="--", label=f"Mean: {y_train.mean():.2f}")
axes[0].legend()

axes[1].hist(test_predictions, bins=20, color="coral", edgecolor="white", alpha=0.8)
axes[1].set_xlabel("Grammar Score", fontsize=12)
axes[1].set_ylabel("Count", fontsize=12)
axes[1].set_title("Test Prediction Distribution", fontsize=14, fontweight="bold")
axes[1].axvline(test_predictions.mean(), color="red", linestyle="--", label=f"Mean: {test_predictions.mean():.2f}")
axes[1].legend()

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "01_label_distribution.png", dpi=150, bbox_inches="tight")
plt.close()

fig, ax = plt.subplots(figsize=(8, 8))
ax.scatter(y_train, oof_predictions, alpha=0.5, s=40, c="steelblue", edgecolor="white")
ax.plot([0, 5], [0, 5], "r--", linewidth=2, label="Perfect Prediction")
ax.set_xlabel("Actual Grammar Score", fontsize=12)
ax.set_ylabel("Predicted Grammar Score (OOF)", fontsize=12)
ax.set_title(f"Predicted vs Actual (Pearson: {final_train_pearson:.3f}, RMSE: {final_train_rmse:.3f})",
             fontsize=14, fontweight="bold")
ax.set_xlim(0, 5.5)
ax.set_ylim(0, 5.5)
ax.legend(fontsize=12)
ax.set_aspect("equal")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "02_predicted_vs_actual.png", dpi=150, bbox_inches="tight")
plt.close()

fold_pearsons_ridge = []
fold_rmses_ridge = []
fold_pearsons_svr = []
fold_rmses_svr = []

for fold_idx, (tr_idx, val_idx) in enumerate(kf.split(X_train_scaled)):
    y_val = y_train[val_idx]
    
    rp = pearsonr(y_val, ridge_oof[val_idx])[0]
    rr = np.sqrt(mean_squared_error(y_val, ridge_oof[val_idx]))
    fold_pearsons_ridge.append(rp)
    fold_rmses_ridge.append(rr)
    
    sp = pearsonr(y_val, svr_oof[val_idx])[0]
    sr_val = np.sqrt(mean_squared_error(y_val, svr_oof[val_idx]))
    fold_pearsons_svr.append(sp)
    fold_rmses_svr.append(sr_val)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

x = np.arange(5)
width = 0.35
axes[0].bar(x - width/2, fold_pearsons_ridge, width, label="Ridge", color="steelblue", alpha=0.8)
axes[0].bar(x + width/2, fold_pearsons_svr, width, label="SVR", color="coral", alpha=0.8)
axes[0].set_xlabel("Fold", fontsize=12)
axes[0].set_ylabel("Pearson r", fontsize=12)
axes[0].set_title("CV Fold-wise Pearson Correlation", fontsize=14, fontweight="bold")
axes[0].set_xticks(x)
axes[0].set_xticklabels([f"Fold {i+1}" for i in range(5)])
axes[0].legend()

axes[1].bar(x - width/2, fold_rmses_ridge, width, label="Ridge", color="steelblue", alpha=0.8)
axes[1].bar(x + width/2, fold_rmses_svr, width, label="SVR", color="coral", alpha=0.8)
axes[1].set_xlabel("Fold", fontsize=12)
axes[1].set_ylabel("RMSE", fontsize=12)
axes[1].set_title("CV Fold-wise RMSE", fontsize=14, fontweight="bold")
axes[1].set_xticks(x)
axes[1].set_xticklabels([f"Fold {i+1}" for i in range(5)])
axes[1].legend()

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "03_cv_fold_performance.png", dpi=150, bbox_inches="tight")
plt.close()

feature_correlations = []
for col_idx, col_name in enumerate(feature_cols):
    r, _ = pearsonr(X_train[:, col_idx], y_train)
    feature_correlations.append((col_name, r))

feature_correlations.sort(key=lambda x: abs(x[1]), reverse=True)
top_features = feature_correlations[:25]

fig, ax = plt.subplots(figsize=(10, 8))
feat_names = [f[0] for f in top_features]
feat_corrs = [f[1] for f in top_features]
colors = ["steelblue" if c > 0 else "coral" for c in feat_corrs]
ax.barh(range(len(feat_names)), feat_corrs, color=colors, alpha=0.8)
ax.set_yticks(range(len(feat_names)))
ax.set_yticklabels(feat_names, fontsize=9)
ax.set_xlabel("Pearson Correlation with Label", fontsize=12)
ax.set_title("Top 25 Features by Correlation with Grammar Score", fontsize=14, fontweight="bold")
ax.invert_yaxis()
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "04_top_feature_correlations.png", dpi=150, bbox_inches="tight")
plt.close()

top_feat_names = [f[0] for f in feature_correlations[:15]]
top_feat_indices = [feature_cols.index(n) for n in top_feat_names]
top_feat_data = X_train[:, top_feat_indices]

corr_matrix = np.corrcoef(np.column_stack([top_feat_data, y_train.reshape(-1, 1)]).T)
labels = top_feat_names + ["label"]

fig, ax = plt.subplots(figsize=(12, 10))
im = ax.imshow(corr_matrix, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(labels)))
ax.set_yticks(range(len(labels)))
ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
ax.set_yticklabels(labels, fontsize=8)
ax.set_title("Feature Correlation Heatmap (Top 15 + Label)", fontsize=14, fontweight="bold")
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "05_correlation_heatmap.png", dpi=150, bbox_inches="tight")
plt.close()

residuals = y_train - oof_predictions
fig, ax = plt.subplots(figsize=(8, 6))
ax.scatter(oof_predictions, residuals, alpha=0.5, s=40, c="steelblue", edgecolor="white")
ax.axhline(0, color="red", linestyle="--", linewidth=2)
ax.set_xlabel("Predicted Grammar Score", fontsize=12)
ax.set_ylabel("Residual (Actual - Predicted)", fontsize=12)
ax.set_title("Residual Plot", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "06_residual_plot.png", dpi=150, bbox_inches="tight")
plt.close()

print("Done.")
