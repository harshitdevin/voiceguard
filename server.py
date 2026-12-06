"""
server.py — Optional Python/Flask backend for enhanced audio analysis.

Provides a POST /analyze endpoint that accepts an audio file and returns
detailed acoustic features computed with librosa, numpy, and scipy.

Endpoint
--------
POST /analyze
  Content-Type: multipart/form-data
  Field:        file  (audio/*)

Returns
-------
JSON object with:
  - overall_score  (0-100)
  - verdict
  - features       (detailed feature dict)
  - report         (textual explanation)

Run
---
  python server.py

Then in index.html set BACKEND_URL = 'http://localhost:5000' to send
requests here instead of doing browser-only analysis.
"""

from __future__ import annotations

import io
import logging
import math
import tempfile
import os
from typing import Any

import numpy as np
import scipy.signal
import scipy.stats
import librosa
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

try:
    import torch
    from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
    HAS_NEURAL = True
except ImportError:
    HAS_NEURAL = False

MODEL_ID = "Hemgg/Deepfake-audio-detection"
_NEURAL_CACHE: dict[str, Any] = {"fe": None, "model": None, "failed": False}

app = Flask(__name__)
CORS(app)

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
log = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────

WEIGHTS = {
    "benford":   0.25,
    "spectral":  0.20,
    "pitch":     0.20,
    "noise":     0.15,
    "formant":   0.10,
    "rhythm":    0.10,
}

VERDICTS = [
    (40,  "AI Cloned",        "verdict-ai"),
    (60,  "Likely Synthetic", "verdict-synthetic"),
    (75,  "Uncertain",        "verdict-uncertain"),
    (100, "Genuine Voice",    "verdict-genuine"),
]

MAX_DURATION_S = 120  # cap at 2 minutes to keep analysis fast
TARGET_SR = 22050     # normalize sample rate across mic (48kHz) and files (16-44.1kHz)


# ── Helpers ───────────────────────────────────────────────────────────────────

def clamp(v: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, v))


def coeff_variation(arr: np.ndarray) -> float:
    m = float(np.mean(arr))
    return float(np.std(arr) / m) if m != 0 else 0.0


def extract_voiced(y: np.ndarray, sr: int) -> np.ndarray:
    """Strip silence/background gaps via Voice Activity Detection (VAD) and peak-normalize."""
    intervals = librosa.effects.split(y, top_db=25, frame_length=1024, hop_length=256)
    if len(intervals) > 0:
        voiced = np.concatenate([y[s:e] for s, e in intervals])
        if voiced.size >= sr * 0.5:
            y = voiced
    peak = float(np.max(np.abs(y))) if y.size > 0 else 0.0
    if peak > 1e-6:
        y = y / peak
    return y


# ── Benford's Law ─────────────────────────────────────────────────────────────

def benford_analysis(y: np.ndarray, sr: int) -> dict[str, Any]:
    """Apply Benford's Law to voiced-speech STFT magnitudes (80 Hz - 7.5 kHz) using scale-invariant MAD."""
    stft_full = np.abs(librosa.stft(y, n_fft=2048, hop_length=512))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    speech_mask = (freqs >= 80) & (freqs <= 7500)
    stft = stft_full[speech_mask, :]

    magnitudes = stft.flatten()
    magnitudes = magnitudes[magnitudes > 1e-6]

    if magnitudes.size < 100:
        return {"benfordScore": 50, "chi2": 0.0, "mad": 0.0, "valid": False}

    # First significant digit
    exps   = np.floor(np.log10(magnitudes)).astype(int)
    norms  = magnitudes / np.power(10.0, exps.astype(float))
    digits = np.floor(norms).astype(int)
    digits = digits[(digits >= 1) & (digits <= 9)]

    if digits.size == 0:
        return {"benfordScore": 50, "chi2": 0.0, "mad": 0.0, "valid": False}

    observed = np.array([(digits == d).sum() / digits.size for d in range(1, 10)])
    expected = np.array([math.log10(1 + 1 / d) for d in range(1, 10)])

    chi2_stat = float(scipy.stats.chisquare(
        f_obs=observed * digits.size,
        f_exp=expected * digits.size,
    ).statistic)

    # Nigrini's Mean Absolute Deviation (MAD) — invariant to audio length
    mad = float(np.mean(np.abs(observed - expected)))

    # MAD calibration: <0.006 close conformity (88-100), 0.006-0.015 acceptable (55-88), >0.025 nonconforming (<30)
    if mad <= 0.004:
        score = 96.0
    elif mad <= 0.012:
        score = 96.0 - (mad - 0.004) / 0.008 * 30.0
    elif mad <= 0.025:
        score = 66.0 - (mad - 0.012) / 0.013 * 46.0
    else:
        score = max(0.0, 20.0 - (mad - 0.025) / 0.025 * 20.0)

    return {
        "benfordScore": int(clamp(round(score))),
        "chi2":         round(chi2_stat, 2),
        "mad":          round(mad, 5),
        "observed":     observed.tolist(),
        "expected":     expected.tolist(),
        "total":        int(digits.size),
        "valid":        True,
    }


# ── Spectral Smoothness ───────────────────────────────────────────────────────

def spectral_smoothness(y: np.ndarray, sr: int) -> dict[str, Any]:
    """Frame-to-frame spectral flux coefficient of variation."""
    stft  = np.abs(librosa.stft(y, n_fft=2048, hop_length=512))
    flux  = np.sqrt(np.sum(np.diff(stft, axis=1) ** 2, axis=0) / stft.shape[0])
    cv    = coeff_variation(flux) if flux.size > 1 else 0.3

    if cv < 0.05:
        score = 5
    elif cv < 0.15:
        score = clamp(round(cv / 0.15 * 30), 5, 30)
    elif cv < 0.8:
        score = clamp(round(30 + (cv - 0.15) / 0.65 * 65), 30, 95)
    else:
        score = clamp(round(95 - (cv - 0.8) * 30), 50, 95)

    return {
        "smoothnessScore": clamp(score),
        "cvFlux":          round(cv, 4),
        "meanFlux":        round(float(np.mean(flux)), 6),
    }


# ── Pitch Jitter & Shimmer ───────────────────────────────────────────────────

def pitch_analysis(y: np.ndarray, sr: int) -> dict[str, Any]:
    """F0 jitter & RMS shimmer via librosa pyin."""
    try:
        f0, voiced_flag, _ = librosa.pyin(
            y, fmin=60, fmax=500, sr=sr, frame_length=1024, hop_length=256
        )
        voiced_f0 = f0[voiced_flag & (f0 > 0)]
    except Exception:
        voiced_f0 = np.array([])

    if voiced_f0.size < 3:
        return {"jitterScore": 50, "shimmerScore": 50, "jitterPct": None, "shimmerPct": None}

    # Jitter
    jitter_abs = float(np.mean(np.abs(np.diff(voiced_f0))))
    mean_f0    = float(np.mean(voiced_f0))
    jitter_pct = jitter_abs / mean_f0 * 100 if mean_f0 > 0 else 0.0

    # Shimmer via RMS per frame
    hop = 256
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=hop)[0]
    shimmer_abs = float(np.mean(np.abs(np.diff(rms))))
    mean_rms    = float(np.mean(rms))
    shimmer_pct = shimmer_abs / mean_rms * 100 if mean_rms > 0 else 0.0

    def jitter_score(jp: float) -> float:
        if jp < 0.1:   return 10
        if jp < 0.5:   return clamp(10 + (jp - 0.1) / 0.4 * 40, 10, 50)
        if jp < 3.0:   return clamp(50 + (jp - 0.5) / 2.5 * 40, 50, 90)
        if jp < 6.0:   return clamp(90 - (jp - 3.0) / 3.0 * 30, 60, 90)
        return clamp(60 - (jp - 6.0) * 4, 10, 60)

    def shimmer_score(sp: float) -> float:
        if sp < 0.5:    return 10
        if sp < 2.0:    return clamp(10 + (sp - 0.5) / 1.5 * 50, 10, 60)
        if sp < 10.0:   return clamp(60 + (sp - 2.0) / 8.0 * 35, 60, 95)
        return clamp(95 - (sp - 10.0) * 2, 50, 95)

    return {
        "jitterScore":  clamp(jitter_score(jitter_pct)),
        "shimmerScore": clamp(shimmer_score(shimmer_pct)),
        "jitterPct":    round(jitter_pct, 4),
        "shimmerPct":   round(shimmer_pct, 4),
        "f0Mean":       round(mean_f0, 2),
        "f0Count":      int(voiced_f0.size),
    }


# ── Noise Floor ───────────────────────────────────────────────────────────────

def noise_analysis(y: np.ndarray, sr: int) -> dict[str, Any]:
    """Analyze noise floor variation, HNR via HPSS, and high-frequency vocoder artifacts."""
    stft_c  = librosa.stft(y, n_fft=2048, hop_length=512)
    stft    = np.abs(stft_c)
    freqs   = librosa.fft_frequencies(sr=sr, n_fft=2048)

    # Noise floor per frame = 10th percentile
    noise_floors = np.percentile(stft, 10, axis=0)
    nf_cv        = coeff_variation(noise_floors) if noise_floors.size > 1 else 0.0

    # High-frequency ratio (>6 kHz at 22.05kHz SR)
    hf_mask   = freqs >= 6000
    hf_energy = float(stft[hf_mask, :].sum())
    tot_energy= float(stft.sum())
    hf_ratio  = hf_energy / tot_energy if tot_energy > 0 else 0.0

    # Harmonics-to-Noise Ratio proxy via HPSS
    y_harm, y_perc = librosa.effects.hpss(y)
    harm_e = float(np.sum(y_harm ** 2)) + 1e-9
    noise_e = float(np.sum((y - y_harm) ** 2)) + 1e-9
    hnr_db = 10.0 * math.log10(harm_e / noise_e)

    # Score noise floor CV
    if nf_cv < 0.05:
        score = 20.0
    elif nf_cv < 0.25:
        score = clamp(20.0 + (nf_cv - 0.05) / 0.20 * 45.0, 20.0, 65.0)
    else:
        score = clamp(65.0 + (nf_cv - 0.25) / 0.75 * 30.0, 65.0, 95.0)

    # Natural speech HNR is typically 3–18 dB; overly clean (>22 dB) or synthetic (<0 dB) is suspicious
    if hnr_db > 22.0:
        score = max(score - 20.0, 10.0)
    elif 4.0 <= hnr_db <= 16.0:
        score = min(score + 10.0, 95.0)

    if hf_ratio < 0.005:
        score = max(score - 15.0, 5.0)

    return {
        "noiseScore":    int(clamp(round(score))),
        "noiseFloorCV":  round(nf_cv, 4),
        "hfEnergyRatio": round(hf_ratio, 4),
        "hnrDb":         round(hnr_db, 2),
    }


# ── Formant Transitions (via MFCC proxy) ─────────────────────────────────────

def formant_analysis(y: np.ndarray, sr: int) -> dict[str, Any]:
    """Use MFCC trajectory variability as a proxy for formant transitions."""
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, hop_length=256)
    # CV of each coefficient's trajectory
    cvs  = [coeff_variation(mfcc[i]) for i in range(1, 4)]  # skip energy (0)
    avg_cv = float(np.mean([c for c in cvs if c > 0])) if any(c > 0 for c in cvs) else 0.2

    if avg_cv < 0.03:   score = 10
    elif avg_cv < 0.1:  score = clamp(10 + (avg_cv - 0.03) / 0.07 * 40, 10, 50)
    elif avg_cv < 0.35: score = clamp(50 + (avg_cv - 0.1) / 0.25 * 40, 50, 90)
    else:               score = clamp(90 - (avg_cv - 0.35) * 40, 50, 90)

    return {
        "formantScore": clamp(score),
        "formantCV":    round(avg_cv, 4),
    }


# ── Rhythm Analysis ───────────────────────────────────────────────────────────

def rhythm_analysis(y: np.ndarray, sr: int) -> dict[str, Any]:
    hop    = 256
    rms    = librosa.feature.rms(y=y, frame_length=512, hop_length=hop)[0]
    max_e  = float(rms.max())
    thresh = max_e * 0.05

    pause_durs: list[float] = []
    in_pause = False
    pause_start = 0

    for i, e in enumerate(rms):
        if not in_pause and e < thresh:
            in_pause = True
            pause_start = i
        elif in_pause and e >= thresh:
            dur_ms = (i - pause_start) * hop / sr * 1000
            if dur_ms > 10:
                pause_durs.append(dur_ms)
            in_pause = False

    if len(pause_durs) < 3:
        return {"rhythmScore": 50, "pauseCount": len(pause_durs), "pauseCV": None}

    pause_arr = np.array(pause_durs)
    pause_cv  = coeff_variation(pause_arr)
    energy_cv = coeff_variation(rms)

    if pause_cv < 0.1:    score = 10
    elif pause_cv < 0.3:  score = clamp(10 + (pause_cv - 0.1) / 0.2 * 40, 10, 50)
    elif pause_cv < 1.0:  score = clamp(50 + (pause_cv - 0.3) / 0.7 * 40, 50, 90)
    else:                  score = clamp(90 - (pause_cv - 1.0) * 15, 60, 90)

    if energy_cv > 0.5:
        score = min(score + 8, 100)

    return {
        "rhythmScore": clamp(score),
        "pauseCV":     round(pause_cv, 4),
        "pauseCount":  len(pause_durs),
        "pauseMeanMs": round(float(pause_arr.mean()), 1),
    }


# ── Neural Deepfake Classifier ────────────────────────────────────────────────

def get_deepfake_model():
    """Lazily load and cache the pretrained Wav2Vec2 deepfake audio classifier."""
    if not HAS_NEURAL or _NEURAL_CACHE["failed"]:
        return None, None
    if _NEURAL_CACHE["model"] is None:
        try:
            log.info("Loading deepfake detection model: %s", MODEL_ID)
            _NEURAL_CACHE["fe"] = AutoFeatureExtractor.from_pretrained(MODEL_ID)
            _NEURAL_CACHE["model"] = AutoModelForAudioClassification.from_pretrained(MODEL_ID)
            _NEURAL_CACHE["model"].eval()
            log.info("Deepfake detection model loaded.")
        except Exception as exc:
            log.warning("Could not load neural model (%s); using DSP-only mode.", exc)
            _NEURAL_CACHE["failed"] = True
            return None, None
    return _NEURAL_CACHE["fe"], _NEURAL_CACHE["model"]


def neural_deepfake_analysis(y: np.ndarray, sr: int) -> dict[str, Any]:
    """Run pretrained Wav2Vec2 deepfake classifier on 16kHz audio (up to 15s)."""
    fe, model = get_deepfake_model()
    if fe is None or model is None:
        return {"available": False}

    y16 = librosa.resample(y, orig_sr=sr, target_sr=16000) if sr != 16000 else y
    max_samples = 16000 * 15
    if y16.size > max_samples:
        y16 = y16[:max_samples]

    inputs = fe(y16.astype(np.float32), sampling_rate=16000, return_tensors="pt", padding=True)
    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0].tolist()

    id2label = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
    real_prob = 0.5
    fake_prob = 0.5
    for idx, label in id2label.items():
        if any(tok in label for tok in ("real", "bonafide", "genuine", "human")):
            real_prob = float(probs[idx])
        elif any(tok in label for tok in ("fake", "spoof", "ai")):
            fake_prob = float(probs[idx])

    return {
        "available":   True,
        "neuralScore": int(clamp(round(real_prob * 100))),
        "realProb":    round(real_prob, 4),
        "fakeProb":    round(fake_prob, 4),
        "model":       MODEL_ID,
    }


# ── Overall Score & Verdict ───────────────────────────────────────────────────

def compute_overall(scores: dict) -> int:
    pitch_avg = round((scores["pitch"]["jitterScore"] + scores["pitch"]["shimmerScore"]) / 2)
    dsp_score = (
        scores["benford"]["benfordScore"]     * WEIGHTS["benford"]  +
        scores["spectral"]["smoothnessScore"] * WEIGHTS["spectral"] +
        pitch_avg                              * WEIGHTS["pitch"]    +
        scores["noise"]["noiseScore"]          * WEIGHTS["noise"]    +
        scores["formant"]["formantScore"]      * WEIGHTS["formant"]  +
        scores["rhythm"]["rhythmScore"]        * WEIGHTS["rhythm"]
    )
    neural = scores.get("neural", {})
    if neural.get("available"):
        # Blend neural deepfake classifier (65%) with explainable DSP/Benford forensics (35%)
        total = 0.65 * neural["neuralScore"] + 0.35 * dsp_score
    else:
        total = dsp_score
    return int(clamp(round(total)))


def get_verdict(score: int) -> tuple[str, str]:
    for max_s, label, css in VERDICTS:
        if score <= max_s:
            return label, css
    return VERDICTS[-1][1], VERDICTS[-1][2]


def build_report(scores: dict, overall: int, verdict_label: str) -> str:
    lines = [
        f"Overall authenticity score: {overall}/100 — {verdict_label}",
        "",
    ]
    neural = scores.get("neural", {})
    if neural.get("available"):
        lines.append(
            f"Neural Deepfake Classifier: real={neural['realProb']*100:.1f}%, "
            f"fake={neural['fakeProb']*100:.1f}% (score {neural['neuralScore']})"
        )
    lines.extend([
        f"Benford's Law: score {scores['benford']['benfordScore']}, MAD = {scores['benford'].get('mad', '—')}, χ² = {scores['benford']['chi2']}",
        f"Spectral Smoothness: score {scores['spectral']['smoothnessScore']}, flux CV = {scores['spectral']['cvFlux']}",
        f"Pitch Jitter: {scores['pitch'].get('jitterPct')}% (score {scores['pitch']['jitterScore']})",
        f"Amplitude Shimmer: {scores['pitch'].get('shimmerPct')}% (score {scores['pitch']['shimmerScore']})",
        f"Noise Floor: score {scores['noise']['noiseScore']}, HNR = {scores['noise'].get('hnrDb', '—')} dB, HF ratio = {scores['noise']['hfEnergyRatio']}",
        f"Formant Analysis: score {scores['formant']['formantScore']}, CV = {scores['formant']['formantCV']}",
        f"Rhythm & Pauses: score {scores['rhythm']['rhythmScore']}, pauses = {scores['rhythm']['pauseCount']}",
    ])
    return "\n".join(lines)


# ── Route ─────────────────────────────────────────────────────────────────────

@app.route("/analyze", methods=["POST"])
def analyze():
    if "file" not in request.files:
        return jsonify({"error": "No file field in request"}), 400

    f = request.files["file"]
    if not f.filename:
        return jsonify({"error": "Empty filename"}), 400

    # Save to temp file (librosa needs a path for most formats)
    suffix = os.path.splitext(f.filename)[-1] or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        f.save(tmp.name)
        tmp_path = tmp.name

    try:
        y, sr = librosa.load(tmp_path, sr=TARGET_SR, mono=True, duration=MAX_DURATION_S)
    except Exception as exc:
        os.unlink(tmp_path)
        return jsonify({"error": f"Could not decode audio: {exc}"}), 422
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass

    duration = float(len(y) / sr)
    if duration < 1.0:
        return jsonify({"error": "Audio too short — minimum 1 second required"}), 422

    if float(np.max(np.abs(y))) < 1e-4:
        return jsonify({"error": "Audio appears to be silence — no signal detected"}), 422

    log.info("Analysing %.1f s @ %d Hz: %s", duration, sr, f.filename)

    # Use VAD-trimmed & normalized speech for spectral/pitch/Benford, full y for rhythm pauses
    y_voiced = extract_voiced(y, sr)

    scores = {
        "neural":   neural_deepfake_analysis(y, sr),
        "benford":  benford_analysis(y_voiced, sr),
        "spectral": spectral_smoothness(y_voiced, sr),
        "pitch":    pitch_analysis(y_voiced, sr),
        "noise":    noise_analysis(y_voiced, sr),
        "formant":  formant_analysis(y_voiced, sr),
        "rhythm":   rhythm_analysis(y, sr),
    }

    overall = compute_overall(scores)
    verdict_label, verdict_css = get_verdict(overall)
    report = build_report(scores, overall, verdict_label)

    return jsonify({
        "overall": overall,
        "verdict": {
            "label":    verdict_label,
            "cssClass": verdict_css,
        },
        "scores": scores,
        "report": report,
        "meta": {
            "duration":   round(duration, 2),
            "sampleRate": sr,
            "channels":   1,
        },
    })


STATIC_DIR = os.path.dirname(os.path.abspath(__file__))
ALLOWED_STATIC = {
    "index.html", "benford.js", "analyzer.js", "realtime.js",
    "call.js", "manifest.json", "sw.js",
}


@app.route("/", methods=["GET"])
def serve_index():
    return send_from_directory(STATIC_DIR, "index.html")


@app.route("/<path:filename>", methods=["GET"])
def serve_static(filename: str):
    if filename in ALLOWED_STATIC:
        return send_from_directory(STATIC_DIR, filename)
    return jsonify({"error": "Not found"}), 404


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    get_deepfake_model()
    port = int(os.environ.get("PORT", 5001))
    app.run(host="0.0.0.0", port=port, debug=False)
