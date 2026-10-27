# VoiceGuard 🎙️

**Real-time AI voice clone & synthetic voice detector**

VoiceGuard detects whether a voice is **genuine human**, **AI-cloned**, or **synthetic/TTS** — in real time via microphone or from an uploaded audio file.

Built as an MDC project using signal processing and Benford's Law analysis. No AI models used for detection — pure mathematical analysis.

---

## How It Works

VoiceGuard uses 6 independent detection algorithms, each scoring 0–100 (higher = more natural/genuine):

| Algorithm | Weight | What it detects |
|-----------|--------|----------------|
| **Benford's Law** | 20% | FFT magnitude digit distribution — natural signals follow logarithmic leading-digit distribution |
| **Spectral Smoothness** | 25% | Frame-to-frame spectral flux — AI voices are unnaturally smooth |
| **Pitch Jitter & Shimmer** | 30% | Cycle-to-cycle pitch & amplitude variation — real voices have natural micro-variations |
| **Noise Floor** | 8% | Structured vs natural noise floor patterns |
| **Formant Transitions** | 10% | LPC-based vocal tract resonance tracking |
| **Rhythm & Micro-Pauses** | 7% | Pause duration irregularity — TTS is metronomic |

### Verdict Thresholds
| Score | Verdict |
|-------|---------|
| 0–35 | 🔴 AI Cloned |
| 36–60 | 🟠 Likely Synthetic |
| 61–80 | 🟡 Uncertain |
| 81–100 | 🟢 Genuine Voice |

---

## Features

- 🎤 **Live mic detection** — real-time analysis while speaking or on a call
- 📁 **File upload** — supports `.mp3`, `.wav`, `.ogg`, `.flac`
- 📊 **Benford's Law chart** — visual comparison of expected vs observed digit distribution
- 📋 **Detailed analysis report** — per-algorithm scores and explanation
- 🐍 **Optional Python backend** — more accurate analysis via `librosa`
- 🌐 **No install required** — pure HTML/CSS/JS, open in any browser

---

## Quick Start

### Browser Only (no install)
```bash
git clone https://github.com/harshitdevin/voiceguard.git
cd voiceguard
python3 -m http.server 8080
# Open http://localhost:8080
```

### With Python Backend (more accurate)
```bash
pip3 install -r requirements.txt
python3 server.py
# Backend runs at http://localhost:5001
```

---

## File Structure

```
voiceguard/
├── index.html        — Full frontend UI
├── analyzer.js       — 6-algorithm detection engine (Web Audio API)
├── benford.js        — Benford's Law analysis module
├── realtime.js       — Live mic capture & oscilloscope
├── server.py         — Flask + librosa backend (optional)
└── requirements.txt  — Python dependencies
```

---

## Tech Stack

- **Frontend**: Vanilla HTML/CSS/JavaScript — no frameworks, no npm
- **Audio**: Web Audio API (`OfflineAudioContext`, `AnalyserNode`, `ScriptProcessorNode`)
- **DSP**: Custom autocorrelation F0 extraction, LPC Levinson-Durbin, spectral flux
- **Backend**: Python Flask + librosa + scipy (optional)

---

## MDC Project

Built for MDC (Major Design Challenge) — detecting AI voice cloning and synthetic speech using mathematical signal analysis without relying on machine learning models.

---

## License

MIT
# voiceguard
