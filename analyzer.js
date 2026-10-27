/**
 * analyzer.js — Core Voice Authenticity Analysis Engine
 *
 * Performs multi-dimensional signal analysis on decoded audio buffers:
 *   1. Benford's Law (via benford.js)
 *   2. Spectral Smoothness / Flux
 *   3. Pitch Jitter & Shimmer
 *   4. Noise Floor
 *   5. Formant Transitions
 *   6. Micro-Pause & Rhythm
 *
 * All analysis is done client-side using the Web Audio API and raw DSP.
 * No external libraries required.
 */

'use strict';

const VoiceAnalyzer = (() => {

  // ─── Weighted fusion parameters ──────────────────────────────────────────
  // Pitch jitter/shimmer + spectral flux are most reliable for mic/realtime.
  // Noise floor is unreliable for mic (background noise looks "real"), so lower weight.
  const WEIGHTS = {
    benford:  0.20,
    spectral: 0.25,
    pitch:    0.30,
    noise:    0.08,
    formant:  0.10,
    rhythm:   0.07,
  };

  // ─── Verdict thresholds ───────────────────────────────────────────────────
  const VERDICTS = [
    { max: 35,  label: 'AI Cloned',        cssClass: 'verdict-ai',        icon: '⚠' },
    { max: 60,  label: 'Likely Synthetic',  cssClass: 'verdict-synthetic', icon: '⚠' },
    { max: 80,  label: 'Uncertain',         cssClass: 'verdict-uncertain', icon: '~' },
    { max: 100, label: 'Genuine Voice',     cssClass: 'verdict-genuine',   icon: '✓' },
  ];

  // ─── Utility helpers ──────────────────────────────────────────────────────

  function clamp(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
  }

  function mean(arr) {
    if (!arr.length) return 0;
    return arr.reduce((s, v) => s + v, 0) / arr.length;
  }

  function variance(arr) {
    if (arr.length < 2) return 0;
    const m = mean(arr);
    return arr.reduce((s, v) => s + (v - m) ** 2, 0) / arr.length;
  }

  function stddev(arr) {
    return Math.sqrt(variance(arr));
  }

  /**
   * Frame a mono Float32Array into overlapping windows.
   * @param {Float32Array} samples
   * @param {number} frameSize
   * @param {number} hopSize
   */
  function frameSignal(samples, frameSize = 2048, hopSize = 512) {
    const frames = [];
    for (let start = 0; start + frameSize <= samples.length; start += hopSize) {
      frames.push(samples.slice(start, start + frameSize));
    }
    return frames;
  }

  /**
   * Apply Hann window to a frame.
   */
  function applyHann(frame) {
    const N = frame.length;
    const out = new Float32Array(N);
    for (let i = 0; i < N; i++) {
      out[i] = frame[i] * 0.5 * (1 - Math.cos((2 * Math.PI * i) / (N - 1)));
    }
    return out;
  }

  /**
   * Simple real DFT magnitude spectrum (O(N²) — acceptable for N≤2048 in analysis).
   * For production, replace with an FFT. Web Audio's AnalyserNode is used for
   * real-time, but here we need it offline on decoded buffers.
   */
  function dftMagnitudes(frame) {
    const N = frame.length;
    const half = Math.floor(N / 2);
    const mags = new Float32Array(half);
    for (let k = 0; k < half; k++) {
      let re = 0, im = 0;
      for (let n = 0; n < N; n++) {
        const angle = (2 * Math.PI * k * n) / N;
        re += frame[n] * Math.cos(angle);
        im -= frame[n] * Math.sin(angle);
      }
      mags[k] = Math.sqrt(re * re + im * im) / N;
    }
    return mags;
  }

  /**
   * Fast magnitude via OfflineAudioContext FFT when available.
   * Falls back to our own DFT for small frames.
   * Returns a plain Float32Array of magnitudes.
   */
  async function computeFFTMagnitudes(frame, sampleRate) {
    // Use FFT-via-OfflineAudioContext trick for speed
    const size = frame.length;
    try {
      const offCtx = new OfflineAudioContext(1, size, sampleRate || 44100);
      const buf = offCtx.createBuffer(1, size, sampleRate || 44100);
      buf.copyToChannel(frame, 0);
      const analyser = offCtx.createAnalyser();
      analyser.fftSize = size;
      const src = offCtx.createBufferSource();
      src.buffer = buf;
      src.connect(analyser);
      analyser.connect(offCtx.destination);
      src.start(0);
      await offCtx.startRendering();
      const mags = new Float32Array(analyser.frequencyBinCount);
      analyser.getFloatFrequencyData(mags);
      // Convert dBFS to linear
      for (let i = 0; i < mags.length; i++) {
        mags[i] = Math.pow(10, mags[i] / 20);
      }
      return mags;
    } catch (_) {
      // Fallback: our DFT
      return dftMagnitudes(applyHann(frame));
    }
  }

  // ─── 1. Benford's Law ─────────────────────────────────────────────────────

  async function runBenford(channelData, sampleRate, onProgress) {
    onProgress && onProgress('Benford\'s Law analysis…', 10);
    const frames = frameSignal(channelData, 2048, 1024);
    // Only use up to 40 frames to keep it fast
    const sampled = frames.filter((_, i) => i % Math.max(1, Math.floor(frames.length / 40)) === 0);

    const allMags = [];
    for (const frame of sampled) {
      const mags = await computeFFTMagnitudes(applyHann(frame), sampleRate);
      for (let i = 0; i < mags.length; i++) allMags.push(mags[i]);
    }

    return BenfordAnalyzer.analyze(allMags);
  }

  // ─── 2. Spectral Smoothness (Flux) ───────────────────────────────────────

  async function runSpectralSmoothness(channelData, sampleRate, onProgress) {
    onProgress && onProgress('Spectral flux analysis…', 25);
    const frames = frameSignal(channelData, 2048, 512);
    const sampled = frames.filter((_, i) => i % Math.max(1, Math.floor(frames.length / 60)) === 0);

    const spectra = [];
    for (const f of sampled) {
      spectra.push(await computeFFTMagnitudes(applyHann(f), sampleRate));
    }

    if (spectra.length < 2) return { smoothnessScore: 50, flux: [] };

    const fluxValues = [];
    for (let i = 1; i < spectra.length; i++) {
      let flux = 0;
      const len = Math.min(spectra[i].length, spectra[i - 1].length);
      for (let k = 0; k < len; k++) {
        const diff = spectra[i][k] - spectra[i - 1][k];
        flux += diff * diff;
      }
      fluxValues.push(Math.sqrt(flux / len));
    }

    const meanFlux  = mean(fluxValues);
    const sdFlux    = stddev(fluxValues);
    // Coefficient of variation: high CV → irregular → natural
    const cv = meanFlux > 0 ? sdFlux / meanFlux : 0;

    // Natural voices: CV typically 0.3 – 2.5; AI: very low (<0.15) — too smooth
    // Mic recordings naturally have HIGH spectral variation — boost their score
    let smoothnessScore;
    if (cv < 0.05) {
      smoothnessScore = 5;
    } else if (cv < 0.15) {
      smoothnessScore = clamp(Math.round(cv / 0.15 * 25), 5, 25);
    } else if (cv < 0.40) {
      smoothnessScore = clamp(Math.round(25 + (cv - 0.15) / 0.25 * 40), 25, 65);
    } else if (cv < 1.5) {
      smoothnessScore = clamp(Math.round(65 + (cv - 0.40) / 1.1 * 30), 65, 95);
    } else {
      // Extremely high variance — still natural but noisy room
      smoothnessScore = clamp(Math.round(95 - (cv - 1.5) * 10), 70, 95);
    }

    return {
      smoothnessScore: clamp(smoothnessScore, 0, 100),
      meanFlux: parseFloat(meanFlux.toFixed(6)),
      cvFlux: parseFloat(cv.toFixed(4)),
      fluxValues,
    };
  }

  // ─── 3. Pitch Jitter & Shimmer ───────────────────────────────────────────

  /**
   * Autocorrelation-based F0 extraction.
   * Returns the dominant period in samples, or 0 if unvoiced.
   */
  function estimateF0(frame, sampleRate, minHz = 60, maxHz = 500) {
    const N = frame.length;
    const minLag = Math.floor(sampleRate / maxHz);
    const maxLag = Math.floor(sampleRate / minHz);

    // Autocorrelation
    let maxAC = -Infinity, bestLag = 0;
    for (let lag = minLag; lag <= Math.min(maxLag, N - 1); lag++) {
      let ac = 0;
      for (let n = 0; n < N - lag; n++) {
        ac += frame[n] * frame[n + lag];
      }
      if (ac > maxAC) { maxAC = ac; bestLag = lag; }
    }

    // Voiced threshold: ac peak must be meaningfully positive
    let energy = 0;
    for (let n = 0; n < N; n++) energy += frame[n] * frame[n];
    if (energy < 1e-8 || maxAC < 0.1 * energy) return 0; // unvoiced / silence

    return bestLag > 0 ? sampleRate / bestLag : 0;
  }

  async function runPitchAnalysis(channelData, sampleRate, onProgress) {
    onProgress && onProgress('Pitch jitter & shimmer analysis…', 40);
    const frameSize = 1024;
    const hopSize   = 256;
    const frames    = frameSignal(channelData, frameSize, hopSize);
    const sampled   = frames.filter((_, i) => i % Math.max(1, Math.floor(frames.length / 80)) === 0);

    const f0s      = [];
    const energies = [];

    for (const f of sampled) {
      const f0 = estimateF0(f, sampleRate);
      if (f0 > 0) {
        f0s.push(f0);
        let e = 0;
        for (let n = 0; n < f.length; n++) e += f[n] * f[n];
        energies.push(Math.sqrt(e / f.length));
      }
    }

    if (f0s.length < 3) return { jitterScore: 50, shimmerScore: 50, jitterPct: null, shimmerPct: null };

    // Jitter: mean absolute cycle-to-cycle F0 difference / mean F0
    let jitterSum = 0;
    for (let i = 1; i < f0s.length; i++) jitterSum += Math.abs(f0s[i] - f0s[i - 1]);
    const meanF0 = mean(f0s);
    const jitterPct = (jitterSum / (f0s.length - 1)) / meanF0 * 100;

    // Shimmer: mean absolute amplitude difference / mean amplitude
    let shimmerSum = 0;
    for (let i = 1; i < energies.length; i++) shimmerSum += Math.abs(energies[i] - energies[i - 1]);
    const meanEnergy = mean(energies);
    const shimmerPct = meanEnergy > 0 ? (shimmerSum / (energies.length - 1)) / meanEnergy * 100 : 0;

    // Natural voice jitter: 0.5% – 6%;  AI TTS: <0.3% or extremely regular
    // IMPORTANT: Mic captures natural micro-variations, so real voice jitter is often 2-8%
    let jitterScore;
    if (jitterPct < 0.2)      jitterScore = 8;
    else if (jitterPct < 0.5) jitterScore = clamp(Math.round(8 + (jitterPct - 0.2) / 0.3 * 30), 8, 38);
    else if (jitterPct < 8.0) jitterScore = clamp(Math.round(38 + (jitterPct - 0.5) / 7.5 * 52), 38, 90);
    else if (jitterPct < 15.0) jitterScore = clamp(Math.round(90 - (jitterPct - 8.0) / 7.0 * 30), 60, 90);
    else                       jitterScore = clamp(Math.round(60 - (jitterPct - 15.0) * 2), 15, 60);

    // Shimmer: real voice 2-15%; AI: <0.5%
    let shimmerScore;
    if (shimmerPct < 0.3)       shimmerScore = 8;
    else if (shimmerPct < 1.0)  shimmerScore = clamp(Math.round(8 + (shimmerPct - 0.3) / 0.7 * 35), 8, 43);
    else if (shimmerPct < 15.0) shimmerScore = clamp(Math.round(43 + (shimmerPct - 1.0) / 14.0 * 47), 43, 90);
    else                         shimmerScore = clamp(Math.round(90 - (shimmerPct - 15.0) * 2), 50, 90);

    return {
      jitterScore:  clamp(jitterScore,  0, 100),
      shimmerScore: clamp(shimmerScore, 0, 100),
      jitterPct:    parseFloat(jitterPct.toFixed(4)),
      shimmerPct:   parseFloat(shimmerPct.toFixed(4)),
      f0Mean:       parseFloat(meanF0.toFixed(2)),
      f0Count:      f0s.length,
    };
  }

  // ─── 4. Noise Floor Analysis ──────────────────────────────────────────────

  async function runNoiseAnalysis(channelData, sampleRate, onProgress) {
    onProgress && onProgress('Noise floor analysis…', 55);
    const frameSize = 4096;
    const frames    = frameSignal(channelData, frameSize, frameSize);
    const sampled   = frames.filter((_, i) => i % Math.max(1, Math.floor(frames.length / 20)) === 0);

    if (sampled.length === 0) return { noiseScore: 50 };

    const noiseFloors  = [];
    const hfRatios     = [];
    const nyquist      = sampleRate / 2;
    const hfBoundary   = 8000; // 8 kHz

    for (const f of sampled) {
      const mags = await computeFFTMagnitudes(applyHann(f), sampleRate);
      const binHz = nyquist / mags.length;
      const hfStart = Math.floor(hfBoundary / binHz);

      // Noise floor = 10th percentile of all magnitudes
      const sorted = Float32Array.from(mags).sort();
      const p10 = sorted[Math.floor(sorted.length * 0.1)];
      noiseFloors.push(p10);

      // High-frequency energy ratio
      let hfEnergy = 0, totalEnergy = 0;
      for (let k = 0; k < mags.length; k++) {
        totalEnergy += mags[k];
        if (k >= hfStart) hfEnergy += mags[k];
      }
      hfRatios.push(totalEnergy > 0 ? hfEnergy / totalEnergy : 0);
    }

    // Variance in noise floor across frames
    const nfVariance = variance(noiseFloors);
    const nfMean     = mean(noiseFloors);
    const nfCV       = nfMean > 0 ? Math.sqrt(nfVariance) / nfMean : 0;

    // AI voices tend to have very flat (low CV) noise floors
    const hfMean  = mean(hfRatios);

    let noiseScore;
    // Low nfCV → very flat → likely AI
    // BUT: mic recordings may also have low CV if in a quiet room — don't over-penalize
    if (nfCV < 0.02) {
      noiseScore = 20; // very flat: suspicious but not conclusive alone
    } else if (nfCV < 0.15) {
      noiseScore = clamp(Math.round(20 + (nfCV - 0.02) / 0.13 * 45), 20, 65);
    } else {
      noiseScore = clamp(Math.round(65 + (nfCV - 0.15) / 0.85 * 30), 65, 95);
    }

    // HF ratio: AI voices often have VERY low HF content (TTS doesn't model breath/room)
    // Real mic voices have natural HF noise (room, breath, plosives)
    if (hfMean < 0.005) noiseScore = Math.max(noiseScore - 20, 5);   // suspiciously clean
    else if (hfMean > 0.05) noiseScore = Math.min(noiseScore + 12, 100); // natural HF present

    return {
      noiseScore: clamp(noiseScore, 0, 100),
      noiseFloorCV: parseFloat(nfCV.toFixed(4)),
      hfEnergyRatio: parseFloat(hfMean.toFixed(4)),
    };
  }

  // ─── 5. Formant Transition Analysis ──────────────────────────────────────

  /**
   * LPC-based formant estimation (simplified Burg-style).
   * Returns top 3 formant frequencies for a frame.
   */
  function estimateFormants(frame, sampleRate, order = 12) {
    const N    = frame.length;
    // Pre-emphasis
    const pre  = new Float32Array(N);
    pre[0]     = frame[0];
    for (let i = 1; i < N; i++) pre[i] = frame[i] - 0.97 * frame[i - 1];

    // Autocorrelation
    const r = new Float32Array(order + 1);
    for (let k = 0; k <= order; k++) {
      let s = 0;
      for (let i = 0; i < N - k; i++) s += pre[i] * pre[i + k];
      r[k] = s;
    }

    if (r[0] < 1e-10) return [];

    // Levinson-Durbin recursion
    const a = new Float32Array(order + 1);
    const e = new Float32Array(order + 1);
    a[0] = e[0] = r[0];
    const tmp = new Float32Array(order + 1);
    for (let i = 1; i <= order; i++) {
      let lambda = -r[i];
      for (let j = 1; j < i; j++) lambda -= a[j] * r[i - j];
      lambda /= e[i - 1];
      for (let j = 1; j < i; j++) tmp[j] = a[j] + lambda * a[i - j];
      for (let j = 1; j < i; j++) a[j] = tmp[j];
      a[i] = lambda;
      e[i] = e[i - 1] * (1 - lambda * lambda);
    }

    // Find roots of LPC polynomial via companion-matrix eigenvalues (simplified: angle scan)
    const formants = [];
    const step = Math.PI / 1000;
    let prevMag = 0;
    for (let theta = step; theta < Math.PI; theta += step) {
      let re = 1, im = 0;
      for (let k = 1; k <= order; k++) {
        const cosT = Math.cos(k * theta), sinT = Math.sin(k * theta);
        const reN = re * cosT - im * sinT + a[k] * Math.cos(k * theta);
        const imN = re * sinT + im * cosT - a[k] * Math.sin(k * theta);
        re = reN; im = imN;
      }
      const mag = Math.sqrt(re * re + im * im);
      if (prevMag > 0 && mag > prevMag) { // Local minimum → formant candidate
        const freq = (theta / Math.PI) * (sampleRate / 2);
        if (freq > 90 && freq < 5000) formants.push(freq);
      }
      prevMag = mag;
    }

    return formants.slice(0, 3);
  }

  async function runFormantAnalysis(channelData, sampleRate, onProgress) {
    onProgress && onProgress('Formant transition analysis…', 68);
    const frameSize = 1024;
    const hopSize   = 256;
    const frames    = frameSignal(channelData, frameSize, hopSize);
    const sampled   = frames.filter((_, i) => i % Math.max(1, Math.floor(frames.length / 60)) === 0);

    const formantTrajectories = [[], [], []]; // F1, F2, F3

    for (const f of sampled) {
      const formants = estimateFormants(f, sampleRate);
      for (let fi = 0; fi < 3; fi++) {
        if (formants[fi] !== undefined) formantTrajectories[fi].push(formants[fi]);
      }
    }

    // Score based on variability of formant transitions
    const cvs = formantTrajectories.map(traj => {
      if (traj.length < 3) return 0.3;
      return stddev(traj) / (mean(traj) || 1);
    });
    const avgCV = mean(cvs.filter(v => v > 0)) || 0.2;

    // Natural speech: formant CV ~0.1–0.35; AI: very low (<0.05) or very uniform
    let formantScore;
    if (avgCV < 0.03)       formantScore = 10;
    else if (avgCV < 0.1)   formantScore = clamp(Math.round(10 + (avgCV - 0.03) / 0.07 * 40), 10, 50);
    else if (avgCV < 0.35)  formantScore = clamp(Math.round(50 + (avgCV - 0.1) / 0.25 * 40), 50, 90);
    else                     formantScore = clamp(Math.round(90 - (avgCV - 0.35) * 40), 50, 90);

    return {
      formantScore: clamp(formantScore, 0, 100),
      formantCV: parseFloat(avgCV.toFixed(4)),
      f1Mean: formantTrajectories[0].length ? parseFloat(mean(formantTrajectories[0]).toFixed(1)) : null,
      f2Mean: formantTrajectories[1].length ? parseFloat(mean(formantTrajectories[1]).toFixed(1)) : null,
    };
  }

  // ─── 6. Micro-Pause & Rhythm Analysis ────────────────────────────────────

  async function runRhythmAnalysis(channelData, sampleRate, onProgress) {
    onProgress && onProgress('Rhythm & micro-pause analysis…', 80);
    const frameSize = 512;
    const hopSize   = 256;
    const frames    = frameSignal(channelData, frameSize, hopSize);

    // Energy envelope
    const energyEnv = frames.map(f => {
      let e = 0;
      for (let i = 0; i < f.length; i++) e += f[i] * f[i];
      return Math.sqrt(e / f.length);
    });

    if (energyEnv.length < 10) return { rhythmScore: 50 };

    // Find silence/pause boundaries (energy drops below threshold)
    const maxE     = Math.max(...energyEnv);
    const threshold = maxE * 0.05;
    const pauseDurations = [];
    let inPause = false, pauseStart = 0;

    for (let i = 0; i < energyEnv.length; i++) {
      if (!inPause && energyEnv[i] < threshold) {
        inPause    = true;
        pauseStart = i;
      } else if (inPause && energyEnv[i] >= threshold) {
        const dur = (i - pauseStart) * (hopSize / sampleRate) * 1000; // ms
        if (dur > 10) pauseDurations.push(dur); // ignore sub-10ms
        inPause = false;
      }
    }

    if (pauseDurations.length < 3) return { rhythmScore: 50, pauseCount: pauseDurations.length };

    // Regularity of pause durations: high CV → irregular → natural
    const pauseCV = stddev(pauseDurations) / (mean(pauseDurations) || 1);

    // Also measure energy envelope regularity
    const energyCV = stddev(energyEnv) / (mean(energyEnv) || 1);

    let rhythmScore;
    // Metronomic AI speech: very low pause CV (<0.2)
    if (pauseCV < 0.1)       rhythmScore = 10;
    else if (pauseCV < 0.3)  rhythmScore = clamp(Math.round(10 + (pauseCV - 0.1) / 0.2 * 40), 10, 50);
    else if (pauseCV < 1.0)  rhythmScore = clamp(Math.round(50 + (pauseCV - 0.3) / 0.7 * 40), 50, 90);
    else                      rhythmScore = clamp(Math.round(90 - (pauseCV - 1.0) * 15), 60, 90);

    // Boost slightly for naturally varying energy
    if (energyCV > 0.5) rhythmScore = Math.min(rhythmScore + 8, 100);

    return {
      rhythmScore: clamp(rhythmScore, 0, 100),
      pauseCV: parseFloat(pauseCV.toFixed(4)),
      pauseCount: pauseDurations.length,
      pauseMeanMs: parseFloat(mean(pauseDurations).toFixed(1)),
    };
  }

  // ─── Final Score & Verdict ────────────────────────────────────────────────

  function computeOverallScore(scores) {
    const pitchScore = Math.round((scores.pitch.jitterScore + scores.pitch.shimmerScore) / 2);
    const weighted =
      scores.benford.benfordScore     * WEIGHTS.benford +
      scores.spectral.smoothnessScore * WEIGHTS.spectral +
      pitchScore                       * WEIGHTS.pitch   +
      scores.noise.noiseScore          * WEIGHTS.noise   +
      scores.formant.formantScore      * WEIGHTS.formant +
      scores.rhythm.rhythmScore        * WEIGHTS.rhythm;
    return Math.round(clamp(weighted, 0, 100));
  }

  function getVerdict(score) {
    return VERDICTS.find(v => score <= v.max) || VERDICTS[VERDICTS.length - 1];
  }

  function buildReport(scores, overall, verdict) {
    const lines = [];
    lines.push(`Overall authenticity score: ${overall}/100 — ${verdict.label}`);
    lines.push('');
    lines.push(`Benford\'s Law: score ${scores.benford.benfordScore}, χ² = ${scores.benford.chi2}`);
    lines.push(`  ${scores.benford.benfordScore < 40
      ? 'FFT magnitude digit distribution significantly deviates from natural Benford distribution, indicating structured synthesis.'
      : 'FFT magnitude distribution conforms reasonably to Benford\'s Law, consistent with natural audio.'}`);
    lines.push('');
    lines.push(`Spectral Smoothness: score ${scores.spectral.smoothnessScore}, flux CV = ${scores.spectral.cvFlux}`);
    lines.push(`  ${scores.spectral.smoothnessScore < 40
      ? 'Frame-to-frame spectral changes are overly uniform, a hallmark of synthesised speech.'
      : 'Spectral flux shows natural irregular variation across frames.'}`);
    lines.push('');
    lines.push(`Pitch Jitter: ${scores.pitch.jitterPct !== null ? scores.pitch.jitterPct + '%' : 'N/A'} (score ${scores.pitch.jitterScore})`);
    lines.push(`Amplitude Shimmer: ${scores.pitch.shimmerPct !== null ? scores.pitch.shimmerPct + '%' : 'N/A'} (score ${scores.pitch.shimmerScore})`);
    lines.push(`  ${scores.pitch.jitterScore < 40
      ? 'Pitch and amplitude variation is suspiciously low, consistent with TTS or voice cloning output.'
      : 'Pitch and amplitude micro-variations are within the natural human voice range.'}`);
    lines.push('');
    lines.push(`Noise Floor: score ${scores.noise.noiseScore}, HF ratio = ${scores.noise.hfEnergyRatio}`);
    lines.push(`  ${scores.noise.noiseScore < 40
      ? 'Noise floor is unusually flat or structured, consistent with synthesised audio.'
      : 'Noise floor exhibits natural variation patterns.'}`);
    lines.push('');
    lines.push(`Formant Analysis: score ${scores.formant.formantScore}, CV = ${scores.formant.formantCV}`);
    lines.push(`  ${scores.formant.formantScore < 40
      ? 'Formant trajectories are overly smooth, suggesting artificial vocal tract modelling.'
      : 'Formant transitions show natural variability in vocal tract resonances.'}`);
    lines.push('');
    lines.push(`Rhythm & Pauses: score ${scores.rhythm.rhythmScore}, ${scores.rhythm.pauseCount} pauses detected`);
    lines.push(`  ${scores.rhythm.rhythmScore < 40
      ? 'Speech timing appears metronomic with overly regular pause intervals.'
      : 'Micro-pause distribution shows natural irregular timing patterns.'}`);
    return lines.join('\n');
  }

  // ─── Public API ───────────────────────────────────────────────────────────

  /**
   * Analyse a decoded AudioBuffer.
   * @param {AudioBuffer} audioBuffer
   * @param {Function} onProgress  - callback(message, pct)
   * @returns {Promise<Object>}    analysis result
   */
  async function analyze(audioBuffer, onProgress = null) {
    const sampleRate  = audioBuffer.sampleRate;
    const duration    = audioBuffer.duration;

    if (duration < 1.5) {
      throw new Error('Audio too short — please provide at least 1.5 seconds of audio.');
    }

    // Mix down to mono
    let channelData;
    if (audioBuffer.numberOfChannels === 1) {
      channelData = audioBuffer.getChannelData(0);
    } else {
      const ch0 = audioBuffer.getChannelData(0);
      const ch1 = audioBuffer.getChannelData(1);
      channelData = new Float32Array(ch0.length);
      for (let i = 0; i < ch0.length; i++) channelData[i] = (ch0[i] + ch1[i]) * 0.5;
    }

    // Check for silence
    let maxAmp = 0;
    for (let i = 0; i < channelData.length; i++) if (Math.abs(channelData[i]) > maxAmp) maxAmp = Math.abs(channelData[i]);
    if (maxAmp < 1e-4) throw new Error('Audio appears to be silence — no signal detected.');

    // Run all analyses
    const benfordResult   = await runBenford(channelData, sampleRate, onProgress);
    const spectralResult  = await runSpectralSmoothness(channelData, sampleRate, onProgress);
    const pitchResult     = await runPitchAnalysis(channelData, sampleRate, onProgress);
    const noiseResult     = await runNoiseAnalysis(channelData, sampleRate, onProgress);
    const formantResult   = await runFormantAnalysis(channelData, sampleRate, onProgress);
    const rhythmResult    = await runRhythmAnalysis(channelData, sampleRate, onProgress);

    onProgress && onProgress('Computing final score…', 92);

    const scores = {
      benford:  benfordResult,
      spectral: spectralResult,
      pitch:    pitchResult,
      noise:    noiseResult,
      formant:  formantResult,
      rhythm:   rhythmResult,
    };

    const overall = computeOverallScore(scores);
    const verdict = getVerdict(overall);
    const report  = buildReport(scores, overall, verdict);

    onProgress && onProgress('Analysis complete.', 100);

    return {
      overall,
      verdict,
      scores,
      report,
      meta: {
        duration: parseFloat(duration.toFixed(2)),
        sampleRate,
        channels: audioBuffer.numberOfChannels,
      },
    };
  }

  return {
    analyze,
    getVerdict,
    WEIGHTS,
    VERDICTS,
  };
})();

if (typeof module !== 'undefined' && module.exports) {
  module.exports = VoiceAnalyzer;
}
