/**
 * realtime.js — Real-time Microphone Processing Module
 *
 * Uses Web Audio API to capture microphone input, display a live oscilloscope
 * waveform, accumulate audio samples, and run rolling authenticity analysis.
 *
 * Emits events via a simple callback system so index.html can update the UI.
 */

'use strict';

const RealtimeProcessor = (() => {

  // ─── Configuration ────────────────────────────────────────────────────────
  const CONFIG = {
    fftSize:          2048,
    chunkSize:        2048,   // ScriptProcessor buffer size
    accumulateTarget: 32768,  // ~0.75s @ 44.1kHz — more data = more accurate
    rollingInterval:  2000,   // ms between analysis updates (prevents request pileup)
    minDurationSec:   3.0,    // wait 3s before first analysis (need enough pitched frames)
    waveColor:        '#2563eb',
    waveBackground:   '#ffffff',
  };

  // ─── State ────────────────────────────────────────────────────────────────
  let audioCtx        = null;
  let analyserNode    = null;
  let scriptNode      = null;
  let sourceNode      = null;
  let stream          = null;
  let isRunning       = false;
  let isAnalyzing     = false;
  let waveCanvas      = null;
  let waveCtx         = null;
  let animFrameId     = null;
  let accumulatedPCM  = [];
  let lastAnalysisAt  = 0;
  let totalSamples    = 0;
  let callbacks       = {};

  // ─── Event system ────────────────────────────────────────────────────────

  function on(event, fn) {
    callbacks[event] = fn;
  }

  function emit(event, ...args) {
    if (callbacks[event]) callbacks[event](...args);
  }

  // ─── Waveform drawing ─────────────────────────────────────────────────────

  function drawWaveform() {
    if (!isRunning || !waveCtx || !analyserNode) return;

    animFrameId = requestAnimationFrame(drawWaveform);

    const W = waveCanvas.width;
    const H = waveCanvas.height;
    const timeDomain = new Float32Array(analyserNode.fftSize);
    analyserNode.getFloatTimeDomainData(timeDomain);

    // Clear
    waveCtx.fillStyle = CONFIG.waveBackground;
    waveCtx.fillRect(0, 0, W, H);

    // Centre line
    waveCtx.strokeStyle = '#e5e2de';
    waveCtx.lineWidth = 1;
    waveCtx.beginPath();
    waveCtx.moveTo(0, H / 2);
    waveCtx.lineTo(W, H / 2);
    waveCtx.stroke();

    // Waveform
    waveCtx.strokeStyle = CONFIG.waveColor;
    waveCtx.lineWidth   = 1.5;
    waveCtx.beginPath();

    const step = W / timeDomain.length;
    for (let i = 0; i < timeDomain.length; i++) {
      const x = i * step;
      const y = (1 - (timeDomain[i] * 0.9 + 1) / 2) * H;
      i === 0 ? waveCtx.moveTo(x, y) : waveCtx.lineTo(x, y);
    }
    waveCtx.stroke();

    // Level indicator (RMS)
    let rms = 0;
    for (let i = 0; i < timeDomain.length; i++) rms += timeDomain[i] ** 2;
    rms = Math.sqrt(rms / timeDomain.length);
    emit('level', rms);
  }

  // ─── Audio capture & accumulation ────────────────────────────────────────

  function onAudioProcess(event) {
    const inputBuffer = event.inputBuffer.getChannelData(0);

    for (let i = 0; i < inputBuffer.length; i++) {
      accumulatedPCM.push(inputBuffer[i]);
    }
    totalSamples += inputBuffer.length;

    const now = Date.now();
    const elapsedSec = totalSamples / audioCtx.sampleRate;

    if (
      elapsedSec >= CONFIG.minDurationSec &&
      now - lastAnalysisAt >= CONFIG.rollingInterval &&
      accumulatedPCM.length >= CONFIG.accumulateTarget
    ) {
      lastAnalysisAt = now;
      runAnalysisOnAccumulated();
    }
  }

  function encodeWavBlob(samples, sampleRate) {
    const buffer = new ArrayBuffer(44 + samples.length * 2);
    const view = new DataView(buffer);
    const writeStr = (offset, str) => {
      for (let i = 0; i < str.length; i++) view.setUint8(offset + i, str.charCodeAt(i));
    };
    writeStr(0, 'RIFF');
    view.setUint32(4, 36 + samples.length * 2, true);
    writeStr(8, 'WAVE');
    writeStr(12, 'fmt ');
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeStr(36, 'data');
    view.setUint32(40, samples.length * 2, true);
    let offset = 44;
    for (let i = 0; i < samples.length; i++, offset += 2) {
      const s = Math.max(-1, Math.min(1, samples[i]));
      view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    }
    return new Blob([view], { type: 'audio/wav' });
  }

  async function runAnalysisOnAccumulated() {
    if (!audioCtx || isAnalyzing) return;
    isAnalyzing = true;
    const sampleRate = audioCtx.sampleRate;
    const pcm = Float32Array.from(accumulatedPCM.slice(-Math.min(accumulatedPCM.length, sampleRate * 8)));

    // Keep a rolling window (last 10 seconds)
    if (accumulatedPCM.length > sampleRate * 10) {
      accumulatedPCM = accumulatedPCM.slice(-sampleRate * 10);
    }

    // Silence check
    let maxAmp = 0;
    for (let i = 0; i < pcm.length; i++) {
      const v = Math.abs(pcm[i]);
      if (v > maxAmp) maxAmp = v;
    }
    if (maxAmp < 0.01) {
      isAnalyzing = false;
      return;
    }

    try {
      emit('analysisStart');
      // Try Python librosa + neural backend first for higher accuracy
      let result = null;
      try {
        const wavBlob = encodeWavBlob(pcm, sampleRate);
        const form = new FormData();
        form.append('file', wavBlob, 'mic_capture.wav');
        const apiBase = (typeof window !== 'undefined' && window.VOICEGUARD_API) ? window.VOICEGUARD_API : 'http://localhost:5001';
        const resp = await fetch(apiBase + '/analyze', { method: 'POST', body: form });
        if (resp.ok) {
          result = await resp.json();
        }
      } catch (_) {
        // Backend unreachable; fall back to client-side JS analyzer
      }

      if (!result) {
        const tmpCtx = new OfflineAudioContext(1, pcm.length, sampleRate);
        const buf    = tmpCtx.createBuffer(1, pcm.length, sampleRate);
        buf.copyToChannel(pcm, 0);
        result = await VoiceAnalyzer.analyze(buf, (msg, pct) => emit('progress', msg, pct));
      }
      if (isRunning) emit('result', result);
    } catch (err) {
      if (!err.message.includes('too short') && !err.message.includes('silence')) {
        emit('error', err.message);
      }
    } finally {
      isAnalyzing = false;
    }
  }

  // ─── Public API ───────────────────────────────────────────────────────────

  async function start(canvasEl) {
    if (isRunning) return;

    waveCanvas = canvasEl;
    waveCtx    = canvasEl.getContext('2d');

    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: false,
          noiseSuppression: false,
          autoGainControl: false,
        },
        video: false,
      });
    } catch (err) {
      emit('error', 'Microphone access denied: ' + err.message);
      return;
    }

    audioCtx     = new (window.AudioContext || window.webkitAudioContext)();
    analyserNode = audioCtx.createAnalyser();
    analyserNode.fftSize = CONFIG.fftSize;

    sourceNode = audioCtx.createMediaStreamSource(stream);
    scriptNode = audioCtx.createScriptProcessor(CONFIG.chunkSize, 1, 1);

    scriptNode.onaudioprocess = onAudioProcess;

    sourceNode.connect(analyserNode);
    sourceNode.connect(scriptNode);
    scriptNode.connect(audioCtx.destination);

    accumulatedPCM  = [];
    totalSamples    = 0;
    lastAnalysisAt  = 0;
    isRunning       = true;

    drawWaveform();
    emit('started');
  }

  function stop() {
    if (!isRunning) return;

    isRunning = false;
    isAnalyzing = false;
    cancelAnimationFrame(animFrameId);

    if (scriptNode) { scriptNode.disconnect(); scriptNode.onaudioprocess = null; }
    if (sourceNode) sourceNode.disconnect();
    if (analyserNode) analyserNode.disconnect();
    if (stream)    stream.getTracks().forEach(t => t.stop());
    if (audioCtx)  audioCtx.close();

    scriptNode = sourceNode = analyserNode = stream = audioCtx = null;

    // Clear canvas
    if (waveCtx) {
      waveCtx.fillStyle = CONFIG.waveBackground;
      waveCtx.fillRect(0, 0, waveCanvas.width, waveCanvas.height);
    }

    emit('stopped');
  }

  function getIsRunning() { return isRunning; }

  return { start, stop, on, getIsRunning };
})();

if (typeof module !== 'undefined' && module.exports) {
  module.exports = RealtimeProcessor;
}
