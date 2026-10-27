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
    rollingInterval:  1200,   // ms between analysis updates (more stable)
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

  async function runAnalysisOnAccumulated() {
    const sampleRate = audioCtx.sampleRate;
    const pcm = Float32Array.from(accumulatedPCM.slice(-Math.min(accumulatedPCM.length, sampleRate * 8)));

    // Keep a rolling window (last 10 seconds)
    if (accumulatedPCM.length > sampleRate * 10) {
      accumulatedPCM = accumulatedPCM.slice(-sampleRate * 10);
    }

    // Wrap in an AudioBuffer
    const tmpCtx = new OfflineAudioContext(1, pcm.length, sampleRate);
    const buf    = tmpCtx.createBuffer(1, pcm.length, sampleRate);
    buf.copyToChannel(pcm, 0);

    try {
      emit('analysisStart');
      const result = await VoiceAnalyzer.analyze(buf, (msg, pct) => emit('progress', msg, pct));
      emit('result', result);
    } catch (err) {
      // Not enough data yet — silently ignore
      if (!err.message.includes('too short') && !err.message.includes('silence')) {
        emit('error', err.message);
      }
    }
  }

  // ─── Public API ───────────────────────────────────────────────────────────

  async function start(canvasEl) {
    if (isRunning) return;

    waveCanvas = canvasEl;
    waveCtx    = canvasEl.getContext('2d');

    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true, video: false });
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
