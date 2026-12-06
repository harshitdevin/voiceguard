/**
 * call.js — Live Call Monitor & Background Voice Verification Module
 *
 * Simulates receiving a phone call (either via live mic or a caller audio stream),
 * runs continuous background authenticity checks every ~3 seconds via the local
 * backend (http://localhost:5001/analyze) with browser DSP fallback, and triggers
 * a visual pop-up, device vibration, and warning tone if AI/synthetic speech is detected.
 */

'use strict';

const CallMonitor = (() => {
  const CONFIG = {
    checkIntervalMs: 3000,
    minAudioSec:     2.5,
    windowSec:       8.0,
    aiThreshold:     60, // <= 60 triggers AI/Synthetic warning
  };

  let state = 'idle'; // 'idle' | 'ringing' | 'active'
  let audioCtx = null;
  let analyser = null;
  let scriptNode = null;
  let sourceNode = null;
  let micStream = null;
  let callerAudioEl = null;
  let callerObjectUrl = null;
  let isMuted = false;

  let pcmBuffer = [];
  let sampleRate = 44100;
  let callSeconds = 0;
  let callTimerId = null;
  let checkTimerId = null;
  let ringTimerId = null;
  let animFrameId = null;
  let isAnalyzing = false;
  let lastWarningAt = 0;

  let waveCanvas = null;
  let waveCtx = null;
  let callbacks = {};

  function on(evt, fn) {
    callbacks[evt] = fn;
  }

  function emit(evt, ...args) {
    if (callbacks[evt]) callbacks[evt](...args);
  }

  // ── Web Audio Tones & Vibration ───────────────────────────────────────────

  function playTone(freq, durationMs, delayMs = 0, type = 'sine', gainVal = 0.14) {
    try {
      const ctx = audioCtx || new (window.AudioContext || window.webkitAudioContext)();
      const startAt = ctx.currentTime + delayMs / 1000;
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = type;
      osc.frequency.setValueAtTime(freq, startAt);
      gain.gain.setValueAtTime(0.001, startAt);
      gain.gain.exponentialRampToValueAtTime(gainVal, startAt + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.001, startAt + durationMs / 1000);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(startAt);
      osc.stop(startAt + durationMs / 1000 + 0.02);
    } catch (_) {
      // Audio playback blocked or unavailable
    }
  }

  function triggerWarningAlert() {
    const now = Date.now();
    if (now - lastWarningAt < 4000) return; // avoid spamming every second
    lastWarningAt = now;

    // Vibrate phone twice on AI / non-genuine voice detection
    if (navigator.vibrate) {
      navigator.vibrate([250, 150, 250]);
    }
    // Subtle two-tone alert beep for devices without vibration
    playTone(880, 150, 0, 'triangle', 0.16);
    playTone(660, 200, 200, 'triangle', 0.16);
  }

  function startRingtone() {
    stopRingtone();
    const ringOnce = () => {
      if (state !== 'ringing') return;
      playTone(440, 250, 0, 'sine', 0.1);
      playTone(480, 250, 280, 'sine', 0.1);
      if (navigator.vibrate) navigator.vibrate([250, 150, 250]);
    };
    ringOnce();
    ringTimerId = setInterval(ringOnce, 2200);
  }

  function stopRingtone() {
    if (ringTimerId) {
      clearInterval(ringTimerId);
      ringTimerId = null;
    }
  }

  // ── WAV Encoding ──────────────────────────────────────────────────────────

  function encodeWavBlob(samples, sr) {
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
    view.setUint32(24, sr, true);
    view.setUint32(28, sr * 2, true);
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

  // ── Waveform Rendering ────────────────────────────────────────────────────

  function drawCallWave() {
    if (state !== 'active' || !waveCtx || !analyser) return;
    animFrameId = requestAnimationFrame(drawCallWave);

    const W = waveCanvas.width;
    const H = waveCanvas.height;
    const data = new Float32Array(analyser.fftSize);
    analyser.getFloatTimeDomainData(data);

    waveCtx.fillStyle = '#ffffff';
    waveCtx.fillRect(0, 0, W, H);

    waveCtx.strokeStyle = '#e5e2de';
    waveCtx.lineWidth = 1;
    waveCtx.beginPath();
    waveCtx.moveTo(0, H / 2);
    waveCtx.lineTo(W, H / 2);
    waveCtx.stroke();

    waveCtx.strokeStyle = '#2563eb';
    waveCtx.lineWidth = 1.5;
    waveCtx.beginPath();
    const step = W / data.length;
    for (let i = 0; i < data.length; i++) {
      const x = i * step;
      const y = (1 - (data[i] * 0.9 + 1) / 2) * H;
      i === 0 ? waveCtx.moveTo(x, y) : waveCtx.lineTo(x, y);
    }
    waveCtx.stroke();
  }

  // ── Background Analysis Loop ──────────────────────────────────────────────

  async function runBackgroundCheck() {
    if (state !== 'active' || isAnalyzing || !audioCtx) return;

    const minSamples = Math.floor(sampleRate * CONFIG.minAudioSec);
    if (pcmBuffer.length < minSamples) return;

    const maxSamples = Math.floor(sampleRate * CONFIG.windowSec);
    const slice = Float32Array.from(pcmBuffer.slice(-Math.min(pcmBuffer.length, maxSamples)));

    // Keep rolling buffer bounded
    if (pcmBuffer.length > sampleRate * 12) {
      pcmBuffer = pcmBuffer.slice(-sampleRate * 12);
    }

    // Silence check
    let peak = 0;
    for (let i = 0; i < slice.length; i++) {
      const v = Math.abs(slice[i]);
      if (v > peak) peak = v;
    }
    if (peak < 0.008) return;

    isAnalyzing = true;
    emit('checking');

    try {
      let result = null;
      try {
        const wavBlob = encodeWavBlob(slice, sampleRate);
        const form = new FormData();
        form.append('file', wavBlob, 'live_call.wav');
        const apiBase = (typeof window !== 'undefined' && window.VOICEGUARD_API) ? window.VOICEGUARD_API : 'http://localhost:5001';
        const resp = await fetch(apiBase + '/analyze', { method: 'POST', body: form });
        if (resp.ok) {
          result = await resp.json();
        }
      } catch (_) {
        // Fallback to browser DSP if backend is offline
      }

      if (!result) {
        const tmpCtx = new OfflineAudioContext(1, slice.length, sampleRate);
        const buf = tmpCtx.createBuffer(1, slice.length, sampleRate);
        buf.copyToChannel(slice, 0);
        result = await VoiceAnalyzer.analyze(buf);
      }

      if (state === 'active') {
        if (result.overall <= CONFIG.aiThreshold) {
          triggerWarningAlert();
        }
        emit('checkResult', result);
      }
    } catch (err) {
      if (!err.message.includes('too short') && !err.message.includes('silence')) {
        emit('error', err.message);
      }
    } finally {
      isAnalyzing = false;
    }
  }

  // ── Call Lifecycle ────────────────────────────────────────────────────────

  function simulateIncoming(callerName, callerNumber) {
    if (state !== 'idle') return;
    state = 'ringing';
    emit('ringing', { callerName, callerNumber });
    startRingtone();
  }

  async function acceptCall(canvasEl, callerFile = null) {
    if (state !== 'ringing') return;
    stopRingtone();

    waveCanvas = canvasEl;
    waveCtx = canvasEl.getContext('2d');
    pcmBuffer = [];
    callSeconds = 0;
    isMuted = false;
    isAnalyzing = false;
    lastWarningAt = 0;

    audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    sampleRate = audioCtx.sampleRate;
    analyser = audioCtx.createAnalyser();
    analyser.fftSize = 2048;

    try {
      if (callerFile) {
        // Simulated remote caller audio stream (plays to speaker + taps directly into PCM)
        callerObjectUrl = URL.createObjectURL(callerFile);
        callerAudioEl = new Audio(callerObjectUrl);
        callerAudioEl.loop = true;
        sourceNode = audioCtx.createMediaElementSource(callerAudioEl);
        sourceNode.connect(audioCtx.destination);
      } else {
        // Raw live microphone capture
        micStream = await navigator.mediaDevices.getUserMedia({
          audio: {
            echoCancellation: false,
            noiseSuppression: false,
            autoGainControl: false,
          },
          video: false,
        });
        sourceNode = audioCtx.createMediaStreamSource(micStream);
      }
    } catch (err) {
      cleanupAudio();
      state = 'idle';
      emit('error', 'Could not start call audio: ' + err.message);
      emit('ended');
      return;
    }

    scriptNode = audioCtx.createScriptProcessor(2048, 1, 1);
    scriptNode.onaudioprocess = (e) => {
      if (state !== 'active' || isMuted) return;
      const ch = e.inputBuffer.getChannelData(0);
      for (let i = 0; i < ch.length; i++) pcmBuffer.push(ch[i]);
    };

    sourceNode.connect(analyser);
    sourceNode.connect(scriptNode);
    scriptNode.connect(audioCtx.destination);

    state = 'active';
    if (callerAudioEl) {
      await callerAudioEl.play();
    }

    callTimerId = setInterval(() => {
      callSeconds += 1;
      emit('tick', callSeconds);
    }, 1000);

    checkTimerId = setInterval(runBackgroundCheck, CONFIG.checkIntervalMs);
    drawCallWave();
    emit('accepted', { mode: callerFile ? 'Caller Stream' : 'Live Mic' });
  }

  function declineCall() {
    if (state !== 'ringing') return;
    stopRingtone();
    state = 'idle';
    emit('declined');
  }

  function endCall() {
    if (state === 'idle') return;
    stopRingtone();
    state = 'idle';
    cleanupAudio();
    emit('ended');
  }

  function toggleMute() {
    isMuted = !isMuted;
    if (callerAudioEl) callerAudioEl.muted = isMuted;
    emit('muteChanged', isMuted);
    return isMuted;
  }

  function cleanupAudio() {
    if (callTimerId) { clearInterval(callTimerId); callTimerId = null; }
    if (checkTimerId) { clearInterval(checkTimerId); checkTimerId = null; }
    if (animFrameId) { cancelAnimationFrame(animFrameId); animFrameId = null; }

    if (callerAudioEl) {
      callerAudioEl.pause();
      callerAudioEl = null;
    }
    if (callerObjectUrl) {
      URL.revokeObjectURL(callerObjectUrl);
      callerObjectUrl = null;
    }
    if (scriptNode) { scriptNode.disconnect(); scriptNode.onaudioprocess = null; scriptNode = null; }
    if (sourceNode) { sourceNode.disconnect(); sourceNode = null; }
    if (analyser) { analyser.disconnect(); analyser = null; }
    if (micStream) { micStream.getTracks().forEach(t => t.stop()); micStream = null; }
    if (audioCtx) { audioCtx.close(); audioCtx = null; }

    if (waveCtx && waveCanvas) {
      waveCtx.fillStyle = '#ffffff';
      waveCtx.fillRect(0, 0, waveCanvas.width, waveCanvas.height);
    }
  }

  return {
    on,
    simulateIncoming,
    acceptCall,
    declineCall,
    endCall,
    toggleMute,
    getState: () => state,
  };
})();
