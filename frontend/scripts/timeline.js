/**
 * timeline.js — Real-time Emotion Timeline Chart
 *
 * Draws a scrolling timeline of detected emotions over the last 60 seconds.
 * Each emotion has its own color band; the chart scrolls left as time passes.
 *
 * Theory of Automata Project — Muhammad Ahmad · Sami Ullah
 */

'use strict';

class EmotionTimeline {
  constructor(canvasId) {
    this.canvas = document.getElementById(canvasId);
    this.ctx = this.canvas?.getContext('2d');
    if (!this.ctx) return;

    // Ring buffer: 120 data points (one per 500ms = 60 seconds)
    this.maxPoints = 120;
    this.history = []; // [{emotion, ts}]

    this.emotionColors = {
      happy:    '#F59E0B',
      sad:      '#3B82F6',
      angry:    '#EF4444',
      stressed: '#F97316',
      neutral:  '#8B5CF6',
    };

    this.emotionIndex = {
      happy: 0, neutral: 1, sad: 2, stressed: 3, angry: 4,
    };

    this._setupCanvas();
    this._startRenderLoop();
  }

  _setupCanvas() {
    const dpr = window.devicePixelRatio || 1;
    const rect = this.canvas.getBoundingClientRect();
    this.canvas.width  = (rect.width  || 280) * dpr;
    this.canvas.height = (rect.height || 60)  * dpr;
    this.ctx.scale(dpr, dpr);
    this._w = rect.width  || 280;
    this._h = rect.height || 60;
  }

  addPoint(emotion) {
    this.history.push({ emotion, ts: Date.now() });
    if (this.history.length > this.maxPoints) this.history.shift();
  }

  _startRenderLoop() {
    const draw = () => {
      this._render();
      this._rafId = requestAnimationFrame(draw);
    };
    this._rafId = requestAnimationFrame(draw);
  }

  _render() {
    if (!this.ctx || this.history.length < 2) return;
    const ctx = this.ctx;
    const w = this._w, h = this._h;

    ctx.clearRect(0, 0, w, h);

    // Background
    ctx.fillStyle = 'rgba(18,18,40,0.6)';
    ctx.fillRect(0, 0, w, h);

    // Draw filled area chart
    const pts = this.history;
    const n = pts.length;
    const stepX = w / this.maxPoints;
    const startX = w - n * stepX;

    const numEmotions = 5;
    const bandH = h / numEmotions;

    // Draw each data point as a colored horizontal band segment
    pts.forEach((pt, i) => {
      const x = startX + i * stepX;
      const color = this.emotionColors[pt.emotion] || '#8B5CF6';
      const ei = this.emotionIndex[pt.emotion] ?? 2;
      const y = ei * bandH;

      ctx.fillStyle = color + 'CC';
      ctx.fillRect(x, y + 1, stepX + 0.5, bandH - 2);
    });

    // Emotion labels on the left
    Object.entries(this.emotionIndex).forEach(([emotion, idx]) => {
      const y = idx * bandH + bandH / 2;
      ctx.fillStyle = this.emotionColors[emotion] + '88';
      ctx.font = '7px Sora, sans-serif';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText(emotion.slice(0,3).toUpperCase(), 2, y);
    });

    // Vertical time markers every 30 points
    for (let i = 0; i < n; i += 30) {
      const x = startX + i * stepX;
      ctx.beginPath();
      ctx.moveTo(x, 0); ctx.lineTo(x, h);
      ctx.strokeStyle = 'rgba(255,255,255,0.06)';
      ctx.lineWidth = 0.5;
      ctx.stroke();
    }

    // Current time indicator (right edge)
    ctx.beginPath();
    ctx.moveTo(w - 1, 0); ctx.lineTo(w - 1, h);
    ctx.strokeStyle = 'rgba(167,139,250,0.5)';
    ctx.lineWidth = 1.5;
    ctx.stroke();
  }

  destroy() {
    if (this._rafId) cancelAnimationFrame(this._rafId);
  }
}

window.EmotionTimeline = EmotionTimeline;
