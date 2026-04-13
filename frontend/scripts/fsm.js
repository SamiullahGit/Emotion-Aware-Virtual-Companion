/**
 * fsm.js — Finite State Machine Visualizer
 *
 * Renders an animated FSM with 5 emotion states as nodes and transitions
 * as directed edges. Current state is highlighted; transitions animate
 * when the emotion changes.
 *
 * This directly demonstrates Theory of Automata concepts:
 *   - States: {happy, sad, angry, stressed, neutral}
 *   - Alphabet: continuous video frames
 *   - Transition function: CNN emotion classifier output
 *   - Current state: detected emotion
 *
 * Theory of Automata Project — Muhammad Ahmad · Sami Ullah
 */

'use strict';

class FSMVisualizer {
  constructor(canvasId) {
    this.canvas = document.getElementById(canvasId);
    this.ctx = this.canvas?.getContext('2d');
    if (!this.ctx) return;

    this.currentState = 'neutral';
    this.previousState = null;
    this.transitionProgress = 0; // 0→1 animation progress
    this.transitionAnimId = null;

    // Node positions (5 states in a pentagon arrangement)
    // Canvas is 500x180 — arrange in a wide ellipse
    this.nodes = {
      happy:    { x: 250, y: 35,  label: 'HAPPY',    color: '#F59E0B' },
      neutral:  { x: 440, y: 100, label: 'NEUTRAL',  color: '#8B5CF6' },
      sad:      { x: 370, y: 165, label: 'SAD',       color: '#3B82F6' },
      stressed: { x: 130, y: 165, label: 'STRESSED',  color: '#F97316' },
      angry:    { x: 60,  y: 100, label: 'ANGRY',     color: '#EF4444' },
    };

    this.nodeRadius = 28;

    // Transition history for drawing recent arrows
    this.transitionHistory = []; // [{from, to, opacity}]

    // Start render loop immediately with fallback size
    this._setupCanvas();
    this._startRenderLoop();

    // After layout fully settles, re-read real dimensions and redraw
    requestAnimationFrame(() => {
      requestAnimationFrame(() => {
        this._setupCanvas();
      });
    });
  }

  _setupCanvas() {
    const dpr = window.devicePixelRatio || 1;
    const rect = this.canvas.getBoundingClientRect();
    const w = rect.width  || 500;
    const h = rect.height || 220;
    this.canvas.width  = w * dpr;
    this.canvas.height = h * dpr;
    this.ctx.scale(dpr, dpr);
    this._logicalW = w;
    this._logicalH = h;

    // Reposition nodes relative to actual canvas size
    const pad = this.nodeRadius + 8; // keep nodes fully inside canvas
    const cx = w / 2;
    const cy = h / 2 + 6; // shift center slightly down so top node clears header
    const rx = (w / 2) - pad;
    const ry = (h / 2) - pad;

    const stateNames = ['happy', 'angry', 'stressed', 'sad', 'neutral'];
    stateNames.forEach((name, i) => {
      const angle = (i * 2 * Math.PI / 5) - Math.PI / 2;
      this.nodes[name].x = cx + rx * Math.cos(angle);
      this.nodes[name].y = cy + ry * Math.sin(angle);
    });
  }

  setState(newEmotion) {
    if (newEmotion === this.currentState) return;

    this.previousState = this.currentState;
    this.currentState  = newEmotion;

    // Add to transition history
    this.transitionHistory.push({
      from: this.previousState,
      to: newEmotion,
      opacity: 1.0,
    });
    if (this.transitionHistory.length > 3) this.transitionHistory.shift();

    // Animate the transition
    this.transitionProgress = 0;
  }

  _startRenderLoop() {
    const draw = (ts) => {
      this._render(ts);
      this._rafId = requestAnimationFrame(draw);
    };
    this._rafId = requestAnimationFrame(draw);
  }

  _render(ts) {
    if (!this.ctx) return;
    const ctx = this.ctx;
    const w = this._logicalW, h = this._logicalH;

    // Clear
    ctx.clearRect(0, 0, w, h);

    // Advance transition animation
    if (this.transitionProgress < 1) {
      this.transitionProgress = Math.min(1, this.transitionProgress + 0.04);
    }

    // Fade old transitions
    this.transitionHistory.forEach(t => {
      t.opacity = Math.max(0, t.opacity - 0.008);
    });

    // Draw edges (all possible transitions as faint lines)
    this._drawEdges(ctx);

    // Draw transition history (animated arrows)
    this.transitionHistory.forEach(t => {
      if (t.opacity > 0.01) this._drawTransitionArrow(ctx, t.from, t.to, t.opacity);
    });

    // Draw nodes
    Object.entries(this.nodes).forEach(([name, node]) => {
      this._drawNode(ctx, name, node, ts);
    });
  }

  _drawEdges(ctx) {
    const states = Object.keys(this.nodes);
    states.forEach(from => {
      states.forEach(to => {
        if (from === to) return;
        const a = this.nodes[from], b = this.nodes[to];
        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
        ctx.strokeStyle = 'rgba(255,255,255,0.04)';
        ctx.lineWidth = 0.8;
        ctx.stroke();
      });
    });
  }

  _drawTransitionArrow(ctx, fromName, toName, opacity) {
    const a = this.nodes[fromName], b = this.nodes[toName];
    if (!a || !b) return;

    const dx = b.x - a.x, dy = b.y - a.y;
    const dist = Math.sqrt(dx*dx + dy*dy);
    const nx = dx/dist, ny = dy/dist;

    // Start/end at node edges
    const sx = a.x + nx * this.nodeRadius;
    const sy = a.y + ny * this.nodeRadius;
    const ex = b.x - nx * this.nodeRadius;
    const ey = b.y - ny * this.nodeRadius;

    // Glow line
    ctx.beginPath();
    ctx.moveTo(sx, sy);
    ctx.lineTo(ex, ey);
    const gradient = ctx.createLinearGradient(sx, sy, ex, ey);
    gradient.addColorStop(0, `${a.color}${Math.round(opacity * 180).toString(16).padStart(2,'0')}`);
    gradient.addColorStop(1, `${b.color}${Math.round(opacity * 255).toString(16).padStart(2,'0')}`);
    ctx.strokeStyle = gradient;
    ctx.lineWidth = 2.5;
    ctx.shadowColor = b.color;
    ctx.shadowBlur = 8 * opacity;
    ctx.stroke();
    ctx.shadowBlur = 0;

    // Arrowhead
    const arrowSize = 7;
    const angle = Math.atan2(ey - sy, ex - sx);
    ctx.beginPath();
    ctx.moveTo(ex, ey);
    ctx.lineTo(ex - arrowSize * Math.cos(angle - 0.4), ey - arrowSize * Math.sin(angle - 0.4));
    ctx.lineTo(ex - arrowSize * Math.cos(angle + 0.4), ey - arrowSize * Math.sin(angle + 0.4));
    ctx.closePath();
    ctx.fillStyle = `${b.color}${Math.round(opacity * 255).toString(16).padStart(2,'0')}`;
    ctx.fill();
  }

  _drawNode(ctx, name, node, ts) {
    const isActive = name === this.currentState;
    const isPrev   = name === this.previousState;
    const r = this.nodeRadius;

    // Pulse animation for active node
    const pulse = isActive ? (1 + 0.08 * Math.sin(ts / 400)) : 1;
    const drawR = r * pulse;

    // Outer glow for active state
    if (isActive) {
      const grd = ctx.createRadialGradient(node.x, node.y, drawR, node.x, node.y, drawR * 2.2);
      grd.addColorStop(0, node.color + '60');
      grd.addColorStop(1, node.color + '00');
      ctx.beginPath();
      ctx.arc(node.x, node.y, drawR * 2.2, 0, Math.PI * 2);
      ctx.fillStyle = grd;
      ctx.fill();
    }

    // Node circle
    ctx.beginPath();
    ctx.arc(node.x, node.y, drawR, 0, Math.PI * 2);

    if (isActive) {
      // Filled with color gradient
      const grd = ctx.createRadialGradient(node.x - r*0.3, node.y - r*0.3, 0, node.x, node.y, drawR);
      grd.addColorStop(0, node.color + 'FF');
      grd.addColorStop(1, node.color + 'AA');
      ctx.fillStyle = grd;
      ctx.fill();
      ctx.strokeStyle = node.color;
      ctx.lineWidth = 2;
      ctx.shadowColor = node.color;
      ctx.shadowBlur = 15;
      ctx.stroke();
      ctx.shadowBlur = 0;
    } else {
      ctx.fillStyle = 'rgba(13,13,32,0.9)';
      ctx.fill();
      ctx.strokeStyle = node.color + (isPrev ? 'AA' : '44');
      ctx.lineWidth = isPrev ? 2 : 1;
      ctx.stroke();
    }

    // State label
    ctx.fillStyle = isActive ? '#ffffff' : node.color + '99';
    ctx.font = `${isActive ? 600 : 400} ${isActive ? 9 : 8}px 'Sora', sans-serif`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(node.label, node.x, node.y);
  }

  destroy() {
    if (this._rafId) cancelAnimationFrame(this._rafId);
    if (this._resizeObserver) this._resizeObserver.disconnect();
  }
}

window.FSMVisualizer = FSMVisualizer;
