/**
 * webcam.js — Webcam Manager
 *
 * Handles all camera interactions:
 *   - Requesting camera permission and streaming to a <video> element
 *   - Rendering frames to the visible <canvas> for display
 *   - Capturing frames to a hidden <canvas> as base64 JPEGs
 *   - POSTing frames to the /detect-emotion backend at a set interval
 *   - Tracking and exposing actual FPS
 *   - Emitting custom `emotionDetected` events for app.js to consume
 *
 * Events emitted on `document`:
 *   emotionDetected  — detail: { emotion, confidence, all_scores, face_detected }
 *   webcamError      — detail: { message }
 *
 * Theory of Automata Project — Emotion-Aware Virtual Companion
 */

'use strict';

class WebcamManager {
  /**
   * @param {object} options
   * @param {string}  options.videoId        - ID of the hidden <video> element
   * @param {string}  options.displayCanvasId - ID of the visible display canvas
   * @param {string}  options.captureCanvasId - ID of the hidden capture canvas
   * @param {string}  options.apiBase        - Backend base URL (e.g. 'http://localhost:8000')
   * @param {number}  [options.captureWidth=640]
   * @param {number}  [options.captureHeight=480]
   */
  constructor({
    videoId         = 'webcam-video',
    displayCanvasId = 'display-canvas',
    captureCanvasId = 'capture-canvas',
    apiBase         = 'http://localhost:8000',
    captureWidth    = 640,
    captureHeight   = 480,
  } = {}) {
    // DOM elements
    this.video          = document.getElementById(videoId);
    this.displayCanvas  = document.getElementById(displayCanvasId);
    this.captureCanvas  = document.getElementById(captureCanvasId);
    this.displayCtx     = this.displayCanvas?.getContext('2d');
    this.captureCtx     = this.captureCanvas?.getContext('2d');

    // Configuration
    this.apiBase       = apiBase;
    this.captureWidth  = captureWidth;
    this.captureHeight = captureHeight;

    // State
    this.stream          = null;      // MediaStream from getUserMedia
    this.detectionTimer  = null;      // setInterval handle
    this.renderTimer     = null;      // requestAnimationFrame handle
    this.isRunning       = false;
    this.isDetecting     = false;
    this.lastDetectionTs = 0;         // timestamp of last API call

    // FPS tracking
    this._fpsFrameCount  = 0;
    this._fpsLastTime    = performance.now();
    this.fps             = 0;

    // Request tracking (prevent overlapping API calls)
    this._requestInFlight = false;

    // Face bounding box (set by app.js from API response)
    this.lastFaceBbox = null; // {x, y, w, h} as fractions

    // Set hidden canvas dimensions
    if (this.captureCanvas) {
      this.captureCanvas.width  = captureWidth;
      this.captureCanvas.height = captureHeight;
    }
  }

  // =========================================================================
  // Camera control
  // =========================================================================

  /**
   * Request camera access and start streaming.
   * Resolves when the stream is active; rejects on permission denial.
   *
   * @returns {Promise<void>}
   */
  async start() {
    if (this.isRunning) {
      console.warn('[WebcamManager] Already running.');
      return;
    }

    try {
      // Request camera with ideal resolution
      this.stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width:  { ideal: this.captureWidth  },
          height: { ideal: this.captureHeight },
          facingMode: 'user',             // front camera preferred
          frameRate: { ideal: 30 },
        },
        audio: false,
      });

      // Pipe stream into hidden video element
      this.video.srcObject = this.stream;

      // Wait for the video to be ready to play
      await new Promise((resolve, reject) => {
        this.video.onloadedmetadata = resolve;
        this.video.onerror = reject;
      });

      await this.video.play();

      // Size display canvas to match video
      const { videoWidth: vw, videoHeight: vh } = this.video;
      this.displayCanvas.width  = vw;
      this.displayCanvas.height = vh;

      this.isRunning = true;

      // Start rendering loop
      this._startRenderLoop();

      console.log(`[WebcamManager] Camera started: ${vw}×${vh}`);

    } catch (err) {
      const msg = this._describeError(err);
      console.error(`[WebcamManager] Failed to start camera: ${msg}`);
      this._emitEvent('webcamError', { message: msg });
      throw err;
    }
  }

  /**
   * Stop camera, clear intervals, release media tracks.
   */
  stop() {
    this.stopDetection();
    this._stopRenderLoop();

    if (this.stream) {
      this.stream.getTracks().forEach(track => track.stop());
      this.stream = null;
    }

    if (this.video) {
      this.video.srcObject = null;
    }

    this.isRunning = false;
    console.log('[WebcamManager] Camera stopped.');
  }

  // =========================================================================
  // Frame capture
  // =========================================================================

  /**
   * Capture the current video frame to the hidden canvas and return
   * a base64-encoded JPEG string.
   *
   * @param {number} [quality=0.85] - JPEG quality (0–1)
   * @returns {string|null} base64 JPEG, or null if camera isn't ready
   */
  captureFrame(quality = 0.85) {
    if (!this.isRunning || !this.video || this.video.readyState < 2) return null;

    const ctx = this.captureCtx;
    if (!ctx) return null;

    // Draw the current video frame onto the hidden capture canvas
    ctx.drawImage(this.video, 0, 0, this.captureWidth, this.captureHeight);

    // Export as JPEG base64
    return this.captureCanvas.toDataURL('image/jpeg', quality);
  }

  // =========================================================================
  // Emotion detection loop
  // =========================================================================

  /**
   * Start automatic emotion detection at the specified interval.
   *
   * @param {number} [intervalMs=500] - How often to send a frame to the API
   */
  startDetection(intervalMs = 500) {
    if (this.isDetecting) return;
    this.isDetecting = true;

    console.log(`[WebcamManager] Starting detection every ${intervalMs}ms`);

    this.detectionTimer = setInterval(async () => {
      // Skip if a request is already in-flight (prevents queue buildup)
      if (this._requestInFlight) return;
      if (!this.isRunning) return;

      const frame = this.captureFrame();
      if (!frame) return;

      await this._sendFrameToAPI(frame);
    }, intervalMs);
  }

  /**
   * Stop the detection loop.
   */
  stopDetection() {
    if (this.detectionTimer) {
      clearInterval(this.detectionTimer);
      this.detectionTimer = null;
    }
    this.isDetecting = false;
  }

  // =========================================================================
  // Private: render loop (draws video to display canvas each frame)
  // =========================================================================

  _startRenderLoop() {
    const render = (timestamp) => {
      if (!this.isRunning) return;

      // Draw video frame to the visible display canvas
      if (this.displayCtx && this.video.readyState >= 2) {
        const dw = this.displayCanvas.width;
        const dh = this.displayCanvas.height;

        // Mirror horizontally (selfie camera feel)
        this.displayCtx.save();
        this.displayCtx.translate(dw, 0);
        this.displayCtx.scale(-1, 1);
        this.displayCtx.drawImage(this.video, 0, 0, dw, dh);
        this.displayCtx.restore();

        // Draw face bounding box overlay
        if (this.lastFaceBbox) {
          const { x, y, w, h } = this.lastFaceBbox;
          const dw = this.displayCanvas.width;
          const dh = this.displayCanvas.height;
          // Mirror x coordinate (canvas is flipped)
          const bx = (1 - x - w) * dw;
          const by = y * dh;
          const bw = w * dw;
          const bh = h * dh;

          // Get current emotion color from CSS variable
          const style = getComputedStyle(document.documentElement);
          const emotionColor = style.getPropertyValue('--emotion-color').trim() || '#8B5CF6';

          // Outer glow
          this.displayCtx.shadowColor = emotionColor;
          this.displayCtx.shadowBlur = 12;
          this.displayCtx.strokeStyle = emotionColor;
          this.displayCtx.lineWidth = 2;
          this.displayCtx.strokeRect(bx, by, bw, bh);
          this.displayCtx.shadowBlur = 0;

          // Corner brackets (top-left, top-right, bottom-left, bottom-right)
          const cs = 12; // corner size
          this.displayCtx.strokeStyle = '#ffffff';
          this.displayCtx.lineWidth = 2.5;
          [[bx,by,1,1],[bx+bw,by,-1,1],[bx,by+bh,1,-1],[bx+bw,by+bh,-1,-1]].forEach(([cx,cy,dx,dy]) => {
            this.displayCtx.beginPath();
            this.displayCtx.moveTo(cx + dx*cs, cy);
            this.displayCtx.lineTo(cx, cy);
            this.displayCtx.lineTo(cx, cy + dy*cs);
            this.displayCtx.stroke();
          });
        }
      }

      // FPS calculation
      this._fpsFrameCount++;
      const elapsed = timestamp - this._fpsLastTime;
      if (elapsed >= 1000) {
        this.fps = Math.round((this._fpsFrameCount * 1000) / elapsed);
        this._fpsFrameCount = 0;
        this._fpsLastTime = timestamp;
      }

      this.renderTimer = requestAnimationFrame(render);
    };

    this.renderTimer = requestAnimationFrame(render);
  }

  _stopRenderLoop() {
    if (this.renderTimer) {
      cancelAnimationFrame(this.renderTimer);
      this.renderTimer = null;
    }
  }

  // =========================================================================
  // Private: API communication
  // =========================================================================

  /**
   * POST a base64 JPEG frame to the backend /detect-emotion endpoint.
   * On success, emits an `emotionDetected` event with the result.
   *
   * @param {string} base64Frame
   */
  async _sendFrameToAPI(base64Frame) {
    this._requestInFlight = true;
    this.lastDetectionTs = performance.now();

    try {
      const response = await fetch(`${this.apiBase}/detect-emotion`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image: base64Frame }),

        // Abort if the request takes longer than 5 seconds
        signal: AbortSignal.timeout(5000),
      });

      if (!response.ok) {
        throw new Error(`HTTP ${response.status}: ${response.statusText}`);
      }

      const data = await response.json();

      // Emit custom event for app.js to consume
      this._emitEvent('emotionDetected', data);

    } catch (err) {
      // Don't spam the console — only log every 10th error
      if (Math.random() < 0.1) {
        console.warn(`[WebcamManager] Detection API error: ${err.message}`);
      }
      // Emit an error event so the UI can show appropriate feedback
      this._emitEvent('webcamError', { message: err.message });

    } finally {
      this._requestInFlight = false;
    }
  }

  // =========================================================================
  // Private: event helpers
  // =========================================================================

  /**
   * Dispatch a CustomEvent on the document so any component can listen.
   *
   * @param {string} eventName
   * @param {object} detail
   */
  _emitEvent(eventName, detail) {
    document.dispatchEvent(new CustomEvent(eventName, { detail, bubbles: false }));
  }

  /**
   * Produce a human-readable error message from a getUserMedia error.
   *
   * @param {Error} err
   * @returns {string}
   */
  _describeError(err) {
    if (!err) return 'Unknown camera error.';
    if (err.name === 'NotAllowedError' || err.name === 'PermissionDeniedError') {
      return 'Camera permission denied. Please allow camera access and refresh.';
    }
    if (err.name === 'NotFoundError' || err.name === 'DevicesNotFoundError') {
      return 'No camera found. Please connect a webcam and refresh.';
    }
    if (err.name === 'NotReadableError' || err.name === 'TrackStartError') {
      return 'Camera is in use by another application.';
    }
    if (err.name === 'OverconstrainedError') {
      return 'Camera does not support the requested constraints.';
    }
    return err.message || 'Camera error.';
  }
}

// Export to global scope
window.WebcamManager = WebcamManager;
