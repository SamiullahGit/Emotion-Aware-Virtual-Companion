/**
 * app.js — Application Controller
 *
 * The top-level coordinator that:
 *   1. Checks backend health on startup
 *   2. Initialises WebcamManager and AvatarController
 *   3. Listens for `emotionDetected` events from the webcam
 *   4. Detects when emotion is stable for N seconds → triggers LLM response
 *   5. Manages the chat UI with typewriter animation
 *   6. Updates the status bar and emotion displays
 *   7. Handles settings (camera toggle, response frequency)
 *   8. Gracefully degrades when backend is unreachable (Demo Mode)
 *   9. Wires up Electron window controls via electronAPI
 *
 * Theory of Automata Project — Emotion-Aware Virtual Companion
 * Muhammad Ahmad (CMS 501395) · Sami Ullah (CMS 518157)
 */

'use strict';

// ===========================================================================
// Configuration
// ===========================================================================

/** Backend FastAPI server URL */
const API_BASE = 'http://127.0.0.1:8000';

/** Minimum gap between any two auto-responses (ms). */
const MIN_RESPONSE_GAP_MS = 5000;

/** Default auto-response interval (ms). */
const DEFAULT_RESPONSE_INTERVAL_MS = 4000;

/** Emotions that trigger immediate guidance on detection. */
const NEGATIVE_EMOTIONS = ['sad', 'angry', 'stressed'];

/** How long a negative emotion must persist before a follow-up tip (ms). */
const FOLLOWUP_STABLE_MS = 20000;

/** Minimum gap between follow-up suggestions (ms). */
const FOLLOWUP_INTERVAL_MS = 30000;

/** Typewriter character reveal speed (ms per character). */
const TYPEWRITER_SPEED_MS = 28;

/** Emoji mapping for each emotion. */
const EMOTION_EMOJIS = {
  happy:    '😊',
  sad:      '😢',
  angry:    '😠',
  stressed: '😰',
  neutral:  '😐',
};

/** All known emotion names (for CSS class management). */
const EMOTIONS = ['happy', 'sad', 'angry', 'stressed', 'neutral'];

// ===========================================================================
// AppController class
// ===========================================================================

class AppController {
  constructor() {
    this.webcam = null;
    this.avatar = null;
    this.fsmVisualizer = null;
    this.emotionTimeline = null;
    this.voiceEnabled = false;
    this._sessionStart = Date.now();
    this._detectionCount = 0;
    this._responseCount = 0;
    this._emotionCounts = { happy:0, sad:0, angry:0, stressed:0, neutral:0 };
    this._synth = window.speechSynthesis || null;

    // Voice recognition (speech-to-text)
    this._recognition = null;
    this._isListening = false;

    // Auto mood suggestion tracking
    this._lastAutoSuggestTs = 0;

    // State
    this.currentEmotion       = 'neutral';
    this.lastEmotion          = 'neutral';
    this.lastEmotionChangeTs  = performance.now();
    this.lastResponseTs       = 0;
    this.responseIntervalMs   = DEFAULT_RESPONSE_INTERVAL_MS;
    this.isWaitingForResponse = false;
    this.isDemoMode           = false;
    this.backendReachable     = false;
    this.cameraEnabled        = true;
    this._messageCount        = 1; // start at 1 for the static welcome msg

    // DOM cache
    this.dom = {};

    document.addEventListener('DOMContentLoaded', () => this.init());
  }

  // =========================================================================
  // Initialisation
  // =========================================================================

  init() {
    console.log('[App] Initialising Emotion-Aware Virtual Companion…');

    this._cacheDOM();
    this._bindEvents();

    // Initialise all components immediately — never block on network
    try {
      this.avatar = new AvatarController('aria-avatar');
    } catch (err) {
      console.warn('[App] Avatar failed to init:', err);
    }

    try {
      this.fsmVisualizer = new FSMVisualizer('fsm-canvas');
    } catch(e) { console.warn('[App] FSM init failed:', e); }

    try {
      this.emotionTimeline = new EmotionTimeline('timeline-canvas');
    } catch(e) { console.warn('[App] Timeline init failed:', e); }

    this._startSessionTimer();

    // Webcam manager ready immediately
    this.webcam = new WebcamManager({
      videoId:         'webcam-video',
      displayCanvasId: 'display-canvas',
      captureCanvasId: 'capture-canvas',
      apiBase:         API_BASE,
      captureWidth:    640,
      captureHeight:   480,
    });

    document.addEventListener('emotionDetected', (e) => this._onEmotionDetected(e.detail));
    document.addEventListener('webcamError',     (e) => this._onWebcamError(e.detail));

    // Init voice recognition
    this._initVoiceRecognition();

    this._startStatusLoop();

    // Health check runs in background — never blocks UI
    this._setStatus('connecting');
    this._checkHealth().then(() => {
      // Auto-start camera after backend confirmed ready
      if (this.cameraEnabled) this._startCamera();
    });

    console.log('[App] Initialisation complete.');
  }

  // =========================================================================
  // DOM helpers
  // =========================================================================

  _cacheDOM() {
    const $ = (id) => document.getElementById(id);

    this.dom = {
      // Status capsule
      statusCapsule:    $('status-capsule'),
      statusDot:        $('status-dot'),
      statusText:       $('status-text'),
      demoTag:          $('demo-tag'),

      // Emotion display
      emotionChip:      $('emotion-chip'),
      emotionEmoji:     $('emotion-emoji'),
      emotionLabel:     $('emotion-label'),
      confidenceFill:   $('confidence-fill'),
      confidenceValue:  $('confidence-value'),

      // Score bars
      scoreHappy:    $('score-happy'),
      scoreSad:      $('score-sad'),
      scoreAngry:    $('score-angry'),
      scoreStressed: $('score-stressed'),
      scoreNeutral:  $('score-neutral'),

      // Camera overlay
      cameraEnableOverlay: $('camera-enable-overlay'),
      cameraEnableBtn:     $('camera-enable-btn'),
      cameraEnableHint:    $('camera-enable-hint'),
      recordDot:           $('record-dot'),

      // Avatar extras
      auraRing:         $('aura-ring'),
      avatarLabel:      $('avatar-label'),
      avatarEmotionText: $('avatar-emotion-text'),

      // Chat
      chatContainer:    $('chat-container'),
      chatInput:        $('chat-input'),
      sendBtn:          $('send-btn'),
      msgCount:         $('msg-count'),

      // Thinking indicator
      thinkingIndicator: $('thinking-indicator'),

      // Settings
      settingsToggle:  $('settings-toggle'),
      settingsContent: $('settings-content'),
      cameraToggle:    $('camera-toggle'),
      responseFreq:    $('response-frequency'),
      freqDisplay:     $('freq-display'),

      // Bottom strip
      fpsValue:         $('fps-value'),
      bottomConfidence: $('bottom-confidence'),
      bottomFace:       $('bottom-face'),
      bottomMode:       $('bottom-mode'),

      // Window controls (Electron)
      wcMin:   $('wc-min'),
      wcMax:   $('wc-max'),
      wcClose: $('wc-close'),

      // Session stats
      statDetections: $('stat-detections'),
      statDominant:   $('stat-dominant'),
      statResponses:  $('stat-responses'),
      statsDuration:  $('stats-duration'),

      // New controls
      voiceBtn:       $('voice-btn'),
      micBtn:         $('mic-btn'),
      fsmCanvas:      $('fsm-canvas'),
      timelineCanvas: $('timeline-canvas'),
    };
  }

  _bindEvents() {
    // ---- Electron window controls ----
    if (window.electronAPI) {
      this.dom.wcMin?.addEventListener('click', () => window.electronAPI.minimize());
      this.dom.wcMax?.addEventListener('click', () => window.electronAPI.maximize());
      this.dom.wcClose?.addEventListener('click', () => window.electronAPI.close());

      window.electronAPI.onWindowStateChanged((state) => {
        // Could update maximize icon here if desired
        console.log('[App] Window state:', state);
      });
    }

    // ---- Send message ----
    this.dom.sendBtn?.addEventListener('click', () => this._sendUserMessage());
    this.dom.chatInput?.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        this._sendUserMessage();
      }
    });

    // ---- Settings toggle ----
    this.dom.settingsToggle?.addEventListener('click', () => {
      const content = this.dom.settingsContent;
      if (!content) return;
      const isOpen = !content.hidden;
      content.hidden = isOpen;
      this.dom.settingsToggle.setAttribute('aria-expanded', String(!isOpen));
    });

    // ---- Camera enable button ----
    this.dom.cameraEnableBtn?.addEventListener('click', async () => {
      this.dom.cameraEnableBtn.textContent = 'Starting…';
      this.dom.cameraEnableBtn.disabled = true;
      await this._startCamera();
    });

    // ---- Camera toggle ----
    this.dom.cameraToggle?.addEventListener('change', async (e) => {
      this.cameraEnabled = e.target.checked;
      if (this.cameraEnabled) {
        await this._startCamera();
      } else {
        this.webcam?.stop();
        if (this.dom.cameraEnableOverlay) {
          this.dom.cameraEnableOverlay.classList.remove('hidden');
        }
        if (this.dom.recordDot) {
          this.dom.recordDot.classList.remove('active');
        }
      }
    });

    // ---- Response frequency slider ----
    this.dom.responseFreq?.addEventListener('input', (e) => {
      const seconds = parseInt(e.target.value, 10);
      this.responseIntervalMs = seconds * 1000;
      if (this.dom.freqDisplay) this.dom.freqDisplay.textContent = `${seconds}s`;
    });

    // ---- Voice output toggle (speaker) ----
    this.dom.voiceBtn?.addEventListener('click', () => {
      this.voiceEnabled = !this.voiceEnabled;
      this.dom.voiceBtn.classList.toggle('active', this.voiceEnabled);
      if (!this.voiceEnabled && this._synth) this._synth.cancel();
    });

    // ---- Mic button (speech-to-text) ----
    this.dom.micBtn?.addEventListener('click', () => this._toggleListening());
  }

  // =========================================================================
  // Health check
  // =========================================================================

  async _checkHealth() {
    try {
      const res  = await fetch(`${API_BASE}/health`, { signal: AbortSignal.timeout(5000) });
      const data = await res.json();

      this.backendReachable = true;
      this.isDemoMode       = data.demo_mode;

      if (data.demo_mode) {
        this._setStatus('demo');
        if (this.dom.demoTag) this.dom.demoTag.hidden = false;
        if (this.dom.bottomMode) this.dom.bottomMode.textContent = 'DEMO';
      } else {
        this._setStatus('connected');
        if (this.dom.bottomMode) this.dom.bottomMode.textContent = 'FULL CNN';
      }

      console.log(`[App] Backend health ok — demo=${data.demo_mode} model=${data.model_loaded}`);

    } catch (err) {
      console.warn(`[App] Backend unreachable: ${err.message}`);
      this.backendReachable = false;
      this.isDemoMode       = true;

      this._setStatus('error');
      if (this.dom.demoTag) this.dom.demoTag.hidden = false;
      if (this.dom.bottomMode) this.dom.bottomMode.textContent = 'OFFLINE';

      this._addChatMessage(
        'Backend not reachable. Make sure the FastAPI server is running on port 8000. ' +
        'Running in demo mode — emotion analysis unavailable.',
        'neutral',
        false
      );
    }
  }

  // =========================================================================
  // Camera startup
  // =========================================================================

  async _startCamera() {
    try {
      await this.webcam.start();
      this.webcam.startDetection(500);

      // Hide enable overlay
      if (this.dom.cameraEnableOverlay) {
        this.dom.cameraEnableOverlay.classList.add('hidden');
      }
      // Show record dot
      if (this.dom.recordDot) {
        this.dom.recordDot.classList.add('active');
      }

    } catch (err) {
      console.error(`[App] Camera failed: ${err.message}`);

      if (this.dom.cameraEnableBtn) {
        this.dom.cameraEnableBtn.textContent = 'Retry';
        this.dom.cameraEnableBtn.disabled = false;
      }

      let hint = err.message;
      if (err.name === 'NotAllowedError' || err.name === 'PermissionDeniedError') {
        hint = 'Permission denied — allow camera in OS/browser settings then retry.';
      } else if (err.name === 'NotFoundError') {
        hint = 'No camera detected. Connect a webcam and retry.';
      } else if (err.name === 'NotReadableError') {
        hint = 'Camera busy — close other apps using it.';
      }

      if (this.dom.cameraEnableHint) {
        this.dom.cameraEnableHint.textContent = hint;
      }
    }
  }

  // =========================================================================
  // Voice recognition (speech-to-text input)
  // =========================================================================

  _initVoiceRecognition() {
    const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SR) {
      console.warn('[App] SpeechRecognition not supported in this browser.');
      if (this.dom.micBtn) {
        this.dom.micBtn.title = 'Voice input not supported here';
        this.dom.micBtn.disabled = true;
      }
      return;
    }

    this._recognition = new SR();
    this._recognition.continuous  = false;
    this._recognition.interimResults = false;
    this._recognition.lang = 'en-US';

    this._recognition.onstart = () => {
      this._isListening = true;
      this.dom.micBtn?.classList.add('listening');
      if (this.dom.chatInput) this.dom.chatInput.placeholder = 'Listening… speak now';
    };

    this._recognition.onresult = (e) => {
      const transcript = e.results[0]?.[0]?.transcript?.trim();
      if (transcript && this.dom.chatInput) {
        this.dom.chatInput.value = transcript;
        this._sendUserMessage();
      }
    };

    this._recognition.onerror = (e) => {
      console.warn('[App] Speech recognition error:', e.error);
      this._stopListening();
    };

    this._recognition.onend = () => {
      this._stopListening();
    };
  }

  _toggleListening() {
    if (!this._recognition) return;
    if (this._isListening) {
      this._recognition.stop();
      this._stopListening();
    } else {
      try {
        this._recognition.start();
      } catch (e) {
        console.warn('[App] Could not start recognition:', e);
      }
    }
  }

  _stopListening() {
    this._isListening = false;
    this.dom.micBtn?.classList.remove('listening');
    if (this.dom.chatInput) this.dom.chatInput.placeholder = 'Message Companion…';
  }

  // =========================================================================
  // Emotion detection handler
  // =========================================================================

  _onEmotionDetected(data) {
    const { emotion, confidence, all_scores, face_detected } = data;
    const now = performance.now();

    // Update FSM
    if (this.fsmVisualizer) this.fsmVisualizer.setState(emotion);

    // Update timeline
    if (this.emotionTimeline) this.emotionTimeline.addPoint(emotion);

    // Update face bbox on webcam
    if (this.webcam && data.face_bbox) {
      this.webcam.lastFaceBbox = data.face_bbox;
    } else if (this.webcam && !data.face_detected) {
      this.webcam.lastFaceBbox = null;
    }

    // Update session stats
    this._detectionCount++;
    this._emotionCounts[emotion] = (this._emotionCounts[emotion] || 0) + 1;
    if (this.dom.statDetections) this.dom.statDetections.textContent = this._detectionCount;
    const dominant = Object.entries(this._emotionCounts).sort((a,b)=>b[1]-a[1])[0]?.[0] || '—';
    if (this.dom.statDominant) this.dom.statDominant.textContent = dominant.charAt(0).toUpperCase() + dominant.slice(1);

    // Update bottom strip face indicator
    if (this.dom.bottomFace) {
      this.dom.bottomFace.textContent = face_detected ? 'YES' : 'NO';
    }

    // Update all emotion UI
    this._updateEmotionDisplay(emotion, confidence, all_scores, face_detected);

    // Emotion change → immediate guidance
    if (emotion !== this.lastEmotion) {
      this.lastEmotion         = emotion;
      this.lastEmotionChangeTs = now;
      this.currentEmotion      = emotion;

      if (this.avatar) this.avatar.setEmotion(emotion);
      this._applyEmotionClass(emotion);

      // Respond immediately when a significant emotion is detected
      const timeSinceLast = now - this.lastResponseTs;
      const shouldRespondNow =
        face_detected &&
        emotion !== 'neutral' &&
        timeSinceLast >= MIN_RESPONSE_GAP_MS &&
        !this.isWaitingForResponse &&
        this.backendReachable;

      if (shouldRespondNow) {
        this.lastResponseTs = now;
        // Auto-enable voice for negative emotion guidance
        if (NEGATIVE_EMOTIONS.includes(emotion)) {
          this.voiceEnabled = true;
          this.dom.voiceBtn?.classList.add('active');
        }
        this._requestLLMResponse(emotion, '');
      }

    } else {
      // Emotion is stable — check for follow-up tip on persistent negative emotion
      const stableMs          = now - this.lastEmotionChangeTs;
      const timeSinceLast     = now - this.lastResponseTs;
      const timeSinceFollowup = now - this._lastAutoSuggestTs;

      const shouldFollowUp =
        face_detected &&
        NEGATIVE_EMOTIONS.includes(emotion) &&
        stableMs          >= FOLLOWUP_STABLE_MS &&
        timeSinceLast     >= FOLLOWUP_INTERVAL_MS &&
        timeSinceFollowup >= FOLLOWUP_INTERVAL_MS &&
        !this.isWaitingForResponse &&
        this.backendReachable;

      if (shouldFollowUp) {
        this._lastAutoSuggestTs = now;
        this.lastResponseTs     = now;
        this.voiceEnabled = true;
        this.dom.voiceBtn?.classList.add('active');
        this._requestLLMResponse(emotion, '__followup__');
      }
    }
  }

  _onWebcamError(detail) {
    if (detail?.message?.includes('Backend') || detail?.message?.includes('fetch')) {
      if (this.backendReachable) {
        this.backendReachable = false;
        this._setStatus('error');
      }
    }
  }

  // =========================================================================
  // Emotion UI updates
  // =========================================================================

  _updateEmotionDisplay(emotion, confidence, all_scores, face_detected) {
    const emoji = EMOTION_EMOJIS[emotion] || '😐';
    const pct   = face_detected ? Math.round(confidence * 100) : 0;

    // Emotion chip
    if (this.dom.emotionEmoji) {
      this.dom.emotionEmoji.textContent = face_detected ? emoji : '👤';
    }
    if (this.dom.emotionLabel) {
      this.dom.emotionLabel.textContent = face_detected
        ? (emotion.charAt(0).toUpperCase() + emotion.slice(1))
        : 'No Face';
    }

    // Confidence bar
    if (this.dom.confidenceFill)  this.dom.confidenceFill.style.width = `${pct}%`;
    if (this.dom.confidenceValue) this.dom.confidenceValue.textContent = face_detected ? `${pct}%` : '—';

    // Per-emotion score bars
    if (all_scores) {
      const scoreMap = {
        happy:    this.dom.scoreHappy,
        sad:      this.dom.scoreSad,
        angry:    this.dom.scoreAngry,
        stressed: this.dom.scoreStressed,
        neutral:  this.dom.scoreNeutral,
      };
      for (const [em, el] of Object.entries(scoreMap)) {
        if (el) el.style.width = `${Math.round((all_scores[em] || 0) * 100)}%`;
      }
    }

    // Bottom strip
    if (this.dom.bottomConfidence) {
      this.dom.bottomConfidence.textContent = face_detected ? `${pct}%` : '—';
    }

    // Avatar emotion text
    if (this.dom.avatarEmotionText && face_detected) {
      this.dom.avatarEmotionText.textContent =
        emotion.charAt(0).toUpperCase() + emotion.slice(1);
    }
  }

  /**
   * Apply emotion CSS class to <html> so CSS vars update globally.
   */
  _applyEmotionClass(emotion) {
    const html = document.documentElement;
    EMOTIONS.forEach(em => html.classList.remove(`emotion-${em}`));
    html.classList.add(`emotion-${emotion}`);
  }

  // =========================================================================
  // LLM response
  // =========================================================================

  async _requestLLMResponse(emotion, userMessage) {
    if (this.isWaitingForResponse) return;

    this.isWaitingForResponse = true;
    this.lastResponseTs       = performance.now();

    if (this.dom.thinkingIndicator) this.dom.thinkingIndicator.hidden = false;

    try {
      const res = await fetch(`${API_BASE}/get-response`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ emotion, user_message: userMessage }),
        signal: AbortSignal.timeout(15000),
      });

      if (!res.ok) throw new Error(`HTTP ${res.status}`);

      const data = await res.json();
      this._addChatMessage(data.response, emotion, false);

    } catch (err) {
      console.error(`[App] LLM response error: ${err.message}`);
      if (userMessage) {
        this._addChatMessage(
          "I'm having trouble reaching my language module right now. " +
          "But I'm here — take your time.",
          emotion,
          false
        );
      }
    } finally {
      this.isWaitingForResponse = false;
      if (this.dom.thinkingIndicator) this.dom.thinkingIndicator.hidden = true;
    }
  }

  // =========================================================================
  // Chat
  // =========================================================================

  _sendUserMessage() {
    const text = this.dom.chatInput?.value.trim();
    if (!text) return;

    this._addChatMessage(text, this.currentEmotion, true);
    if (this.dom.chatInput) this.dom.chatInput.value = '';

    if (this.backendReachable) {
      this._requestLLMResponse(this.currentEmotion, text);
    } else {
      setTimeout(() => {
        this._addChatMessage(
          'The backend server is offline. Start it with: ' +
          'uvicorn main:app --reload --port 8000',
          'neutral',
          false
        );
      }, 500);
    }
  }

  /**
   * Append a chat message bubble to the conversation log.
   *
   * @param {string}  text    - Message text
   * @param {string}  emotion - Current emotion (for context)
   * @param {boolean} isUser  - true = user bubble, false = AI bubble
   */
  _addChatMessage(text, _emotion = 'neutral', isUser = false) {
    const container = this.dom.chatContainer;
    if (!container) return;

    const msgEl = document.createElement('div');
    msgEl.className = `chat-msg chat-msg--${isUser ? 'user' : 'ai'}`;

    const bubble = document.createElement('div');
    bubble.className = 'msg-bubble';

    const meta = document.createElement('div');
    meta.className = `msg-meta msg-meta--${isUser ? 'user' : 'ai'}`;

    const now = new Date();
    const timeStr = now.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
    meta.textContent = `${isUser ? 'You' : 'Companion'} · ${timeStr}`;

    msgEl.appendChild(bubble);
    msgEl.appendChild(meta);
    container.appendChild(msgEl);

    this._scrollChatToBottom();

    if (isUser) {
      bubble.textContent = text;
    } else {
      this._typewriterReveal(bubble, text);
    }

    // Speak AI responses if voice is enabled
    if (!isUser && this.voiceEnabled && this._synth && text) {
      this._synth.cancel();
      const utterance = new SpeechSynthesisUtterance(text);
      utterance.rate = 0.95;
      utterance.pitch = 1.05;
      utterance.volume = 0.9;
      // Pick a pleasant voice if available
      const voices = this._synth.getVoices();
      const preferred = voices.find(v => v.name.includes('Zira') || v.name.includes('Samantha') || v.lang === 'en-US');
      if (preferred) utterance.voice = preferred;
      this._synth.speak(utterance);
    }
    // Update response count
    if (!isUser) {
      this._responseCount++;
      if (this.dom.statResponses) this.dom.statResponses.textContent = this._responseCount;
    }

    // Update message count
    this._messageCount++;
    if (this.dom.msgCount) {
      this.dom.msgCount.textContent =
        `${this._messageCount} message${this._messageCount !== 1 ? 's' : ''}`;
    }
  }

  _typewriterReveal(element, text) {
    let index = 0;
    const cursor = document.createElement('span');
    cursor.className = 'typewriter-cursor';
    element.appendChild(cursor);

    const interval = setInterval(() => {
      if (index < text.length) {
        element.insertBefore(document.createTextNode(text[index]), cursor);
        index++;
        this._scrollChatToBottom();
      } else {
        clearInterval(interval);
        cursor.remove();
      }
    }, TYPEWRITER_SPEED_MS);
  }

  _scrollChatToBottom() {
    const c = this.dom.chatContainer;
    if (c) c.scrollTo({ top: c.scrollHeight, behavior: 'smooth' });
  }

  // =========================================================================
  // Status
  // =========================================================================

  _setStatus(state) {
    const dot     = this.dom.statusDot;
    const text    = this.dom.statusText;
    const capsule = this.dom.statusCapsule;

    if (dot)     dot.className = 'status-dot';
    if (capsule) {
      capsule.classList.remove('connected', 'demo', 'error', 'connecting');
    }

    const labels = {
      connecting: 'Connecting',
      connected:  'Connected',
      demo:       'Demo Mode',
      error:      'Offline',
    };

    if (text)    text.textContent = labels[state] || state;
    if (capsule && state !== 'connecting') {
      capsule.classList.add(state);
    }
  }

  _startSessionTimer() {
    setInterval(() => {
      const elapsed = Date.now() - this._sessionStart;
      const mins = Math.floor(elapsed / 60000);
      const secs = Math.floor((elapsed % 60000) / 1000);
      if (this.dom.statsDuration) {
        this.dom.statsDuration.textContent =
          String(mins).padStart(2,'0') + ':' + String(secs).padStart(2,'0');
      }
    }, 1000);
  }

  _startStatusLoop() {
    setInterval(() => {
      if (this.webcam && this.dom.fpsValue) {
        this.dom.fpsValue.textContent = this.webcam.fps || '—';
      }
    }, 1000);
  }
}

// ===========================================================================
// Bootstrap
// ===========================================================================

window._app = new AppController();
