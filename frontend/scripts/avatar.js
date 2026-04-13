/**
 * avatar.js — SVG Avatar Controller (ARIA)
 *
 * Manages all animations and morphing of the inline SVG avatar:
 *   - Smooth emotion-driven facial expression changes
 *   - Continuous breathing / floating animation
 *   - Autonomous blinking
 *   - Glow ring color transitions matching current emotion
 *
 * The SVG element IDs referenced here must match those in index.html:
 *   #aria-avatar, #avatar-face, #left-eye, #right-eye,
 *   #left-brow, #right-brow, #mouth, #blush-left, #blush-right, #glow-ring
 *
 * Theory of Automata Project — Emotion-Aware Virtual Companion
 */

'use strict';

class AvatarController {
  /**
   * @param {string} [svgId='aria-avatar'] - ID of the root SVG element
   */
  constructor(svgId = 'aria-avatar') {
    // -----------------------------------------------------------------------
    // Select all SVG elements we will animate
    // -----------------------------------------------------------------------
    this.svg        = document.getElementById(svgId);
    this.avatarFace = document.getElementById('avatar-face');
    this.leftEye    = document.getElementById('left-eye');
    this.rightEye   = document.getElementById('right-eye');
    this.leftBrow   = document.getElementById('left-brow');
    this.rightBrow  = document.getElementById('right-brow');
    this.mouth      = document.getElementById('mouth');
    this.blushLeft  = document.getElementById('blush-left');
    this.blushRight = document.getElementById('blush-right');
    this.glowRing   = document.getElementById('glow-ring');

    // Also grab the left/right eye GROUPS (for scale transforms)
    this.leftEyeGroup  = document.getElementById('left-eye-group');
    this.rightEyeGroup = document.getElementById('right-eye-group');

    // -----------------------------------------------------------------------
    // State
    // -----------------------------------------------------------------------
    this.currentEmotion = 'neutral';
    this.isBlinking = false;
    this._blinkTimeoutId = null;
    this._breathAnimId = null;

    // -----------------------------------------------------------------------
    // Emotion definitions — SVG attribute targets per emotion
    // -----------------------------------------------------------------------
    this.emotionConfig = {
      neutral: {
        // Gentle smile — default state
        mouthPath:    'M 160,230 Q 200,255 240,230',
        leftBrow:     'M 140,148 Q 163,140 178,145',
        rightBrow:    'M 222,145 Q 237,140 260,148',
        eyeScaleY:    1.0,            // full open
        blushOpacity: 0,
        glowColor:    '#00F5FF',
        glowOpacity:  0.7,
        faceTint:     null,
      },
      happy: {
        // Raised cheeks, curved smile, rosy blush, slightly squinting eyes
        mouthPath:    'M 155,225 Q 200,268 245,225',
        leftBrow:     'M 138,144 Q 163,136 180,142',
        rightBrow:    'M 220,142 Q 237,136 262,144',
        eyeScaleY:    0.72,           // squinting
        blushOpacity: 0.55,
        glowColor:    '#FFD700',
        glowOpacity:  0.9,
        faceTint:     null,
      },
      sad: {
        // Down-turned mouth, inner brows raised creating a worried look
        mouthPath:    'M 158,245 Q 200,218 242,245',
        leftBrow:     'M 140,140 Q 155,150 178,148',   // inner raised, outer lowered
        rightBrow:    'M 222,148 Q 245,150 260,140',
        eyeScaleY:    0.88,           // heavy-lidded
        blushOpacity: 0,
        glowColor:    '#4A90E2',
        glowOpacity:  0.6,
        faceTint:     null,
      },
      angry: {
        // Slight frown, brows furrowed together and downward on inner side
        mouthPath:    'M 160,238 Q 200,228 240,238',
        leftBrow:     'M 140,152 Q 163,145 178,150',   // angled down-inward
        rightBrow:    'M 222,150 Q 237,145 260,152',
        eyeScaleY:    0.78,           // narrowed/glaring
        blushOpacity: 0,
        glowColor:    '#FF4444',
        glowOpacity:  0.85,
        faceTint:     null,
      },
      stressed: {
        // Open/tense mouth, high eyebrows, wide eyes
        mouthPath:    'M 162,232 Q 200,248 238,232',
        leftBrow:     'M 138,142 Q 163,132 180,138',   // high / arched
        rightBrow:    'M 220,138 Q 237,132 262,142',
        eyeScaleY:    1.15,           // wide / alarmed
        blushOpacity: 0,
        glowColor:    '#FF8C00',
        glowOpacity:  0.85,
        faceTint:     null,
      },
    };

    // -----------------------------------------------------------------------
    // Start autonomous behaviours
    // -----------------------------------------------------------------------
    this.startBreathing();
    this.scheduleBlink();

    // Set initial emotion silently (no animation on first load)
    this._applyEmotion('neutral', false);

    console.log('[AvatarController] Initialised successfully.');
  }

  // =========================================================================
  // Public API
  // =========================================================================

  /**
   * Smoothly transition the avatar to express the given emotion.
   * Uses a fade-out → morph → fade-in cycle for a polished look.
   *
   * @param {string} emotion - One of: angry | stressed | happy | neutral | sad
   */
  setEmotion(emotion) {
    const validEmotions = new Set(['angry', 'stressed', 'happy', 'neutral', 'sad']);
    const target = validEmotions.has(emotion) ? emotion : 'neutral';

    // Skip if already showing this emotion
    if (target === this.currentEmotion) return;

    this.currentEmotion = target;

    // ---- Phase 1: Fade out (150ms) ----------------------------------------
    this.svg.style.transition = 'opacity 0.15s ease';
    this.svg.style.opacity = '0';

    // ---- Phase 2: Morph SVG attributes (happens while invisible) ----------
    setTimeout(() => {
      this._applyEmotion(target, true);

      // ---- Phase 3: Fade back in (150ms) ----------------------------------
      this.svg.style.opacity = '1';

      // Update the emotion label below the avatar
      const labelEl = document.getElementById('avatar-emotion-label');
      if (labelEl) {
        labelEl.textContent = target.toUpperCase();
        labelEl.style.color = this.emotionConfig[target].glowColor;
        labelEl.style.textShadow = `0 0 10px ${this.emotionConfig[target].glowColor}`;
      }
    }, 150);
  }

  // =========================================================================
  // Breathing animation
  // =========================================================================

  /**
   * Start a subtle scale-based breathing animation using requestAnimationFrame.
   * The SVG gently expands and contracts on a ~4-second cycle.
   */
  startBreathing() {
    // We use CSS animation defined in main.css (@keyframes breathe) rather
    // than rAF for better performance, so this method is intentionally light.
    // The rAF loop below adds a subtle additional micro-movement.
    let t = 0;
    const loop = (timestamp) => {
      t = timestamp / 4000; // period ~4 seconds
      // Subtle vertical drift (+/- 1px) in addition to CSS float animation
      const drift = Math.sin(t * Math.PI * 2) * 0.5;
      if (this.svg) {
        this.svg.style.transform = `translateY(${drift}px)`;
      }
      this._breathAnimId = requestAnimationFrame(loop);
    };
    this._breathAnimId = requestAnimationFrame(loop);
  }

  /**
   * Stop the breathing animation (call when component is destroyed).
   */
  stopBreathing() {
    if (this._breathAnimId) {
      cancelAnimationFrame(this._breathAnimId);
      this._breathAnimId = null;
    }
  }

  // =========================================================================
  // Blinking
  // =========================================================================

  /**
   * Schedule the next autonomous blink.
   * Blinks occur randomly every 3–6 seconds to feel lifelike.
   */
  scheduleBlink() {
    // Random interval between 3000ms and 6000ms
    const delay = 3000 + Math.random() * 3000;
    this._blinkTimeoutId = setTimeout(() => {
      this.blink();
      this.scheduleBlink(); // schedule next blink after this one
    }, delay);
  }

  /**
   * Perform a single blink: rapidly close and reopen the eyes.
   * Uses SVG transform on the eye groups.
   */
  blink() {
    if (this.isBlinking) return;
    this.isBlinking = true;

    const closeEyes = () => {
      // Scale Y to 0.08 (almost closed) around the eye center Y=174
      const closeTransform = 'scaleY(0.08)';
      if (this.leftEyeGroup) {
        this.leftEyeGroup.style.transform = closeTransform;
        this.leftEyeGroup.style.transformOrigin = '163px 174px';
      }
      if (this.rightEyeGroup) {
        this.rightEyeGroup.style.transform = closeTransform;
        this.rightEyeGroup.style.transformOrigin = '237px 174px';
      }
    };

    const openEyes = () => {
      const config = this.emotionConfig[this.currentEmotion];
      const scaleY = config ? config.eyeScaleY : 1.0;
      const openTransform = `scaleY(${scaleY})`;
      if (this.leftEyeGroup) {
        this.leftEyeGroup.style.transform = openTransform;
        this.leftEyeGroup.style.transformOrigin = '163px 174px';
      }
      if (this.rightEyeGroup) {
        this.rightEyeGroup.style.transform = openTransform;
        this.rightEyeGroup.style.transformOrigin = '237px 174px';
      }
      this.isBlinking = false;
    };

    // Add smooth transition for blink
    const setTransition = (val) => {
      if (this.leftEyeGroup)  this.leftEyeGroup.style.transition  = `transform ${val}`;
      if (this.rightEyeGroup) this.rightEyeGroup.style.transition = `transform ${val}`;
    };

    // Close quickly (80ms), hold briefly, open slowly (120ms)
    setTransition('80ms ease-in');
    closeEyes();

    setTimeout(() => {
      setTransition('120ms ease-out');
      openEyes();
    }, 100);
  }

  // =========================================================================
  // Private helpers
  // =========================================================================

  /**
   * Apply the SVG attributes for the given emotion.
   *
   * @param {string} emotion
   * @param {boolean} animated - Whether to use CSS transitions for the morph
   */
  _applyEmotion(emotion, animated) {
    const config = this.emotionConfig[emotion];
    if (!config) return;

    // -- Transition timing for SVG attribute interpolation ------------------
    // SVG CSS transitions work for presentation attributes we set via .style
    const transitionStr = animated ? 'all 0.3s ease' : 'none';
    const applyTransition = (el) => {
      if (el) el.style.transition = transitionStr;
    };

    [this.mouth, this.leftBrow, this.rightBrow,
     this.blushLeft, this.blushRight, this.glowRing].forEach(applyTransition);

    // -- Mouth path ----------------------------------------------------------
    if (this.mouth) {
      this.mouth.setAttribute('d', config.mouthPath);
    }

    // -- Eyebrows ------------------------------------------------------------
    if (this.leftBrow)  this.leftBrow.setAttribute('d',  config.leftBrow);
    if (this.rightBrow) this.rightBrow.setAttribute('d', config.rightBrow);

    // -- Eye scaling (open/squint/wide) via transform on groups --------------
    const eyeTransform = `scaleY(${config.eyeScaleY})`;
    if (this.leftEyeGroup) {
      this.leftEyeGroup.style.transition  = animated ? 'transform 0.3s ease' : 'none';
      this.leftEyeGroup.style.transform   = eyeTransform;
      this.leftEyeGroup.style.transformOrigin = '163px 174px';
    }
    if (this.rightEyeGroup) {
      this.rightEyeGroup.style.transition  = animated ? 'transform 0.3s ease' : 'none';
      this.rightEyeGroup.style.transform   = eyeTransform;
      this.rightEyeGroup.style.transformOrigin = '237px 174px';
    }

    // -- Blush opacity -------------------------------------------------------
    if (this.blushLeft)  this.blushLeft.style.opacity  = config.blushOpacity;
    if (this.blushRight) this.blushRight.style.opacity = config.blushOpacity;

    // -- Glow ring color & opacity -------------------------------------------
    if (this.glowRing) {
      this.glowRing.setAttribute('stroke', config.glowColor);
      this.glowRing.style.opacity = config.glowOpacity;
    }

    // -- SVG drop-shadow class -----------------------------------------------
    if (this.svg) {
      // Remove all emotion classes then add the current one
      ['happy', 'sad', 'angry', 'stressed', 'neutral'].forEach(em => {
        this.svg.classList.remove(`emotion-${em}`);
      });
      this.svg.classList.add(`emotion-${emotion}`);
    }

    // -- Update mouth stroke color to match emotion glow --------------------
    if (this.mouth) {
      this.mouth.setAttribute('stroke', config.glowColor);
    }
    if (this.leftBrow) {
      this.leftBrow.setAttribute('stroke', config.glowColor);
    }
    if (this.rightBrow) {
      this.rightBrow.setAttribute('stroke', config.glowColor);
    }
    if (this.leftEye) {
      this.leftEye.setAttribute('fill', config.glowColor);
    }
    if (this.rightEye) {
      this.rightEye.setAttribute('fill', config.glowColor);
    }
  }
}

// Export to global scope so app.js can instantiate it
window.AvatarController = AvatarController;
