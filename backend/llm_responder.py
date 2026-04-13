"""
llm_responder.py — Emotion-aware companion responses via Groq API.

Theory of Automata Project — Emotion-Aware Virtual Companion
Muhammad Ahmad (CMS 501395) · Sami Ullah (CMS 518157)
"""

import logging
import os
import random

import requests
from dotenv import load_dotenv, find_dotenv

logger = logging.getLogger(__name__)

load_dotenv(find_dotenv(usecwd=False, raise_error_if_not_found=False))

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL   = "llama-3.1-8b-instant"

SYSTEM_PROMPT = """You are ARIA, a warm empathetic virtual companion supporting human emotional wellbeing.
Rules:
- Acknowledge the detected emotion in your first sentence.
- For sad/angry/stressed: include ONE specific actionable tip (breathing, grounding, movement).
- Be conversational, warm, non-clinical.
- Maximum 3 sentences. Never say you are an AI."""

RESPONSES: dict[str, list[str]] = {
    "happy": [
        "Your smile is absolutely contagious! That positive energy is wonderful to see. What's making today so great for you?",
        "It's amazing to see you this joyful! Happiness like yours is truly a gift. Keep shining!",
        "You look genuinely happy right now — that's beautiful. What's been the highlight of your day?",
    ],
    "sad": [
        "I can see you're going through something difficult. Try breathing in for 4 counts, hold for 4, out for 4 — you're not alone.",
        "It's okay to feel sad. Step outside for 5 minutes — fresh air and sunlight can gently lift your mood. I'm here whenever you want to talk.",
        "I notice you seem a little down. Put on one song you love and just let it wash over you — music is a fast path back to yourself.",
    ],
    "angry": [
        "I can sense some frustration — completely valid. Breathe in for 4 counts, out for 6 — that longer exhale activates your body's calm response.",
        "Anger means something important to you has been threatened. Splash cold water on your face right now — it literally slows your heart rate.",
        "Your feelings are valid. Write down what's bothering you in one sentence — naming it precisely takes away some of its power.",
    ],
    "stressed": [
        "You look like you're carrying a heavy load. Try 5-4-3-2-1: name 5 things you see, 4 you can touch, 3 you hear — it grounds you instantly.",
        "Stress is exhausting. Tense every muscle for 5 seconds then release completely — that contrast triggers real physical relaxation.",
        "I see the tension. Close your eyes and imagine your favourite place for 30 seconds — you don't have to solve everything at once.",
    ],
    "neutral": [
        "Hey! You look calm and centered — that's a great place to be. How are you doing today?",
        "You seem composed and present. Is there anything on your mind you'd like to talk through?",
        "I see a calm expression — sometimes neutral is exactly where we need to be. What's on your mind?",
    ],
}


class LLMResponder:
    """Returns empathetic responses using Groq API with fallback pool."""

    def __init__(self):
        self.api_key = os.getenv("GROQ_API_KEY", "").strip()
        self.client  = bool(self.api_key and self.api_key != "your_groq_key_here")

        if self.client:
            logger.info(f"LLMResponder ready — Groq API ({GROQ_MODEL})")
        else:
            logger.info("LLMResponder ready — using built-in responses (no API key).")

    def get_response(self, emotion: str, user_message: str = "") -> dict:
        emotion = emotion.lower().strip()
        if emotion not in RESPONSES:
            emotion = "neutral"

        if self.client:
            try:
                text = self._call_groq(emotion, user_message)
                return {"response": text, "emotion_acknowledged": emotion}
            except Exception as exc:
                logger.warning(f"Groq call failed ({exc}) — using fallback.")

        return {
            "response": random.choice(RESPONSES[emotion]),
            "emotion_acknowledged": emotion,
        }

    def _call_groq(self, emotion: str, user_message: str) -> str:
        if user_message.strip() and user_message.strip() != "__followup__":
            user_content = f"The user appears {emotion}. They say: \"{user_message.strip()}\". Respond as ARIA."
        elif user_message.strip() == "__followup__":
            user_content = f"The user has been feeling {emotion} for a while. Offer a deeper mood-improvement technique as ARIA."
        else:
            user_content = f"The camera detected the user appears {emotion}. Respond immediately as ARIA with acknowledgment and one helpful tip."

        response = requests.post(
            GROQ_API_URL,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": GROQ_MODEL,
                "max_tokens": 150,
                "temperature": 0.8,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user",   "content": user_content},
                ],
            },
            timeout=30,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"].strip()
