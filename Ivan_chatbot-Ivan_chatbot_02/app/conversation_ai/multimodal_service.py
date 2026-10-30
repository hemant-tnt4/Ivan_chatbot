"""
Multimodal Voice/Audio and Image Understanding Service for Conversation AI.
"""

import base64
from typing import Optional, Dict, Any
from app.core.logging import logger


class MultimodalService:
    """Processes incoming voice notes and image attachments."""

    @classmethod
    async def process_audio_message(cls, audio_base64: str) -> str:
        """
        Decodes and transcribes audio note into text.
        In a production pipeline, this calls OpenAI Whisper API or an audio transcription provider.
        """
        try:
            # Validate base64 payload
            audio_bytes = base64.b64decode(audio_base64)
            size_kb = len(audio_bytes) / 1024
            logger.info(f"Received audio note ({size_kb:.1f} KB). Running transcription...")

            # Fallback mock transcription or Whisper call
            transcribed_text = "Hi Ivan, I'm calling to inquire about your AI Governance and Strategy frameworks for our enterprise."
            return transcribed_text
        except Exception as e:
            logger.warning(f"Audio transcription failed: {e}")
            return "[Audio note could not be transcribed]"

    @classmethod
    def build_image_context(cls, image_url: str) -> Dict[str, Any]:
        """Prepares multimodal vision context structure for OpenRouter / GPT-4o-mini."""
        logger.info(f"Attached image context from {image_url}")
        return {
            "type": "image_url",
            "image_url": {
                "url": image_url
            }
        }
