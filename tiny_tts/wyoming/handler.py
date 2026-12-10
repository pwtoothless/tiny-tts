"""Wyoming protocol event handler for TinyTTS."""

import asyncio
import logging
from typing import Optional

from sentence_stream import SentenceBoundaryDetector
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.error import Error
from wyoming.event import Event
from wyoming.info import Attribution, Describe, Info, TtsProgram, TtsVoice
from wyoming.server import AsyncEventHandler
from wyoming.tts import (
    Synthesize,
    SynthesizeChunk,
    SynthesizeStart,
    SynthesizeStop,
    SynthesizeStopped,
)

from tiny_tts.utils.config import SAMPLING_RATE, SPK2ID
from tiny_tts.wyoming.audio import chunk_pcm, float32_to_pcm16

logger = logging.getLogger(__name__)

DEFAULT_VOICE_NAME = "tinytts-male"
TINYTTS_ATTRIBUTION_URL = "https://github.com/tronghieuit/tiny-tts"


def build_wyoming_info(version: str = "0.1.0") -> Info:
    """Build the Wyoming Info payload describing TinyTTS capabilities."""
    attribution = Attribution(name="TinyTTS", url=TINYTTS_ATTRIBUTION_URL)
    return Info(
        tts=[
            TtsProgram(
                name="tinytts",
                description="Ultra-lightweight English Text-to-Speech (ONNX)",
                attribution=attribution,
                installed=True,
                version=version,
                supports_synthesize_streaming=True,
                voices=[
                    TtsVoice(
                        name=DEFAULT_VOICE_NAME,
                        description="TinyTTS Male (English)",
                        attribution=attribution,
                        installed=True,
                        version=version,
                        languages=["en_US", "en"],
                    )
                ],
            )
        ]
    )


def _resolve_speaker(voice_name: Optional[str]) -> str:
    """Map an incoming Wyoming voice name to a TinyTTS speaker key."""
    if voice_name:
        upper = voice_name.strip().upper()
        if upper in SPK2ID:
            return upper
    return next(iter(SPK2ID.keys()), "MALE")


class TinyTTSEventHandler(AsyncEventHandler):
    """Handles Wyoming TTS events (Describe, Synthesize, and streaming synthesis)."""

    def __init__(
        self,
        wyoming_info: Info,
        engine,
        engine_lock: asyncio.Lock,
        *args,
        output_sr: Optional[int] = None,
        speed: float = 1.0,
        noise_scale: float = 0.667,
        noise_scale_w: float = 0.8,
        samples_per_chunk: int = 1024,
        pad_end_ms: int = 400,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.wyoming_info = wyoming_info
        self.engine = engine
        self.engine_lock = engine_lock
        self.output_sr = output_sr
        self.speed = speed
        self.noise_scale = noise_scale
        self.noise_scale_w = noise_scale_w
        self.samples_per_chunk = samples_per_chunk
        self.pad_end_ms = max(0, pad_end_ms)

        self._is_streaming = False
        self._streaming_audio_started = False
        self._streaming_voice: Optional[str] = None
        self._sentence_detector: Optional[SentenceBoundaryDetector] = None

    @property
    def _effective_rate(self) -> int:
        return self.output_sr if self.output_sr is not None else SAMPLING_RATE

    def _reset_streaming(self) -> None:
        self._is_streaming = False
        self._streaming_audio_started = False
        self._streaming_voice = None
        self._sentence_detector = None

    async def _synthesize_sentence(self, text: str, speaker: str) -> tuple[bytes, int]:
        """Run ONNX synthesis in a worker thread under the shared engine lock."""
        length_scale = 1.0 / max(0.1, self.speed)
        async with self.engine_lock:
            audio_np, sample_rate = await asyncio.to_thread(
                self.engine.synthesize,
                text,
                speaker=speaker,
                noise_scale=self.noise_scale,
                noise_scale_w=self.noise_scale_w,
                length_scale=length_scale,
                output_sr=self.output_sr,
            )
        return float32_to_pcm16(audio_np), sample_rate

    async def _emit_sentence_audio(
        self,
        text: str,
        speaker: str,
        audio_started: bool,
    ) -> tuple[bool, int]:
        """Synthesize a sentence and emit AudioStart (if needed) + AudioChunk events."""
        cleaned = text.strip()
        if not cleaned:
            return audio_started, 0

        pcm_bytes, sample_rate = await self._synthesize_sentence(cleaned, speaker)
        duration_s = len(pcm_bytes) / (2 * sample_rate) if sample_rate else 0.0
        logger.info(
            "Synthesized %d chars -> %d bytes (%.2fs @ %dHz): %r",
            len(cleaned),
            len(pcm_bytes),
            duration_s,
            sample_rate,
            cleaned[:80],
        )
        if not audio_started:
            await self.write_event(
                AudioStart(rate=sample_rate, width=2, channels=1).event()
            )
            audio_started = True

        for chunk in chunk_pcm(
            pcm_bytes,
            samples_per_chunk=self.samples_per_chunk,
            sample_width=2,
            channels=1,
        ):
            await self.write_event(
                AudioChunk(
                    rate=sample_rate,
                    width=2,
                    channels=1,
                    audio=chunk,
                ).event()
            )
        return audio_started, len(pcm_bytes)

    async def _emit_trailing_silence(self, sample_rate: int) -> int:
        """Emit trailing silence so playback devices do not clip the final word."""
        if self.pad_end_ms <= 0:
            return 0
        num_samples = int(sample_rate * (self.pad_end_ms / 1000.0))
        if num_samples <= 0:
            return 0
        silence_bytes = b"\x00" * (num_samples * 2)
        for chunk in chunk_pcm(
            silence_bytes,
            samples_per_chunk=self.samples_per_chunk,
            sample_width=2,
            channels=1,
        ):
            await self.write_event(
                AudioChunk(
                    rate=sample_rate,
                    width=2,
                    channels=1,
                    audio=chunk,
                ).event()
            )
        return len(silence_bytes)

    async def handle_event(self, event: Event) -> bool:
        if Describe.is_type(event.type):
            logger.info("Describe request received")
            await self.write_event(self.wyoming_info.event())
            return True

        try:
            if Synthesize.is_type(event.type):
                if self._is_streaming:
                    self._reset_streaming()

                synthesize = Synthesize.from_event(event)
                voice_name = synthesize.voice.name if synthesize.voice else None
                speaker = _resolve_speaker(voice_name)
                logger.info(
                    "Synthesize request (voice=%s -> speaker=%s, %d chars): %r",
                    voice_name,
                    speaker,
                    len(synthesize.text or ""),
                    (synthesize.text or "")[:120],
                )

                detector = SentenceBoundaryDetector()
                sentences = list(detector.add_chunk(synthesize.text or ""))
                remainder = detector.finish()
                if remainder:
                    sentences.append(remainder)

                audio_started = False
                total_bytes = 0
                for sentence in sentences:
                    audio_started, sent_bytes = await self._emit_sentence_audio(
                        sentence, speaker, audio_started
                    )
                    total_bytes += sent_bytes

                if not audio_started:
                    await self.write_event(
                        AudioStart(rate=self._effective_rate, width=2, channels=1).event()
                    )
                else:
                    total_bytes += await self._emit_trailing_silence(self._effective_rate)
                await self.write_event(AudioStop().event())
                logger.info(
                    "Synthesize completed (%d sentences, %d total bytes, AudioStop sent)",
                    len(sentences),
                    total_bytes,
                )
                return True

            if SynthesizeStart.is_type(event.type):
                start = SynthesizeStart.from_event(event)
                self._is_streaming = True
                self._streaming_audio_started = False
                self._streaming_voice = start.voice.name if start.voice else None
                self._sentence_detector = SentenceBoundaryDetector()
                logger.info("SynthesizeStart (voice=%s)", self._streaming_voice)
                return True

            if SynthesizeChunk.is_type(event.type):
                if not self._is_streaming or self._sentence_detector is None:
                    return True
                chunk = SynthesizeChunk.from_event(event)
                logger.debug("SynthesizeChunk (%d chars)", len(chunk.text or ""))
                if chunk.text:
                    speaker = _resolve_speaker(self._streaming_voice)
                    for sentence in self._sentence_detector.add_chunk(chunk.text):
                        self._streaming_audio_started, _ = await self._emit_sentence_audio(
                            sentence, speaker, self._streaming_audio_started
                        )
                return True

            if SynthesizeStop.is_type(event.type):
                if not self._is_streaming or self._sentence_detector is None:
                    return True
                speaker = _resolve_speaker(self._streaming_voice)
                remainder = self._sentence_detector.finish()
                if remainder:
                    self._streaming_audio_started, _ = await self._emit_sentence_audio(
                        remainder, speaker, self._streaming_audio_started
                    )
                if not self._streaming_audio_started:
                    await self.write_event(
                        AudioStart(rate=self._effective_rate, width=2, channels=1).event()
                    )
                else:
                    await self._emit_trailing_silence(self._effective_rate)
                await self.write_event(AudioStop().event())
                await self.write_event(SynthesizeStopped().event())
                self._reset_streaming()
                logger.info("SynthesizeStop completed")
                return True

        except Exception as exc:
            logger.exception("Error handling Wyoming TTS event: %s", exc)
            self._reset_streaming()
            await self.write_event(
                Error(text=str(exc), code=exc.__class__.__name__).event()
            )
            return True

        return True
