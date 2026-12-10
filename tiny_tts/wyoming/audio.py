"""Audio format conversion and chunking helpers for Wyoming TTS."""

from typing import Iterator
import numpy as np


def float32_to_pcm16(audio: np.ndarray) -> bytes:
    """Convert a 1D float32 audio array in [-1.0, 1.0] to 16-bit little-endian PCM bytes."""
    if audio.size == 0:
        return b""
    clipped = np.clip(audio, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype("<i2")
    return pcm16.tobytes()


def chunk_pcm(
    pcm_bytes: bytes,
    samples_per_chunk: int = 1024,
    sample_width: int = 2,
    channels: int = 1,
) -> Iterator[bytes]:
    """Yield fixed-size PCM byte chunks."""
    if not pcm_bytes:
        return
    bytes_per_chunk = max(1, samples_per_chunk) * sample_width * channels
    for offset in range(0, len(pcm_bytes), bytes_per_chunk):
        yield pcm_bytes[offset : offset + bytes_per_chunk]
