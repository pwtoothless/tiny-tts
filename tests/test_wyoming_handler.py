import asyncio
from functools import partial
import importlib
import os
import socket
import sys
from typing import List, Optional

import numpy as np
import pytest
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.client import AsyncTcpClient
from wyoming.event import Event
from wyoming.info import Describe, Info
from wyoming.server import AsyncServer
from wyoming.tts import (
    Synthesize,
    SynthesizeChunk,
    SynthesizeStart,
    SynthesizeStop,
    SynthesizeStopped,
)

from tiny_tts.wyoming.__main__ import _parse_tcp_port, parse_args
from tiny_tts.wyoming.audio import chunk_pcm, float32_to_pcm16
from tiny_tts.wyoming.handler import (
    DEFAULT_VOICE_NAME,
    TinyTTSEventHandler,
    build_wyoming_info,
)


class FakeOnnxEngine:
    """In-memory fake OnnxTinyTTS for fast protocol unit tests."""

    def __init__(self, samples_per_call: int = 2048):
        self.calls: List[dict] = []
        self.samples_per_call = samples_per_call

    def synthesize(
        self,
        text: str,
        speaker: str = "MALE",
        noise_scale: float = 0.667,
        noise_scale_w: float = 0.8,
        length_scale: float = 1.0,
        output_sr: Optional[int] = None,
    ):
        self.calls.append(
            {
                "text": text,
                "speaker": speaker,
                "length_scale": length_scale,
                "output_sr": output_sr,
            }
        )
        sr = output_sr if output_sr is not None else 44100
        audio = np.linspace(-0.5, 0.5, self.samples_per_call, dtype=np.float32)
        return audio, sr


class RecordingHandler(TinyTTSEventHandler):
    """Captures outgoing Wyoming events without needing a live TCP socket."""

    def __init__(self, *args, **kwargs):
        # Pass dummy reader/writer since we override write_event
        super().__init__(*args, reader=None, writer=None, **kwargs)
        self.written_events: List[Event] = []

    async def write_event(self, event: Event) -> None:
        self.written_events.append(event)


def test_no_torch_required_for_wyoming_and_onnx(monkeypatch):
    """Verify tiny_tts, infer_onnx, and wyoming can be imported without torch."""
    monkeypatch.setitem(sys.modules, "torch", None)
    for mod_name in ["tiny_tts", "tiny_tts.infer_onnx", "tiny_tts.wyoming"]:
        if mod_name in sys.modules:
            importlib.reload(sys.modules[mod_name])
        else:
            importlib.import_module(mod_name)


def test_float32_to_pcm16_and_chunk_pcm():
    audio = np.array([-1.5, -1.0, 0.0, 1.0, 1.5], dtype=np.float32)
    pcm = float32_to_pcm16(audio)
    unpacked = np.frombuffer(pcm, dtype="<i2")
    assert unpacked.tolist() == [-32767, -32767, 0, 32767, 32767]

    assert float32_to_pcm16(np.array([], dtype=np.float32)) == b""

    chunks = list(chunk_pcm(pcm, samples_per_chunk=2, sample_width=2, channels=1))
    assert [len(c) for c in chunks] == [4, 4, 2]
    assert b"".join(chunks) == pcm


@pytest.mark.asyncio
async def test_describe_returns_tinytts_info():
    engine = FakeOnnxEngine()
    handler = RecordingHandler(build_wyoming_info("0.1.0"), engine, asyncio.Lock())

    keep_open = await handler.handle_event(Describe().event())
    assert keep_open is True
    assert len(handler.written_events) == 1

    info = Info.from_event(handler.written_events[0])
    assert len(info.tts) == 1
    prog = info.tts[0]
    assert prog.name == "tinytts"
    assert prog.supports_synthesize_streaming is True
    assert prog.voices[0].name == DEFAULT_VOICE_NAME
    assert "en_US" in prog.voices[0].languages


@pytest.mark.asyncio
async def test_oneshot_synthesize_splits_sentences_and_streams():
    engine = FakeOnnxEngine(samples_per_call=2500)
    handler = RecordingHandler(
        build_wyoming_info(),
        engine,
        asyncio.Lock(),
        samples_per_chunk=1024,
        pad_end_ms=0,
    )

    keep_open = await handler.handle_event(
        Synthesize(text="Hello world. How are you?").event()
    )
    assert keep_open is True
    assert [c["text"] for c in engine.calls] == ["Hello world.", "How are you?"]

    types = [e.type for e in handler.written_events]
    assert types[0] == "audio-start"
    assert types[-1] == "audio-stop"
    assert all(t == "audio-chunk" for t in types[1:-1])

    start = AudioStart.from_event(handler.written_events[0])
    assert (start.rate, start.width, start.channels) == (44100, 2, 1)

    total_bytes = sum(
        len(AudioChunk.from_event(e).audio) for e in handler.written_events[1:-1]
    )
    assert total_bytes == 2 * 2500 * 2  # 2 sentences * 2500 samples * 2 bytes


@pytest.mark.asyncio
async def test_oneshot_synthesize_resampled_rate():
    engine = FakeOnnxEngine(samples_per_call=1000)
    handler = RecordingHandler(
        build_wyoming_info(),
        engine,
        asyncio.Lock(),
        output_sr=22050,
    )

    await handler.handle_event(Synthesize(text="Testing sample rate.").event())
    start = AudioStart.from_event(handler.written_events[0])
    chunk = AudioChunk.from_event(handler.written_events[1])
    assert start.rate == 22050
    assert chunk.rate == 22050


@pytest.mark.asyncio
async def test_streaming_synthesize_start_chunk_stop():
    engine = FakeOnnxEngine(samples_per_call=1024)
    handler = RecordingHandler(
        build_wyoming_info(),
        engine,
        asyncio.Lock(),
        samples_per_chunk=1024,
    )

    await handler.handle_event(SynthesizeStart().event())
    await handler.handle_event(SynthesizeChunk(text="First sentence! Sec").event())
    assert [c["text"] for c in engine.calls] == ["First sentence!"]

    await handler.handle_event(SynthesizeChunk(text="ond sentence.").event())
    await handler.handle_event(SynthesizeStop().event())
    assert [c["text"] for c in engine.calls] == [
        "First sentence!",
        "Second sentence.",
    ]

    types = [e.type for e in handler.written_events]
    assert types[0] == "audio-start"
    assert types[-2:] == ["audio-stop", "synthesize-stopped"]
    assert AudioStop.is_type(handler.written_events[-2].type)
    assert SynthesizeStopped.is_type(handler.written_events[-1].type)


@pytest.mark.asyncio
async def test_empty_text_synthesizes_cleanly():
    engine = FakeOnnxEngine()
    handler = RecordingHandler(build_wyoming_info(), engine, asyncio.Lock())

    await handler.handle_event(Synthesize(text="   ").event())
    assert engine.calls == []
    assert [e.type for e in handler.written_events] == ["audio-start", "audio-stop"]

    handler.written_events.clear()
    await handler.handle_event(SynthesizeStart().event())
    await handler.handle_event(SynthesizeChunk(text="  ").event())
    await handler.handle_event(SynthesizeStop().event())
    assert engine.calls == []
    assert [e.type for e in handler.written_events] == [
        "audio-start",
        "audio-stop",
        "synthesize-stopped",
    ]


def test_cli_parse_args_and_port(monkeypatch):
    monkeypatch.setenv("TINYTTS_DEVICE", "cuda")
    monkeypatch.setenv("TINYTTS_OUTPUT_SR", "22050")
    monkeypatch.setenv("TINYTTS_ZEROCONF", "false")
    args = parse_args([])
    assert args.device == "cuda"
    assert args.output_sr == 22050
    assert args.zeroconf is False
    assert _parse_tcp_port("tcp://0.0.0.0:10200") == 10200
    assert _parse_tcp_port("unix:///tmp/wyoming.sock") is None


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.mark.asyncio
async def test_e2e_onnx_tcp_server():
    onnx_dir = os.path.abspath("onnx")
    if not os.path.isfile(os.path.join(onnx_dir, "decoder.onnx")):
        pytest.skip("ONNX model directory not found")

    from tiny_tts.infer_onnx import OnnxTinyTTS

    try:
        engine = OnnxTinyTTS(onnx_dir=onnx_dir, use_gpu=False)
    except Exception as exc:
        pytest.skip(f"ONNX engine unavailable in local test env: {exc}")

    port = _free_tcp_port()
    server = AsyncServer.from_uri(f"tcp://127.0.0.1:{port}")
    server_task = asyncio.create_task(
        server.run(
            partial(
                TinyTTSEventHandler,
                build_wyoming_info(),
                engine,
                asyncio.Lock(),
            )
        )
    )
    await asyncio.sleep(0.1)

    try:
        async with AsyncTcpClient("127.0.0.1", port) as client:
            await client.write_event(Describe().event())
            info_event = await asyncio.wait_for(client.read_event(), timeout=5.0)
            assert info_event is not None
            info = Info.from_event(info_event)
            assert info.tts[0].name == "tinytts"

            await client.write_event(Synthesize(text="Hello from TinyTTS.").event())
            pcm_chunks = []
            while True:
                ev = await asyncio.wait_for(client.read_event(), timeout=15.0)
                assert ev is not None
                if AudioStart.is_type(ev.type):
                    start = AudioStart.from_event(ev)
                    assert start.rate == 44100
                elif AudioChunk.is_type(ev.type):
                    pcm_chunks.append(AudioChunk.from_event(ev).audio)
                elif AudioStop.is_type(ev.type):
                    break

            assert sum(len(c) for c in pcm_chunks) > 1000
    finally:
        server_task.cancel()
        try:
            await server_task
        except asyncio.CancelledError:
            pass
