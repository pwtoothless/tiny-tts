"""CLI entrypoint for the TinyTTS Wyoming protocol server."""

import argparse
import asyncio
from functools import partial
import logging
import os
from typing import Optional
from urllib.parse import urlparse

from wyoming.server import AsyncServer

from tiny_tts.infer_onnx import OnnxTinyTTS, resolve_use_gpu
from tiny_tts.wyoming.handler import TinyTTSEventHandler, build_wyoming_info

logger = logging.getLogger(__name__)


def _env_bool(name: str, default: bool) -> bool:
    val = os.environ.get(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


def _default_onnx_dir() -> str:
    env_dir = os.environ.get("TINYTTS_ONNX_DIR")
    if env_dir:
        return env_dir
    cwd_onnx = os.path.abspath("onnx")
    if os.path.isdir(cwd_onnx):
        return cwd_onnx
    pkg_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return os.path.join(pkg_root, "onnx")


def _parse_tcp_port(uri: str) -> Optional[int]:
    parsed = urlparse(uri)
    if parsed.scheme == "tcp":
        return parsed.port or 10200
    return None


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="tiny-tts-wyoming",
        description="Wyoming protocol TTS server for TinyTTS (ONNX)",
    )
    parser.add_argument(
        "--uri",
        default=os.environ.get("TINYTTS_URI", "tcp://0.0.0.0:10200"),
        help="Server URI to bind (default: tcp://0.0.0.0:10200 or TINYTTS_URI)",
    )
    parser.add_argument(
        "--onnx-dir",
        default=_default_onnx_dir(),
        help="Directory containing TinyTTS ONNX model files (default: ./onnx or TINYTTS_ONNX_DIR)",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default=os.environ.get("TINYTTS_DEVICE", "auto").lower(),
        help="Inference device for ONNX Runtime (default: auto or TINYTTS_DEVICE)",
    )
    parser.add_argument(
        "--output-sr",
        type=int,
        default=int(os.environ["TINYTTS_OUTPUT_SR"]) if os.environ.get("TINYTTS_OUTPUT_SR") else None,
        help="Optional output sample rate (e.g. 22050). Defaults to native 44100 Hz.",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=float(os.environ.get("TINYTTS_SPEED", "1.0")),
        help="Speech speed multiplier (1.0=normal, >1 faster, <1 slower)",
    )
    parser.add_argument(
        "--noise-scale",
        type=float,
        default=float(os.environ.get("TINYTTS_NOISE_SCALE", "0.667")),
        help="Acoustic noise scale (default: 0.667)",
    )
    parser.add_argument(
        "--noise-scale-w",
        type=float,
        default=float(os.environ.get("TINYTTS_NOISE_SCALE_W", "0.8")),
        help="Duration predictor noise scale (default: 0.8)",
    )
    parser.add_argument(
        "--samples-per-chunk",
        type=int,
        default=int(os.environ.get("TINYTTS_SAMPLES_PER_CHUNK", "1024")),
        help="PCM samples per Wyoming AudioChunk (default: 1024)",
    )
    parser.add_argument(
        "--pad-end-ms",
        type=int,
        default=int(os.environ.get("TINYTTS_PAD_END_MS", "400")),
        help="Trailing silence in milliseconds before AudioStop (default: 400)",
    )
    parser.add_argument(
        "--zeroconf",
        action=argparse.BooleanOptionalAction,
        default=_env_bool("TINYTTS_ZEROCONF", True),
        help="Advertise service on local network via Zeroconf/mDNS (default: enabled)",
    )
    parser.add_argument(
        "--zeroconf-name",
        default=os.environ.get("TINYTTS_ZEROCONF_NAME", "tinytts"),
        help="Zeroconf service instance name (default: tinytts)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        default=_env_bool("TINYTTS_DEBUG", False),
        help="Enable debug logging",
    )
    return parser.parse_args(argv)


async def _start_zeroconf(port: int, name: str):
    from wyoming.zeroconf import HomeAssistantZeroconf

    zc = HomeAssistantZeroconf(port=port, name=name)
    await zc.register_server()
    logger.info("Registered Zeroconf mDNS service '%s' on port %s", name, port)
    return zc


async def _stop_zeroconf(zc) -> None:
    if zc is None:
        return
    try:
        aiozc = getattr(zc, "_aiozc", None)
        if aiozc is not None:
            await aiozc.async_close()
    except Exception as exc:
        logger.debug("Error closing Zeroconf: %s", exc)


async def main(argv=None) -> None:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

    use_gpu = resolve_use_gpu(args.device)
    engine = OnnxTinyTTS(onnx_dir=args.onnx_dir, use_gpu=use_gpu)

    # Warm up G2P + ONNX sessions before accepting Home Assistant traffic
    logger.info("Warming up TinyTTS ONNX engine...")
    await asyncio.to_thread(engine.synthesize, "Hello.", output_sr=args.output_sr)
    logger.info("TinyTTS ONNX warmup complete")

    wyoming_info = build_wyoming_info()
    engine_lock = asyncio.Lock()
    server = AsyncServer.from_uri(args.uri)
    logger.info("Listening on %s", args.uri)

    zc = None
    tcp_port = _parse_tcp_port(args.uri)
    if args.zeroconf and tcp_port is not None:
        try:
            zc = await _start_zeroconf(tcp_port, args.zeroconf_name)
        except Exception as exc:
            logger.warning("Failed to start Zeroconf mDNS advertisement: %s", exc)
    elif args.zeroconf and tcp_port is None:
        logger.warning("Zeroconf skipped: URI '%s' is not a tcp:// URI", args.uri)

    try:
        await server.run(
            partial(
                TinyTTSEventHandler,
                wyoming_info,
                engine,
                engine_lock,
                output_sr=args.output_sr,
                speed=args.speed,
                noise_scale=args.noise_scale,
                noise_scale_w=args.noise_scale_w,
                samples_per_chunk=args.samples_per_chunk,
                pad_end_ms=args.pad_end_ms,
            )
        )
    finally:
        await _stop_zeroconf(zc)


def run() -> None:
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    run()
