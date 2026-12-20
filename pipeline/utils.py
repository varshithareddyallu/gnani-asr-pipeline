"""Small shared helpers: JSONL files, audio I/O, ffprobe."""
import json
import subprocess
from pathlib import Path

import numpy as np


def read_jsonl(path: Path) -> list[dict]:
    if not Path(path).exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def append_jsonl(path: Path, row: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def ffprobe(path: Path) -> dict:
    """Read the file header (codec, sample rate, channels, bit depth, duration)."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
        capture_output=True, text=True, check=True,
    )
    info = json.loads(out.stdout)
    a = next(s for s in info["streams"] if s.get("codec_type") == "audio")
    return {
        "codec": a.get("codec_name"),
        "sample_rate": int(a.get("sample_rate", 0)),
        "channels": int(a.get("channels", 0)),
        "bit_depth": int(a.get("bits_per_sample") or a.get("bits_per_raw_sample") or 0),
        "duration_s": float(info["format"].get("duration", 0.0)),
    }


def load_audio(path: Path, sr: int, channel: int | None = None) -> np.ndarray:
    """Decode any audio file with ffmpeg to float32 mono at `sr`.
    channel=None mixes all channels; channel=k keeps only channel k."""
    af = ["-af", f"pan=mono|c0=c{channel}"] if channel is not None else ["-ac", "1"]
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), *af, "-ar", str(sr), "-f", "f32le", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()


def load_channels(path: Path, sr: int, n_channels: int) -> np.ndarray:
    """Decode keeping channels separate -> array (n_channels, samples)."""
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-ar", str(sr), "-f", "f32le", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    x = np.frombuffer(raw, dtype=np.float32)
    return x.reshape(-1, n_channels).T.copy()


def write_wav(path: Path, audio: np.ndarray, sr: int) -> None:
    """Write 16-bit PCM mono WAV (the standard ASR training format)."""
    import wave
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    import wave
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        data = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    return data.astype(np.float32) / 32768.0, sr


def rms_db(x: np.ndarray) -> float:
    return float(20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-10))


def frame_energy(x: np.ndarray, sr: int, frame_ms: int = 25, hop_ms: int = 10) -> np.ndarray:
    """Power of each short frame; used for SNR and for finding quiet split points."""
    n, h = int(sr * frame_ms / 1000), int(sr * hop_ms / 1000)
    if len(x) < n:
        return np.array([np.mean(x ** 2) + 1e-12])
    idx = np.arange(0, len(x) - n + 1, h)
    frames = np.stack([x[i:i + n] for i in idx])
    return np.mean(frames ** 2, axis=1) + 1e-12
