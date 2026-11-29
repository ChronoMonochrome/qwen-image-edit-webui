from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path


def extract_video_frames(video_path: Path, interval_sec: float, work_dir: Path) -> list[tuple[int, float, Path]]:
    if interval_sec <= 0:
        raise ValueError("Интервал извлечения кадров должен быть больше 0 секунд.")
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("Не найден ffmpeg в PATH.")
    frames_dir = work_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    pattern = str(frames_dir / "frame_%04d.png")
    cmd = [ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-i", str(video_path), "-vf", f"fps={1.0 / interval_sec:.8f}", pattern]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode:
        raise RuntimeError(f"Ошибка ffmpeg: {proc.stderr.strip() or proc.returncode}")
    paths = sorted(frames_dir.glob("frame_*.png"))
    return [(i, (i - 1) * interval_sec, path) for i, path in enumerate(paths, 1)]


def parse_sd_progress(line: str, total_steps: int) -> float | None:
    match = re.search(r"(?:\bstep\s*)?(\d+)\s*/\s*(\d+)\b", line, flags=re.IGNORECASE)
    if match:
        cur, den = int(match.group(1)), int(match.group(2))
        if den > 0 and 0 <= cur <= den:
            return min(1.0, max(0.0, cur / den))
    match = re.search(r"(\d+(?:\.\d+)?)\s*%", line)
    if match:
        pct = float(match.group(1))
        if 0 <= pct <= 100:
            return pct / 100.0
    if total_steps > 0 and "sampling" in line.lower():
        return 0.05
    return None
