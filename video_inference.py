"""Bounded local video inference with browser-compatible MP4 output."""

from __future__ import annotations

import csv
import io
import math
import tempfile
from pathlib import Path
from time import perf_counter
from typing import Any, Callable

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image

from inference import BASE_DIR, predict

MAX_VIDEO_BYTES = 100 * 1024 * 1024
MAX_VIDEO_SECONDS = 60
MAX_VIDEO_FRAMES = 3600
MAX_FRAME_PIXELS = 3840 * 2160
MAX_OUTPUT_BYTES = 128 * 1024 * 1024
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv"}
FRAME_COLUMNS = ["frame", "waktu_detik", "kursi_terdeteksi", "kursi_kosong",
                 "kursi_terisi", "keterisian"]


def predict_video(model: Any, lock: Any, data: bytes, filename: str,
                  confidence: float, image_size: int, device: str,
                  show_confidence: bool,
                  progress: Callable[[int, int], None] | None = None) -> dict:
    """Process every decoded frame; export counts per frame, never unique counts."""
    extension = Path(filename).suffix.lower()
    if extension not in VIDEO_EXTENSIONS:
        raise ValueError("Format video harus MP4, MOV, AVI, atau MKV.")
    if not data:
        raise ValueError("File video kosong. Pilih video lain.")
    if len(data) > MAX_VIDEO_BYTES:
        raise ValueError("Ukuran video maksimal 100 MB.")

    cache = BASE_DIR / ".cache" / "video"
    cache.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    with tempfile.TemporaryDirectory(prefix="clip-", dir=cache) as directory:
        source = Path(directory) / f"input{extension}"
        destination = Path(directory) / "hasil.mp4"
        source.write_bytes(data)
        capture = cv2.VideoCapture(str(source))
        writer = None
        frame_rows = []
        try:
            if not capture.isOpened():
                raise ValueError("Video tidak dapat dibaca. Coba ekspor ulang sebagai MP4 H.264.")
            fps = capture.get(cv2.CAP_PROP_FPS)
            frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
            width = capture.get(cv2.CAP_PROP_FRAME_WIDTH)
            height = capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
            if not all(math.isfinite(value) and value > 0
                       for value in (fps, frame_count, width, height)):
                raise ValueError("Metadata video tidak valid. Coba ekspor ulang sebagai MP4.")
            total = int(frame_count)
            if fps > 60.01 or total > MAX_VIDEO_FRAMES or total / fps > MAX_VIDEO_SECONDS + .01:
                raise ValueError("Video maksimal 60 detik dan 60 FPS. Potong video terlebih dahulu.")
            if min(width, height) < 2 or width * height > MAX_FRAME_PIXELS:
                raise ValueError("Resolusi video maksimal 3840 x 2160 piksel (8,3 megapiksel).")

            # ponytail: cap output at 1280 px; full-resolution export needs a separate memory budget.
            scale = min(1.0, 1280 / max(width, height))
            size = (max(2, int(width * scale) // 2 * 2),
                    max(2, int(height * scale) // 2 * 2))
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                if len(frame_rows) >= MAX_VIDEO_FRAMES or len(frame_rows) / fps >= MAX_VIDEO_SECONDS:
                    raise ValueError("Video melewati batas 60 detik atau 3600 frame.")
                if frame.shape[0] * frame.shape[1] > MAX_FRAME_PIXELS:
                    raise ValueError("Resolusi frame video terlalu besar.")
                if (frame.shape[1], frame.shape[0]) != size:
                    frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
                image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                output = predict(model, lock, image, confidence, image_size, device, show_confidence)
                summary = output["summary"]
                index = len(frame_rows)
                frame_rows.append({
                    "frame": index + 1, "waktu_detik": round(index / fps, 4),
                    "kursi_terdeteksi": summary["total"], "kursi_kosong": summary["empty"],
                    "kursi_terisi": summary["occupied"], "keterisian": summary["occupancy"],
                })
                if writer is None:
                    writer = imageio_ffmpeg.write_frames(
                        str(destination), size, fps=fps, codec="libx264", quality=6,
                        macro_block_size=1, ffmpeg_log_level="error", ffmpeg_timeout=30,
                        output_params=["-preset", "ultrafast", "-movflags", "+faststart"],
                    )
                    writer.send(None)
                writer.send(np.asarray(output["annotated"]).tobytes())
                if destination.exists() and destination.stat().st_size > MAX_OUTPUT_BYTES:
                    raise ValueError("Hasil video terlalu besar. Gunakan klip yang lebih pendek.")
                if progress is not None:
                    progress(len(frame_rows), total)
            if not frame_rows:
                raise ValueError("Video tidak berisi frame yang dapat dibaca.")
            if len(frame_rows) < total:
                raise ValueError("Video terpotong atau rusak. Ekspor ulang video lalu coba lagi.")
        finally:
            capture.release()
            if writer is not None:
                writer.close()

        if not destination.is_file() or destination.stat().st_size == 0:
            raise ValueError("Video hasil gagal dibuat. Periksa instalasi imageio-ffmpeg.")
        if destination.stat().st_size > MAX_OUTPUT_BYTES:
            raise ValueError("Hasil video terlalu besar. Gunakan klip yang lebih pendek.")
        buffer = io.StringIO(newline="")
        csv_writer = csv.DictWriter(buffer, fieldnames=FRAME_COLUMNS)
        csv_writer.writeheader()
        csv_writer.writerows(frame_rows)
        return {
            "video": destination.read_bytes(), "csv": buffer.getvalue().encode("utf-8-sig"),
            "frame_rows": frame_rows, "frames_processed": len(frame_rows),
            "fps": fps, "duration_seconds": len(frame_rows) / fps, "size": size,
            "summary": summary, "peak_total": max(row["kursi_terdeteksi"] for row in frame_rows),
            "elapsed_seconds": perf_counter() - started, "device": output["device"],
        }
