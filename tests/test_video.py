"""Video regression checks use a short synthetic clip and the real weights."""

import csv
import io
import sys
import tempfile
import unittest
from pathlib import Path
from threading import Lock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from inference import BASE_DIR, MODEL_PATH


def short_video(directory: Path) -> bytes:
    path = directory / "synthetic.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 6, (160, 120))
    if not writer.isOpened():
        raise RuntimeError("Test video encoder could not start")
    try:
        for index in range(3):
            frame = np.full((120, 160, 3), 230, dtype=np.uint8)
            cv2.rectangle(frame, (20 + index * 5, 30), (80, 90), (40, 70, 100), -1)
            writer.write(frame)
    finally:
        writer.release()
    return path.read_bytes()


class VideoTests(unittest.TestCase):
    def test_real_video_inference_exports_decodable_h264_and_frame_csv(self):
        import video_inference
        from ultralytics import YOLO

        cache = BASE_DIR / ".cache" / "tests"
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache) as directory:
            directory = Path(directory)
            model = YOLO(str(MODEL_PATH), task="detect")
            progress = []
            output = video_inference.predict_video(
                model, Lock(), short_video(directory), "synthetic.mp4",
                confidence=.95, image_size=320, device="cpu", show_confidence=True,
                progress=lambda done, total: progress.append((done, total)),
            )
            self.assertEqual(output["frames_processed"], 3)
            self.assertEqual(len(output["frame_rows"]), 3)
            self.assertAlmostEqual(output["fps"], 6)
            self.assertAlmostEqual(output["duration_seconds"], .5)
            self.assertEqual(output["size"], (160, 120))
            self.assertEqual(progress[-1], (3, 3))
            self.assertGreater(output["elapsed_seconds"], 0)
            self.assertEqual(output["summary"]["total"], output["frame_rows"][-1]["kursi_terdeteksi"])
            self.assertEqual(output["summary"]["empty"], output["frame_rows"][-1]["kursi_kosong"])
            self.assertEqual(output["summary"]["occupied"], output["frame_rows"][-1]["kursi_terisi"])
            csv_rows = list(csv.DictReader(io.StringIO(output["csv"].decode("utf-8-sig"))))
            self.assertEqual(len(csv_rows), 3)
            self.assertEqual([int(row["frame"]) for row in csv_rows], [1, 2, 3])
            self.assertAlmostEqual(float(csv_rows[1]["waktu_detik"]), 1 / 6, places=3)
            self.assertIn(b"avc1", output["video"])
            result_path = directory / "result.mp4"
            result_path.write_bytes(output["video"])
            capture = cv2.VideoCapture(str(result_path))
            decoded = 0
            try:
                while True:
                    ok, frame = capture.read()
                    if not ok:
                        break
                    self.assertEqual(frame.shape[:2], (120, 160))
                    decoded += 1
            finally:
                capture.release()
            self.assertEqual(decoded, 3)
        self.assertEqual(list((BASE_DIR / ".cache" / "video").iterdir()), [])

    def test_streamlit_video_upload_inference_and_source_reset(self):
        from streamlit.testing.v1 import AppTest

        cache = BASE_DIR / ".cache" / "tests"
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache) as directory:
            data = short_video(Path(directory))
        app = AppTest.from_file(str(BASE_DIR / "app.py"), default_timeout=120).run()
        self.assertIn("Unggah video", app.radio[0].options)
        app.radio[0].set_value("Unggah video").run()
        self.assertTrue({".mp4", ".mov", ".avi", ".mkv"}.issubset(app.file_uploader[0].allowed_type))
        app.file_uploader[0].set_value(("synthetic.mp4", data, "video/mp4")).run()
        self.assertEqual(len(app.exception), 0)
        app.button[0].click().run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.error), 0)
        output = app.session_state["last_video_analysis"]["output"]
        self.assertEqual(output["frames_processed"], 3)
        self.assertEqual(len(app.get("download_button")), 2)
        self.assertEqual(len(app.metric), 4)
        app.slider[0].set_value(.5).run()
        self.assertNotIn("last_video_analysis", app.session_state)
        self.assertEqual(len(app.metric), 0)
        app.button[0].click().run()
        self.assertEqual(len(app.exception), 0)
        self.assertIn("last_video_analysis", app.session_state)
        app.radio[0].set_value("Unggah gambar").run()
        self.assertEqual(len(app.exception), 0)
        self.assertNotIn("last_video_analysis", app.session_state)

    def test_invalid_video_rejected_and_temporary_files_cleaned(self):
        from unittest.mock import patch
        from video_inference import predict_video

        arguments = {"confidence": .25, "image_size": 320, "device": "cpu", "show_confidence": True}
        for data, name, message in [
            (b"", "empty.mp4", "kosong"),
            (b"wrong file", "bad.txt", "Format"),
            (b"wrong file", "corrupt.mp4", "tidak dapat dibaca"),
        ]:
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, message):
                predict_video(None, Lock(), data, name, **arguments)
        with patch("video_inference.MAX_VIDEO_BYTES", 2), self.assertRaisesRegex(ValueError, "100 MB"):
            predict_video(None, Lock(), b"big", "big.mp4", **arguments)
        cache = BASE_DIR / ".cache" / "tests"
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache) as directory:
            clip = short_video(Path(directory))
        with patch("video_inference.MAX_VIDEO_SECONDS", .1), self.assertRaisesRegex(ValueError, "60 detik"):
            predict_video(None, Lock(), clip, "long.mp4", **arguments)
        with patch("video_inference.MAX_FRAME_PIXELS", 100), self.assertRaisesRegex(ValueError, "Resolusi"):
            predict_video(None, Lock(), clip, "large.mp4", **arguments)
        with patch("video_inference.predict", side_effect=RuntimeError("inference failed")):
            with self.assertRaisesRegex(RuntimeError, "inference failed"):
                predict_video(None, Lock(), clip, "failed.mp4", **arguments)
        self.assertEqual(list((BASE_DIR / ".cache" / "video").iterdir()), [])

    def test_streamlit_corrupt_video_shows_actionable_error(self):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_file(str(BASE_DIR / "app.py"), default_timeout=120).run()
        app.radio[0].set_value("Unggah video").run()
        app.file_uploader[0].set_value(("bad.mp4", b"invalid video", "video/mp4")).run()
        app.button[0].click().run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.error), 1)
        self.assertIn("tidak dapat dibaca", app.error[0].value)
        self.assertNotIn("last_video_analysis", app.session_state)


if __name__ == "__main__":
    unittest.main()
