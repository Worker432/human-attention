import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from video_attention import process_video


class FakePredictor:
    def predict(self, frame, *args, **kwargs):
        logp = np.full((24, 32), -12.)
        logp[12, 16] = 0.
        return logp, np.zeros_like(logp), 0.


class VideoAttentionTests(unittest.TestCase):
    def test_export_and_cancel(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder)/'source.avi'
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*'MJPG'), 10., (64, 48))
            self.assertTrue(writer.isOpened())
            for i in range(6):
                image = np.zeros((48, 64, 3), np.uint8)
                cv2.rectangle(image, (20+i, 15), (40+i, 35), (255, 255, 255), -1)
                writer.write(image)
            writer.release()
            output = Path(folder)/'result'
            report = process_video(source, output, predictor=FakePredictor())
            self.assertEqual(report['frames'], 6)
            self.assertEqual(len((output/'frames.jsonl').read_text().splitlines()), 6)
            for name in ('flow.mp4', 'heatmap.mp4'):
                capture = cv2.VideoCapture(str(output/name))
                frames = 0
                while capture.read()[0]:
                    frames += 1
                capture.release()
                self.assertEqual(frames, 6)
            cancelled = Path(folder)/'cancelled'
            with self.assertRaises(InterruptedError):
                process_video(source, cancelled, predictor=FakePredictor(), cancelled=lambda: True)
            self.assertFalse(cancelled.exists())
            self.assertFalse(list(Path(folder).glob('.video-attention-*')))
