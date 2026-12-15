import io
import struct
import unittest
from native_camera import read_frame

class NativeFrameTests(unittest.TestCase):
    def test_framed_stream_has_no_partial_or_overlarge_frames(self):
        stream=io.BytesIO(struct.pack('<I',3)+b'abc'+struct.pack('<I',2)+b'de')
        self.assertEqual(read_frame(stream),b'abc');self.assertEqual(read_frame(stream),b'de');self.assertIsNone(read_frame(stream))
        for data in (b'\x01',struct.pack('<I',100)+b'a',struct.pack('<I',9*1024*1024)):
            with self.assertRaises(RuntimeError):read_frame(io.BytesIO(data))

if __name__=='__main__':unittest.main()
