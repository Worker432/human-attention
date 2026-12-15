import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import unittest
from unittest.mock import patch
from PySide6.QtWidgets import QApplication
from live_camera_app import LiveCameraPanel
from camera_devices import resolve_camera_id


class CameraDeviceTests(unittest.TestCase):
    def test_stable_id_is_resolved_after_indices_change_and_missing_device_is_not_replaced(self):
        self.assertEqual(resolve_camera_id('phone',[dict(id='phone',index=0)]),0)
        with self.assertRaises(RuntimeError):resolve_camera_id('phone',[dict(id='mac',index=0)])

    def test_list_only_has_detected_devices_and_retains_phone_identity_across_refresh(self):
        app=QApplication.instance() or QApplication([])
        devices=[dict(id='mac',index=0,name='Mac Camera'),dict(id='phone',index=1,name='iPhone Camera')]
        with patch('camera_devices.enumerate_cameras',return_value=devices):p=LiveCameraPanel()
        try:
            self.assertEqual(p.camera.count(),2)
            p.camera.setCurrentIndex(1)
            with patch('camera_devices.enumerate_cameras',return_value=[dict(id='phone',index=0,name='iPhone Camera')]):p.refresh_cameras()
            self.assertEqual(p.camera.currentData()['id'],'phone')
            self.assertEqual(p.camera_index(),0)
            with patch('camera_devices.enumerate_cameras',return_value=[dict(id='mac',index=0,name='Mac Camera')]):p.refresh_cameras()
            self.assertEqual(p.camera.currentIndex(),-1)
            self.assertFalse(p.start_button.isEnabled())
            with patch('camera_devices.enumerate_cameras',return_value=devices):p.refresh_cameras()
            self.assertEqual(p.camera.currentData()['id'],'phone')
            self.assertTrue(p.start_button.isEnabled())
        finally:p.close()
