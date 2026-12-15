import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import unittest
from unittest.mock import patch
from PySide6.QtWidgets import QApplication
from workbench import Workbench

class WorkbenchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.app=QApplication.instance() or QApplication([])
    def test_sections_share_workspace_and_camera_timers_stop_on_navigation(self):
        with patch('camera_devices.enumerate_cameras',return_value=[]):
            shell=Workbench()
            try:
                shell.nav.setCurrentRow(1);self.assertEqual(shell.active_index,1)
                camera=shell.active;self.assertTrue(camera.servo.timer.isActive())
                shell.nav.setCurrentRow(2);self.assertEqual(shell.active_index,2)
                self.assertFalse(camera.servo.timer.isActive());self.assertFalse(camera.canvas.timer.isActive())
                shell.nav.setCurrentRow(3);self.assertEqual(shell.active_index,3)
                shell.nav.setCurrentRow(4);self.assertEqual(shell.stack.currentWidget(),shell.collection)
                shell.nav.setCurrentRow(0);self.assertIsNone(shell.active)
            finally:shell.close()

if __name__=='__main__':unittest.main()
