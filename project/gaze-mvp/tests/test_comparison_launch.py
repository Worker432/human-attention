import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QProcess
from live_camera_app import LiveCameraPanel


class ComparisonLaunchTests(unittest.TestCase):
    def test_active_camera_stops_and_snapshot_is_sent_without_reopening_device(self):
        for sweep in (False, True):
            with self.subTest(sweep=sweep):self._run_launch(sweep)

    def _run_launch(self, sweep):
        app=QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            executable=root/'.venv-detector/bin/python'
            executable.parent.mkdir(parents=True)
            if os.name=='nt':self.skipTest('POSIX fixture launcher')
            executable.symlink_to(sys.executable)
            (root/'attention_comparison.py').write_text('''import base64,json,sys
from pathlib import Path
assert '--frame-stdin' in sys.argv
payload=base64.b64decode(sys.stdin.buffer.readline())
assert payload.startswith(b'\\x89PNG')
Path(__file__).with_suffix('.received').write_bytes(payload)
Path(__file__).with_suffix('.args').write_text(json.dumps(sys.argv))
print(json.dumps(dict(event='comparison_progress',completed=600,total=600,target=[.5,.5],text='done')),flush=True)
means={k:dict(return_share=.1,repeat_share=.1,unique_cells=10,spatial_entropy=.5) for k in ['with_memory','without_memory']}
print(json.dumps(dict(event='comparison',means=means)),flush=True)
''')
            panel=LiveCameraPanel()
            import json
            initial=json.loads((panel.control/'settings.json').read_text())
            self.assertEqual((initial['strength'],initial['recovery'],initial['interval']), (2.,4.,.8))
            self.assertTrue(initial['unmirror'])
            panel.strength_slider.setValue(25)
            import json
            self.assertEqual(json.loads((panel.control/'settings.json').read_text())['strength'], 2.5)
            self.assertEqual(panel.process.state(), QProcess.ProcessState.NotRunning)
            panel.canvas.image=QImage(320,240,QImage.Format.Format_RGB32)
            panel.canvas.image.fill(0xff223344)
            shown=[]
            panel.show_comparison=lambda:shown.append(True)
            code="from pathlib import Path;import sys,time;p=Path(sys.argv[1]);\nwhile not p.exists():time.sleep(.01)"
            panel.process.setProgram(sys.executable)
            panel.process.setArguments(['-c',code,str(panel.control/'stop')])
            panel.process.start();self.assertTrue(panel.process.waitForStarted(2000))
            try:
                with patch('live_camera_app.BASE',root):
                    panel.start_comparison(sweep=sweep)
                    self.assertTrue(panel.pending_comparison)
                    deadline=time.monotonic()+8
                    while not shown and time.monotonic()<deadline:
                        app.processEvents();time.sleep(.01)
                self.assertTrue(shown, panel.status.text())
                self.assertTrue((root/'attention_comparison.received').exists())
                import json
                args=json.loads((root/'attention_comparison.args').read_text())
                self.assertEqual('--strength-sweep' in args,sweep)
                self.assertEqual(args[args.index('--strength')+1], '2.5')
                self.assertFalse(panel.comparing)
                self.assertIsNone(panel.frame_payload)
            finally:
                if panel.process.state()!=QProcess.ProcessState.NotRunning:
                    panel.process.kill();panel.process.waitForFinished(2000)
                panel.close()


if __name__=='__main__':unittest.main()
