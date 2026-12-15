import json
import copy
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from pathlib import Path
import tempfile
import unittest
import numpy as np
from PySide6.QtWidgets import QApplication
from PySide6.QtGui import QImage
from attention_comparison import save_frame, build_report, run_condition
from comparison_viewer import ComparisonViewer, read_comparison
from attention_heatmap import HeatmapDensity


class ViewerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.qt=QApplication.instance() or QApplication([])

    def fixture(self, root):
        trials=[]
        for enabled in (True, False):
            for seed in range(42,47):
                trials.append(run_condition(lambda _:np.zeros((20,32)),(32,20),seed,10,.8,4,enabled))
        report=build_report(trials,dict(interval_seconds=.8))
        image=np.zeros((100,160,3),np.uint8);image[:,:,2]=180
        report['frame']=save_frame(root,image)
        path=root/'report.json';path.write_text(json.dumps(report))
        return path

    def test_saved_frame_reopens_with_paired_routes_heatmaps_and_step_controls(self):
        with tempfile.TemporaryDirectory() as directory:
            path=self.fixture(Path(directory))
            report,image,pairs=read_comparison(path)
            self.assertEqual((image.width(),image.height()),(160,100))
            self.assertEqual(len(pairs),5)
            viewer=ComparisonViewer(path)
            try:
                self.assertEqual(len(viewer.canvases[0].points),10)
                viewer.slider.setValue(3)
                self.assertEqual(len(viewer.canvases[1].points),3)
                viewer.aggregate.setChecked(True)
                viewer.route.setChecked(False)
                self.assertFalse(viewer.canvases[0].route)
                self.assertFalse(viewer.canvases[0].heat.isNull())
                viewer.seed.setCurrentIndex(2)
                self.assertEqual(viewer.seed.currentData(),44)
                self.assertFalse(viewer.canvases[0].rendered().isNull())
            finally:viewer.close()
            (path.parent/'frame.png').write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError,'повреждён'):read_comparison(path)

    def test_strength_report_can_switch_left_condition_against_same_baseline(self):
        with tempfile.TemporaryDirectory() as directory:
            path=self.fixture(Path(directory))
            report=json.loads(path.read_text())
            original=report['trials']
            report['experiment']='inhibition_strength_static_frame'
            report['config']['conditions']=[dict(key=k,label=k,strength=s) for k,s in [('off',0),('weak',2.5),('current',5),('strong',8)]]
            report['trials']=[]
            for condition in report['config']['conditions']:
                for trial in original[:5]:
                    t=copy.deepcopy(trial);t['condition']=condition['key'];report['trials'].append(t)
            path.write_text(json.dumps(report))
            viewer=ComparisonViewer(path)
            try:
                self.assertEqual(viewer.active_key,'current')
                self.assertEqual(viewer.baseline_key,'off')
                viewer.strength_slider.setValue(0)
                self.assertEqual(viewer.active_key, 'off')
                self.assertEqual(viewer.canvases[0].heat,viewer.canvases[1].heat)
                viewer.condition.setCurrentIndex(viewer.condition.findData('strong'))
                self.assertEqual(viewer.active_key,'strong')
                viewer.aggregate.setChecked(True)
                self.assertFalse(viewer.canvases[1].heat.isNull())
            finally:viewer.close()

    def test_shared_heat_scale_does_not_independently_normalize_each_arm(self):
        one=HeatmapDensity(160,100);two=HeatmapDensity(160,100)
        one.add([dict(x=80,y=50)]);two.add([dict(x=80,y=50)]*2)
        peak=max(two.values)
        a,b=one.image(maximum=peak),two.image(maximum=peak)
        self.assertNotEqual(a.pixel(a.width()//2,a.height()//2),b.pixel(b.width()//2,b.height()//2))

    def test_old_reports_without_frame_have_clear_message(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/'report.json';p.write_text(json.dumps(dict(experiment='extra_inhibition_static_frame')))
            with self.assertRaisesRegex(ValueError,'старом сравнении'):read_comparison(p)


if __name__=='__main__':unittest.main()
