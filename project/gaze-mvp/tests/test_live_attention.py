import unittest
import numpy as np
from live_attention import AttentionMemory, scene_changed, track_points, sample_density


class LiveAttentionTests(unittest.TestCase):
    def test_inhibition_decays_and_memory_is_bounded(self):
        memory = AttentionMemory(recovery=2, capacity=3)
        memory.add(.5, .5, 0)
        early = memory.penalty(101, 101, 0)[50, 50]
        later = memory.penalty(101, 101, 2)[50, 50]
        self.assertAlmostEqual(later/early, np.exp(-1))
        self.assertEqual(memory.penalty(101, 101, 9).sum(), 0)
        for i in range(10):memory.add(.5, .5, i)
        self.assertEqual(len(memory.visits), 3)
        memory.reset()
        self.assertEqual(len(memory.visits), 0)
        self.assertEqual(memory.generation, 1)

    def test_history_preserves_missing_lags_and_sampling_rejects_nan(self):
        memory = AttentionMemory()
        memory.add(.2, .7, 1)
        x, y = memory.history([-1, -2, -3, -4])
        self.assertEqual((x[0], y[0]), (.2, .7))
        self.assertTrue(np.isnan(x[1:]).all())
        with self.assertRaises(ValueError):
            sample_density(np.full((10, 10), np.nan), np.zeros((10, 10)), np.random.default_rng(1))

    def test_flow_moves_memory_with_a_translated_scene_and_drops_cuts(self):
        import cv2
        rng = np.random.default_rng(2)
        image = rng.integers(0, 256, (120, 160), dtype=np.uint8)
        image = cv2.GaussianBlur(image, (5, 5), 0)
        moved = cv2.warpAffine(image, np.float32([[1, 0, 6], [0, 1, 3]]), (160, 120), borderMode=cv2.BORDER_REFLECT)
        point = track_points(image, moved, [(.5, .5)])[0]
        self.assertIsNotNone(point)
        self.assertAlmostEqual(point[0], .5+6/159, delta=.005)
        self.assertAlmostEqual(point[1], .5+3/119, delta=.005)
        self.assertTrue(scene_changed(np.zeros_like(image), np.full_like(image, 255)))
        self.assertEqual(track_points(np.zeros_like(image), np.full_like(image, 255), [(.5, .5)]), [None])


if __name__ == '__main__':
    unittest.main()


class OrientationTests(unittest.TestCase):
    def test_correction_reverses_columns_without_modifying_source(self):
        from live_attention import orient_scene_frame
        frame=np.arange(24,dtype=np.uint8).reshape(2,4,3)
        original=frame.copy()
        corrected=orient_scene_frame(frame,True)
        np.testing.assert_array_equal(corrected[:,0],original[:,-1])
        np.testing.assert_array_equal(frame,original)
        np.testing.assert_array_equal(orient_scene_frame(corrected,True),original)
        np.testing.assert_array_equal(orient_scene_frame(frame,False),original)
