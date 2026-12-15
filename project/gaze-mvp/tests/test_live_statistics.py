import unittest
from live_attention import TargetStatistics


class TargetStatisticsTests(unittest.TestCase):
    def test_return_requires_leaving_area_and_reports_elapsed_time(self):
        stats = TargetStatistics()
        stats.add((.2, .2), 10, (640, 480))
        stats.add((.21, .2), 11, (640, 480))
        stats.add((.8, .8), 12, (640, 480))
        stats.add((.2, .2), 14, (640, 480))
        result = stats.snapshot(14)
        self.assertEqual([r['kind'] for r in result['rows']], ['new', 'repeat', 'new', 'return'])
        self.assertEqual(result['returns'], 1)
        self.assertEqual(result['repeats'], 1)
        self.assertEqual(result['mean_return_seconds'], 3)
        self.assertEqual(result['return_share'], .25)
        self.assertEqual(result['rows'][-1]['elapsed'], 4)

    def test_motion_is_compared_in_current_coordinates_and_lost_tracks_not_matched(self):
        stats = TargetStatistics()
        stats.add((.1, .2), 0, (640, 480))
        stats.update_positions([(.6, .2)])
        stats.add((.6, .2), 1, (640, 480))
        self.assertEqual(stats.snapshot(1)['repeats'], 1)
        self.assertEqual(stats.snapshot(1)['rows'][0]['x'], .1)
        stats.update_positions([None, None])
        stats.add((.6, .2), 2, (640, 480))
        self.assertEqual(stats.snapshot(2)['rows'][-1]['kind'], 'new')
        self.assertEqual(stats.snapshot(2)['tracked'], 1)

    def test_old_visits_do_not_count_as_returns_and_statistics_expire(self):
        stats = TargetStatistics()
        stats.add((.2, .2), 0, (640, 480))
        stats.add((.8, .8), 1, (640, 480))
        stats.add((.2, .2), 11, (640, 480))
        self.assertEqual(stats.snapshot(11)['returns'], 0)
        self.assertEqual(stats.snapshot(72)['count'], 0)
        stats.reset()
        stats.add((.1, .1), 80, (640, 480))
        self.assertEqual(stats.snapshot(80)['rows'][0]['number'], 1)


if __name__ == '__main__':
    unittest.main()
