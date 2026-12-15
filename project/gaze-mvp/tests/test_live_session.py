import csv
import json
from pathlib import Path
import tempfile
import unittest
from live_session import LiveSession


class LiveSessionTests(unittest.TestCase):
    def test_targets_are_flushed_before_close_and_reset_does_not_erase_them(self):
        with tempfile.TemporaryDirectory() as directory:
            journal = LiveSession(directory, {'device': 'cpu'})
            try:
                journal.fixation((.5,.25), journal.started+1, (641,481),
                    dict(number=1,kind='new',gap=None), .2, .3, .01, 4, .8)
                with (journal.path/'targets.csv').open(encoding='utf-8-sig') as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual(len(rows), 1)
                self.assertEqual(float(rows[0]['x_pixels']), 320.)
                self.assertEqual(float(rows[0]['y_pixels']), 120.)
                journal.reset('user')
                journal.fixation((.5,.25), journal.started+3, (641,481),
                    dict(number=1,kind='return',gap=2.), .2, .3, .01, 4, .8)
                events = [json.loads(line) for line in (journal.path/'events.jsonl').read_text().splitlines()]
                self.assertEqual([e['event'] for e in events], ['start','target','reset','target'])
                self.assertEqual(events[-1]['scene'], 2)
            finally:
                journal.close()
            journal.close()
            summary = json.loads((journal.path/'summary.json').read_text())
            self.assertEqual((summary['targets'],summary['returns'],summary['scenes']), (2,1,2))
            self.assertEqual({p.name for p in journal.path.iterdir()}, {'session.json','targets.csv','events.jsonl','summary.json'})

    def test_sessions_have_distinct_paths_and_errors_are_retained(self):
        with tempfile.TemporaryDirectory() as directory:
            first, second = LiveSession(directory, {}), LiveSession(directory, {})
            self.assertNotEqual(first.path, second.path)
            first.event('error', message='camera unavailable')
            first.close('error');second.close()
            self.assertEqual(json.loads((first.path/'summary.json').read_text())['reason'], 'error')
            self.assertEqual(json.loads((second.path/'summary.json').read_text())['return_share'], 0)


if __name__ == '__main__':unittest.main()
