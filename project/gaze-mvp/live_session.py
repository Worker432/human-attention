"""Append-only model prediction journal; camera images are never written."""
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import uuid
from live_defaults import STRENGTH


class LiveSession:
    fields = ['target', 'scene', 'scene_target', 'elapsed_seconds', 'x_normalized', 'y_normalized',
              'x_pixels', 'y_pixels', 'frame_width', 'frame_height', 'transition',
              'return_seconds', 'inference_seconds', 'source_age_seconds', 'frame_age_seconds',
              'recovery_seconds', 'interval_seconds', 'strength']

    def __init__(self, root, config):
        self.started = time.monotonic()
        self.path = Path(root)/(datetime.now().strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:8])
        self.path.mkdir(parents=True)
        self.events = (self.path/'events.jsonl').open('w', encoding='utf-8', buffering=1)
        self.file = (self.path/'targets.csv').open('w', encoding='utf-8-sig', newline='')
        self.csv = csv.DictWriter(self.file, fieldnames=self.fields)
        self.csv.writeheader();self.file.flush()
        self.targets = self.returns = self.repeats = 0
        self.scene = 1
        self.closed = False
        metadata = dict(schema=1, source='model_prediction', model='DeepGaze III',
            started_utc=datetime.now(timezone.utc).isoformat(), config=config,
            coordinate_system='x from left, y from top; normalized 0..1, pixels = normalized*(dimension-1)',
            note='Virtual selected targets, not human recordings or servo positions. No video or images saved.')
        (self.path/'session.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
        self.event('start', **metadata)

    def event(self, kind, now=None, **data):
        packet = dict(event=kind, elapsed_seconds=(time.monotonic() if now is None else now)-self.started,
                      utc=datetime.now(timezone.utc).isoformat(), scene=self.scene, **data)
        self.events.write(json.dumps(packet, ensure_ascii=False, allow_nan=False)+'\n')
        self.events.flush()

    def reset(self, reason):
        self.scene += 1
        self.event('reset', reason=reason)

    def fixation(self, target, now, size, prediction, latency, source_age, frame_age, recovery, interval, strength=STRENGTH):
        self.targets += 1
        self.returns += prediction['kind'] == 'return'
        self.repeats += prediction['kind'] == 'repeat'
        w, h = size
        row = dict(target=self.targets, scene=self.scene, scene_target=prediction['number'],
            elapsed_seconds=now-self.started, x_normalized=target[0], y_normalized=target[1],
            x_pixels=target[0]*(w-1), y_pixels=target[1]*(h-1), frame_width=w, frame_height=h,
            transition=prediction['kind'], return_seconds=prediction['gap'], inference_seconds=latency,
            source_age_seconds=source_age, frame_age_seconds=frame_age, recovery_seconds=recovery,
            interval_seconds=interval, strength=strength)
        self.event('target', now=now, values=row)
        self.csv.writerow(row);self.file.flush()

    def close(self, reason='stopped'):
        if self.closed:return
        self.event('end', reason=reason)
        summary = dict(schema=1, reason=reason, duration_seconds=time.monotonic()-self.started,
                       targets=self.targets, returns=self.returns, repeats=self.repeats,
                       return_share=self.returns/self.targets if self.targets else 0., scenes=self.scene)
        temp = self.path/'summary.tmp'
        temp.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
        temp.replace(self.path/'summary.json')
        self.events.close();self.file.close();self.closed = True
