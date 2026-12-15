"""Heuristic temporal attention memory; no claim of learned video gaze."""
from collections import deque
from dataclasses import dataclass
import math
import numpy as np


@dataclass
class Visit:
    x: float
    y: float
    stamp: float


class AttentionMemory:
    def __init__(self, recovery=4., capacity=64, strength=5.):
        self.recovery = recovery
        self.strength = strength
        self.visits = deque(maxlen=capacity)
        self.generation = 0

    def reset(self):
        self.visits.clear()
        self.generation += 1

    def add(self, x, y, stamp):
        if not all(math.isfinite(v) for v in (x, y, stamp)) or not (0 <= x <= 1 and 0 <= y <= 1):
            raise ValueError('Invalid normalized fixation')
        self.visits.append(Visit(x, y, stamp))

    def expire(self, now):
        self.visits = deque((v for v in self.visits if now-v.stamp < self.recovery*4), maxlen=self.visits.maxlen)

    def penalty(self, width, height, now):
        self.expire(now)
        yy, xx = np.mgrid[:height, :width]
        value = np.zeros((height, width), np.float64)
        radius = min(width, height)*.10
        for v in self.visits:
            strength = self.strength*math.exp(-max(0., now-v.stamp)/self.recovery)
            value += strength*np.exp(-((xx-v.x*(width-1))**2+(yy-v.y*(height-1))**2)/(2*radius**2))
        return np.minimum(value, self.strength*2.4)

    def history(self, included):
        # Original trained model's lags, with missing correspondences masked as NaN.
        visits = list(self.visits)
        return ([visits[i].x if len(visits) >= -i else float('nan') for i in included],
                [visits[i].y if len(visits) >= -i else float('nan') for i in included])


def scene_changed(previous, current):
    import cv2
    if previous.shape != current.shape:
        return True
    a = cv2.resize(previous, (32, 24)).astype(np.float32)
    b = cv2.resize(current, (32, 24)).astype(np.float32)
    return float(np.abs(a-b).mean()) > 55.


def track_points(previous, current, normalized):
    """Local LK correspondence, forward/backward checked; failures become None."""
    import cv2
    if not normalized:
        return []
    if scene_changed(previous, current):
        return [None]*len(normalized)
    h, w = previous.shape
    scale = np.array([w-1, h-1], np.float32)
    source = (np.array(normalized, np.float32)*scale).reshape(-1, 1, 2)
    kw = dict(winSize=(25, 25), maxLevel=3,
              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, .03))
    target, status, error = cv2.calcOpticalFlowPyrLK(previous, current, source, None, **kw)
    if target is None:
        return [None]*len(normalized)
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(current, previous, target, None, **kw)
    if back is None:
        return [None]*len(normalized)
    out = []
    for i, xy in enumerate(target[:, 0]):
        valid = (status[i, 0] and reverse[i, 0] and error[i, 0] < 35
                 and np.linalg.norm(source[i, 0]-back[i, 0]) < 1.5
                 and np.isfinite(xy).all() and 0 <= xy[0] < w-1 and 0 <= xy[1] < h-1)
        out.append(tuple((xy/scale).tolist()) if valid else None)
    return out


def sample_density(logp, penalty, rng):
    value = np.asarray(logp, dtype=np.float64)-penalty
    if value.ndim != 2 or not np.isfinite(value).all():
        raise ValueError('Invalid model probability map')
    prob = np.exp(value-value.max())
    prob /= prob.sum()
    y, x = divmod(int(rng.choice(prob.size, p=prob.ravel())), value.shape[1])
    return x/max(1, value.shape[1]-1), y/max(1, value.shape[0]-1)


class TargetStatistics:
    """Rolling, motion-mapped spatial revisits; not object recognition or gaze data."""
    def __init__(self, window=60., revisit_window=10., capacity=512):
        self.window = window
        self.revisit_window = revisit_window
        self.events = deque(maxlen=capacity)
        self.sequence = 0
        self.started = None

    def reset(self):
        self.events.clear()
        self.sequence = 0
        self.started = None

    def expire(self, now):
        while self.events and now-self.events[0]['stamp'] > self.window:
            self.events.popleft()

    def positions(self):
        return [event['point'] for event in self.events if event['point'] is not None]

    def update_positions(self, mapped):
        iterator = iter(mapped)
        for event in self.events:
            if event['point'] is not None:
                event['point'] = next(iterator)

    def add(self, target, now, frame_size):
        self.expire(now)
        w, h = frame_size
        radius = .10*min(w, h)
        def close(event):
            point = event['point']
            return (point is not None and now-event['stamp'] <= self.revisit_window
                    and math.hypot((point[0]-target[0])*w, (point[1]-target[1])*h) <= radius)
        nearby = next((event for event in reversed(self.events) if close(event)), None)
        previous = self.events[-1] if self.events else None
        # A return requires a reliably tracked intervening target outside this area.
        repeated = previous is not None and close(previous)
        returned = (nearby is not None and previous is not None
                    and previous['point'] is not None and not repeated)
        kind = 'repeat' if repeated else ('return' if returned else 'new')
        self.sequence += 1
        if self.started is None:self.started = now
        self.events.append(dict(number=self.sequence, stamp=now, elapsed=now-self.started,
            selected=tuple(target), point=tuple(target), kind=kind,
            gap=now-nearby['stamp'] if returned else None))

    def snapshot(self, now):
        self.expire(now)
        returns = [event for event in self.events if event['kind'] == 'return']
        repeats = sum(event['kind'] == 'repeat' for event in self.events)
        count = len(self.events)
        return dict(count=count, returns=len(returns), repeats=repeats,
            return_share=len(returns)/count if count else 0.,
            mean_return_seconds=sum(event['gap'] for event in returns)/len(returns) if returns else None,
            tracked=sum(event['point'] is not None for event in self.events),
            rows=[dict(number=e['number'], elapsed=e['elapsed'], x=e['selected'][0],
                       y=e['selected'][1], kind=e['kind'], gap=e['gap']) for e in list(self.events)[-10:]])


def orient_scene_frame(frame, unmirror=True):
    """Correct source mirroring before both inference and preview, exactly once."""
    return frame[:, ::-1].copy() if unmirror else frame
