"""Offline, frame-by-frame model attention export. Video output has no audio."""
import argparse
from collections import deque
import json
import math
from pathlib import Path
import shutil
import tempfile

import cv2
import numpy as np

from live_attention import sample_density, scene_changed, track_points
from live_camera_worker import Predictor


def process_video(source, output, interval=.8, seed=42, max_side=640,
                  device='cpu', predictor=None, progress=None, cancelled=None):
    if not math.isfinite(interval) or interval <= 0:
        raise ValueError('Интервал должен быть положительным')
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists():
        raise ValueError('Папка результатов уже существует. Выберите новое имя.')
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix='.video-attention-', dir=output.parent))
    capture = cv2.VideoCapture(str(source))
    writers = []
    completed = False
    try:
        if not capture.isOpened():
            raise ValueError('Не удалось открыть видео')
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError('Не удалось определить частоту кадров')
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        predictor = predictor or Predictor(device, max_side)
        rng = np.random.default_rng(seed)
        history = deque(maxlen=4)
        trail = deque(maxlen=60)
        previous = None
        next_target = 0.
        target = None
        count = 0
        size = None
        with (staging/'frames.jsonl').open('w') as records:
            while True:
                if cancelled and cancelled():
                    raise InterruptedError('Обработка отменена')
                ok, frame = capture.read()
                if not ok:
                    break
                h, w = frame.shape[:2]
                if size is None:
                    size = (w, h)
                    # Pad odd dimensions for codecs requiring even frame sizes.
                    encoded = (w+w%2, h+h%2)
                    for name in ('flow.mp4', 'heatmap.mp4'):
                        writer = cv2.VideoWriter(str(staging/name), cv2.VideoWriter_fourcc(*'mp4v'), fps, encoded)
                        writers.append(writer)
                        if not writer.isOpened():
                            raise RuntimeError('Кодек MP4 недоступен')
                if size != (w, h):
                    raise ValueError('Размер кадров изменился внутри видео')
                stamp = count/fps
                reset = previous is not None and scene_changed(previous, frame)
                if reset:
                    history.clear(); trail.clear(); target = None; next_target = stamp
                elif previous is not None:
                    points = list(history)+list(trail)+([target] if target else [])
                    mapped = track_points(cv2.cvtColor(previous, cv2.COLOR_BGR2GRAY),
                                          cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), points)
                    old_history = mapped[:len(history)]
                    history.clear()
                    for point in old_history:
                        if point is None:
                            history.clear()
                        else:
                            history.append(point)
                    old_trail = mapped[len(old_history):len(old_history)+len(trail)]
                    trail.clear()
                    # Do not connect a path across a lost correspondence.
                    for point in old_trail:
                        if point is None:
                            trail.clear()
                        else:
                            trail.append(point)
                    target = mapped[-1] if target is not None else None
                hx = [p[0] for p in history]
                hy = [p[1] for p in history]
                logp, _, _ = predictor.predict(frame, hx, hy, [], 4., strength=0.)
                logp = np.asarray(logp, dtype=np.float64)
                if logp.ndim != 2 or not np.isfinite(logp).all():
                    raise ValueError('Некорректная карта вероятности')
                density = np.exp(logp-logp.max())
                levels = cv2.resize(density, (w, h), interpolation=cv2.INTER_LINEAR)
                colors = cv2.applyColorMap(np.uint8(np.clip(levels*255, 0, 255)), cv2.COLORMAP_TURBO)
                alpha = (levels*.65)[..., None]
                heatmap = np.uint8(frame*(1-alpha)+colors*alpha)
                chosen = target is None or stamp >= next_target
                if chosen:
                    target = sample_density(logp, np.zeros_like(logp), rng)
                    history.append(target); trail.append(target)
                    next_target = stamp+interval
                flow = frame.copy()
                pixels = [(round(x*(w-1)), round(y*(h-1))) for x, y in trail]
                if len(pixels) > 1:
                    cv2.polylines(flow, [np.array(pixels, np.int32)], False, (0, 220, 255), 2, cv2.LINE_AA)
                for point in pixels:
                    cv2.circle(flow, point, 4, (0, 220, 255), -1, cv2.LINE_AA)
                if target:
                    point = (round(target[0]*(w-1)), round(target[1]*(h-1)))
                    cv2.circle(flow, point, 9, (255, 255, 255), 2, cv2.LINE_AA)
                for writer, rendered in zip(writers, (flow, heatmap)):
                    cv2.putText(rendered, 'MODEL PREDICTION - DeepGaze III', (10, 24),
                                cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1, cv2.LINE_AA)
                    writer.write(cv2.copyMakeBorder(rendered, 0, h%2, 0, w%2, cv2.BORDER_REPLICATE))
                records.write(json.dumps(dict(frame=count, time_seconds=stamp, target=target,
                                              new_target=chosen, scene_reset=reset))+'\n')
                previous = frame
                count += 1
                if progress:
                    progress(count, total)
        if not count:
            raise ValueError('В видео нет доступных кадров')
        if total > 0 and count < total:
            raise ValueError(f'Видео прочитано не полностью: {count} из {total} кадров')
        for writer in writers:
            writer.release()
        report = dict(source=str(source), model='DeepGazeIII', data_source='model_prediction',
                      frames=count, fps=fps, width=size[0], height=size[1], seed=seed,
                      fixation_interval_seconds=interval, audio=False,
                      heatmap='Per-frame conditional next-target density; relative peak-normalized colors',
                      motion='Optical-flow mapped history; reset on scene cuts', max_side=max_side,
                      flow='Last 60 model targets, mapped into the current frame')
        (staging/'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
        staging.rename(output)
        completed = True
        return report
    finally:
        capture.release()
        for writer in writers:
            writer.release()
        if not completed:
            shutil.rmtree(staging, ignore_errors=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source'); parser.add_argument('output')
    parser.add_argument('--interval', type=float, default=.8)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max-side', type=int, default=640)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--stop-file', type=Path)
    args = parser.parse_args()
    stop_file = args.stop_file
    del args.stop_file
    process_video(**vars(args), cancelled=lambda: stop_file is not None and stop_file.exists(), progress=lambda done, total: print(f'{done}/{total}', flush=True))
