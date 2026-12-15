"""Latest-frame camera, single-flight DeepGaze and motion-aware temporal memory."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import signal
import sys
import threading
import subprocess
import time
from collections import deque

import cv2
import numpy as np
from scanpath_prediction import BASE, load_model, center_bias
from live_session import LiveSession
import live_defaults as defaults
from live_attention import AttentionMemory, TargetStatistics, Visit, scene_changed, track_points, sample_density, orient_scene_frame


class LatestCamera(threading.Thread):
    def __init__(self, index, unmirror=defaults.UNMIRROR):
        super().__init__(daemon=True)
        self.index = index
        self.unmirror = unmirror
        self.lock = threading.Lock()
        self.latest = None
        self.device_id = None
        self.bridge = None
        self.error = None
        self.stop = threading.Event()

    def shutdown(self):
        self.stop.set()
        if self.bridge is not None and self.bridge.poll() is None:self.bridge.terminate()

    def run_native(self):
        from native_camera import ensure_bridge, devices, read_frame
        proc = None
        try:
            if self.stop.is_set():return
            device_id = self.device_id
            if device_id is None:
                available = devices()
                if not 0 <= self.index < len(available):raise RuntimeError('Камера больше не обнаружена. Обновите список.')
                device_id = available[self.index]['id']
            proc = subprocess.Popen([str(ensure_bridge()), '--capture', device_id], stdin=subprocess.DEVNULL,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            self.bridge = proc
            seq = 0
            while not self.stop.is_set():
                data = read_frame(proc.stdout)
                if data is None:
                    if self.stop.is_set():break
                    details = proc.stderr.read().decode('utf-8',errors='replace').strip()
                    raise RuntimeError(details[-1000:] or 'Камера прекратила передачу кадров')
                stamp = time.monotonic()
                frame = cv2.imdecode(np.frombuffer(data,dtype=np.uint8),cv2.IMREAD_COLOR)
                if frame is None:raise RuntimeError('Не удалось прочитать кадр нативной камеры')
                frame = orient_scene_frame(frame,self.unmirror)
                seq += 1
                with self.lock:self.latest = (seq,stamp,frame)
        except Exception as exc:
            if not self.stop.is_set():self.error = str(exc)
        finally:
            if proc is not None:
                if proc.poll() is None:
                    proc.terminate()
                    try:proc.wait(timeout=3)
                    except subprocess.TimeoutExpired:proc.kill();proc.wait()
                proc.stdout.close();proc.stderr.close()
            self.bridge = None

    def run(self):
        if sys.platform == 'darwin':
            self.run_native();return
        backend = cv2.CAP_AVFOUNDATION if sys.platform == 'darwin' else cv2.CAP_ANY
        cap = cv2.VideoCapture(self.index, backend)
        try:
            if not cap.isOpened():
                raise RuntimeError('Камера недоступна. Проверьте разрешение камеры и её номер.')
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            seq = 0
            while not self.stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError('Не удалось получить кадр камеры')
                stamp = time.monotonic()
                factor = min(1., 640/max(frame.shape[:2]))
                frame = cv2.resize(frame, (round(frame.shape[1]*factor), round(frame.shape[0]*factor)))
                frame = orient_scene_frame(frame, self.unmirror)
                seq += 1
                with self.lock:
                    self.latest = (seq, stamp, frame)
        except Exception as exc:
            self.error = str(exc)
        finally:
            cap.release()

    def snapshot(self):
        with self.lock:
            return self.latest


def emit(**value):
    print(json.dumps(value, ensure_ascii=False, allow_nan=False), flush=True)


class Predictor:
    def __init__(self, device, max_side):
        self.device, self.max_side = device, max_side
        self.model = None
        self.bias_cache = {}

    def predict(self, frame, hx, hy, visits, recovery, strength=defaults.STRENGTH):
        import torch
        from scanpath_prediction import load_model, center_bias
        from prepared_scanpath import PreparedScanpath
        started = time.monotonic()
        if self.model is None:
            self.model = load_model(self.device)
        h, w = frame.shape[:2]
        scale = self.max_side/max(h, w)
        w, h = max(32, round(w*scale)), max(32, round(h*scale))
        rgb = cv2.cvtColor(cv2.resize(frame, (w, h)), cv2.COLOR_BGR2RGB)
        image = torch.from_numpy(rgb.copy()).permute(2, 0, 1)[None].float().to(self.device)
        if (w, h) not in self.bias_cache:
            bias, _ = center_bias(w, h)
            self.bias_cache[w, h] = torch.from_numpy(bias)[None].to(self.device)
        # Snapshot history stays tied to the frame passed into this call.
        lags = self.model.included_fixations
        if not hx:
            hx, hy = [.5], [.5]
        xs = [hx[i]*(w-1) if len(hx) >= -i else float('nan') for i in lags]
        ys = [hy[i]*(h-1) if len(hy) >= -i else float('nan') for i in lags]
        with torch.inference_mode():
            lp = PreparedScanpath(self.model, image)(self.bias_cache[w, h],
                torch.tensor([xs], device=self.device), torch.tensor([ys], device=self.device))
        logp = lp.detach().cpu().numpy()[0, 0]
        memory = AttentionMemory(recovery, strength=strength)
        memory.visits.extend(visits)
        return logp, memory.penalty(w, h, started), time.monotonic()-started


def main(args):
    import torch
    torch.set_num_threads(4)
    device = args.device
    if device == 'auto':
        device = 'mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')
    stop = threading.Event()
    for name in ('SIGINT', 'SIGTERM', 'SIGHUP'):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), lambda *_: stop.set())
    camera = LatestCamera(args.camera)
    camera.device_id = getattr(args, 'camera_id', None)
    predictor = Predictor(device, args.max_side)
    pool = ThreadPoolExecutor(max_workers=1)
    memory = AttentionMemory(defaults.RECOVERY_SECONDS, strength=defaults.STRENGTH)
    statistics = TargetStatistics()
    # DeepGaze's chronological history must not bridge a lost correspondence.
    history = deque(maxlen=4)
    rng = np.random.default_rng(42)
    future = None
    source_gray = None
    source_stamp = 0.
    source_generation = 0
    previous = None
    seq = 0
    target = None
    target_stamp = None
    last_prediction = 0.
    last_emit = 0.
    last_control = None
    paused = False
    reset_id = None
    interval = defaults.INTERVAL_SECONDS
    latency = None
    status = 'Загрузка DeepGaze…'
    journal = LiveSession(getattr(args, 'sessions', BASE/'collected/live-camera'),
        dict(device=device, camera=args.camera, camera_backend='native AVFoundation' if sys.platform=='darwin' else 'OpenCV', max_side=args.max_side, max_age=args.max_age,
             seed=42, strength=defaults.STRENGTH, recovery_seconds=defaults.RECOVERY_SECONDS, interval_seconds=defaults.INTERVAL_SECONDS,
             camera_id=getattr(args,'camera_id',None), unmirror=defaults.UNMIRROR, revisit_window_seconds=10., radius_short_side=.10))
    reason = 'stopped'
    last_stats = 0.
    emit(event='session', text='Запись сеанса началась', path=str(journal.path))
    camera.start()
    emit(event='status', text='Камера запускается; модель загружается при первом кадре.')
    try:
        while not stop.is_set() and not (args.control/'stop').exists():
            config = args.control/'settings.json'
            if config.exists():
                stamp = config.stat().st_mtime_ns
                if stamp != last_control:
                    settings = json.loads(config.read_text())
                    last_control = stamp
                    journal.event('settings', values=settings)
                    unmirror = bool(settings.get('unmirror', defaults.UNMIRROR))
                    if camera.unmirror != unmirror:
                        camera.unmirror = unmirror
                        memory.reset();statistics.reset();history.clear();target = None
                        previous = None
                        snapshot = camera.snapshot()
                        if snapshot is not None:seq = snapshot[0]
                        journal.reset('orientation_change')
                    new_pause = bool(settings.get('paused', False))
                    new_reset = settings.get('reset', 0)
                    if reset_id is not None and new_reset != reset_id:
                        statistics.reset()
                        journal.reset('user')
                    if (reset_id is not None and new_reset != reset_id) or new_pause != paused:
                        memory.reset();history.clear();target = None
                    if new_pause != paused:journal.event('pause' if new_pause else 'resume')
                    reset_id = new_reset
                    paused = new_pause
                    new_strength = float(settings.get('strength', defaults.STRENGTH))
                    if not np.isfinite(new_strength) or not 0 <= new_strength <= 10:
                        raise ValueError('Сила подавления должна быть от 0 до 10')
                    if new_strength != memory.strength:
                        memory.generation += 1  # Discard in-flight prediction using the previous strength.
                    memory.strength = new_strength
                    memory.recovery = max(.5, min(15., float(settings.get('recovery', defaults.RECOVERY_SECONDS))))
                    interval = max(.2, min(5., float(settings.get('interval', defaults.INTERVAL_SECONDS))))
            if camera.error:
                raise RuntimeError(camera.error)
            item = camera.snapshot()
            if item is None or item[0] == seq:
                time.sleep(.01)
                continue
            seq, captured, frame = item
            now = time.monotonic()
            if now-captured > .5:
                continue
            gray = cv2.cvtColor(cv2.resize(frame, (320, 240)), cv2.COLOR_BGR2GRAY)
            if previous is not None:
                if scene_changed(previous, gray):
                    memory.reset();statistics.reset();history.clear();target = None
                    journal.reset('scene_change')
                    status = 'Новая сцена — память сброшена'
                else:
                    visits = list(memory.visits)
                    statistics.expire(now)
                    stat_points = statistics.positions()
                    points = [(v.x, v.y) for v in visits]+list(history)+([target] if target else [])+stat_points
                    mapped = track_points(previous, gray, points)
                    memory.visits = deque((Visit(*xy, v.stamp) for v, xy in zip(visits, mapped) if xy is not None), maxlen=64)
                    old_history = mapped[len(visits):len(visits)+len(history)]
                    # Keep only the contiguous suffix of valid history.
                    history.clear()
                    for xy in old_history:
                        if xy is None:history.clear()
                        else:history.append(xy)
                    offset = len(visits)+len(old_history)
                    if target:
                        target = mapped[offset]
                        offset += 1
                    statistics.update_positions(mapped[offset:])
            previous = gray
            memory.expire(now)
            if future is not None and future.done():
                logp, penalty, latency = future.result()
                future = None
                if not paused and memory.generation == source_generation and now-source_stamp <= args.max_age:
                    chosen = sample_density(logp, penalty, rng)
                    moved = track_points(source_gray, gray, [chosen])[0]
                    if moved is not None:
                        target = moved
                        target_stamp = now
                        statistics.add(target, now, (frame.shape[1], frame.shape[0]))
                        journal.fixation(target, now, (frame.shape[1], frame.shape[0]),
                            statistics.events[-1], latency, now-source_stamp, now-captured, memory.recovery, interval, memory.strength)
                        memory.add(*target, now)
                        history.append(target)
                        status = 'Смотрим вокруг'
                    else:
                        journal.event('prediction_dropped', reason='correspondence_lost', source_age_seconds=now-source_stamp)
                        status = 'Движение сцены — выбираем заново'
                else:
                    journal.event('prediction_dropped', reason='paused' if paused else ('memory_changed' if memory.generation != source_generation else 'stale'), source_age_seconds=now-source_stamp)
                    status = 'Устаревший прогноз пропущен'
            if future is None and not paused and now-last_prediction >= interval:
                source_gray = gray.copy()
                source_stamp, source_generation = captured, memory.generation
                visits = [Visit(v.x, v.y, v.stamp) for v in memory.visits]
                points = list(history)
                future = pool.submit(predictor.predict, frame.copy(), [p[0] for p in points],
                                     [p[1] for p in points], visits, memory.recovery, memory.strength)
                last_prediction = now
            if now-last_stats >= 1.:
                journal.event('statistics', now=now, values=statistics.snapshot(now))
                last_stats = now
            if now-last_emit >= .08:
                ok, jpeg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ok:
                    emit(event='frame', jpeg=base64.b64encode(jpeg).decode('ascii'), target=target,
                         target_age=now-target_stamp if target_stamp is not None and target is not None else None,
                         memory=[dict(x=v.x, y=v.y, strength=float(np.exp(-(now-v.stamp)/memory.recovery))) for v in memory.visits],
                         status='Прогноз на паузе' if paused else status, latency=latency,
                         frame_age=now-captured, device=device, busy=future is not None,
                         statistics=statistics.snapshot(now))
                last_emit = now
    except Exception as exc:
        reason = 'error'
        journal.event('error', message=str(exc))
        raise
    finally:
        try:
            journal.close(reason)
        finally:
            camera.shutdown()
            camera.join(timeout=4)
            pool.shutdown(wait=True, cancel_futures=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--camera', type=int, default=0)
    p.add_argument('--camera-id')
    p.add_argument('--sessions', type=Path, default=BASE/'collected/live-camera')
    p.add_argument('--control', type=Path, required=True)
    p.add_argument('--device', choices=['auto', 'cpu', 'mps', 'cuda'], default='auto')
    p.add_argument('--max-side', type=int, default=320)
    p.add_argument('--max-age', type=float, default=3.)
    args = p.parse_args()
    try:
        main(args)
    except Exception as exc:
        emit(event='error', text=str(exc))
        sys.exit(1)
