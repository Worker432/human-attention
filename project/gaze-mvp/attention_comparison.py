"""Paired static-frame ablation of EXTRA inhibition, not DeepGaze's own history."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import time
import uuid
import numpy as np
from live_attention import AttentionMemory, TargetStatistics, sample_density
from scanpath_prediction import BASE, DEEPGAZE_COMMIT
import live_defaults as defaults


def summarize(points, kinds, gaps, size=(1., 1.)):
    bins = Counter((min(7, int(x*8)), min(5, int(y*6))) for x, y in points)
    n = len(points)
    w, h = size
    jumps = [math.hypot((b[0]-a[0])*w, (b[1]-a[1])*h)/math.hypot(w,h) for a,b in zip(points, points[1:])]
    entropy = -sum((v/n)*math.log(v/n) for v in bins.values())/math.log(48) if n else 0.
    return dict(targets=n, mean_jump_fraction=float(np.mean(jumps)) if jumps else 0., returns=sum(k == 'return' for k in kinds),
                repeats=sum(k == 'repeat' for k in kinds),
                return_share=sum(k == 'return' for k in kinds)/n if n else 0.,
                repeat_share=sum(k == 'repeat' for k in kinds)/n if n else 0.,
                unique_cells=len(bins), spatial_entropy=entropy,
                mean_return_seconds=float(np.mean(gaps)) if gaps else None)


def run_condition(next_density, size, seed, steps, interval, recovery, enabled, progress=None, strength=5.):
    """Virtual, equal time steps in both arms; never wall-clock inference timing."""
    rng = np.random.default_rng(seed)
    memory = AttentionMemory(recovery, strength=strength)
    statistics = TargetStatistics()
    history = []
    records = []
    w, h = size
    for step in range(steps):
        now = step*interval
        logp = next_density(history)
        penalty = memory.penalty(w, h, now) if enabled else np.zeros((h, w))
        point = sample_density(logp, penalty, rng)
        statistics.add(point, now, (w, h))
        event = statistics.events[-1]
        records.append(dict(step=step+1, virtual_seconds=now, x=point[0], y=point[1],
                            kind=event['kind'], return_seconds=event['gap']))
        memory.add(*point, now)
        history = (history+[point])[-4:]
        if progress is not None:progress(step+1, point)
    metrics = summarize([(r['x'], r['y']) for r in records], [r['kind'] for r in records],
                        [r['return_seconds'] for r in records if r['return_seconds'] is not None], size)
    return dict(seed=seed, memory_enabled=enabled, metrics=metrics, targets=records)


def aggregate(trials):
    keys = ['return_share', 'repeat_share', 'unique_cells', 'spatial_entropy', 'mean_jump_fraction']
    return {key: float(np.mean([trial['metrics'][key] for trial in trials])) for key in keys}


def build_report(trials, config):
    groups = {name: [t for t in trials if t['memory_enabled'] == enabled]
              for name, enabled in [('with_memory', True), ('without_memory', False)]}
    seeds = [[t['seed'] for t in group] for group in groups.values()]
    if not seeds[0] or seeds[0] != seeds[1] or len(set(seeds[0])) != len(seeds[0]):
        raise ValueError('Unpaired seeds')
    means = {name: aggregate(group) for name, group in groups.items()}
    paired = []
    for a, b in zip(groups['with_memory'], groups['without_memory']):
        if a['seed'] != b['seed']:raise ValueError('Unpaired seeds')
        paired.append(dict(seed=a['seed'], **{key: a['metrics'][key]-b['metrics'][key]
                      for key in means['with_memory']}))
    return dict(schema=1, experiment='extra_inhibition_static_frame', config=config,
                means=means, paired_differences=paired, trials=trials,
                note='One static scene, five paired seeds; descriptive comparison, not human-gaze validation. DeepGaze history remains enabled in both arms. Timing is virtual. Larger diversity or fewer returns alone does not establish better gaze.')


def build_strength_report(trials, config):
    groups = {condition['key']: sorted([t for t in trials if t['condition'] == condition['key']], key=lambda t:t['seed'])
              for condition in config['conditions']}
    expected = config['seeds']
    if any([t['seed'] for t in group] != expected for group in groups.values()):
        raise ValueError('Unpaired strength trials')
    means = {key:aggregate(group) for key,group in groups.items()}
    differences = {}
    for key, group in groups.items():
        if key == 'off':continue
        differences[key] = [dict(seed=a['seed'], **{metric:a['metrics'][metric]-b['metrics'][metric]
                           for metric in means[key]}) for a,b in zip(group, groups['off'])]
    return dict(schema=2, experiment='inhibition_strength_static_frame', config=config,
        means=means, paired_differences=differences, trials=trials,
        note='Same frame and paired seeds. Extra inhibition strength only; history and decay unchanged. No automatic best-strength or human-gaze claim.')


def save_frame(folder, frame):
    import cv2
    ok, encoded = cv2.imencode('.png', frame)
    if not ok:raise RuntimeError('Не удалось сохранить стоп-кадр')
    data = encoded.tobytes()
    (folder/'frame.png').write_bytes(data)
    return dict(file='frame.png', sha256=hashlib.sha256(data).hexdigest(),
                width=frame.shape[1], height=frame.shape[0])


def emit(**packet):
    print(json.dumps(packet, ensure_ascii=False, allow_nan=False), flush=True)


def main(args):
    import base64
    import cv2
    import torch
    from live_camera_worker import LatestCamera
    from prepared_scanpath import PreparedScanpath
    from scanpath_prediction import load_model, center_bias
    torch.set_num_threads(4)
    device = 'mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')
    if getattr(args, 'frame_stdin', False):
        emit(event='status', text='Получаем показанный кадр, повторно камеру не открываем…')
        payload = __import__('sys').stdin.buffer.readline(8*1024*1024)
        raw = base64.b64decode(payload, validate=False)
        frame = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:raise ValueError('Не удалось получить стоп-кадр из окна камеры')
    else:
        camera = LatestCamera(args.camera)
        camera.start()
        try:
            deadline = time.monotonic()+10
            while camera.snapshot() is None:
                if camera.error:raise RuntimeError(camera.error)
                if time.monotonic() > deadline:raise RuntimeError('Камера не ответила за 10 секунд')
                time.sleep(.03)
            _, _, frame = camera.snapshot()
            frame = frame.copy()
        finally:
            camera.shutdown();camera.join(timeout=4)
    ok, jpeg = cv2.imencode('.jpg', frame)
    if ok:emit(event='comparison_preview', jpeg=base64.b64encode(jpeg).decode('ascii'))
    emit(event='status', text='Стоп-кадр получен. Загружаем модель для сравнения…')
    h, w = frame.shape[:2]
    scale = 320/max(h, w)
    w, h = max(32, round(w*scale)), max(32, round(h*scale))
    rgb = cv2.cvtColor(cv2.resize(frame, (w, h)), cv2.COLOR_BGR2RGB)
    model = load_model(device)
    image = torch.from_numpy(rgb.copy()).permute(2, 0, 1)[None].float().to(device)
    bias, bias_sha = center_bias(w, h)
    bias = torch.from_numpy(bias)[None].to(device)
    prepared = PreparedScanpath(model, image)
    def density(history):
        points = history or [(.5, .5)]
        xs = [points[i][0]*(w-1) if len(points) >= -i else float('nan') for i in model.included_fixations]
        ys = [points[i][1]*(h-1) if len(points) >= -i else float('nan') for i in model.included_fixations]
        with torch.inference_mode():
            return prepared(bias, torch.tensor([xs], device=device), torch.tensor([ys], device=device)).cpu().numpy()[0, 0]
    sweep = getattr(args, 'strength_sweep', False)
    strength = getattr(args, 'strength', defaults.STRENGTH)
    conditions = ([dict(key='off', label='Без подавления', strength=0.),
                   dict(key='weak', label='Слабое', strength=2.5),
                   dict(key='current', label='Среднее', strength=5.),
                   dict(key='strong', label='Сильное', strength=8.)] if sweep else
                  [dict(key='with_memory', label='С памятью', strength=strength),
                   dict(key='without_memory', label='Без подавления', strength=0.)])
    trials = []
    completed = 0
    total = 5*60*len(conditions)
    for index, seed in enumerate(range(42, 47)):
        # Rotate condition order; no state is carried between trials.
        order = conditions[index%len(conditions):]+conditions[:index%len(conditions)]
        for condition in order:
            enabled = condition['strength'] > 0
            emit(event='status', text=f"Сравнение {index+1}/5 · {condition['label']} · 60 целей")
            def progress(step, point):
                if step%5 == 0:
                    emit(event='comparison_progress', completed=completed+step, total=total, target=point,
                         text=f"Стоп-кадр · {condition['label']} · {completed+step}/{total} целей")
            trial = run_condition(density, (w, h), seed, 60, args.interval, args.recovery, enabled, progress, condition['strength'])
            trial['strength'] = condition['strength']
            if sweep:trial['condition'] = condition['key']
            else:trial['memory_enabled'] = condition['key'] == 'with_memory'
            trials.append(trial)
            completed += 60
    trials.sort(key=lambda t: (t.get('condition', str(not t['memory_enabled'])), t['seed']))
    config = dict(interval_seconds=args.interval, recovery_seconds=args.recovery, strength=strength,
        seeds=list(range(42, 47)), steps_per_trial=60, size=[w, h], grid=[8, 6],
        frame_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(), centerbias_sha256=bias_sha,
        device=device, torch=str(torch.__version__), deepgaze_commit=DEEPGAZE_COMMIT,
        history_enabled_in_both=True, revisit_window_seconds=10, radius_short_side=.10,
        created_utc=datetime.now(timezone.utc).isoformat())
    if sweep:config['conditions'] = conditions
    report = build_strength_report(trials, config) if sweep else build_report(trials, config)
    folder = Path(getattr(args, 'output', BASE/'collected/attention-comparisons'))/(datetime.now().strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:8])
    folder.mkdir(parents=True)
    report['frame'] = save_frame(folder, frame)
    (folder/'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    columns = conditions
    lines = ['# Сравнение дополнительной памяти', '',
        '| Показатель | '+' | '.join(c['label'] for c in columns)+' |',
        '|---|'+'---:|'*len(columns)]
    for label, key, fmt in [('Возвраты','return_share','.1%'), ('Повторы рядом','repeat_share','.1%'),
        ('Ячеек из 48','unique_cells','.1f'), ('Разнообразие','spatial_entropy','.3f'),
        ('Средний переход, доля диагонали','mean_jump_fraction','.1%')]:
        lines.append('| '+label+' | '+' | '.join(format(report['means'][c['key']][key],fmt) for c in columns)+' |')
    lines += ['', 'Один стоп-кадр, пять одинаковых seed, по 60 целей. Условное время шага '+str(args.interval)+' с.',
        'История DeepGaze включена во всех режимах. Меняется только сила дополнительного подавления.',
        'Слабое: 2.5; среднее: 5; сильное: 8. Затухание, радиус и интервал одинаковы.' if sweep else 'Сила подавления: '+str(strength),
        'Более длинные переходы и большее разнообразие сами по себе не доказывают более человеческий взгляд.',
        'Стоп-кадр: frame.png. Все маршруты, параметры и парные разности: report.json. Видео не записывается.']
    (folder/'report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    emit(event='session', text='Сравнение сохранено', path=str(folder))
    emit(event='comparison', means=report['means'], conditions=conditions if sweep else None)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--camera', type=int, default=0)
    p.add_argument('--strength-sweep', action='store_true')
    p.add_argument('--strength', type=float, default=defaults.STRENGTH)
    p.add_argument('--frame-stdin', action='store_true')
    p.add_argument('--output', type=Path, default=BASE/'collected/attention-comparisons')
    p.add_argument('--interval', type=float, default=defaults.INTERVAL_SECONDS)
    p.add_argument('--recovery', type=float, default=defaults.RECOVERY_SECONDS)
    args = p.parse_args()
    try:
        if args.interval <= 0 or args.recovery <= 0 or not math.isfinite(args.strength) or args.strength < 0:raise ValueError('Интервалы должны быть положительными')
        main(args)
    except Exception as exc:
        emit(event='error', text=str(exc));raise SystemExit(1)
