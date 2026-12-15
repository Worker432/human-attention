"""Modern AVFoundation discovery through the Continuity-enabled native helper."""
import json
import subprocess
import sys
from pathlib import Path


def enumerate_cameras():
    if sys.platform != 'darwin':raise RuntimeError('Именованный список камер пока поддерживается на Mac.')
    from native_camera import devices
    return devices()


def resolve_camera_id(device_id, devices):
    for device in devices:
        if device['id']==device_id:return device['index']
    raise RuntimeError('Выбранная камера отключена или больше не доступна. Обновите список и подключите iPhone заново.')


def resolve_for_capture(device_id):
    return resolve_camera_id(device_id,enumerate_cameras())


if __name__=='__main__':
    try:print(json.dumps(enumerate_cameras(),ensure_ascii=False))
    except Exception as exc:print(str(exc),file=sys.stderr);raise SystemExit(1)
