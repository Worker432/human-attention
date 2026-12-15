"""Local AVFoundation helper with its own explicit Continuity Camera declaration."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess

BASE=Path(__file__).resolve().parent
CACHE=BASE/'.cache/camera-bridge'


def ensure_bridge():
    import fcntl
    CACHE.mkdir(parents=True,exist_ok=True)
    with (CACHE/'build.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        source=BASE/'native/CameraBridge.swift';plist=BASE/'native/CameraBridge-Info.plist'
        signature=hashlib.sha256(source.read_bytes()+plist.read_bytes()).hexdigest()
        app=CACHE/'Human Attention Camera.app'
        binary=app/'Contents/MacOS/CameraBridge'
        stamp=CACHE/'version'
        if binary.exists() and stamp.exists() and stamp.read_text()==signature:return binary
        binary.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(plist,app/'Contents/Info.plist')
        env=os.environ.copy();env['CLANG_MODULE_CACHE_PATH']=str(CACHE/'modules')
        command=['xcrun','swiftc','-swift-version','5','-O','-module-cache-path',str(CACHE/'modules'),str(source),
                 '-Xlinker','-sectcreate','-Xlinker','__TEXT__','-Xlinker','__info_plist','-Xlinker',str(plist),'-o',str(binary)]
        result=subprocess.run(command,capture_output=True,text=True,env=env,timeout=180)
        if result.returncode:raise RuntimeError('Не удалось собрать модуль камеры: '+result.stderr[-2000:])
        result=subprocess.run(['codesign','--force','--sign','-',str(app)],capture_output=True,text=True,timeout=30)
        if result.returncode:raise RuntimeError('Не удалось подписать локальный модуль камеры: '+result.stderr[-500:])
        stamp.write_text(signature)
        return binary


def devices():
    result=subprocess.run([str(ensure_bridge())],capture_output=True,text=True,timeout=10)
    if result.returncode:raise RuntimeError('Служба камер: '+result.stderr[-500:])
    return json.loads(result.stdout)


def read_frame(stream):
    header=stream.read(4)
    if not header:return None
    if len(header)!=4:raise RuntimeError('Неполный заголовок кадра')
    size=struct.unpack('<I',header)[0]
    if not 0<size<=8*1024*1024:raise RuntimeError('Некорректный размер кадра')
    data=bytearray()
    while len(data)<size:
        chunk=stream.read(size-len(data))
        if not chunk:raise RuntimeError('Поток камеры оборвался')
        data.extend(chunk)
    return bytes(data)


def authorization_status():
    return subprocess.check_output([str(ensure_bridge()),'--authorization-status'],text=True,timeout=10).strip()
