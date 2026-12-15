"""Qt front end for offline video export, inference runs outside the UI thread."""
from datetime import datetime
from pathlib import Path
import threading
import subprocess
import tempfile
import os

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QFormLayout, QLineEdit,
    QPushButton, QFileDialog, QLabel, QDoubleSpinBox, QProgressBar)


class VideoJob(QThread):
    progress = Signal(int, int)
    succeeded = Signal(str)
    failed = Signal(str)

    def __init__(self, source, output, interval, parent):
        super().__init__(parent)
        self.source, self.output, self.interval = source, output, interval
        self.stop = threading.Event()
        self.stop_file = None

    def run(self):
        base = Path(__file__).resolve().parent
        executable = base / ('.venv-detector/Scripts/python.exe' if os.name == 'nt'
                             else '.venv-detector/bin/python')
        try:
            if not executable.is_file():
                raise RuntimeError('Выполните «Настроить прогноз»: окружение модели не найдено.')
            with tempfile.TemporaryDirectory(prefix='video-job-') as temporary:
                self.stop_file = Path(temporary)/'stop'
                if self.stop.is_set():
                    self.stop_file.touch()
                command = [str(executable), '-u', str(base/'video_attention.py'),
                           self.source, self.output, '--interval', str(self.interval),
                           '--stop-file', str(self.stop_file)]
                with tempfile.TemporaryFile(mode='w+t') as errors:
                    process = subprocess.Popen(command, cwd=base, stdout=subprocess.PIPE,
                                               stderr=errors, text=True)
                    try:
                        for line in process.stdout:
                            values = line.strip().split('/')
                            if len(values) == 2 and all(v.isdigit() for v in values):
                                self.progress.emit(int(values[0]), int(values[1]))
                        code = process.wait()
                    finally:
                        process.stdout.close()
                        if process.poll() is None:
                            self.stop_file.touch()
                            process.wait()
                    if code:
                        errors.seek(0)
                        detail = errors.read().strip().splitlines()
                        raise RuntimeError(detail[-1] if detail else 'Ошибка обработки видео')
            self.succeeded.emit(self.output)
        except Exception as exc:
            self.failed.emit(str(exc))


class VideoPanel(QWidget):
    def __init__(self):
        super().__init__()
        self.job = None
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel('Прогноз внимания на видео'))
        note = QLabel('Каждый кадр обрабатывается DeepGaze III. Сохраняются два MP4: маршрут и карта вероятности следующей точки. Скорость видео сохраняется, звук не переносится. Обработка может быть значительно медленнее воспроизведения.')
        note.setWordWrap(True); layout.addWidget(note)
        form = QFormLayout()
        self.source = QLineEdit(); form.addRow('Видео', self.source)
        choose = QPushButton('Выбрать видео…'); choose.clicked.connect(self.choose)
        form.addRow(choose)
        self.interval = QDoubleSpinBox(); self.interval.setRange(.05, 10)
        self.interval.setValue(.8); self.interval.setSuffix(' с')
        form.addRow('Интервал выбора цели', self.interval)
        layout.addLayout(form)
        self.start = QPushButton('Обработать и сохранить…'); self.start.clicked.connect(self.begin)
        layout.addWidget(self.start)
        self.cancel = QPushButton('Отменить'); self.cancel.setEnabled(False)
        self.cancel.clicked.connect(self.stop_job); layout.addWidget(self.cancel)
        self.bar = QProgressBar(); layout.addWidget(self.bar)
        self.status = QLabel('Выберите исходное видео.'); self.status.setWordWrap(True)
        layout.addWidget(self.status); layout.addStretch()

    def choose(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Видео', '', 'Видео (*.mp4 *.mov *.avi *.mkv);;Все файлы (*)')
        if path:
            self.source.setText(path)

    def begin(self):
        if not Path(self.source.text()).is_file():
            self.status.setText('Выберите существующее видео.'); return
        folder = QFileDialog.getExistingDirectory(self, 'Папка для результатов')
        if not folder:
            return
        output = str(Path(folder)/('video-attention-'+datetime.now().strftime('%Y%m%d-%H%M%S-%f')))
        self.job = VideoJob(self.source.text(), output, self.interval.value(), self)
        self.job.progress.connect(self.update_progress)
        self.job.succeeded.connect(lambda path: self.status.setText('Сохранено: '+path))
        self.job.failed.connect(self.status.setText)
        self.job.finished.connect(self.finished)
        self.start.setEnabled(False); self.cancel.setEnabled(True)
        self.status.setText('Загрузка модели и обработка…'); self.bar.setRange(0, 0)
        self.job.start()

    def update_progress(self, count, total):
        self.bar.setRange(0, max(total, count)); self.bar.setValue(count)
        self.status.setText(f'Обработано кадров: {count} / {total if total else "?"}')

    def finished(self):
        self.start.setEnabled(True); self.cancel.setEnabled(False)
        self.bar.setRange(0, 100); self.bar.setValue(0)

    def stop_job(self):
        if self.job:
            self.job.stop.set()
            if self.job.stop_file and self.job.stop_file.parent.exists():
                self.job.stop_file.touch()
            self.status.setText('Отмена после завершения текущего кадра…')

    def closeEvent(self, event):
        if self.job and self.job.isRunning():
            self.stop_job(); event.ignore()
        else:
            event.accept()
