"""Native camera preview; heavy model runs in its separate environment."""
import base64
import json
import math
import os
from pathlib import Path
import tempfile
import time

from PySide6.QtCore import QProcess, QRectF, Qt, QTimer, QUrl, QByteArray, QBuffer, QIODevice
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QRadialGradient, QDesktopServices
from PySide6.QtWidgets import (QApplication, QCheckBox, QDialog, QDoubleSpinBox,
    QFormLayout, QHBoxLayout, QLabel, QPushButton, QSpinBox, QVBoxLayout, QWidget,
    QTableWidget, QTableWidgetItem, QHeaderView, QAbstractItemView, QProgressBar, QFileDialog, QSlider, QComboBox)

import live_defaults as defaults

BASE = Path(__file__).resolve().parent


class CameraCanvas(QWidget):
    def __init__(self):
        super().__init__()
        self.image = QImage()
        self.target = None
        self.point = None
        self.memory = []
        self.show_memory = True
        self.last_tick = time.monotonic()
        self.setMinimumSize(480, 320)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(16)

    def tick(self):
        now = time.monotonic()
        dt = min(.1, now-self.last_tick)
        self.last_tick = now
        if self.target is None:
            self.point = None
        elif self.point is None:
            self.point = self.target
        else:
            dx, dy = self.target[0]-self.point[0], self.target[1]-self.point[1]
            distance = math.hypot(dx, dy)
            factor = min(1., dt*.85/max(distance, 1e-9))
            self.point = (self.point[0]+dx*factor, self.point[1]+dy*factor)
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor('#e9e8e2'))
        if self.image.isNull():
            p.setPen(QColor('#687160'))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, 'Поставьте камеру так, чтобы она видела сцену.\nЗатем нажмите «Включить камеру».')
            return
        scale = min(self.width()/self.image.width(), self.height()/self.image.height())
        w, h = self.image.width()*scale, self.image.height()*scale
        rect = QRectF((self.width()-w)/2, (self.height()-h)/2, w, h)
        p.drawImage(rect, self.image)
        p.setClipRect(rect)
        if self.show_memory:
            for visit in self.memory:
                x, y = rect.x()+visit['x']*w, rect.y()+visit['y']*h
                radius = min(w, h)*.10
                gradient = QRadialGradient(x, y, radius)
                color = QColor('#eea451')
                color.setAlpha(round(95*min(1., visit['strength'])))
                gradient.setColorAt(0, color)
                gradient.setColorAt(1, QColor(238, 164, 81, 0))
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(gradient)
                p.drawEllipse(QRectF(x-radius, y-radius, radius*2, radius*2))
        if self.point is not None:
            x, y = rect.x()+self.point[0]*w, rect.y()+self.point[1]*h
            p.setBrush(QColor('#d87846'))
            p.setPen(QPen(QColor('#fff9ec'), 3))
            p.drawEllipse(QRectF(x-9, y-9, 18, 18))
            p.setPen(QPen(QColor('#fff9ec'), 1))
            p.drawLine(int(x-17), int(y), int(x+17), int(y))
            p.drawLine(int(x), int(y-17), int(x), int(y+17))


class LiveCameraPanel(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Взгляд вокруг')
        self.resize(1100, 920)
        self.setStyleSheet((BASE/'prediction_style.qss').read_text().replace('__CHECK_ICON__', str(BASE/'icons/check.svg')).replace('__SPIN_UP_ICON__', str(BASE/'icons/chevron-up.svg')).replace('__SPIN_DOWN_ICON__', str(BASE/'icons/chevron-down.svg')))
        self.setObjectName('predictionWindow')
        self.temp = tempfile.TemporaryDirectory(prefix='deepgaze-camera-')
        self.control = Path(self.temp.name)
        self.permission_process = QProcess(self)
        self.permission_process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self.permission_process.finished.connect(self.permission_done)
        self.permission_process.errorOccurred.connect(self.permission_error)
        self.permission_denied = False
        self.process = QProcess(self)
        self.process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self.process.readyReadStandardOutput.connect(self.read_output)
        self.process.started.connect(self.send_comparison_frame)
        self.frame_payload = None
        self.process.finished.connect(self.on_process_finished)
        self.process.errorOccurred.connect(self.process_error)
        self.buffer = b''
        self.error_tail = ''
        self.session_path = None
        self.reset_id = 0
        self.paused = False
        self.closing = False
        self.stopping = False
        self.comparing = False
        self.pending_comparison = False
        self.sweep_comparison = False
        self.comparison_means = None
        self.comparison_conditions = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 22, 24, 22)
        title = QLabel('Взгляд вокруг')
        title.setObjectName('pageTitle')
        layout.addWidget(title)
        subtitle = QLabel('Камера показывает мир. Модель выбирает, куда посмотреть дальше.')
        subtitle.setWordWrap(True)
        layout.addWidget(subtitle)
        self.canvas = CameraCanvas()
        stage = QHBoxLayout()
        stage.addWidget(self.canvas, 1)
        from virtual_head_widget import VirtualHeadPanel
        self.servo = VirtualHeadPanel(self)
        stage.addWidget(self.servo)
        layout.addLayout(stage, 1)
        controls = QHBoxLayout()
        self.camera = QComboBox()
        self.camera.setMinimumWidth(180)
        self.camera.setMaximumWidth(300)
        self.camera.setPlaceholderText('Нет доступных камер')
        self.preferred_camera_id = None
        self.camera.currentIndexChanged.connect(self.camera_selection_changed)
        controls.addWidget(QLabel('Камера'))
        controls.addWidget(self.camera)
        self.camera_refresh = QPushButton('Обновить')
        self.camera_refresh.clicked.connect(self.refresh_cameras)
        controls.addWidget(self.camera_refresh)
        self.start_button = QPushButton('Включить камеру')
        self.start_button.setProperty('primary', True)
        self.start_button.clicked.connect(self.toggle_camera)
        controls.addWidget(self.start_button)
        self.pause_button = QPushButton('Пауза взгляда')
        self.pause_button.setEnabled(False)
        self.pause_button.clicked.connect(self.pause)
        controls.addWidget(self.pause_button)
        self.reset_button = QPushButton('Посмотреть заново')
        self.reset_button.setEnabled(False)
        self.reset_button.clicked.connect(self.reset)
        controls.addWidget(self.reset_button)
        controls.addStretch()
        memory = QCheckBox('Показать память')
        memory.setChecked(True)
        memory.toggled.connect(self.show_memory)
        controls.addWidget(memory)
        self.unmirror = QCheckBox('Коррекция зеркала')
        self.unmirror.setChecked(defaults.UNMIRROR)
        self.unmirror.setToolTip('Развернуть исходный кадр по горизонтали. Исправление применяется к модели, точкам и сохранённому кадру. Отключите для камеры с уже правильной ориентацией.')
        self.unmirror.toggled.connect(self.write_settings)
        controls.addWidget(self.unmirror)
        layout.addLayout(controls)
        settings = QHBoxLayout()
        self.recovery = QDoubleSpinBox()
        self.recovery.setRange(.5, 15.)
        self.recovery.setValue(defaults.RECOVERY_SECONDS)
        self.recovery.setSuffix(' с')
        self.recovery.setToolTip('Скорость затухания памяти: больше — просмотренные области дольше подавляются.')
        self.interval = QDoubleSpinBox()
        self.interval.setRange(.2, 5.)
        self.interval.setValue(defaults.INTERVAL_SECONDS)
        self.interval.setSuffix(' с')
        settings.addWidget(QLabel('Затухание памяти'))
        settings.addWidget(self.recovery)
        settings.addSpacing(16)
        settings.addWidget(QLabel('Минимум между прогнозами'))
        settings.addWidget(self.interval)
        settings.addStretch()
        self.recovery.valueChanged.connect(self.write_settings)
        self.interval.valueChanged.connect(self.write_settings)
        self.compare_button = QPushButton('Сравнить с памятью и без')
        self.compare_button.setToolTip('Один стоп-кадр камеры, по 60 целей для пяти пар маршрутов. Отключается только наше дополнительное подавление; встроенная история DeepGaze остаётся.')
        self.compare_button.clicked.connect(self.start_comparison)
        self.compare_button.setEnabled(False)
        settings.addWidget(self.compare_button)
        layout.addLayout(settings)
        strength_row = QHBoxLayout()
        strength_row.addWidget(QLabel('Сила подавления'))
        self.strength_slider = QSlider(Qt.Orientation.Horizontal)
        self.strength_slider.setRange(0, 100)
        self.strength_slider.setValue(round(defaults.STRENGTH*10))
        self.strength_slider.setTracking(False)
        self.strength_slider.setAccessibleName('Сила дополнительного подавления от 0 до 10')
        self.strength_slider.setToolTip('0 — без подавления; 2,5 — слабое; 5 — среднее; 8 — сильное. В живом просмотре применяется после отпускания. Сравнение запускается только кнопкой.')
        strength_row.addWidget(self.strength_slider, 1)
        self.strength_value = QLabel('2,0 · слабое')
        self.strength_value.setMinimumWidth(165)
        strength_row.addWidget(self.strength_value)
        self.strength_slider.valueChanged.connect(self.change_strength)
        layout.addLayout(strength_row)
        self.comparison_progress = QProgressBar()
        self.comparison_progress.setRange(0, 600)
        self.comparison_progress.hide()
        layout.addWidget(self.comparison_progress)
        self.status = QLabel('Готово к запуску. Цели сохраняются автоматически, видео не записывается.')
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.camera_access_button = QPushButton('Доступ к камере…')
        self.camera_access_button.clicked.connect(self.check_camera_permission)
        layout.addWidget(self.camera_access_button, alignment=Qt.AlignmentFlag.AlignLeft)
        record_row = QHBoxLayout()
        self.record_label = QLabel('Запись начнётся вместе с камерой')
        self.record_label.setTextFormat(Qt.TextFormat.PlainText)
        self.record_label.setWordWrap(True)
        record_row.addWidget(self.record_label, 1)
        self.records_button = QPushButton('Открыть запись')
        self.records_button.setEnabled(False)
        self.records_button.clicked.connect(self.open_records)
        self.view_comparison_button = QPushButton('Просмотреть сравнение…')
        self.view_comparison_button.clicked.connect(self.open_comparison)
        self.strength_button = QPushButton('Подобрать силу памяти')
        self.strength_button.setEnabled(False)
        self.strength_button.clicked.connect(lambda: self.start_comparison(sweep=True))
        record_row.addWidget(self.strength_button)
        record_row.addWidget(self.view_comparison_button)
        record_row.addWidget(self.records_button)
        layout.addLayout(record_row)
        self.statistics_label = QLabel('Последние 60 с · целей пока нет')
        self.statistics_label.setWordWrap(True)
        self.statistics_label.setToolTip('Возврат: новая цель попала в радиус 10% короткой стороны от посещения за последние 10 с, после другой области. Повтор рядом: предыдущая цель в том же радиусе. Потерянные при слежении точки не сопоставляются. Это области изображения, не идентификаторы объектов.')
        layout.addWidget(self.statistics_label)
        self.target_history = QTableWidget(0, 5)
        self.target_history.setHorizontalHeaderLabels(['Цель', 'С начала, с', 'Ширина · высота', 'Переход', 'Возврат через, с'])
        self.target_history.horizontalHeaderItem(2).setToolTip('Положение при выборе цели: доля ширины от левого края и высоты от верхнего. Это координаты исходного кадра, не текущее положение после слежения.')
        self.target_history.verticalHeader().hide()
        self.target_history.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.target_history.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.target_history.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.target_history.setMaximumHeight(175)
        self.target_history.setMinimumHeight(110)
        self.history_key = None
        layout.addWidget(self.target_history)
        note = QLabel('Экспериментальный прогноз, а не измеренный взгляд. Оранжевые области — память посещений. Движение точки условное; длительности фиксаций не предсказываются.')
        note.setWordWrap(True)
        note.setObjectName('subtitle')
        layout.addWidget(note)
        self.write_settings()
        self.refresh_cameras()
        from PySide6.QtMultimedia import QMediaDevices
        self.media_devices = QMediaDevices(self)
        self.media_devices.videoInputsChanged.connect(self.refresh_cameras)

    def check_camera_permission(self):
        if self.permission_denied:
            QDesktopServices.openUrl(QUrl('x-apple.systempreferences:com.apple.preference.security?Privacy_Camera'))
            return
        if self.permission_process.state()!=QProcess.ProcessState.NotRunning:return
        if self.process.state()!=QProcess.ProcessState.NotRunning:
            self.status.setText('Сначала выключите камеру перед проверкой разрешений.');return
        from native_camera import ensure_bridge
        try:executable = ensure_bridge()
        except Exception as exc:self.status.setText(str(exc));return
        self.camera_access_button.setEnabled(False)
        self.status.setText('Проверяем доступ. Если macOS покажет запрос камеры, разрешите доступ приложению.')
        self.permission_process.start(str(executable), ['--authorize'])

    def permission_done(self, code, *_):
        text=bytes(self.permission_process.readAllStandardOutput()).decode('utf-8',errors='replace').strip()
        self.camera_access_button.setEnabled(True)
        if code:
            self.permission_denied = True
            self.camera_access_button.setText('Открыть настройки камеры')
            self.status.setText(text[-700:] or 'Разрешите доступ к камере в настройках macOS.')
        else:
            self.permission_denied = False
            self.refresh_cameras()
            self.status.setText('Доступ разрешён. Выберите камеру в обновлённом списке.')

    def permission_error(self, error):
        if error==QProcess.ProcessError.FailedToStart:
            self.camera_access_button.setEnabled(True)
            self.status.setText('Не удалось запустить проверку доступа к камере.')

    def camera_selection_changed(self, index):
        if hasattr(self, 'start_button') and self.process.state() == QProcess.ProcessState.NotRunning:
            self.start_button.setEnabled(index >= 0)
            if self.camera.currentData():self.preferred_camera_id = self.camera.currentData()['id']

    def camera_index(self):
        data = self.camera.currentData()
        return data['index'] if data else 0

    def refresh_cameras(self):
        if self.process.state() != QProcess.ProcessState.NotRunning:return
        selected = self.camera.currentData()
        preferred = selected['id'] if selected else self.preferred_camera_id
        from camera_devices import enumerate_cameras
        try:devices = enumerate_cameras()
        except Exception as exc:
            self.camera.clear()
            self.start_button.setEnabled(False)
            self.status.setText('Не удалось получить список камер: '+str(exc))
            return
        self.camera.clear()
        for device in devices:self.camera.addItem(device['name'], device)
        if preferred is not None:
            index = next((i for i,d in enumerate(devices) if d['id'] == preferred), -1)
            self.camera.setCurrentIndex(index)
            self.camera.setPlaceholderText('Выбранная камера отключена' if index < 0 else 'Выберите камеру')
        else:self.camera.setCurrentIndex(0 if devices else -1)
        self.preferred_camera_id = preferred or (devices[0]['id'] if devices else None)
        self.start_button.setEnabled(self.camera.currentIndex() >= 0)
        if not devices:self.status.setText('Камеры не обнаружены. Подключите iPhone или внешнюю камеру и нажмите «Обновить».')

    def change_strength(self, value):
        strength = value/10.
        label = 'без подавления' if value == 0 else ('слабое' if strength < 3.75 else ('среднее' if strength < 6.5 else 'сильное'))
        self.strength_value.setText(f'{strength:.1f} · {label}'.replace('.', ','))
        self.write_settings()

    def send_comparison_frame(self):
        if self.comparing and self.frame_payload is not None:
            self.process.write(self.frame_payload)
            self.process.closeWriteChannel()
            self.frame_payload = None

    def start_comparison(self, sweep=False):
        if self.comparing:return
        if self.canvas.image.isNull():
            self.status.setText('Сначала включите камеру и дождитесь изображения.')
            return
        if not self.pending_comparison:
            self.sweep_comparison = bool(sweep)
            data = QByteArray()
            buffer = QBuffer(data)
            buffer.open(QIODevice.OpenModeFlag.WriteOnly)
            if not self.canvas.image.save(buffer, 'PNG'):
                self.status.setText('Не удалось подготовить стоп-кадр.')
                return
            buffer.close()
            self.frame_payload = base64.b64encode(bytes(data))+b'\n'

        if self.process.state() != QProcess.ProcessState.NotRunning:
            self.pending_comparison = True
            self.compare_button.setEnabled(False)
            self.strength_button.setEnabled(False)
            self.stop_camera()
            return
        executable = BASE/('.venv-detector/Scripts/python.exe' if os.name == 'nt' else '.venv-detector/bin/python')
        if not executable.exists():
            self.status.setText('Сначала настройте среду модели.')
            return
        self.pending_comparison = False
        self.comparing = True
        self.servo.stop()
        self.comparison_conditions = None
        self.comparison_means = None
        self.stopping = False
        self.error_tail = ''
        self.buffer = b''
        self.session_path = None
        self.records_button.setEnabled(False)
        self.record_label.setText('Подготовка сравнения на одном стоп-кадре…')
        self.canvas.target = self.canvas.point = None
        self.canvas.memory = []
        self.camera.setEnabled(False)
        self.camera_refresh.setEnabled(False)
        self.pause_button.setEnabled(False)
        self.reset_button.setEnabled(False)
        self.compare_button.setEnabled(False)
        self.strength_button.setEnabled(False)
        self.recovery.setEnabled(False)
        self.unmirror.setEnabled(False)
        self.strength_slider.setEnabled(False)
        self.interval.setEnabled(False)
        self.start_button.setEnabled(True)
        self.start_button.setText('Отменить сравнение')
        self.status.setText('Стоп-кадр зафиксирован. Загружаем модель — изображение больше не меняется.')
        self.comparison_progress.setRange(0, 0)
        self.comparison_progress.show()
        self.process.setWorkingDirectory(str(BASE))
        self.process.setProgram(str(executable))
        self.process.setArguments(['-u', str(BASE/'attention_comparison.py'), '--frame-stdin', '--camera', str(self.camera_index()),
            '--interval', str(self.interval.value()), '--recovery', str(self.recovery.value()),
            '--strength', str(self.strength_slider.value()/10.)])
        if self.sweep_comparison:
            self.process.setArguments(self.process.arguments()+['--strength-sweep'])
        self.process.start()

    def open_comparison(self, path=None):
        if path is None or isinstance(path, bool):
            name, _ = QFileDialog.getOpenFileName(self, 'Открыть сохранённое сравнение',
                str(BASE/'collected/attention-comparisons'), 'Отчёт сравнения (report.json)')
            if not name:return
            path = Path(name)
        try:
            from comparison_viewer import ComparisonViewer
            viewer = ComparisonViewer(path, self)
            viewer.setObjectName('predictionWindow')
            viewer.exec()
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.status.setText('Не удалось открыть сравнение: '+str(exc))

    def show_comparison(self):
        means = self.comparison_means
        dialog = QDialog(self)
        dialog.setWindowTitle('Что меняет дополнительная память')
        dialog.setObjectName('predictionWindow')
        dialog.resize(980 if self.comparison_conditions else 760, 430)
        layout = QVBoxLayout(dialog)
        heading = QLabel('Один стоп-кадр · 5 маршрутов на каждый режим · по 60 целей')
        layout.addWidget(heading)
        columns = self.comparison_conditions or [dict(key='with_memory',label=f'Сила {self.strength_slider.value()/10.:g}'),dict(key='without_memory',label='Без подавления')]
        metrics = [('Возвраты', 'return_share', '.1%'), ('Повторы рядом', 'repeat_share', '.1%'),
                   ('Ячеек из 48', 'unique_cells', '.1f'), ('Разнообразие', 'spatial_entropy', '.3f'),
                   ('Переход, доля диагонали', 'mean_jump_fraction', '.1%')]
        table = QTableWidget(len(metrics), 1+len(columns))
        table.setHorizontalHeaderLabels(['Показатель']+[c['label'] for c in columns])
        table.verticalHeader().hide()
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        for row, (label, key, fmt) in enumerate(metrics):
            values = [label]+[format(means[c['key']][key],fmt) if key in means[c['key']] else '—' for c in columns]
            for col, text in enumerate(values):table.setItem(row,col,QTableWidgetItem(text))
        layout.addWidget(table)
        note = QLabel('Средние по пяти одинаковым наборам случайных чисел. Время шагов условное. История DeepGaze включена в обоих режимах. Большее разнообразие само по себе не означает более человеческий взгляд. Отчёт, маршруты и стоп-кадр сохранены. Видео не записывается.')
        note.setWordWrap(True)
        layout.addWidget(note)
        view = QPushButton('Посмотреть маршруты и heatmap')
        view.clicked.connect(lambda: self.open_comparison(self.session_path/'report.json') if self.session_path else None)
        layout.addWidget(view)
        close = QPushButton('Понятно')
        close.clicked.connect(dialog.accept)
        layout.addWidget(close)
        dialog.exec()

    def open_records(self):
        if self.session_path:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.session_path)))

    def update_statistics(self, stats):
        count = stats.get('count', 0)
        mean = stats.get('mean_return_seconds')
        average = f" · средний возврат через {mean:.1f} с" if mean is not None else ''
        self.statistics_label.setText(f"Последние 60 с · целей {count} · возвратов {stats.get('returns', 0)} ({stats.get('return_share', 0):.0%}) · повторов рядом {stats.get('repeats', 0)}"+average+f" · отслеживается {stats.get('tracked', 0)} из {count}")
        rows = stats.get('rows', [])
        key = tuple((r['number'], r['elapsed']) for r in rows)
        if key == self.history_key:return
        self.history_key = key
        self.target_history.setRowCount(len(rows))
        labels = {'new': 'Без совпадений', 'repeat': 'Повтор рядом', 'return': 'Возврат'}
        for index, row in enumerate(rows):
            values = [str(row['number']), f"{row['elapsed']:.1f}",
                      f"{row['x']:.0%} · {row['y']:.0%}",
                      labels[row['kind']], f"{row['gap']:.1f}" if row['gap'] is not None else '—']
            for column, text in enumerate(values):
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.target_history.setItem(index, column, item)
        self.target_history.scrollToBottom()

    def show_memory(self, checked):
        self.canvas.show_memory = checked

    def write_settings(self, *_):
        data = dict(paused=self.paused, reset=self.reset_id, recovery=self.recovery.value(), interval=self.interval.value(), strength=self.strength_slider.value()/10., unmirror=self.unmirror.isChecked())
        temp = self.control/'settings.tmp'
        temp.write_text(json.dumps(data))
        temp.replace(self.control/'settings.json')

    def toggle_camera(self):
        if self.process.state() != QProcess.ProcessState.NotRunning:
            self.stop_camera()
            return
        executable = BASE/('.venv-detector/Scripts/python.exe' if os.name == 'nt' else '.venv-detector/bin/python')
        if not executable.exists():
            self.status.setText('Сначала настройте среду прогноза: «Настроить прогноз.command».')
            return
        if self.camera.currentData() is None:
            self.refresh_cameras()
            if self.camera.currentData() is None:return
        self.preferred_camera_id = self.camera.currentData()['id']
        (self.control/'stop').unlink(missing_ok=True)
        self.stopping = False
        self.paused = False
        self.compare_button.setEnabled(False)
        self.strength_button.setEnabled(False)
        self.canvas.image = QImage()
        self.canvas.target = self.canvas.point = None
        self.canvas.memory = []
        self.update_statistics({})
        self.buffer = b''
        self.error_tail = ''
        self.session_path = None
        self.record_label.setText('Подготовка записи…')
        self.records_button.setEnabled(False)
        self.write_settings()
        self.process.setWorkingDirectory(str(BASE))
        self.process.setProgram(str(executable))
        self.process.setArguments(['-u', str(BASE/'live_camera_worker.py'), '--camera', str(self.camera_index()),
            '--camera-id', self.preferred_camera_id, '--control', str(self.control)])
        self.process.start()
        self.camera.setEnabled(False)
        self.camera_refresh.setEnabled(False)
        self.start_button.setText('Выключить камеру')
        self.pause_button.setEnabled(True)
        self.reset_button.setEnabled(True)
        self.pause_button.setText('Пауза взгляда')
        self.status.setText('Запускаем камеру. При запросе macOS разрешите доступ к камере; затем загрузится модель.')

    def pause(self):
        self.paused = not self.paused
        self.pause_button.setText('Продолжить' if self.paused else 'Пауза взгляда')
        self.write_settings()

    def reset(self):
        self.reset_id += 1
        self.write_settings()
        self.canvas.target = self.canvas.point = None
        self.canvas.memory = []
        self.update_statistics({})

    def read_output(self):
        self.buffer += bytes(self.process.readAllStandardOutput())
        lines = self.buffer.split(b'\n')
        self.buffer = lines.pop()
        latest = None
        for line in lines:
            try:
                value = json.loads(line)
            except (ValueError, UnicodeDecodeError):
                self.error_tail = line.decode('utf-8', errors='replace')[-500:]
                continue
            if value.get('event') == 'session':
                self.session_path = Path(value['path'])
                self.record_label.setText('Запись: '+self.session_path.name)
                self.record_label.setToolTip(str(self.session_path))
                self.records_button.setEnabled(True)
            elif value.get('event') == 'comparison_preview':
                self.canvas.image = QImage.fromData(base64.b64decode(value['jpeg']), 'JPG')
            elif value.get('event') == 'comparison_progress':
                self.comparison_progress.setRange(0, value['total'])
                self.comparison_progress.setValue(value['completed'])
                self.canvas.target = value['target']
                self.status.setText(value['text'])
            elif value.get('event') == 'comparison':
                self.comparison_means = value['means']
                self.comparison_conditions = value.get('conditions')
            elif value.get('event') == 'frame':
                latest = value
            else:
                self.status.setText(value.get('text', ''))
                if value.get('event') == 'error':
                    self.error_tail = value.get('text', '')
        if latest:
            self.compare_button.setEnabled(not self.stopping)
            self.strength_button.setEnabled(not self.stopping)
            self.canvas.image = QImage.fromData(base64.b64decode(latest['jpeg']), 'JPG')
            self.canvas.target = latest['target']
            self.servo.feed(latest['target'], latest.get('target_age'))
            self.canvas.memory = latest['memory']
            self.update_statistics(latest.get('statistics', {}))
            latency = latest['latency']
            timing = f' · расчёт {latency:.2f} с' if latency is not None else ' · первый прогноз готовится'
            self.status.setText(latest['status']+timing+f" · {latest['device']}")

    def process_error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self.status.setText('Не удалось запустить среду модели: '+self.process.errorString())
            self.on_process_finished(-1)

    def stop_camera(self):
        self.stopping = True
        (self.control/'stop').touch()
        if self.comparing:self.process.terminate()
        self.status.setText('Завершаем сравнение…' if self.comparing else 'Выключаем камеру…')
        self.start_button.setEnabled(False)
        self.pause_button.setEnabled(False)
        self.reset_button.setEnabled(False)
        QTimer.singleShot(8000, self.terminate_if_stopping)
        QTimer.singleShot(10000, self.kill_if_stopping)

    def terminate_if_stopping(self):
        if self.stopping and self.process.state() != QProcess.ProcessState.NotRunning:
            self.process.terminate()

    def kill_if_stopping(self):
        if self.stopping and self.process.state() != QProcess.ProcessState.NotRunning:
            self.process.kill()

    def on_process_finished(self, code, *_):
        self.servo.stop()
        compared = self.comparing
        self.comparing = False
        self.compare_button.setEnabled(not self.canvas.image.isNull())
        self.strength_button.setEnabled(not self.canvas.image.isNull())
        self.comparison_progress.hide()
        self.recovery.setEnabled(True)
        self.unmirror.setEnabled(True)
        self.strength_slider.setEnabled(True)
        self.interval.setEnabled(True)
        self.start_button.setText('Включить камеру')
        self.start_button.setEnabled(True)
        self.camera.setEnabled(True)
        self.camera_refresh.setEnabled(True)
        self.refresh_cameras()
        self.pause_button.setEnabled(False)
        self.reset_button.setEnabled(False)
        self.canvas.target = None
        if code and not self.stopping:
            self.status.setText(('Сравнение остановлено: ' if compared else 'Камера остановлена: ')+(self.error_tail or 'ошибка процесса модели'))
        else:
            self.status.setText('Сравнение отменено.' if compared else 'Камера выключена.')
        self.stopping = False
        if self.closing:
            self.close()
        elif self.pending_comparison:
            self.start_comparison()
        elif compared and code == 0 and self.comparison_means is not None:
            self.status.setText('Сравнение завершено. Отчёт сохранён.')
            self.show_comparison()

    def reject(self):
        if self.permission_process.state()!=QProcess.ProcessState.NotRunning:
            self.permission_process.kill();self.permission_process.waitForFinished(1000)
        if self.process.state() != QProcess.ProcessState.NotRunning:
            self.closing = True
            self.stop_camera()
        else:
            self.servo.timer.stop()
            self.canvas.timer.stop()
            self.temp.cleanup()
            super().reject()

    def closeEvent(self, event):
        if self.permission_process.state()!=QProcess.ProcessState.NotRunning:
            self.permission_process.kill()
            self.permission_process.waitForFinished(1000)
        if self.process.state() != QProcess.ProcessState.NotRunning:
            self.closing = True
            self.stop_camera()
            event.ignore()
        else:
            self.servo.timer.stop()
            self.canvas.timer.stop()
            self.temp.cleanup()
            super().closeEvent(event)


if __name__ == '__main__':
    import sys
    app = QApplication(sys.argv)
    panel = LiveCameraPanel()
    panel.show()
    sys.exit(app.exec())
