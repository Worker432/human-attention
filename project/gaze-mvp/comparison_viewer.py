"""Reopen paired paths on their exact saved frame, with shared heatmap scaling."""
import hashlib
import json
import math
from pathlib import Path

from PySide6.QtCore import QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QFileDialog,
    QHBoxLayout, QLabel, QPushButton, QSlider, QVBoxLayout, QWidget)
from attention_heatmap import HeatmapDensity


def read_comparison(path):
    path = Path(path)
    report = json.loads(path.read_text(encoding='utf-8'))
    if report.get('experiment') not in ('extra_inhibition_static_frame', 'inhibition_strength_static_frame'):
        raise ValueError('Это не отчёт сравнения памяти')
    frame = report.get('frame')
    if not frame:
        raise ValueError('В старом сравнении кадр не сохранялся. Выполните новое сравнение для просмотра наложений.')
    image_path = (path.parent/frame['file']).resolve()
    if not image_path.is_relative_to(path.parent.resolve()):raise ValueError('Некорректный путь кадра')
    if hashlib.sha256(image_path.read_bytes()).hexdigest() != frame['sha256']:
        raise ValueError('Сохранённый кадр изменён или повреждён')
    image = QImage(str(image_path))
    if image.isNull() or (image.width(), image.height()) != (frame['width'], frame['height']):
        raise ValueError('Не удалось прочитать исходный кадр')
    sweep = report['experiment'] == 'inhibition_strength_static_frame'
    expected = {c['key'] for c in report['config']['conditions']} if sweep else {True,False}
    pairs = {}
    for trial in report['trials']:
        seed = trial['seed']
        key = trial['condition'] if sweep else trial['memory_enabled']
        if key not in expected or (not sweep and type(key) is not bool) or key in pairs.setdefault(seed, {}):raise ValueError('Некорректные пары маршрутов')
        for point in trial['targets']:
            if not all(math.isfinite(point[k]) and 0 <= point[k] <= 1 for k in ('x', 'y')):
                raise ValueError('Некорректные координаты маршрута')
        pairs[seed][key] = trial['targets']
    if not pairs or any(set(pair) != expected or len({len(points) for points in pair.values()}) != 1 for pair in pairs.values()):
        raise ValueError('Неполные пары маршрутов')
    return report, image, pairs


class ComparisonCanvas(QWidget):
    def __init__(self, image):
        super().__init__()
        self.image = image
        self.points = []
        self.heat = QImage()
        self.route = True
        self.show_heat = True
        self.setMinimumSize(240, 180)

    def draw(self, painter, rect):
        painter.drawImage(rect, self.image)
        painter.save()
        painter.setClipRect(rect)
        if self.show_heat and not self.heat.isNull():
            painter.setOpacity(.60)
            painter.drawImage(rect, self.heat)
            painter.setOpacity(1.)
        if self.route:
            previous = None
            for index, point in enumerate(self.points):
                x, y = rect.x()+point['x']*(rect.width()-1), rect.y()+point['y']*(rect.height()-1)
                if previous is not None:
                    painter.setPen(QPen(QColor(216,120,70,150), 1.3))
                    painter.drawLine(previous[0], previous[1], int(x), int(y))
                radius = 5 if index == len(self.points)-1 else 2.5
                painter.setPen(QPen(QColor('#fff9ec'), 1))
                painter.setBrush(QColor('#d87846'))
                painter.drawEllipse(QRectF(x-radius, y-radius, 2*radius, 2*radius))
                previous = (int(x), int(y))
        painter.restore()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor('#e9e8e2'))
        scale = min(self.width()/self.image.width(), self.height()/self.image.height())
        w, h = self.image.width()*scale, self.image.height()*scale
        self.draw(painter, QRectF((self.width()-w)/2, (self.height()-h)/2, w, h))

    def rendered(self):
        output = QImage(self.image.size(), QImage.Format.Format_RGB32)
        painter = QPainter(output)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.draw(painter, QRectF(0, 0, output.width(), output.height()))
        painter.end()
        return output


class ComparisonViewer(QDialog):
    def __init__(self, report_path, parent=None):
        super().__init__(parent)
        self.report, image, self.pairs = read_comparison(report_path)
        self.setWindowTitle('Маршруты и heatmap — сравнение памяти')
        self.resize(1200, 700)
        layout = QVBoxLayout(self)
        self.sweep = self.report['experiment'] == 'inhibition_strength_static_frame'
        self.baseline_key = 'off' if self.sweep else False
        self.active_key = 'current' if self.sweep else True
        heading = QLabel('Сила памяти и базовый режим' if self.sweep else 'Один кадр, два режима')
        heading.setObjectName('sectionTitle')
        layout.addWidget(heading)
        controls = QHBoxLayout()
        controls.addWidget(QLabel('Пара маршрутов'))
        self.seed = QComboBox()
        for index, seed in enumerate(sorted(self.pairs), 1):self.seed.addItem(f'{index} · вариант {seed}', seed)
        controls.addWidget(self.seed)
        self.condition = QComboBox()
        if self.sweep:
            for c in self.report['config']['conditions']:
                self.condition.addItem('Среднее' if c['key'] == 'current' else c['label'], c['key'])
            self.condition.setCurrentIndex(self.condition.findData('current'))
        self.condition.hide()
        controls.addWidget(self.condition)
        self.route = QCheckBox('Маршруты');self.route.setChecked(True)
        self.heat = QCheckBox('Heatmap');self.heat.setChecked(True)
        self.aggregate = QCheckBox('Heatmap по всем 5 вариантам')
        for control in (self.route, self.heat, self.aggregate):controls.addWidget(control)
        controls.addStretch()
        export = QPushButton('Сохранить изображение…');export.clicked.connect(self.export)
        controls.addWidget(export)
        layout.addLayout(controls)
        strength_row = QHBoxLayout()
        self.strength_control = QWidget()
        strength_row = QHBoxLayout(self.strength_control)
        strength_row.setContentsMargins(0,0,0,0)
        strength_row.addWidget(QLabel('Сила подавления слева'))
        self.strength_slider = QSlider(Qt.Orientation.Horizontal)
        self.strength_slider.setRange(0, max(0,self.condition.count()-1))
        self.strength_slider.setValue(max(0,self.condition.currentIndex()))
        self.strength_slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.strength_slider.setTickInterval(1)
        self.strength_slider.setTracking(False)
        self.strength_slider.setToolTip('Готовые прогнозы: без подавления → слабое → среднее → сильное. Переключение не запускает модель заново.')
        self.strength_slider.valueChanged.connect(self.condition.setCurrentIndex)
        strength_row.addWidget(self.strength_slider, 1)
        self.strength_label = QLabel(self.condition.currentText())
        self.strength_label.setMinimumWidth(150)
        strength_row.addWidget(self.strength_label)
        self.strength_control.setVisible(self.sweep)
        layout.addWidget(self.strength_control)
        sides = QHBoxLayout()
        self.canvases = []
        self.titles = []
        for title in ('С дополнительной памятью', 'Без дополнительного подавления'):
            column = QVBoxLayout()
            label = QLabel(title);label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.titles.append(label)
            column.addWidget(label)
            canvas = ComparisonCanvas(image)
            self.canvases.append(canvas)
            column.addWidget(canvas, 1)
            sides.addLayout(column, 1)
        layout.addLayout(sides, 1)
        playback = QHBoxLayout()
        self.play = QPushButton('Воспроизвести');self.play.clicked.connect(self.toggle_play)
        playback.addWidget(self.play)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, max(len(pair[self.active_key]) for pair in self.pairs.values()))
        self.slider.setValue(self.slider.maximum())
        playback.addWidget(self.slider, 1)
        self.step = QLabel();playback.addWidget(self.step)
        layout.addLayout(playback)
        self.note = QLabel('Тепло показывает скопление выбранных целей; цветовая шкала общая для обоих режимов. Время воспроизведения условное. Снимите «Маршруты», чтобы оставить только heatmap.')
        self.note.setWordWrap(True);layout.addWidget(self.note)
        self.status = QLabel('');self.status.setTextFormat(Qt.TextFormat.PlainText);layout.addWidget(self.status)
        self.timer = QTimer(self)
        self.timer.setInterval(max(50, round(self.report['config'].get('interval_seconds', .8)*1000)))
        self.timer.timeout.connect(self.advance)
        self.slider.sliderPressed.connect(self.stop)
        self.slider.valueChanged.connect(self.refresh)
        self.seed.currentIndexChanged.connect(self.change_seed)
        self.condition.currentIndexChanged.connect(self.change_condition)
        for control in (self.route, self.heat, self.aggregate):control.toggled.connect(self.refresh)
        self.cache = None
        self.refresh()

    def change_condition(self):
        self.stop()
        self.active_key = self.condition.currentData()
        self.strength_slider.setValue(self.condition.currentIndex())
        self.strength_label.setText(self.condition.currentText())
        self.refresh()

    def change_seed(self):
        self.stop()
        self.slider.setMaximum(len(self.pairs[self.seed.currentData()][self.active_key]))
        self.refresh()

    def refresh(self, *_):
        count = self.slider.value()
        seed = self.seed.currentData()
        key = (self.active_key, seed if not self.aggregate.isChecked() else None, count)
        if self.cache is None or self.cache[0] != key:
            densities = []
            for enabled in (self.active_key, self.baseline_key):
                canvas = self.canvases[len(densities)]
                density = HeatmapDensity(canvas.image.width(), canvas.image.height())
                seeds = sorted(self.pairs) if self.aggregate.isChecked() else [seed]
                for value in seeds:
                    density.add([dict(x=p['x']*(canvas.image.width()-1), y=p['y']*(canvas.image.height()-1))
                                 for p in self.pairs[value][enabled][:count]])
                densities.append(density)
            peak = max((max(d.values) for d in densities), default=0.)
            self.cache = (key, [d.image(maximum=peak) for d in densities])
        for index, enabled in enumerate((self.active_key, self.baseline_key)):
            canvas = self.canvases[index]
            canvas.points = self.pairs[seed][enabled][:count]
            canvas.heat = self.cache[1][index]
            canvas.route = self.route.isChecked()
            canvas.show_heat = self.heat.isChecked()
            canvas.update()
        if self.sweep:self.titles[0].setText('Без подавления' if self.active_key == 'off' else self.condition.currentText()+' подавление')
        elif 'strength' in self.report['config']:
            self.titles[0].setText(f"Выбранная сила: {self.report['config']['strength']:g}")
        self.step.setText(f'{count} из {self.slider.maximum()}')

    def toggle_play(self):
        if self.timer.isActive():self.stop();return
        if self.slider.value() == self.slider.maximum():self.slider.setValue(0)
        self.timer.start();self.play.setText('Пауза')

    def advance(self):
        if self.slider.value() >= self.slider.maximum():self.stop()
        else:self.slider.setValue(self.slider.value()+1)

    def stop(self):
        self.timer.stop();self.play.setText('Воспроизвести')

    def export(self):
        self.stop()
        name, _ = QFileDialog.getSaveFileName(self, 'Сохранить сравнение: слева с памятью, справа без', '', 'PNG (*.png)')
        if not name:return
        if not name.lower().endswith('.png'):name += '.png'
        left, right = [canvas.rendered() for canvas in self.canvases]
        image = QImage(left.width()+right.width(), left.height(), QImage.Format.Format_RGB32)
        painter = QPainter(image);painter.drawImage(0,0,left);painter.drawImage(left.width(),0,right);painter.end()
        self.status.setText('Сохранено: '+name if image.save(name,'PNG') else 'Не удалось сохранить изображение')

    def done(self, result):
        self.stop();super().done(result)
