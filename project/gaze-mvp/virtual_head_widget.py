import time
from PySide6.QtCore import Qt,QTimer,QRectF
from PySide6.QtGui import QColor,QPainter,QPen
from PySide6.QtWidgets import QWidget,QVBoxLayout,QLabel,QCheckBox
from virtual_head import VirtualHead


class HeadView(QWidget):
    def __init__(self,model):
        super().__init__();self.model=model;self.setMinimumSize(150,130)
    def paintEvent(self,event):
        p=QPainter(self);p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r=self.rect().adjusted(12,12,-12,-12);p.fillRect(r,QColor('#e9e8e2'))
        cx,cy=r.center().x(),r.center().y()
        p.setPen(QPen(QColor('#c3cbbd'),1));p.drawLine(r.left(),cy,r.right(),cy);p.drawLine(cx,r.top(),cx,r.bottom())
        def xy(angles):return cx+angles[0]/60*r.width()/2,cy-angles[1]/35*r.height()/2
        x,y=xy(self.model.target);p.setPen(QPen(QColor('#d87846'),1.5));p.setBrush(Qt.BrushStyle.NoBrush);p.drawEllipse(QRectF(x-5,y-5,10,10))
        x,y=xy(self.model.angles);p.setBrush(QColor('#365e3e'));p.setPen(Qt.PenStyle.NoPen);p.drawEllipse(QRectF(x-5,y-5,10,10))


class VirtualHeadPanel(QWidget):
    def __init__(self,parent=None):
        super().__init__(parent);self.setMaximumWidth(190);self.model=VirtualHead()
        layout=QVBoxLayout(self);layout.setContentsMargins(8,0,0,0)
        self.enabled=QCheckBox('Виртуальные приводы');self.enabled.setChecked(True);layout.addWidget(self.enabled)
        self.view=HeadView(self.model);layout.addWidget(self.view)
        self.angles=QLabel();layout.addWidget(self.angles)
        self.state=QLabel('Ожидание цели');self.state.setWordWrap(True);layout.addWidget(self.state)
        note=QLabel('Углы от центра кадра.\nУсловный обзор 60° × 45°.\nЗелёный — привод,\nоранжевый — цель.\nОборудование не подключено.')
        note.setWordWrap(True);note.setObjectName('subtitle');layout.addWidget(note);layout.addStretch()
        self.enabled.toggled.connect(lambda _:self.model.stop())
        self.timer=QTimer(self);self.timer.timeout.connect(self.tick);self.timer.start(16);self.tick()
    def feed(self,point,age):
        self.model.feed(point if self.enabled.isChecked() else None,age,time.monotonic())
    def tick(self):
        active=self.model.tick(time.monotonic()) if self.enabled.isChecked() else False
        self.angles.setText(f'Поворот {self.model.angles[0]:+.1f}°\nНаклон {self.model.angles[1]:+.1f}°')
        self.state.setText(('Цель достигнута' if max(abs(a-b) for a,b in zip(self.model.angles,self.model.target))<.1 else 'Следуем к цели') if active else 'Остановлено · нет свежей цели')
        self.view.update()
    def stop(self):self.model.stop()
