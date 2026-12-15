"""One application entry point for attention, recordings and collection."""
from datetime import datetime
from pathlib import Path
import sys
import tempfile

from PySide6.QtCore import QEvent,QProcess,QProcessEnvironment,Qt,QTimer,QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QApplication,QDialog,QDoubleSpinBox,QFileDialog,QFormLayout,
    QFrame,QHBoxLayout,QLabel,QLineEdit,QListWidget,QMainWindow,QPlainTextEdit,QPushButton,
    QSpinBox,QStackedWidget,QVBoxLayout,QWidget)

BASE=Path(__file__).resolve().parent


def style_sheet():
    return (BASE/'prediction_style.qss').read_text().replace('__CHECK_ICON__',str(BASE/'icons/check.svg')).replace('__SPIN_UP_ICON__',str(BASE/'icons/chevron-up.svg')).replace('__SPIN_DOWN_ICON__',str(BASE/'icons/chevron-down.svg'))


class CollectionPage(QWidget):
    def __init__(self,shell):
        super().__init__();self.shell=shell
        layout=QVBoxLayout(self);layout.setContentsMargins(30,25,30,25)
        title=QLabel('Сбор и подготовка данных');title.setObjectName('pageTitle');layout.addWidget(title)
        note=QLabel('Реальные записи взгляда через Beam. Просмотр изображений откроется на весь экран; Esc сохранит прогресс и вернёт сюда.');note.setWordWrap(True);layout.addWidget(note)
        form=QFormLayout()
        self.images=QLineEdit(str(BASE.parent.parent/'dataset/PittImageVideoAdsDataset/pitt_ads_images'))
        row=QHBoxLayout();row.addWidget(self.images);choose=QPushButton('Выбрать папку…');choose.clicked.connect(self.choose_images);row.addWidget(choose);form.addRow('Изображения',row)
        self.participant=QLineEdit('p001');form.addRow('Участник',self.participant)
        self.duration=QDoubleSpinBox();self.duration.setRange(1,60);self.duration.setValue(5);self.duration.setSuffix(' с');form.addRow('Показ изображения',self.duration)
        self.breaks=QSpinBox();self.breaks.setRange(1,1000);self.breaks.setValue(50);form.addRow('Перерыв каждые',self.breaks)
        layout.addLayout(form)
        self.start=QPushButton('Начать сбор через Beam');self.start.setProperty('primary',True);self.start.clicked.connect(self.collect);layout.addWidget(self.start)
        validation=QPushButton('Проверить точность Beam');validation.clicked.connect(lambda:shell.launch('validate_gaze.py',[],True));layout.addWidget(validation)
        row=QHBoxLayout();export=QPushButton('Экспортировать записи в CSV…');export.clicked.connect(self.export);row.addWidget(export)
        vision=QPushButton('Диагностика взгляда через веб-камеру');vision.clicked.connect(lambda:shell.launch('app.py',[],True));row.addWidget(vision);layout.addLayout(row)
        self.message=QLabel('Прогресс сохраняется в папке участника.');self.message.setWordWrap(True);self.message.setTextFormat(Qt.TextFormat.PlainText);layout.addWidget(self.message)
        details=QLabel('Журнал выполнения');layout.addWidget(details)
        self.log=QPlainTextEdit();self.log.setReadOnly(True);self.log.setMaximumBlockCount(500);layout.addWidget(self.log,1)
    def choose_images(self):
        path=QFileDialog.getExistingDirectory(self,'Папка изображений',self.images.text())
        if path:self.images.setText(path)
    def collect(self):
        participant=self.participant.text().strip()
        if not participant or participant in ('.','..') or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in participant):
            self.message.setText('Для участника используйте латинские буквы, цифры, дефис или подчёркивание.');return
        if not Path(self.images.text()).is_dir():self.message.setText('Выберите существующую папку изображений.');return
        self.shell.collection_stop.unlink(missing_ok=True)
        self.shell.launch('collect_app.py',['--images',self.images.text(),'--output',str(BASE/'collected'/participant),
            '--participant',participant,'--duration',str(self.duration.value()),'--break-every',str(self.breaks.value()),'--stop-file',str(self.shell.collection_stop)],True)
    def export(self):
        database,_=QFileDialog.getOpenFileName(self,'База записей',str(BASE/'collected'),'SQLite (*.sqlite3)')
        if not database:return
        folder=QFileDialog.getExistingDirectory(self,'Папка для экспорта')
        if folder:self.shell.launch('collection_store.py',[database,str(Path(folder)/('gaze-export-'+datetime.now().strftime('%Y%m%d-%H%M%S-%f')))],False)


class Workbench(QMainWindow):
    sections=['Главная','Камера и робот','Прогноз по фото','Записи взгляда','Сбор данных','Обучение и файлы','Прогноз по видео']
    def __init__(self):
        super().__init__();self.setWindowTitle('Human Attention');self.resize(1420,980)
        self.setStyleSheet(style_sheet()+'''QMainWindow,QStackedWidget {background:#f4f3ef;}
QListWidget#navigation {background:#e9ece4;border:0;border-radius:10px;padding:8px;}
QListWidget#navigation::item {padding:13px 10px;border-radius:6px;}
QListWidget#navigation::item:selected {background:#365e3e;color:white;}
QLineEdit,QPlainTextEdit {background:white;color:#282d2a;border:1px solid #d7dbd2;border-radius:6px;padding:8px;}
QListWidget {background:#fcfcf9;color:#282d2a;border:0;} QListWidget::item:selected {background:#e8eee2;color:#294532;}''')
        self.temp=tempfile.TemporaryDirectory(prefix='attention-workbench-');self.collection_stop=Path(self.temp.name)/'stop-collection'
        self.external=QProcess(self);self.external.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self.external.readyReadStandardOutput.connect(self.external_output)
        self.external.finished.connect(self.external_done);self.external.errorOccurred.connect(self.external_error)
        self.fullscreen_child=False;self.closing=False;self.pending=None
        self.active=None;self.active_index=0
        central=QWidget();self.setCentralWidget(central);layout=QHBoxLayout(central);layout.setContentsMargins(14,14,14,14);layout.setSpacing(14)
        self.nav=QListWidget();self.nav.setObjectName('navigation');self.nav.addItems(self.sections);self.nav.setFixedWidth(185);layout.addWidget(self.nav)
        self.stack=QStackedWidget();layout.addWidget(self.stack,1)
        self.home=self.make_home();self.stack.addWidget(self.home)
        self.collection=CollectionPage(self);self.stack.addWidget(self.collection)
        self.tools=self.make_tools();self.stack.addWidget(self.tools)
        self.nav.currentRowChanged.connect(self.navigate);self.nav.setCurrentRow(0)
        self.statusBar().showMessage('Готово. Выберите задачу слева.')
    def make_home(self):
        page=QWidget();layout=QVBoxLayout(page);layout.setContentsMargins(35,30,35,30)
        title=QLabel('Human Attention');title.setObjectName('pageTitle');layout.addWidget(title)
        note=QLabel('Все этапы работы со взглядом — в одном месте.');note.setObjectName('subtitle');layout.addWidget(note)
        for index,title,text in [(1,'Камера и робот','Живое внимание, память, сравнения и виртуальные приводы.'),(2,'Прогноз по фото','Маршруты, heatmap и объекты на изображениях.'),(3,'Записи взгляда','Просмотр реальных записей и анализ фиксаций.'),(4,'Сбор данных','Полноэкранный просмотр рекламы с Beam Eye Tracker.')]:
            card=QFrame();card.setObjectName('inspector');row=QVBoxLayout(card);button=QPushButton(title);button.clicked.connect(lambda checked=False,index=index:self.nav.setCurrentRow(index));row.addWidget(button);label=QLabel(text);label.setWordWrap(True);row.addWidget(label);layout.addWidget(card)
        layout.addStretch();return page
    def make_tools(self):
        page=QWidget();layout=QVBoxLayout(page);layout.setContentsMargins(30,25,30,25)
        title=QLabel('Обучение и файлы');title.setObjectName('pageTitle');layout.addWidget(title)
        note=QLabel('DeepGaze используется для прогноза. Экспериментальная HAT обучается отдельно; текущий интерфейс не означает, что её веса уже подключены.');note.setWordWrap(True);layout.addWidget(note)
        for label,path in [('Записи и сравнения',BASE/'collected'),('Модели',BASE/'models'),('Инструкция обучения Windows',BASE/'training/WINDOWS.md'),('Блокнот Colab',BASE/'colab'),('Обучение HAT на Mac',BASE/'Обучение HAT.command'),('Настроить прогноз',BASE/'Настроить прогноз.command')]:
            button=QPushButton(label);button.clicked.connect(lambda checked=False,path=path:self.open_file(path));layout.addWidget(button)
        layout.addStretch();return page
    def open_file(self,path):
        if path.exists():QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))
        else:self.statusBar().showMessage('Файл или папка пока не созданы: '+str(path))
    def set_nav(self,index):
        self.nav.blockSignals(True);self.nav.setCurrentRow(index);self.nav.blockSignals(False)
    def release_active(self):
        if self.active is None:return True
        if not self.active.close():return False
        self.stack.removeWidget(self.active);self.active.deleteLater();self.active=None;return True
    def navigate(self,index):
        if index<0:return
        if index==self.active_index:return
        if self.external.state()!=QProcess.ProcessState.NotRunning:
            self.set_nav(self.active_index);self.statusBar().showMessage('Дождитесь завершения текущей задачи.');return
        if self.active is not None:
            process=getattr(self.active,'process',None)
            if process is not None and process.state()!=QProcess.ProcessState.NotRunning:
                self.pending=index;self.nav.setEnabled(False);self.active.stop_camera();self.statusBar().showMessage('Завершаем камеру перед переходом…');return
        if not self.release_active():
            self.set_nav(self.active_index);self.statusBar().showMessage('Дождитесь окончания обработки перед переходом.');return
        try:
            if index in (0,4,5):widget={0:self.home,4:self.collection,5:self.tools}[index]
            else:
                if index==1:
                    from live_camera_app import LiveCameraPanel
                    widget=LiveCameraPanel();widget.process.finished.connect(self.resume_navigation)
                elif index==6:
                    from video_attention_app import VideoPanel
                    widget=VideoPanel()
                elif index==2:
                    from predict_app import PredictionPanel
                    widget=PredictionPanel()
                else:
                    from review_app import ReviewPanel
                    widget=ReviewPanel(BASE/'collected/p001/dataset.sqlite3')
                    widget.setStyleSheet(style_sheet());widget.box_toggle.setStyleSheet('');widget.fixation_table.setStyleSheet('')
                widget.setObjectName('predictionWindow');widget.setParent(self.stack);widget.setWindowFlags(Qt.WindowType.Widget);widget.installEventFilter(self)
                self.stack.addWidget(widget);self.active=widget
            self.stack.setCurrentWidget(widget);widget.show();self.active_index=index
            self.statusBar().showMessage(self.sections[index])
        except Exception as exc:
            self.set_nav(0);self.active_index=0;self.stack.setCurrentWidget(self.home)
            self.statusBar().showMessage('Не удалось открыть раздел: '+str(exc))
    def resume_navigation(self,*_):
        QTimer.singleShot(0,self.finish_navigation)
    def finish_navigation(self):
        if self.closing:self.close();return
        if self.pending is not None:
            index=self.pending;self.pending=None;self.nav.setEnabled(True);self.navigate(index)
    def eventFilter(self,watched,event):
        if watched is self.active and event.type()==QEvent.Type.KeyPress and event.key()==Qt.Key.Key_Escape:return True
        return super().eventFilter(watched,event)
    def launch(self,script,args,fullscreen):
        if self.external.state()!=QProcess.ProcessState.NotRunning:return
        if script not in {'collect_app.py','validate_gaze.py','app.py','collection_store.py'}:return
        self.fullscreen_child=fullscreen;self.nav.setEnabled(False);self.collection.start.setEnabled(False)
        self.collection.log.clear();self.collection.message.setText('Запускаем задачу…')
        env=QProcessEnvironment.systemEnvironment();env.insert('PYTHONUTF8','1');self.external.setProcessEnvironment(env)
        self.external.setWorkingDirectory(str(BASE));self.external.setProgram(sys.executable);self.external.setArguments(['-u',str(BASE/script),*args]);self.external.start()
        if fullscreen:self.hide()
    def external_output(self):
        text=bytes(self.external.readAllStandardOutput()).decode('utf-8',errors='replace')
        self.collection.log.appendPlainText(text[-10000:])
    def external_error(self,error):
        if error==QProcess.ProcessError.FailedToStart:self.external_done(-1)
    def external_done(self,code,*_):
        self.nav.setEnabled(True);self.collection.start.setEnabled(True)
        self.collection.message.setText('Задача завершена.' if code==0 else 'Не удалось завершить задачу. Подробности — в журнале ниже.')
        if self.fullscreen_child:self.show();self.raise_();self.activateWindow()
        self.fullscreen_child=False
        if self.closing:self.close()
    def closeEvent(self,event):
        if self.external.state()!=QProcess.ProcessState.NotRunning:
            self.closing=True;self.collection_stop.touch();self.statusBar().showMessage('Завершаем задачу. Для выхода из полноэкранной диагностики нажмите Esc.');event.ignore();return
        if self.active is not None:
            process=getattr(self.active,'process',None)
            if process is not None and process.state()!=QProcess.ProcessState.NotRunning:
                self.closing=True;self.active.stop_camera();event.ignore();return
        if not self.release_active():event.ignore();return
        self.temp.cleanup();event.accept()


def main():
    app=QApplication(sys.argv[:1]);app.setApplicationName('Human Attention')
    window=Workbench();window.show();return app.exec()


if __name__=='__main__':raise SystemExit(main())
