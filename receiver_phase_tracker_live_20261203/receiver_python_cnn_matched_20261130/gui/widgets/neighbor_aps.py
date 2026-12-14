"""Interactive asynchronous AP controls, independent of the legacy channel command."""
import json
from PyQt5.QtCore import QTimer,QSignalBlocker
from pathlib import Path
from PyQt5.QtWidgets import (QDialog,QVBoxLayout,QHBoxLayout,QLabel,QTableWidget,
    QCheckBox,QComboBox,QDoubleSpinBox,QSpinBox,QLineEdit,QPushButton,QFileDialog)
from python_rx.control_files import atomic_json


class NeighborDialog(QDialog):
    def __init__(self,parent=None):
        super().__init__(parent)
        self.setWindowTitle('Host IQ: asynchronous neighboring APs')
        self.resize(1100,390);self.folder=None;self.rows=[]
        layout=QVBoxLayout(self)
        label=QLabel('Independent burst clocks and CFO; SIR uses fixed desired input power, before AP fading/filtering.\n'
            '40 MHz: OFDM interference surrogate, or recorded complex .npy IQ at 80 MS/s. '
            'This does not emulate CSMA/CA or analog front-end saturation.')
        label.setWordWrap(True);layout.addWidget(label)
        self.table=QTableWidget(4,9)
        self.table.setHorizontalHeaderLabels(['On','MHz','Offset MHz','CFO kHz','SIR dB','Airtime %','Propagation','80-MS/s .npy IQ','Browse'])
        layout.addWidget(self.table)
        self.timer=QTimer(self);self.timer.setSingleShot(True);self.timer.timeout.connect(self.publish)
        for i in range(4):
            enabled=QCheckBox();bw=QComboBox();bw.addItems(['20','40']);bw.setCurrentIndex(i%2)
            offset=self.spin(-25,25,0 if i%2==0 else 10,.25)
            cfo=self.spin(-200,200,2+i*1.7,.1)
            sir=self.spin(-20,60,20,1);air=self.spin(.1,90,10,1)
            profile=QComboBox()
            for text,key in [('Home B','home_tgn_b'),('Office D','office_tgn_d'),('Warehouse E','industrial_warehouse_tgn_e')]:profile.addItem(text,key)
            profile.setCurrentIndex(1)
            path=QLineEdit();browse=QPushButton('...');browse.clicked.connect(lambda _,field=path:self.browse(field))
            widgets=[enabled,bw,offset,cfo,sir,air,profile,path,browse]
            self.rows.append(widgets)
            for col,widget in enumerate(widgets):self.table.setCellWidget(i,col,widget)
            for widget in widgets[:-1]:
                signal=(widget.toggled if isinstance(widget,QCheckBox) else
                        widget.currentIndexChanged if isinstance(widget,QComboBox) else
                        widget.textChanged if isinstance(widget,QLineEdit) else widget.valueChanged)
                signal.connect(self.changed)
        self.table.resizeColumnsToContents();self.table.setColumnWidth(7,180)
        controls=QHBoxLayout();controls.addWidget(QLabel('AP seed:'))
        self.seed=QSpinBox();self.seed.setRange(0,999999);self.seed.setValue(92081);self.seed.valueChanged.connect(self.changed)
        controls.addWidget(self.seed);controls.addWidget(QLabel('Shared RX P1dB RMS (normalized ADC IQ; 0=bypass):'))
        self.p1db=self.spin(0,100,0,.05);self.p1db.valueChanged.connect(self.changed);controls.addWidget(self.p1db)
        layout.addLayout(controls)
        self.status=QLabel('Start a session to apply settings.');self.status.setWordWrap(True);layout.addWidget(self.status)
        self.poll=QTimer(self);self.poll.timeout.connect(self.refresh_status);self.poll.start(500)

    @staticmethod
    def spin(lo,hi,value,step):
        widget=QDoubleSpinBox();widget.setRange(lo,hi);widget.setDecimals(2);widget.setSingleStep(step);widget.setValue(value)
        return widget

    def browse(self,field):
        name,_=QFileDialog.getOpenFileName(self,'AP IQ at 80 MS/s','','NumPy complex IQ (*.npy)')
        if name:field.setText(name)

    def set_controls_enabled(self,enabled):
        self.table.setEnabled(enabled);self.seed.setEnabled(enabled);self.p1db.setEnabled(enabled)
        if not enabled:self.timer.stop()

    def changed(self,*_):self.timer.start(250)

    def config(self):
        aps=[]
        for enabled,bw,offset,cfo,sir,air,profile,path,_ in self.rows:
            aps.append(dict(enabled=enabled.isChecked(),bandwidth_mhz=int(bw.currentText()),
                offset_mhz=offset.value(),cfo_khz=cfo.value(),sir_db=sir.value(),
                occupancy_pct=air.value(),profile=profile.currentData(),iq_path=path.text().strip()))
        return dict(seed=self.seed.value(),aps=aps,p1db_rms=self.p1db.value())

    def set_run_folder(self,folder):
        self.timer.stop()
        self.folder=Path(folder) if folder is not None else None
        if self.folder is None:return
        path=self.folder/'neighbor_aps.json'
        if not path.exists():
            self.publish();return
        try:cfg=json.loads(path.read_text(encoding='utf8'))
        except (OSError,ValueError) as exc:
            self.status.setText('Cannot load saved AP settings: '+str(exc));return
        # Attaching a dashboard must never publish its defaults over a sweep preset.
        widgets=[self.seed,self.p1db]+[w for row in self.rows for w in row[:-1]]
        blockers=[QSignalBlocker(w) for w in widgets]
        try:
            self.seed.setValue(int(cfg.get('seed',92081)))
            self.p1db.setValue(float(cfg.get('p1db_rms',0)))
            for i,row in enumerate(self.rows):
                ap=cfg.get('aps',[])[i] if i<len(cfg.get('aps',[])) else {}
                enabled,bw,offset,cfo,sir,air,profile,recording,_=row
                enabled.setChecked(bool(ap.get('enabled',False)))
                bw.setCurrentText(str(ap.get('bandwidth_mhz',20)))
                offset.setValue(float(ap.get('offset_mhz',0)))
                cfo.setValue(float(ap.get('cfo_khz',0)))
                sir.setValue(float(ap.get('sir_db',20)))
                air.setValue(float(ap.get('occupancy_pct',10)))
                profile.setCurrentIndex(max(0,profile.findData(ap.get('profile','home_tgn_b'))))
                recording.setText(str(ap.get('iq_path','')))
        finally:del blockers
        self.status.setText('Loaded existing AP settings; waiting for receiver acknowledgement.')

    def publish(self):
        if self.folder is not None:
            atomic_json(self.folder/'neighbor_aps.json',self.config())
            self.status.setText('Requested; waiting for receiver acknowledgement.')

    def refresh_status(self):
        if self.folder is None:return
        try:status=json.loads((self.folder/'host_iq_channel.status.json').read_text())
        except (OSError,ValueError):return
        if status.get('error'):
            self.status.setText('Configuration rejected; previous settings retained: '+status['error']);return
        aps=status.get('aps',[])
        text='; '.join(f"{ap['kind']}, {ap.get('offset_mhz',0):+g} MHz, SIR {ap.get('sir_db',20):g} dB" for ap in aps)
        self.status.setText(f"Applied APs: {len(aps)}. {text}\n"
            f"Added noise RMS: {status.get('injected_noise_complex_rms',0):.5g}; "
            f"reference packets: {status.get('reference_packets',0)}/20. ARM gate precedes these impairments.")
