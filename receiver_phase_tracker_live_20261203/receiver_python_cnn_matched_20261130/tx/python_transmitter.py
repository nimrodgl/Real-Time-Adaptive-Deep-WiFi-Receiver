# SPDX-License-Identifier: MIT
"""NumPy packet construction and direct libiio cyclic transmission."""
import json
import os
from pathlib import Path
import numpy as np
from python_rx.transmit import waveform
from python_radio.native_iio import NativeIio
from tx.schedule import calculate_tx_schedule

class PythonTransmitter:
    def __init__(self,cfg):
        self.cfg=cfg
        artifact=json.loads(Path(cfg['tx_payload_path']).read_text(encoding='utf8'))
        self.encoding=int(artifact['encoding'])
        self.packets=[waveform(bytes.fromhex(p['payload_hex']),self.encoding) for p in artifact['packets']]
        clean_peak=max(max(float(np.max(abs(p.real))),float(np.max(abs(p.imag)))) for p in self.packets)
        pa_metadata={}
        if os.environ.get('WIFI_AP_PA_ENABLED')=='1':
            from tx.ap_pa import apply,characterize
            setting=os.environ.get('WIFI_AP_PA_IBO_DB','5')
            ibo=None if setting=='off' else float(setting)
            smoothness=float(os.environ.get('WIFI_AP_PA_RAPP_P','3'))
            clean=self.packets
            linear_reference=[apply(p,None,smoothness) for p in clean]
            filtered_peak=max(max(float(np.max(abs(p.real))),float(np.max(abs(p.imag)))) for p in linear_reference)
            # One shared reference and fixed margin for both PA/control cases.
            clean_peak=1.01*max(clean_peak,filtered_peak)
            self.packets=[apply(p,ibo,smoothness) for p in clean]
            pa_metadata=dict(tx_ap_pa=dict(model='Rapp' if ibo is not None else 'linear_filtered_control',
                ibo_db=ibo,smoothness=smoothness,synthesis_rate_hz=80_000_000,
                reference_input_rms=.6,location='TX_IQ_before_physical_SDR_DAC',
                digital_characterization=[characterize(x,y) for x,y in zip(clean,self.packets)]))
        if cfg.get('reverse_tx_loop_order'):
            self.packets.sort(key=len,reverse=True)
        schedule=calculate_tx_schedule(cfg['sample_rate_hz'],cfg['tx_rate_pps'],[len(p) for p in self.packets])
        if schedule['mode']!='cyclic':
            raise ValueError('Native TX requires a cyclic schedule within the device buffer limit')
        self.samples=np.zeros(schedule['loop_period_samples'],np.complex64)
        offset=0
        for packet,gap in zip(self.packets,schedule['gap_lengths']):
            self.samples[offset:offset+len(packet)]=packet
            offset+=len(packet)+gap
        # One fixed scale for the entire cyclic waveform preserves relative
        # packet powers and avoids a nonlinear clip in NativeIio's int16 DAC
        # conversion. OFDM peaks can exceed unity even at moderate mean RMS.
        component_peak=float(max(np.max(np.abs(self.samples.real)),np.max(np.abs(self.samples.imag))))
        if pa_metadata and component_peak>clean_peak:
            raise ValueError('AP PA output exceeds the fixed control DAC reference')
        scale_peak=max(clean_peak,component_peak)
        dac_scale=min(1., .9/scale_peak) if scale_peak else 1.
        self.samples*=dac_scale
        self.tx_metadata=dict(tx_rate_pps=cfg['tx_rate_pps'],tx_mode='cyclic',
            tx_unscaled_component_peak=component_peak,tx_fixed_dac_scale=dac_scale,
            tx_component_peak=float(max(np.max(np.abs(self.samples.real)),np.max(np.abs(self.samples.imag)))),
            tx_loop_reversed=bool(cfg.get('reverse_tx_loop_order')),
            tx_packet_lengths=schedule['packet_lengths'],tx_packet_samples=schedule['packet_samples'],
            tx_gap_lengths=schedule['gap_lengths'],tx_silence_samples=schedule['silence_samples'],
            tx_loop_period_samples=schedule['loop_period_samples'],
            tx_loop_period_ms=1000*schedule['loop_period_samples']/cfg['sample_rate_hz'],
            tx_implementation='numpy_direct_libiio')
        self.tx_metadata.update(pa_metadata)
        self.radio=None
        self.tx_sink=self

    def start(self):
        self.radio=NativeIio(self.cfg['iio_uri'])
        try:
            phy=self.radio.device('ad9361-phy')
            rf=int(self.cfg.get('rf_channel',0))
            self._phy_channel=self.radio.channel(phy,f'voltage{rf}',True)
            self._lo_channel=self.radio.channel(phy,'altvoltage1',True)
            self.radio.set(self._lo_channel,'powerdown',1)
            self.radio.set(self._lo_channel,'frequency',int(self.cfg['tx_lo_hz']))
            self.radio.set(self._phy_channel,'sampling_frequency',int(self.cfg['sample_rate_hz']))
            self.radio.set(self._phy_channel,'rf_bandwidth',int(self.cfg['sample_rate_hz']))
            self.set_attenuation(rf,float(self.cfg['tx_attenuation_db']))
            device=self.radio.device('cf-ad9361-dds-core-lpc')
            # Disable the FPGA's built-in DDS tones so the DAC uses DMA IQ.
            for i in range(8):
                dds=self.radio.find_channel(device,f'altvoltage{i}'.encode(),True)
                if dds:
                    self.radio.set(dds,'raw',0)
            self.radio.select_iq(device,rf,True)
            self.radio.set(self._lo_channel,'powerdown',0)
            self.radio.start_cyclic(device,self.samples)
            print(f'[PYTHON-TX] Native libiio={self.radio.path}; cyclic_samples={len(self.samples)}; '
                  f'offered_pps={self.cfg["tx_rate_pps"]}',flush=True)
        except Exception:
            self.stop()
            raise

    def set_attenuation(self,channel,value):
        if int(channel)!=int(self.cfg.get('rf_channel',0)):
            raise ValueError('Attenuation targets an inactive TX channel')
        if not 0<=float(value)<=89.75:
            raise ValueError('TX attenuation outside AD9361 range')
        self.radio.set(self._phy_channel,'hardwaregain',-float(value))

    def set_rx_gain(self,value):
        if not -10<=float(value)<=73:
            raise ValueError('RX gain outside AD9361 range')
        phy=self.radio.device('ad9361-phy')
        rx=self.radio.channel(phy,f'voltage{int(self.cfg.get("rf_channel",0))}',False)
        self.radio.set(rx,'gain_control_mode','manual')
        self.radio.set(rx,'hardwaregain',float(value))

    def stop(self):
        radio, self.radio = self.radio, None
        if radio:
            try:
                stop_buffer = getattr(radio, 'stop_buffer', None)
                if stop_buffer:
                    stop_buffer()
            finally:
                try:
                    if getattr(self, '_lo_channel', None):
                        radio.set(self._lo_channel, 'powerdown', 1)
                finally:
                    radio.close()

    def wait(self):
        pass
