# SPDX-License-Identifier: MIT
"""Small independent ctypes client for the libiio 0.x C ABI.

libiio is an external LGPL library. No native library is bundled
or relicensed. The application only uses its documented public C interface.
"""
import ctypes as c
import ctypes.util
import os
import json
from pathlib import Path
import numpy as np

def library_path():
    override=os.environ.get('LIBIIO_DLL')
    if override:
        path=Path(override).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        return str(path)
    config=Path(__file__).resolve().parents[1]/'configs/local_radio.json'
    if config.is_file():
        path=Path(json.loads(config.read_text(encoding='utf8'))['libiio_dll']).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        return str(path)
    result=ctypes.util.find_library('iio')
    if not result:
        raise RuntimeError('Install native libiio 0.x, or set LIBIIO_DLL to its full path')
    return result

class NativeIio:
    def __init__(self,uri):
        self.path=library_path()
        self.directory_handle=(os.add_dll_directory(str(Path(self.path).parent))
            if os.name=='nt' and Path(self.path).is_absolute() else None)
        self.lib=c.CDLL(self.path,use_errno=True,use_last_error=True)
        self.context=None
        self.buffer=None
        def function(name,restype,*args):
            f=getattr(self.lib,name)
            f.restype=restype
            f.argtypes=args
            return f
        ptr=c.c_void_p
        self.create=function('iio_create_context_from_uri',ptr,c.c_char_p)
        self.destroy=function('iio_context_destroy',None,ptr)
        self.timeout=function('iio_context_set_timeout',c.c_int,ptr,c.c_uint)
        self.find_device=function('iio_context_find_device',ptr,ptr,c.c_char_p)
        self.find_channel=function('iio_device_find_channel',ptr,ptr,c.c_char_p,c.c_bool)
        self.attr_write=function('iio_channel_attr_write',c.c_ssize_t,ptr,c.c_char_p,c.c_char_p)
        self.enable=function('iio_channel_enable',None,ptr)
        self.disable=function('iio_channel_disable',None,ptr)
        self.create_buffer=function('iio_device_create_buffer',ptr,ptr,c.c_size_t,c.c_bool)
        self.destroy_buffer=function('iio_buffer_destroy',None,ptr)
        self.buffer_start=function('iio_buffer_start',ptr,ptr)
        self.buffer_end=function('iio_buffer_end',ptr,ptr)
        self.buffer_step=function('iio_buffer_step',c.c_ssize_t,ptr)
        self.push=function('iio_buffer_push',c.c_ssize_t,ptr)
        self.refill=function('iio_buffer_refill',c.c_ssize_t,ptr)
        self.context=self.create(str(uri).encode())
        if not self.context:
            self.close()
            raise RuntimeError('Cannot open IIO context '+str(uri))
        try:
            self.check(self.timeout(self.context,5000),'set IIO timeout')
        except BaseException:
            self.close()
            raise

    @staticmethod
    def check(value,operation):
        if value<0:
            raise OSError(-value,f'{operation}: {os.strerror(-value)}')
        return value

    def device(self,name):
        result=self.find_device(self.context,name.encode())
        if not result:
            raise RuntimeError('IIO device unavailable: '+name)
        return result

    def channel(self,device,name,output):
        result=self.find_channel(device,name.encode(),output)
        if not result:
            raise RuntimeError('IIO channel unavailable: '+name)
        return result

    def set(self,channel,name,value):
        self.check(self.attr_write(channel,name.encode(),str(value).encode()),'write '+name)

    def select_iq(self,device,rf_channel,output):
        for i in range(4):
            channel=self.find_channel(device,f'voltage{i}'.encode(),output)
            if channel:
                self.disable(channel)
        for i in (2*rf_channel,2*rf_channel+1):
            self.enable(self.channel(device,f'voltage{i}',output))

    def start_cyclic(self,device,samples):
        a=np.asarray(samples,complex)
        packed=np.stack((a.real,a.imag),axis=1)*32768
        packed=np.clip(np.rint(packed),-32768,32767).astype('<i2')
        self.buffer=self.create_buffer(device,len(a),True)
        if not self.buffer:
            raise RuntimeError('Cannot allocate cyclic TX buffer')
        if self.buffer_step(self.buffer)!=4:
            raise RuntimeError('Expected two interleaved int16 I/Q channels')
        available=self.buffer_end(self.buffer)-self.buffer_start(self.buffer)
        if available!=packed.nbytes:
            raise RuntimeError('IIO buffer size differs from the requested cyclic schedule')
        c.memmove(self.buffer_start(self.buffer),packed.ctypes.data,packed.nbytes)
        self.check(self.push(self.buffer),'push cyclic waveform')

    def capture_power(self,frequency,sample_rate,gain_mode,gain_db,count):
        phy=self.device('ad9361-phy')
        self.set(self.channel(phy,'altvoltage0',True),'frequency',int(frequency))
        rx=self.channel(phy,'voltage0',False)
        self.set(rx,'sampling_frequency',int(sample_rate))
        self.set(rx,'gain_control_mode',gain_mode)
        if gain_mode=='manual':
            self.set(rx,'hardwaregain',float(gain_db))
        device=self.device('cf-ad9361-lpc')
        self.select_iq(device,0,False)
        self.buffer=self.create_buffer(device,int(count),False)
        if not self.buffer or self.buffer_step(self.buffer)!=4:
            raise RuntimeError('Cannot create an interleaved RX power capture')
        self.check(self.refill(self.buffer),'capture power samples')
        size=self.buffer_end(self.buffer)-self.buffer_start(self.buffer)
        values=np.frombuffer(c.string_at(self.buffer_start(self.buffer),size),dtype='<i2').astype(float)/2048
        power=float(np.mean(np.sum(values.reshape(-1,2)**2,axis=1)))
        return 10*np.log10(power) if power>0 else None

    def stop_buffer(self):
        buffer, self.buffer = self.buffer, None
        if buffer:
            self.destroy_buffer(buffer)

    def close(self):
        buffer, self.buffer = self.buffer, None
        context, self.context = self.context, None
        directory, self.directory_handle = self.directory_handle, None
        try:
            if buffer:
                self.destroy_buffer(buffer)
        finally:
            try:
                if context:
                    self.destroy(context)
            finally:
                if directory:
                    directory.close()

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.close()
