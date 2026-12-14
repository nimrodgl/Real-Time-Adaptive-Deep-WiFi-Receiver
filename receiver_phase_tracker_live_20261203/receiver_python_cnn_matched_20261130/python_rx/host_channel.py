"""Packet-IQ experiment, not continuous-stream sniffer acquisition validation.

80-MS/s synthesis prevents shifted 40-MHz energy aliasing into a 20-MHz receiver.
The 40-MHz source is an OFDM traffic surrogate, NOT a certified HT PPDU encoder.
An imported 80-MS/s complex .npy recording can replace that surrogate.
"""
import json
from pathlib import Path
import time
import numpy as np
from python_rx.iq_filter import resample_poly, firwin, fftconvolve
from python_rx.channel import WaveformChannelEmulator
from python_rx.transmit import waveform
from ai.common.environment_channel import EnvironmentState, PROFILES

FS=20_000_000
OVERSAMPLE=4


def gaussian(index, count, seed):
    """Sample-addressed complex unit-variance Gaussian; invariant to window slicing."""
    def uniform(offset):
        with np.errstate(over='ignore'):
            x=np.arange(index,index+count,dtype=np.uint64)+np.uint64(seed)+np.uint64(offset)
            x=(x^(x>>30))*np.uint64(0xbf58476d1ce4e5b9)
            x=(x^(x>>27))*np.uint64(0x94d049bb133111eb)
            x=x^(x>>31)
        return ((x>>11).astype(float)+.5)/2**53
    u=uniform(0x9e3779b97f4a7c15);v=uniform(0x3c6ef372fe94f82a)
    return np.sqrt(-np.log(u))*np.exp(2j*np.pi*v)


def wide_template(seed):
    """40-MHz, 128-FFT/32-CP, 312.5-kHz-spaced OFDM surrogate with 114 carriers."""
    rng=np.random.default_rng(seed)
    bins=np.r_[np.arange(-58,-1),np.arange(2,59)]+64
    freq=np.zeros((90,128),complex)
    freq[:,bins]=(2*rng.integers(0,2,(90,len(bins)))-1+
                  1j*(2*rng.integers(0,2,(90,len(bins)))-1))/np.sqrt(2)
    symbols=np.fft.ifft(np.fft.ifftshift(freq,axes=1),axis=1)
    native=np.concatenate((symbols[:,-32:],symbols),axis=1).ravel()
    return resample_poly(native,2,1)


class Neighbor:
    def __init__(self, cfg, seed, ordinal):
        self.cfg=cfg;self.seed=seed+1009*(ordinal+1)
        rng=np.random.default_rng(self.seed)
        self.width=int(cfg.get('bandwidth_mhz',20))
        if self.width not in (20,40):raise ValueError('AP bandwidth must be 20 or 40 MHz')
        recording=str(cfg.get('iq_path','')).strip()
        if recording:
            x=np.load(recording,allow_pickle=False)
            if x.ndim!=1 or not np.iscomplexobj(x) or not np.isfinite(x).all() or len(x)<128:
                raise ValueError('AP recording must be finite 1-D complex IQ at 80 MS/s')
            self.kind='recorded_80MSps'
        elif self.width==40:
            x=wide_template(self.seed);self.kind='40MHz_OFDM_surrogate'
        else:
            psdu=int(cfg.get('psdu_bytes',1500))
            if not 32<=psdu<=1528:raise ValueError('Invalid neighboring AP PSDU length')
            x=resample_poly(waveform(rng.bytes(psdu-28),4),4,1);self.kind='legacy_16QAM_PPDU'
        # Fixed TX template normalization, before fading or receiver filtering.
        self.template=np.asarray(x/np.sqrt(np.mean(abs(x)**2)),complex)
        self.offset=float(cfg.get('offset_mhz',0))*1e6
        self.cfo=float(cfg.get('cfo_khz',2))*1000
        if abs(self.offset)>25e6:raise ValueError('AP center offset exceeds +/-25 MHz synthesis range')
        self.sir=float(cfg.get('sir_db',20))
        occupancy=float(cfg.get('occupancy_pct',10))/100
        if not 0<occupancy<=.9:raise ValueError('AP occupancy must be above zero and at most 90%')
        self.period=max(len(x)+256,int(len(x)/occupancy))
        self.origin=int(rng.integers(0,self.period));self.phase=float(rng.uniform(-np.pi,np.pi))
        profile=cfg.get('profile','office_tgn_d')
        if profile not in PROFILES:raise ValueError('Unknown neighboring AP propagation profile')
        self.channel=EnvironmentState(profile,self.seed,fs=80e6)
        # Complex baseband 20-MHz observation filter, applied BEFORE decimation.
        self.filter=firwin(129,9e6,fs=80e6,window=('kaiser',8.))

    def render(self, first, count, reference_rms):
        margin=256
        origin=first*4-margin;total=count*4+2*margin
        samples=np.zeros(total,complex)
        self.last_events=[]
        # Independent event slots, with deterministic timing jitter; never tied to desired packets.
        first_event=(origin-self.origin-len(self.template))//self.period-1
        last_event=(origin+total-self.origin)//self.period+1
        for event in range(first_event,last_event+1):
            if event<0:continue
            jitter=int((float(gaussian(event,1,self.seed)[0].real)%1)*.15*(self.period-len(self.template)))
            start=self.origin+event*self.period+jitter
            if start>=origin+total or start+len(self.template)+len(self.channel.fir)<=origin:continue
            h=self.channel._fir_at(start/80e6)
            wave=np.convolve(self.template,h)
            lo=max(origin,start);hi=min(origin+total,start+len(wave))
            if hi>lo:
                samples[lo-origin:hi-origin]+=wave[lo-start:hi-start]
                self.last_events.append(dict(start_adc_sample=start/4,stop_adc_sample=(start+len(wave))/4))
        indices=np.arange(origin,origin+total,dtype=float)
        samples*=np.exp(1j*(2*np.pi*(self.offset+self.cfo)*indices/80e6+self.phase))
        return samples[margin:margin+count*4]*reference_rms*10**(-self.sir/20)


class HostIQChannel:
    def __init__(self, path):
        self.path=Path(path);self.base=WaveformChannelEmulator(str(path))
        self.control=self.path.parent/'neighbor_aps.json'
        self.neighbor_revision=None;self.neighbors=[];self.settings={};self.last_error=None
        self.reference_power=None;self.reference_samples=[];self.reference_stream=None
        self.status={};self.config={};self.last_check=0.;self.overlay_stamp=None
        self.receive_filter=firwin(129,9e6,fs=80e6,window=('kaiser',8.))

    def reload(self):
        if time.monotonic()-self.last_check<.1:return
        self.last_check=time.monotonic()
        try:stamp=self.control.stat().st_mtime_ns
        except (FileNotFoundError,PermissionError):return
        if stamp!=self.neighbor_revision:
            try:
                config=json.loads(self.control.read_text(encoding='utf8'))
                p1db=float(config.get('p1db_rms',0.) or 0.)
                if not np.isfinite(p1db) or p1db<0:raise ValueError('Invalid shared compression P1dB RMS')
                aps=config.get('aps',[])
                if len(aps)>4:raise ValueError('At most four virtual APs are supported')
                neighbors=[Neighbor(c,int(config.get('seed',92081)),i) for i,c in enumerate(aps) if c.get('enabled',False)]
                self.settings=config;self.neighbors=neighbors;self.neighbor_revision=stamp;self.last_error=None
            except (PermissionError,FileNotFoundError):
                # A Windows reader/writer can briefly lock an atomic command.
                # Retry later, retaining the last complete acknowledged configuration.
                return
            except (OSError,ValueError,KeyError) as exc:
                self.last_error=str(exc)
                # Keep last acknowledged configuration; expose failure instead of silently disabling it.
                self.neighbor_revision=stamp

    def process(self, iq, info, metadata, wall_s, perf_s):
        self.reload()
        x=np.asarray(iq,complex)
        stream=int(metadata.stream_id)
        if stream!=self.reference_stream:
            self.reference_samples=[];self.reference_stream=stream;self.reference_power=None
        # Fixed clean LTF input-power reference; does not normalize each faded packet.
        if len(self.reference_samples)<20:
            k=int(info['ltf_start']); power=float(np.mean(abs(x[k:k+128])**2))
            if power>1e-20:self.reference_samples.append(power)
            self.reference_power=float(np.median(self.reference_samples)) if self.reference_samples else None
        reference=max(self.reference_power or 0.,1e-20)
        count=(16+8*info['frame_bytes']+6+_dbps(info['encoding'])-1)//_dbps(info['encoding'])
        # Baseline engine owns desired propagation and legacy desired-only nonlinear stress.
        output=self.base.process_candidate(x,ppdu_start=max(0,info['ltf_start']-192),
            ppdu_samples=320+80*(count+1),wall_s=wall_s,perf_s=perf_s)
        # The baseline channel loader owns the overlay revision. Read its
        # applied values instead of racing a second read of the same file.
        self.config=dict(target_snr_db=self.base._target_snr_db,
            noise_snr_db=self.base._noise_snr_db,channel_seed=self.base._seed,
            cfo=getattr(self.base,'_cfo',0.))
        first=int(metadata.adc_sample_index)
        snr=self.config.get('target_snr_db')
        if snr is None:snr=self.config.get('noise_snr_db')
        sigma=0.
        if snr is not None:sigma=np.sqrt(reference*10**(-float(snr)/10))
        p1db=float(self.settings.get('p1db_rms',0.) or 0.)
        if p1db<0 or not np.isfinite(p1db):raise ValueError('Invalid shared compression P1dB RMS')
        oversampled=bool(self.settings.get('force_receive_filter',False) or self.neighbors or p1db)
        if oversampled:
            output=resample_poly(output,4,1)
            for neighbor in self.neighbors:output+=neighbor.render(first,len(x),np.sqrt(reference))
        if sigma:
            factor=4 if oversampled else 1
            output+=np.sqrt(factor)*sigma*gaussian(first*factor,len(output),int(self.config.get('channel_seed',92081)))
        if p1db:
            # Rapp p=1 with amplitude at P1dB specified explicitly in normalized ADC units.
            sat=p1db/np.sqrt(10**.1-1)
            output=output/np.sqrt(1+abs(output/sat)**2)
        if oversampled:
            # One common receiver filter AFTER the shared nonlinear stage.
            output=fftconvolve(output,self.receive_filter,mode='same')[::4][:len(x)]
        cfo=float(self.config.get('cfo',0.) or 0.)*FS/64
        if cfo:output=output*np.exp(2j*np.pi*cfo*np.arange(first,first+len(x))/FS)
        self.status=dict(location='HOST_IQ_before_sync_FFT',receive_filter_enabled=oversampled,reference_power=reference,
            reference_packets=len(self.reference_samples),injected_noise_complex_rms=sigma,
            injected_snr_db=snr,aps=[dict(kind=n.kind,**n.cfg) for n in self.neighbors],
            neighbor_events=[n.last_events for n in self.neighbors],
            error=self.last_error,p1db_rms=p1db,arm_gate_scope='physical_IQ_before_host_impairments')
        status_path=self.path.parent/'host_iq_channel.status.json'
        from python_rx.control_files import atomic_json
        try:atomic_json(status_path,self.status)
        except OSError as exc:self.status['telemetry_error']=str(exc)
        return output


def _dbps(encoding):return (24,36,48,72,96,144,192,216)[encoding]
