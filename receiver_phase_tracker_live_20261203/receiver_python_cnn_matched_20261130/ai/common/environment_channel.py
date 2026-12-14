"""SISO TGn B/D/E PDPs, fractional-delay FIR and time-based Bell fading.

Not a complete MIMO TGn/industrial-factory model. No nonlinear impairment,
interference, path loss or shadowing is added here. Average channel power is
normalized in expectation; individual fades are retained.
"""
import json
import os
from pathlib import Path
import numpy as np

PROFILE_FILE=Path(__file__).resolve().parents[2]/'configs/environment_profiles.json'
PROFILES=json.loads(PROFILE_FILE.read_text())['profiles']
ACTIVE=np.r_[np.arange(-26,0),np.arange(1,27)]


def parameters(profile):
    spec=PROFILES[profile];powers={}
    for cluster in spec['clusters']:
        assert len(cluster['delays_ns'])==len(cluster['powers_db'])
        for delay,power in zip(cluster['delays_ns'],cluster['powers_db']):
            powers[delay]=powers.get(delay,0.)+10**(power/10)
    delays=np.array(sorted(powers),float)*1e-9
    power=np.array([powers[int(round(t*1e9))] for t in delays]);power/=power.sum()
    return delays,power


def fractional_kernels(delays,fs=20e6,half=12):
    """Windowed-sinc fractional delays with explicit common filter delay.

    Keep the entire causal support. Never truncate it to the OFDM CP.
    The receiver timing synchronizer sees the common delay as propagation.
    """
    positions=np.asarray(delays)*fs
    taps=int(np.ceil(positions.max()))+2*half+1
    grid=np.arange(taps);kernels=[]
    for delay in positions:
        offset=grid-(half+delay)
        window=np.zeros(taps)
        inside=abs(offset)<=half
        window[inside]=np.i0(6*np.sqrt(np.maximum(0,1-(offset[inside]/half)**2)))/np.i0(6)
        values=np.sinc(offset)*window
        values/=values.sum()
        kernels.append(values)
    return np.asarray(kernels),half


class EnvironmentState:
    def __init__(self,profile,seed,fs=20e6,*,los=None,speed_kmh=None,carrier_hz=None):
        self.profile=profile;self.delays_s,self.powers=parameters(profile)
        self.kernels,self.common_delay_samples=fractional_kernels(self.delays_s,fs)
        self.fs=fs;self.packet_index=0;self.coherence_packets=1
        self.rng=np.random.default_rng(seed)
        self.speed=float(os.environ.get('WIFI_ENV_SPEED_KMH','1.2') if speed_kmh is None else speed_kmh)
        self.carrier=float(os.environ.get('WIFI_ENV_CARRIER_HZ','2412000000') if carrier_hz is None else carrier_hz)
        self.interval=1/float(os.environ.get('WIFI_ENV_RATE_PPS','20'))
        self.los=os.environ.get('WIFI_ENV_LOS','0')=='1' if los is None else los
        if self.speed<0 or self.carrier<=0:raise ValueError('Invalid mobility/frequency')
        self.fd=(self.speed/3.6)*self.carrier/299792458.
        # Fixed quadrature frequencies approximate the TGn Bell spectrum
        # 1/(1+9*(f/fd)^2), truncated at +/-5 fd. Random Gaussian amplitudes
        # preserve zero-mean complex-Gaussian marginals and unit variance.
        modes=128
        quantiles=(np.arange(modes)+.5)/modes
        limit=np.arctan(15.)
        self.freqs=(self.fd/3)*np.tan((2*quantiles-1)*limit)
        self.coeff=(self.rng.standard_normal((len(self.powers),modes))+
                    1j*self.rng.standard_normal((len(self.powers),modes)))/np.sqrt(2*modes)
        self.los_phase=float(self.rng.uniform(0,2*np.pi))
        self.diffuse_power=self.powers.copy();self.specular_power=0.
        if self.los:
            k=10**(PROFILES[profile]['los_first_tap_k_db']/10)
            self.specular_power=self.powers[0]*k/(1+k)
            self.diffuse_power[0]=self.powers[0]/(1+k)
        # Normalize average power across the actual 52 active subcarriers.
        response=np.exp(-2j*np.pi*ACTIVE[:,None]*np.arange(self.kernels.shape[1])[None,:]/64)@self.kernels.T
        self.scale=np.sqrt(np.mean(abs(response)**2@self.powers))
        self.elapsed=0.;self._explicit_time=False;self.origin=None
        self.fir=self._fir_at(0.);self.response=self.current_response()

    def _fir_at(self,t):
        gains=np.sqrt(self.diffuse_power)*(self.coeff@np.exp(2j*np.pi*self.freqs*t))
        gains[0]+=np.sqrt(self.specular_power)*np.exp(1j*self.los_phase)
        self.gains=gains
        return gains@self.kernels/self.scale

    def set_timestamp(self,timestamp):
        if timestamp is None:return
        timestamp=float(timestamp)
        if self.origin is None:self.origin=timestamp
        self.elapsed=max(0.,timestamp-self.origin);self._explicit_time=True

    def current_response(self):
        # Adapter interface uses a 64-bin representation; the actual full
        # fractional-delay FIR is returned separately to the waveform engine.
        return np.fft.fft(self.fir,64)

    def response_for_next_packet(self):
        t=self.elapsed if self._explicit_time else self.packet_index*self.interval
        self.fir=self._fir_at(t);self.packet_index+=1
        self.response=self.current_response();self._explicit_time=False
        return self.response.copy()

    @property
    def block_index(self):return max(0,self.packet_index-1)

    @property
    def packet_in_block(self):return 1 if self.packet_index else 0

    def metadata(self):
        mean=float(self.delays_s@self.powers)
        return dict(profile=self.profile,profile_label=PROFILES[self.profile]['label'],
            rms_delay_ns=float(np.sqrt(((self.delays_s-mean)**2)@self.powers))*1e9,
            max_delay_ns=float(self.delays_s.max()*1e9),path_delays_ns=(self.delays_s*1e9).tolist(),
            path_powers_db=(10*np.log10(self.powers)).tolist(),fading_mode='block_rayleigh',
            temporal_model='Finite Gaussian-spectral Bell approximation; physical interpacket timestamps',
            doppler_scale_hz=self.fd,environmental_speed_kmh=self.speed,los=self.los,
            first_tap_k_db=PROFILES[self.profile]['los_first_tap_k_db'] if self.los else None,
            common_filter_delay_samples=self.common_delay_samples,fir_taps=len(self.fir),
            normalization='unit ensemble-average active-carrier power, no per-realization normalization',
            scope=PROFILES[self.profile]['scope'])
