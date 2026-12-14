"""Optional AP PA before physical SDR transmission; never a propagation model.

Rapp AM/AM: y=x/[1+(|x|/A)^(2p)]^(1/(2p)), synthesized at 80 MS/s.
The PA-off control uses the same interpolation/decimation filters.
"""
import numpy as np
from python_rx.iq_filter import resample_poly


def apply(packet,ibo_db=None,p=3.):
    packet=np.asarray(packet)
    if ibo_db is not None and (not np.isfinite(ibo_db) or not 0<=ibo_db<=30):
        raise ValueError('Invalid AP PA input backoff')
    if not np.isfinite(p) or not 1<=p<=5:raise ValueError('Invalid Rapp smoothness')
    up=resample_poly(packet,4,1)
    if ibo_db is not None:
        saturation=.6*10**(ibo_db/20)
        up=up/(1+(abs(up)/saturation)**(2*p))**(1/(2*p))
    return resample_poly(up,1,4)[:len(packet)].astype(np.complex64)


def characterize(clean,output):
    clean=np.asarray(clean,complex);output=np.asarray(output,complex)
    gain=np.vdot(clean,output)/np.vdot(clean,clean)
    error=output-gain*clean
    return dict(common_gain_real=float(gain.real),common_gain_imag=float(gain.imag),
        waveform_evm_pct=100*float(np.sqrt(np.mean(abs(error)**2)/np.mean(abs(gain*clean)**2))),
        output_rms_ratio=float(np.sqrt(np.mean(abs(output)**2)/np.mean(abs(clean)**2))),
        scope='Digital PPDU RMS error after one complex gain fit; not a certified IEEE EVM/spectral-mask test')
