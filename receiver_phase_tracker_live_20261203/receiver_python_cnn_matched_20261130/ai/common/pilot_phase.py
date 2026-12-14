# SPDX-License-Identifier: MIT
"""Known-pilot CPE with inverse-propagated-noise reliability weights."""
import numpy as np

POLICY='inverse_noise_weighted_four_pilot_CPE_v1'

def correction(pilots,expected,*,inverse=None,channel=None,gain=None):
    y=np.asarray(pilots,complex);p=np.asarray(expected,float)
    if y.shape!=(4,) or p.shape!=(4,):raise ValueError('Four pilot observations/signs required')
    if (inverse is None)==(channel is None):raise ValueError('Supply one channel or inverse')
    if inverse is not None:
        v=np.asarray(inverse,complex);a=abs(v)**2
        valid=np.isfinite(v)&(a>1e-24)
        weights=np.divide(1.,a,out=np.zeros(4),where=valid)
    else:
        v=np.asarray(channel,complex);weights=abs(v)**2
        valid=np.isfinite(v)&(weights>0)
    valid&=np.isfinite(y)&np.isfinite(p)&np.isfinite(weights)
    weights=np.where(valid,weights,0.)
    maximum=float(weights.max())
    if maximum<=0:return 1.+0j
    weights/=maximum
    phasors=np.where(valid,y*p,0.)*weights
    if gain is not None:
        g=np.asarray(gain,complex)
        phasors*=np.where(np.isfinite(g),g.conj(),0.)
    correlation=np.sum(phasors)
    if abs(correlation)<=1e-12*max(float(np.sum(abs(phasors))),1e-20):return 1.+0j
    return np.exp(-1j*np.angle(correlation))

def smooth_ltf(channel):
    """[1/4,1/2,1/4] on occupied carriers; never cross DC or guard bins."""
    from python_rx.phy import ACTIVE
    h=np.asarray(channel,complex).copy()
    for idx in (ACTIVE[:26],ACTIVE[26:]):
        x=np.pad(h[idx],(1,1),mode='edge');h[idx]=.25*x[:-2]+.5*x[1:-1]+.25*x[2:]
    return h


def phase_aware_ltf(channel, advance=8):
    """Denoise H after removing the configured FFT advance, then restore it."""
    h=np.asarray(channel,complex)
    if h.shape!=(64,):raise ValueError('A 64-bin forward channel is required')
    deramp=np.exp(2j*np.pi*np.arange(-32,32)*advance/64)
    return smooth_ltf(h*deramp)*deramp.conj()
