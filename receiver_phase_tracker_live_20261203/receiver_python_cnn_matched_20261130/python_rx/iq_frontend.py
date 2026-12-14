"""One common IQ frontend; all three backend branches validate L-SIG independently."""
import numpy as np
from python_rx.phy import LTF_TIME, RATES, ReceivedPacket
from python_rx.snr_measurement import stf_diagnostics


def extract_packet(iq, info, *, arm_lsig_gated=False):
    x=np.asarray(iq,complex)
    hint=int(info['ltf_start'])
    enc=int(info['encoding']); length=int(info['frame_bytes'])
    nsym=(16+8*length+6+RATES[enc][1]-1)//RATES[enc][1]
    stf=max(0,hint-160)
    window=min(96,len(x)-stf-16)
    if window<16:raise ValueError('Incomplete STF context')
    coarse=np.angle(np.vdot(x[stf:stf+window],x[stf+16:stf+16+window]))/16
    grid=np.arange(len(x))
    rotated=x*np.exp(-1j*coarse*grid)
    corr=np.correlate(rotated,LTF_TIME,'valid')
    energy=np.convolve(abs(rotated)**2,np.ones(64),'valid')
    score=abs(corr)**2/np.maximum(energy*np.vdot(LTF_TIME,LTF_TIME).real,1e-20)
    lo=max(80,hint-64); hi=min(hint+65,len(score)-64,len(x)-224-80*(nsym-1)-64+1)
    if hi<=lo:raise ValueError('Truncated IQ window')
    pair=np.minimum(score[lo:hi],score[lo+64:hi+64])
    start=lo+int(np.argmax(pair)); peak=float(pair[start-lo])
    # The ARM has already gated/sized these packet-IQ candidates. A second
    # hard correlation gate after host fading/noise silently loses RF slots.
    # Retain the score as telemetry and let each host L-SIG/FEC branch decide.
    if peak<.08 and not arm_lsig_gated:raise ValueError('Noisy LTF acquisition failed')
    # Fixed half-CP timing advance validated in the isolated linear controls.
    start=max(0,start-8)
    fine=np.angle(np.vdot(rotated[start:start+64],rotated[start+64:start+128]))/64
    corrected=rotated*np.exp(-1j*fine*grid)
    offsets=np.r_[start,start+64,start+144,start+224+80*np.arange(nsym)]
    windows=np.ascontiguousarray(corrected[offsets[:,None]+np.arange(64)])
    windows.flags.writeable=False
    raw=np.fft.fftshift(np.fft.fft(windows),axes=1)
    # ARM identity sizes the capture only; no host common header or DATA FEC.
    return ReceivedPacket(raw,enc,length,start,coarse+fine,peak,
                          stf_diagnostics(corrected,start),windows)
