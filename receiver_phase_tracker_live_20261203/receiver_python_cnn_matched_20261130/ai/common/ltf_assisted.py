"""Four-feature LTF-assisted inverse; identical supervision for both optimizers."""
import time
import numpy as np
from ai.common.data_io import seq_mask
from python_rx.phy import LTF


def train(receiver,raw_ltf,active):
    from ai.online.waveform_pilot import waveform_basis
    begin=time.perf_counter()
    raw=np.asarray(raw_ltf,complex)
    if raw.shape!=(2,64):raise ValueError('LTF supervision requires exactly two training symbols')
    average=raw.mean(axis=0)
    basis=np.mean([waveform_basis(row,receiver.frontend.reference_rms) for row in raw],axis=0)
    coefficients=(average[seq_mask].conj()[:,None]*basis[seq_mask]).sum(axis=0)/max(float(np.vdot(average[seq_mask],average[seq_mask]).real),1e-20)
    receiver.frontend.imprint[:]=0;receiver.frontend.imprint[seq_mask]=coefficients
    for symbol in raw:
        base=symbol*receiver.frontend.inverse;expected=LTF[seq_mask]
        phase=np.exp(-1j*np.angle(np.vdot(expected,base[seq_mask])))
        base*=phase;features=receiver.frontend.features(symbol)*phase
        target=expected-base[seq_mask];variance=receiver.frontend.noise[seq_mask]+.0025
        weights=np.minimum(1,3*np.sqrt(variance)/np.maximum(abs(target),1e-12))/variance
        for optimizer in active:receiver.heads[optimizer].step(features[seq_mask],target,weights)
    return 1000*(time.perf_counter()-begin)
