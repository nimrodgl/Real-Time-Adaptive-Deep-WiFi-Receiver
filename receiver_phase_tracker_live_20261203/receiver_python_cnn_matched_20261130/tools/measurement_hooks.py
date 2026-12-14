"""Make exported coded BER use the signs of the actual soft decoder input.

No equalizer state, pilot update, LTF estimate or soft Viterbi input changes.
Installed in the worker and Windows-spawned processing children only.
"""
import numpy as np

def packed_signs(soft,bits):
    llr=np.asarray(soft).reshape(-1,bits)
    if not np.isfinite(llr).all():raise ValueError('Non-finite soft decisions')
    return ((llr>0).astype(np.uint8)@(1<<np.arange(bits))).astype(np.uint8).tolist()

def install():
    from backend.ai_bridge import AiBridge
    if getattr(AiBridge,'_evm5_measurement_hook',False):return
    original=AiBridge.process_raw_packet;classical=AiBridge.compute_classical_only
    def adaptive(self,*a,**kw):
        r=original(self,*a,**kw)
        if r is not None:
            if r.ai_soft_bits is not None:r.ai_hard_bytes=packed_signs(r.ai_soft_bits,r.n_bpsc)
            if r.original_cnn_soft_bits is not None:r.original_cnn_hard_bytes=packed_signs(r.original_cnn_soft_bits,r.n_bpsc)
        return r
    def ls(self,*a,**kw):
        r=classical(self,*a,**kw)
        if r is not None and r.soft_bits is not None:r.classical_hard_bytes=packed_signs(r.soft_bits,r.n_bpsc)
        return r
    AiBridge.process_raw_packet=adaptive;AiBridge.compute_classical_only=ls;AiBridge._evm5_measurement_hook=True
