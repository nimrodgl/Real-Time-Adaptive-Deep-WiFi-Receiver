# SPDX-License-Identifier: MIT
"""Binary synchronized IQ; never reconstructed from the shared FFT."""
import numpy as np
def decode_iq_part(blob,metadata):
    count=int(metadata['symbol_count'])
    if metadata.get('iq_windows_dtype')!='<c16' or len(blob)!=count*64*16:
        raise ValueError('Invalid direct-IQ packet layout')
    windows=np.frombuffer(blob,dtype='<c16').reshape(count,64)
    if not np.isfinite(windows).all():raise ValueError('Nonfinite direct-IQ packet')
    windows.flags.writeable=False
    return windows
def validate_windows(iq,count=None):
    if iq is None:raise RuntimeError('Actual synchronized IQ windows are required; IFFT fallback is forbidden')
    value=np.asarray(iq,dtype=np.complex128)
    if value.ndim!=2 or value.shape[1]!=64 or (count is not None and len(value)!=count) or not np.isfinite(value).all():
        raise ValueError('Direct-IQ shape/content mismatch')
    return value
