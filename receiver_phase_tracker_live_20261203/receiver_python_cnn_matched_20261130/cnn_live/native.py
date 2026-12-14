"""Portable receiver kernels: Numba by default, NumPy reference on request."""
import os
BACKEND = os.environ.get('WIFI_KERNEL_BACKEND', 'numba').lower()
if os.environ.get('WIFI_NUMPY_KERNELS') == '1':
    BACKEND = 'numpy'
if BACKEND == 'numba':
    from .numba_kernels import viterbi, prepare, time_features, NATIVE, NUMBA, LIB
elif BACKEND == 'numpy':
    from .numpy_kernels import viterbi, prepare, time_features
    NATIVE = NUMBA = False
    LIB = None
else:
    raise ValueError('This minimal release supports WIFI_KERNEL_BACKEND=numba or numpy; receiver DLLs are not bundled')
