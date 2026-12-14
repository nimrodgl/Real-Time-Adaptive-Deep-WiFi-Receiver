"""Variable-width convolution interface for the portable receiver kernels."""
from cnn_live import native
_PREPARE = native.prepare
_TRANSFORM = native.time_features
LIB = None
def load():
    return None
def prepare(iq, rms, w1):
    return _PREPARE(iq, rms, w1)
def transform(pre, b, w2, derivative, expanded):
    return _TRANSFORM(pre, b, w2, derivative, expanded)
def install():
    native.prepare = prepare
    native.time_features = transform
