"""Opt-in 16-QAM ablations. No payload/CRC information enters adaptation."""
import os
import math

VARIANTS=('baseline','likelihood','tracking','shrink','likelihood_tracking',
          'likelihood_shrink','tracking_shrink','all','calibration','gain_noise')


def options():
    name=os.environ.get('WIFI_16QAM_BONG_VARIANT','baseline')
    if name not in VARIANTS:raise ValueError('Invalid WIFI_16QAM_BONG_VARIANT')
    learning_rate=float(os.environ.get('WIFI_16QAM_SGD_LR','1e-5'))
    if not math.isfinite(learning_rate) or not 1e-8<=learning_rate<=.1:
        raise ValueError('Invalid WIFI_16QAM_SGD_LR')
    return dict(name=name,likelihood=name in ('all','calibration','gain_noise') or 'likelihood' in name,
                tracking=name=='all' or 'tracking' in name,
                shrink=name=='all' or 'shrink' in name,sgd_learning_rate=learning_rate,
                posterior=name!='calibration',neural_likelihood=name!='gain_noise')
