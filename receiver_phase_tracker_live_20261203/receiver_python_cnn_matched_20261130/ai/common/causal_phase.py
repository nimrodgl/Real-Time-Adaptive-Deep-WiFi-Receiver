# SPDX-License-Identifier: MIT
"""Isolated live qualification of the fixed, causal CPE/frequency tracker."""
import os
import numpy as np
from ai.common.data_io import pilot_idx_64, pilot_base_signs, PN_SEQUENCE

POLICY = 'causal_two_state_CPE_frequency_v1'

def enabled():
    value = os.environ.get('WIFI_CPE_TRACKER', 'baseline')
    if value not in ('baseline', 'tracker'):
        raise ValueError('Unknown CPE tracker variant: ' + value)
    return value == 'tracker'

class PhaseTracker:
    def __init__(self, inverse, channel, raw_noise, gain=None):
        self.inverse = np.asarray(inverse)
        self.channel = np.asarray(channel)
        self.noise = float(raw_noise)
        self.gain = gain
        self.state = None
        self.P = None
        self.cache = {}

    def correction(self, raw, index):
        if index in self.cache:
            return self.cache[index]
        if index != len(self.cache) + 1:
            raise ValueError('DATA phase measurements must be sequential and causal')
        from ai.common.pilot_phase import correction
        expected = pilot_base_signs * PN_SEQUENCE[index % len(PN_SEQUENCE)]
        inv = self.inverse[pilot_idx_64]
        base = np.asarray(raw)[pilot_idx_64] * inv
        observed = correction(base, expected, inverse=inv, gain=self.gain)
        angle = -np.angle(observed)
        weights = np.divide(1., abs(inv)**2, out=np.zeros(4), where=abs(inv)>1e-12)
        weights /= max(float(weights.max()), 1e-30)
        effective = weights if self.gain is None else weights * np.asarray(self.gain).conj()
        total = np.sum(effective * base * expected)
        variance = max(float(.5*self.noise*np.sum(abs(effective)**2*abs(inv)**2)
                             / max(abs(total)**2, 1e-30)), 1e-10)
        if self.state is None:
            omega = (80/64)**2*self.noise/max(float(np.sum(abs(self.channel)**2)),1e-30)
            self.state = np.array([angle, 0.])
            self.P = np.diag([variance, max(omega,1e-10)])
        else:
            F = np.array([[1.,1.],[0.,1.]])
            x = F@self.state
            P = F@self.P@F.T
            q = (2*np.pi*(1.2/3.6)*2.412e9/299792458*4e-6)**2
            P[0,0] += q
            innovation = np.angle(np.exp(1j*(angle-x[0])))
            K = P[:,0]/(P[0,0]+variance)
            x += K*innovation
            I = np.eye(2)
            I[:,0] -= K
            P = I@P@I.T + variance*np.outer(K,K)
            self.state = x
            self.P = (P+P.T)*.5
        result = np.exp(-1j*self.state[0])
        self.cache[index] = result
        return result
