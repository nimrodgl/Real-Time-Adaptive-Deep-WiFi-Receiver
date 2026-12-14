"""Small NumPy-only FIR/resampler; avoids importing unrelated SciPy solvers."""
import numpy as np


def firwin(count,cutoff,fs,window=('kaiser',8.)):
    grid=np.arange(count)-(count-1)/2
    values=2*cutoff/fs*np.sinc(2*cutoff/fs*grid)*np.kaiser(count,window[1])
    return values/values.sum()


def fftconvolve(x,h,mode='same'):
    if mode!='same':raise ValueError('Only centered same-length convolution is supported')
    total=len(x)+len(h)-1;size=1<<(total-1).bit_length()
    values=np.fft.ifft(np.fft.fft(x,size)*np.fft.fft(h,size))[:total]
    start=(len(h)-1)//2
    return values[start:start+len(x)]


def resample_poly(x,up,down):
    if up==down:return np.asarray(x).copy()
    rate=max(up,down);taps=firwin(40*rate+1,1/rate,fs=2)*up
    expanded=np.zeros(len(x)*up,complex);expanded[::up]=x
    return fftconvolve(expanded,taps)[::down]
