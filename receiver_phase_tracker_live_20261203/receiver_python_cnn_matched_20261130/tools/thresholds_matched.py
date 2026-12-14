# SPDX-License-Identifier: MIT
"""Bracket-only descriptive monotone threshold interpolation."""
import numpy as np

def threshold(rows,method,target,scope='RF'):
    """No extrapolation. Pool repeated SNRs, fit monotone descriptive envelope."""
    points={}
    for row in rows:
        x=row.get('primary_active_esn0_db');y=row.get(method+'_'+scope+'_BLER')
        if x is not None and y is not None and row.get('snr_invalid_packets',0)==0:
            points.setdefault(float(x),[]).append(float(y))
    ordered=sorted((x,float(np.mean(y))) for x,y in points.items())
    # Working region plus the nearest adjoining lower-SNR point, solely to
    # bracket 10%. Retain all observations inside that SNR interval, including
    # non-monotone excursions; never filter individual bad points from it.
    working=[i for i,(_,y) in enumerate(ordered) if y<=.1]
    if not working:return None
    ordered=ordered[max(0,min(working)-1):]
    if len(ordered)<2:return None
    # Pool-adjacent-violators for decreasing BLER versus increasing measured SNR.
    blocks=[]
    for i,(_,y) in enumerate(ordered):
        blocks.append([i,i,y,1])
        while len(blocks)>1 and blocks[-2][2]<blocks[-1][2]:
            b=blocks.pop();a=blocks.pop();n=a[3]+b[3]
            blocks.append([a[0],b[1],(a[2]*a[3]+b[2]*b[3])/n,n])
    fitted=np.empty(len(ordered))
    for a,b,y,_ in blocks:fitted[a:b+1]=y
    if not min(fitted)<=target<=max(fitted):return None
    equal=np.flatnonzero(fitted==target)
    if len(equal):return float(np.mean([ordered[i][0] for i in equal]))
    for i in range(len(ordered)-1):
        a,b=fitted[i:i+2]
        if a>target>b:
            x1,x2=ordered[i][0],ordered[i+1][0]
            return float(x1+(target-a)*(x2-x1)/(b-a))
    return None

