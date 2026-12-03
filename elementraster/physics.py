"""Numerical detector line conventions for inert teaching acquisitions."""

from dataclasses import dataclass
import numpy as np
from scipy.special import ndtr


@dataclass(frozen=True)
class LineFamily:
    symbol: str
    primary: float
    companion: float
    weight: float
    edge: float


# Rounded K line energies in keV. Companion fractions are illustrative.
LINES = {
    line.symbol:line for line in (
        LineFamily("al",1.4867,1.5574,.035,1.560),
        LineFamily("si",1.7400,1.8359,.046,1.839),
        LineFamily("k",3.3139,3.5896,.11,3.608),
        LineFamily("ti",4.5108,4.9318,.115,4.966),
        LineFamily("cr",5.4148,5.9467,.127,5.989),
        LineFamily("mn",5.8988,6.4904,.132,6.538),
        LineFamily("fe",6.4040,7.0580,.139,7.112),
    )
}


def bins(energy):
    sample=np.asarray(energy,dtype=float)
    delta=np.diff(sample)*.5
    return np.r_[sample[0]-delta[0],sample[:-1]+delta,sample[-1]+delta[-1]]


def gaussian_line(energy, centre, sigma):
    borders=bins(energy)
    probability=np.diff(ndtr((borders-centre)/sigma))
    return np.where(probability>0,probability,0.)


def continuum(energy, beam, mode=0):
    shaped=np.maximum(beam-energy,0)/np.maximum(energy,.15)
    if mode==0:
        return shaped*np.exp(-energy/7.)
    return np.exp(-energy/2.4)*np.clip((beam-energy)/beam,0,1)


def broadening(centre, intrinsic_sigma, coefficient):
    return np.sqrt(intrinsic_sigma**2+coefficient*np.maximum(centre,.05))


def family_response(energy, kind, intrinsic_sigma, coefficient, escape_kev, escape_fraction,
                    companion_weight=None):
    ratio=kind.weight if companion_weight is None else companion_weight
    centers=(kind.primary,kind.companion)
    weights=(1-ratio,ratio)
    major=np.zeros_like(energy,dtype=float)
    escape=np.zeros_like(major)
    for line,part in zip(centers,weights):
        released = part*escape_fraction if line>1.839 else 0
        major+=(part-released)*gaussian_line(energy,line,broadening(line,intrinsic_sigma,coefficient))
        if released>0 and line-escape_kev>0:
            shifted=line-escape_kev
            escape+=released*gaussian_line(energy,shifted,broadening(shifted,intrinsic_sigma,coefficient))
    return major,escape


def unit_sum(vector):
    size=np.sum(vector,axis=-1,keepdims=True)
    return np.divide(vector,size,out=np.zeros_like(vector,dtype=float),where=size>0)


def projected_pair(signal, energy):
    signal=np.asarray(signal,dtype=float)
    count=signal.shape[-1]
    length=1 << (2*count-2).bit_length()
    spectrum=np.fft.rfft(signal,n=length,axis=-1)
    doubled=np.fft.irfft(spectrum*spectrum,n=length,axis=-1)[...,:2*count-1]
    spacing=float(np.median(np.diff(energy)))
    index=(energy-2*energy[0])/spacing
    safe=np.clip(index,0,2*count-2)
    left=np.floor(safe).astype(int)
    right=np.minimum(left+1,2*count-2)
    delta=safe-left
    interpolation=doubled[...,left]*(1-delta)+doubled[...,right]*delta
    justified=(index>=0)&(index<2*count-1)
    return unit_sum(np.maximum(interpolation,0.)*justified)
