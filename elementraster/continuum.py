"""Original supported continuum estimation outside registered characteristic lines."""

from dataclasses import dataclass

import numpy as np

from . import detector
from .native import InputError, float_value, int_value
from .physics import LINES, continuum, unit_sum


@dataclass(frozen=True)
class Continuum:
    expected: np.ndarray
    training: np.ndarray
    estimated_counts: np.ndarray
    predicted_variance: np.ndarray
    retained_points: np.ndarray
    normalized_error: np.ndarray
    design: np.ndarray
    anchors: tuple[dict,...]

    def public(self, region):
        use=self.retained_points&region
        values=self.estimated_counts[use]
        sigma=self.normalized_error[use]
        return {"native_points_with_continuum_support":int(use.sum()),
                "continuum_counts_median":float(np.median(values)) if values.size else None,
                "normalized_continuum_residual_median":float(np.median(sigma)) if sigma.size else None,
                "excluded_line_windows":list(self.anchors),
                "underlying_support_policy":"Only supported original bins outside the declared measured line and escape neighborhoods constrain the normal continuum."}


def _line_windows(calibration, escape, width, beam):
    entries=[]
    selected=np.ones(calibration.energy.shape,dtype=bool)
    for family in LINES.values():
        if family.edge>=beam:
            continue
        for centre in (family.primary,family.companion):
            sigma=calibration.sigma(centre)
            selected &= (np.abs(calibration.energy-centre)>=width*sigma)
            entries.append({"element":family.symbol,"energy_kev":centre,"half_width_kev":float(width*sigma)})
            if centre>1.839:
                artifact=centre-escape
                width_e=width*calibration.sigma(artifact)
                selected &= np.abs(calibration.energy-artifact)>=width_e
    return selected,tuple(entries)


def design_for(capture, visit, calibration):
    energy=calibration.energy
    beam=capture.beam_kev(visit)
    blank,held=detector.blank_profile(capture,visit)
    # The smooth terms are separable from the empirical blank at finite noise.
    first=unit_sum(continuum(energy,beam))
    second=unit_sum(continuum(energy,beam,1))
    empirical=np.where(held,blank,(first+second)*.5)
    smooth=np.convolve(empirical,np.array([1.,2.,3.,2.,1.])/9,mode="same")
    return np.column_stack((first,second,unit_sum(smooth)))


def _nonnegative_update(observed, design, support, steps):
    data=np.where(support,observed,0.)
    observed=np.maximum(observed,0.)
    total=data.sum(axis=-1)
    compression=design.T
    supported=support.astype(float)
    normal=supported@design
    weights=np.maximum(total[:,None]/max(design.shape[1],1),.01)
    coeff=np.broadcast_to(weights,normal.shape).copy()
    for _ in range(steps):
        fitted=coeff@compression
        ratio=np.divide(data,np.maximum(fitted,1e-12),out=np.zeros(observed.shape),where=support)
        quotient=np.divide(ratio@design,normal,out=np.zeros(normal.shape),where=normal>0)
        coeff*=quotient
    return coeff


def fit(capture, visit, calibration, options):
    raw,valid=capture.raw(visit)
    area=raw.shape[:-1]
    threshold=float_value(options.get("continuum_line_width_sigma",2.25),"Excluded line neighborhood in standard deviations",1.1,4.5)
    window,markers=_line_windows(calibration,capture.detector.silicon_escape_kev,threshold,capture.beam_kev(visit))
    limits=(calibration.energy>.35)&(calibration.energy<.88*capture.beam_kev(visit))
    chosen=window&limits
    if np.count_nonzero(chosen)<14:
        raise InputError("Too few independent continuum bins survive away from known line windows.")
    observed=valid&chosen
    minimum=int_value(options.get("minimum_continuum_bins",14),"Minimum original background channels",8,capture.channels)
    design=design_for(capture,visit,calibration)
    good=(observed.sum(axis=-1)>=minimum)
    out=np.zeros(raw.shape,dtype=float)
    deviation=np.full(area,np.nan)
    error=np.full(area,np.nan)
    predictions=np.flatnonzero(good.ravel())
    flat=raw.reshape((-1,raw.shape[-1]))
    masks=observed.reshape(flat.shape)
    expected=out.reshape(flat.shape)
    for part in np.array_split(predictions,max(1,(len(predictions)+255)//256)):
        if not len(part):
            continue
        coefficients=_nonnegative_update(flat[part],design,masks[part],23)
        model=coefficients@design.T
        expected[part]=model
        delta=np.where(masks[part],(flat[part]-model)**2/np.maximum(model,1.),0.)
        values=np.divide(delta.sum(axis=1),masks[part].sum(axis=1))
        error.ravel()[part]=np.sqrt(values)
        variance=np.divide(model.sum(axis=1),masks[part].sum(axis=1))
        deviation.ravel()[part]=variance
    return Continuum(out,observed,out.sum(axis=-1),deviation,good,error,design,markers)


def observed_window(counts, valid, calibration, limits):
    low,high=limits
    if low>=high:
        raise InputError("Energy limits must increase.")
    region=(calibration.energy>=low)&(calibration.energy<high)
    if not np.any(region):
        raise InputError("This energy window contains no original detector bins.")
    known=np.all(valid[...,region],axis=-1)
    raw=np.sum(counts[...,region],axis=-1,dtype=np.uint64)
    return raw,known,region
