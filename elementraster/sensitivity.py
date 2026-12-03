"""Quantify the scope of an elemental observation under independent detector uncertainty."""

from dataclasses import dataclass, replace

import numpy as np

from . import composition, detector, energy, quantification
from .native import InputError, float_value, int_value, points


@dataclass(frozen=True)
class Path:
    label: str
    zero: float
    shift: float
    response: float
    escape: float

    def public(self):
        return {"case":self.label,"added_energy_intercept_kev":self.zero,"relative_energy_gain_change":self.shift,
                "relative_width_change":self.response,"escape_fraction_change":self.escape}


def cases(initial, verified, options):
    sigma_factor=float_value(options.get("replay_energy_sigma",2.),"Relative energy uncertainty allowance",.01,8.)
    broad=float_value(options.get("replay_extra_detector_resolution",.012),"Independent fractional resolution allowance",.001,.50)
    escape=float_value(options.get("replay_escape_uncertainty",2.),"Detector escape uncertainty multiplier",.1,12.)
    uncertainty=verified.uncertainty*escape
    interpolation=float(np.sqrt(max(initial.position_covariance[1,1],0.)))*sigma_factor/initial.gain
    zero_uncertainty=float(np.sqrt(max(initial.position_covariance[0,0],0.)))*sigma_factor
    return (Path("actual",0.,0.,0.,0.),
            Path("negative common energy error",-zero_uncertainty,-interpolation,0.,0.),
            Path("positive common energy error",zero_uncertainty,interpolation,0.,0.),
            Path("narrower witnessed response",0.,0.,-broad,-uncertainty),
            Path("broader witnessed response",0.,0.,broad,uncertainty))


def _apply(visit, capture, parent, source, item, options):
    scale=1+item.shift
    offset=parent.intercept+item.zero
    gain=parent.gain*scale
    axis=offset+gain*np.arange(capture.channels)
    spectral_width=1+item.response
    altered=replace(parent,intercept=offset,gain=gain,energy=axis,
                    intrinsic_sigma=parent.intrinsic_sigma*spectral_width,spreading=parent.spreading*spectral_width**2)
    escape=replace(source,fraction=float(np.clip(source.fraction+item.escape,0,.33)))
    return composition.recover(capture,visit,options,calibration=altered,detector_escape=escape)


@dataclass(frozen=True)
class CandidateEnvelope:
    count_low: np.ndarray
    count_high: np.ndarray
    max_shift: np.ndarray
    relative_shift: np.ndarray
    support: np.ndarray
    stable: np.ndarray
    original_fit_qualified: np.ndarray
    worst_index: np.ndarray
    facts: dict


def _observation(y,x,estimates,rows):
    observations=[]
    for result,record in zip(estimates,rows):
        spec,noise,valid=result
        case=record.public()
        accepted=bool(valid[y,x])
        case["supported"]=accepted
        case["same_element_normalized_k_ratio"]=float(spec[y,x]) if accepted else None
        case["conditional_k_ratio_uncertainty"]=float(noise[y,x]) if accepted else None
        observations.append(case)
    return observations


def _limits(samples, supported):
    mask=np.broadcast_to(supported,samples.shape)
    minimum=np.min(np.where(mask,samples,np.inf),axis=0)
    maximum=np.max(np.where(mask,samples,-np.inf),axis=0)
    return np.where(supported,minimum,np.nan),np.where(supported,maximum,np.nan)


def analyse(capture, visit, box, options):
    symbol=quantification.select(capture,options,"mn")
    reference=energy.fit(capture,visit,options)
    policy=detector.read_escape(capture,visit,options,reference)
    envelope=cases(reference,policy,options)
    estimate=tuple(_apply(visit,capture,reference,policy,candidate,options).per_dose(symbol)[1:] for candidate in envelope)
    distinct=np.stack([view[0] for view in estimate])
    available=np.stack([view[2] for view in estimate])
    region=box.mask(capture.shape)
    joint=np.all(available,axis=0)&region
    if not joint.any():
        raise InputError("No original element location remains supported in all declared detector cases.")
    base=available[0]&region
    low,high=_limits(distinct,joint)
    diff=high-low
    ratio=np.divide(diff,np.maximum(np.abs(distinct[0]),.001),out=np.full(diff.shape,np.nan),where=joint)
    maximum=float_value(options.get("maximum_detector_k_ratio_spread",.025),"Allowed systematic referred k-ratio change",.00001,1.5)
    accepted=joint&(diff<=maximum)
    worst=np.argmax(np.where(joint,np.abs(distinct-distinct[0]),-1.),axis=0)
    row=points(options.get("point",[capture.grid.width//2,capture.grid.height//2]),capture.shape)
    native=np.argwhere(joint & ~accepted)
    shown=[{"column":int(c),"row":int(r),"physical_coordinates_um":list(capture.grid.point(c,r))}
           for r,c in native[:15]]
    summary={"tested_element":symbol,"recorded_energy_calibration":reference.public(energy.witness_limit(options)),
             "independent_escape_witness":policy.public(),
             "replayed_calibration_variants":[row.public() for row in envelope],
             "native_locations_with_all_case_support":int(joint.sum()),
             "original_cells_without_all_physical_alternatives":int((base&~joint).sum()),
             "native_locations_resistant_to_declared_uncertainty":int(accepted.sum()),
             "declared_k_ratio_stability_limit":maximum,"conditional_result_witnesses_at_original_site":_observation(row[1],row[0],estimate,envelope),
             "first_native_unstable_sites":shown}
    return CandidateEnvelope(low,high,diff,ratio,joint,accepted,base,worst,summary)


@dataclass(frozen=True)
class Residual:
    excess_energy: np.ndarray
    excess_normalized: np.ndarray
    undercount_energy: np.ndarray
    undercount_normalized: np.ndarray
    support: np.ndarray
    agreements: np.ndarray
    overview: dict


def residuals(capture,visit,box,options):
    model=composition.recover(capture,visit,options)
    native=model.support
    expected=model.model
    original=model.observed
    actual=np.divide(original-expected,np.sqrt(np.maximum(expected,1)),out=np.full(expected.shape,np.nan),where=native)
    above=np.argmax(np.where(native,actual,-np.inf),axis=-1)
    below=np.argmin(np.where(native,actual,np.inf),axis=-1)
    rows,cols=np.indices(capture.shape)
    plus=actual[rows,cols,above]
    minus=actual[rows,cols,below]
    energy_axis=model.basis.energy.energy
    top,bottom=energy_axis[above],energy_axis[below]
    used=model.valid_site&box.mask(capture.shape)&np.any(native,axis=-1)
    tolerance=float_value(options.get("original_channel_residual_limit",5.),"Per-channel normalized residual threshold",.1,75.)
    agreement=used&(plus<=tolerance)&(minus>=-tolerance)
    passes_threshold=used&~agreement
    report_max=int_value(options.get("maximum_recorded_residual_sites",20),"Maximum individually reported detector residuals",1,300)
    coordinates=np.argwhere(passes_threshold)
    strongest=[{"point_native":[int(c),int(r)],"independent_energy_of_positive_error":float(top[r,c]),
                "conditional_positive_error":float(plus[r,c]),"independent_energy_of_negative_error":float(bottom[r,c]),
                "conditional_negative_error":float(minus[r,c])} for r,c in coordinates[:report_max]]
    report={"native_sites_with_supported_model_residuals":int(used.sum()),"native_sites_with_all_bins_under_limit":int(agreement.sum()),
            "residual_threshold_in_conditioned_count_sigma":tolerance,"strong_supported_local_model_departures":strongest,
            "basis":"Each largest difference comes from one actually observed original energy channel. Counts come from the separate full-spectrum line and electronics model."}
    return Residual(top,plus,bottom,minus,used,agreement,report)
