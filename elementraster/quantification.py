"""Reference-normalized elemental rates, trace evidence and original-supported areas."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from . import composition, continuum
from .native import InputError, float_value, int_value, key_value, points
from .physics import projected_pair, unit_sum


@dataclass(frozen=True)
class Relative:
    reference: object
    symbol: str
    absolute_rate: np.ndarray
    k_ratio: np.ndarray
    rate_sigma: np.ndarray
    low: np.ndarray
    high: np.ndarray
    qualified: np.ndarray
    apparent_mass_fraction: np.ndarray
    closure: np.ndarray
    closure_support: np.ndarray
    facts: dict


def select(capture, options, default):
    chosen=key_value(options.get("element",default),"Referenced element")
    if chosen not in capture.reference_elements:
        raise InputError("The selected element lacks an original standard spectrum.")
    return chosen


def _med(matrix, available):
    observed=matrix[available]
    return float(np.median(observed)) if len(observed) else None


def read(capture, visit, box, options):
    symbol=select(capture,options,"mn")
    recovered=composition.recover(capture,visit,options)
    reference=recovered.basis.standards[recovered.index(symbol)]
    rate,ratio,uncertainty,valid=recovered.per_dose(symbol)
    extent=box.mask(capture.shape)
    heard=valid&extent
    width=float_value(options.get("relative_interval_multiple",2.),"Conditional k-ratio width multiplier",.1,10.)
    standard_error=np.sqrt(max(reference.counts,1.))/reference.raw_dose
    deviation=np.hypot(uncertainty,ratio*standard_error/reference.per_dose)
    lo=np.maximum(0.,ratio-width*deviation)
    hi=ratio+width*deviation
    shapes=[]
    coverage=[]
    for item in recovered.basis.standards:
        _,response,_,known=recovered.per_dose(item.symbol)
        shapes.append(response*item.certified_fraction)
        coverage.append(known)
    values=np.stack(shapes,axis=-1)
    allowed=np.logical_and.reduce(coverage)&extent
    assembled=np.sum(values,axis=-1)
    component=ratio*reference.certified_fraction
    fraction=np.divide(component,assembled,out=np.full(component.shape,np.nan),where=allowed&(assembled>1e-8))
    closure_tolerance=float_value(options.get("maximum_weighted_closure_error",.07),"Indicative standard-weight closure allowance",.001,1.)
    closure_pass=allowed&(np.abs(1.-assembled)<=closure_tolerance)
    conditional=closure_pass&np.isfinite(fraction)&heard
    details=reference.public()|{
        "mapped_element":symbol,"original_site_with_calibrated_k_ratio":int(heard.sum()),
        "conditional_standard_uncertainty_counts_per_pc":float(standard_error),
        "median_true_counts_per_pc":_med(rate,heard),"median_standard_referenced_k_ratio":_med(ratio,heard),
        "conditional_k_ratio_width_multiplier":width,"full_family_support_cells":int(allowed.sum()),
        "empirical_weighted_closure_tolerance":closure_tolerance,
        "within_declared_mixture_normalization_cells":int(conditional.sum()),
        "interpretation":"K-ratio is line intensity per measured dose divided by the same independently acquired standard. Normalized mixture proportion is available only when the declared reference-weighted closure passes.",
        "quantification_limit":"Empirical relative survey. Matrix absorption and fluorescence correction are not provided.",
    }
    return Relative(reference,symbol,rate,ratio,deviation,lo,hi,heard,fraction,assembled,conditional,details)


@dataclass(frozen=True)
class Trace:
    estimate: object
    signal: np.ndarray
    normalized: np.ndarray
    companion_contrast: np.ndarray
    detection_limit: np.ndarray
    significance: np.ndarray
    wavelengths_found: np.ndarray
    qualified: np.ndarray
    background_rejected: np.ndarray
    original_coverage: np.ndarray
    records: dict


def _physical_window(fit, center, width):
    values=fit.basis.energy.energy
    return np.abs(values-center)<=width


def _companion_check(fit, element, width):
    item=fit.basis.standards[fit.index(element)]
    nominal=item.companion
    wave=_physical_window(fit,nominal,width*fit.basis.energy.sigma(nominal))
    used=fit.support[...,wave]
    if np.count_nonzero(wave)<3:
        return np.full(fit.valid_site.shape,np.nan),np.zeros(fit.valid_site.shape,dtype=bool)
    # Fit the nuisance families on other observed bins so the witness is actually withheld.
    point_shape=fit.valid_site.shape
    raw=fit.observed.reshape((-1,fit.observed.shape[-1])).astype(float)
    local=fit.support.reshape(raw.shape)&~wave
    held=np.zeros_like(raw)
    j=fit.index(element)
    for group in np.array_split(np.flatnonzero(fit.valid_site.ravel()),max(1,(int(fit.valid_site.sum())+255)//256)):
        if not len(group):
            continue
        selected=raw[group]
        keeping=local[group]
        model=fit.basis.matrix
        started=composition._em(selected,keeping,model,np.zeros(selected.shape),22)
        paired=fit.timing.paired.ravel()[group]
        predicted=projected_pair(unit_sum(started@model.T),fit.basis.energy.energy)*paired[:,None]
        retrained=composition._em(selected,keeping,model,predicted,32,started)
        target=np.zeros(model.shape[0])
        target[wave]=fit.basis.primary_templates[j][wave]
        alternative=(retrained@model.T)-retrained[:,j,None]*target+predicted
        held[group]=alternative
    allowance=held.reshape((*point_shape,raw.shape[-1]))[...,wave]
    measured=fit.observed[...,wave]
    support=np.all(used,axis=-1)
    diff=np.sum(np.where(used,measured-allowance,0),axis=-1)
    noise=np.sqrt(np.maximum(np.sum(np.where(used,np.maximum(allowance,0),0),axis=-1),1.))
    return diff/noise,support


def detect(capture, visit, box, options):
    target=select(capture,options,"k")
    fit=composition.recover(capture,visit,options)
    net,uncertainty,supported=fit.net_line(target)
    in_view=box.mask(capture.shape)
    detected=supported&in_view
    min_count=float_value(options.get("trace_required_counts",8.),"Minimum independent net family counts",.1,1e6)
    z=float_value(options.get("trace_sigma_limit",3.),"Trace signal-to-error evidence threshold",.1,20.)
    low_conf=float_value(options.get("trace_companion_significance",.55),"Companion signal threshold",.0,10.)
    witness=float_value(options.get("trace_companion_width",1.7),"Companion interval in local sigma",.6,4.)
    continuum_model=fit.continuum.sum(axis=-1)
    poisson=np.maximum(uncertainty,np.sqrt(continuum_model/fit.complete_bins.clip(1)))
    chosen=fit.index(target)
    rate_unit=fit.basis.standards[chosen].per_dose
    normalized=net/(fit.timing.dose*rate_unit)
    conditional=np.maximum(min_count,poisson*z)
    companion,remains=_companion_check(fit,target,witness)
    significance=np.divide(net,poisson,out=np.full(net.shape,np.nan),where=poisson>0)
    minimum_rate=float_value(options.get("trace_minimum_element_rate",2.8),"Smallest trace line rate in counts/pC",.01,1e5)
    candidate=detected&(net>=conditional)&(net/fit.timing.dose>=minimum_rate)
    estimated=candidate&remains&(companion>=low_conf)
    rejected=candidate&remains&(companion<low_conf)
    note={"element":target,"native_trace_candidate_cells":int(candidate.sum()),
          "independently_observed_companion_cells":int((remains&detected).sum()),
          "confirmed_line_and_companion_cells":int(estimated.sum()),"not_qualified_by_companion_cells":int(rejected.sum()),
          "candidate_with_missing_companion_cells":int((candidate&~remains).sum()),
          "kept_conditional_detection_count_median":_med(conditional,detected),"threshold_sigma":z,"independent_minimum_rate_counts_per_pc":minimum_rate,
          "companion_threshold":low_conf,"physical_companion_window_halfwidth_sigma":witness}
    point=points(options.get("point",[capture.grid.width//2,capture.grid.height//2]),capture.shape)
    column,row=point
    note["original_point_cell"]={"coordinates":[column,row],"original_supported":bool(detected[row,column]),
                                 "captured_energy_companion":bool(remains[row,column]),
                                 "excess_significance":float(significance[row,column]) if detected[row,column] else None}
    return Trace(fit,net,normalized,companion,conditional,significance,remains,estimated,rejected,detected,note)


@dataclass(frozen=True)
class Islands:
    image: np.ndarray
    labelled: np.ndarray
    common: np.ndarray
    rejected: np.ndarray
    counts: np.ndarray
    facts: dict


def components(capture, visit, box, options):
    result=detect(capture,visit,box,options)
    min_area=int_value(options.get("minimum_native_trace_area_cells",5),"Minimum supported connected cells",1,10000)
    geometry=np.array([[0,1,0],[1,1,1],[0,1,0]],dtype=np.int8)
    labels,total=ndimage.label(result.qualified,structure=geometry)
    counts=np.bincount(labels.ravel(),minlength=total+1)
    counts[0]=0
    cases=np.flatnonzero(counts>=min_area)
    renumbered=np.zeros(labels.shape,dtype=np.uint16)
    rows=[]
    for new,old in enumerate(cases,1):
        report=labels==old
        renumbered[report]=new
        y,x=np.nonzero(report)
        datum=capture.grid.point(float(np.mean(x)),float(np.mean(y)))
        rows.append({"connected_component":new,"native_measured_cells":int(report.sum()),
                     "support_area_um2":float(report.sum()*capture.grid.dx*capture.grid.dy),
                     "centroid_with_native_support_um":[float(v) for v in datum],
                     "source_cell_bounds":[int(x.min()),int(y.min()),int(x.max())+1,int(y.max())+1],
                     "local_trace_counts_median":_med(result.signal,report),
                     "minimum_original_trace_significance":float(result.significance[report].min())})
    known=result.original_coverage
    return Islands(renumbered,renumbered>0,known,result.qualified&(renumbered==0),result.signal,
                   result.records|{"qualifying_connected_regions":rows,"minimum_observed_component_area":min_area,
                   "provenance_of_region_membership":"Only directly observed element trace cells. Missing spectral evidence cannot join two regions."})
