"""Measure original pile-up and detector escape without treating artifacts as new elements."""

from dataclasses import dataclass

import numpy as np

from . import composition, continuum, detector
from .native import InputError, float_value, int_value, key_value
from .physics import LINES


def interval(options, low_key, high_key, lo=.0, hi=30.):
    low=float_value(options.get(low_key,lo),"Lower physical energy in keV",.0,50.)
    high=float_value(options.get(high_key,hi),"Upper physical energy in keV",low,50.)
    if high-low<.01:
        raise InputError("The physical energy window must span at least 0.01 keV.")
    return low,high


@dataclass(frozen=True)
class Overlap:
    model: object
    first_only: np.ndarray
    joint: np.ndarray
    competing: np.ndarray
    overlap_fraction: np.ndarray
    error: np.ndarray
    accepted: np.ndarray
    witness_both: np.ndarray
    facts: dict


def _element(capture, options, key, default):
    raw=key_value(options.get(key,default),"Element symbol")
    if raw not in capture.reference_elements or raw not in LINES:
        raise InputError(f"Select a referenced element for {key}.")
    return raw


def _average(field, selector):
    snapshot=field[selector]
    return float(np.median(snapshot)) if snapshot.size else None


def represented(capture, visit, box, options):
    target=_element(capture,options,"element","mn")
    competitor=_element(capture,options,"competing_element","cr")
    if target==competitor:
        raise InputError("Choose different target and interfering elements.")
    ensemble=composition.recover(capture,visit,options)
    energy=ensemble.basis.energy.energy
    position=LINES[target].primary
    width=ensemble.basis.energy.sigma(position)
    minimum,maximum=interval(options,"overlap_low_kev","overlap_high_kev",position-1.35*width,position+1.35*width)
    original,retained,window=continuum.observed_window(ensemble.observed,ensemble.support,ensemble.basis.energy,(minimum,maximum))
    a,b=ensemble.index(target),ensemble.index(competitor)
    data=ensemble.line_response_matrix
    portions=np.sum(data[window],axis=0)
    nu=ensemble.estimates[...,a]*portions[a]
    comp=ensemble.estimates[...,b]*portions[b]
    tail=np.sum(ensemble.continuum[...,window],axis=-1)
    collision=np.sum(ensemble.paired_prediction[...,window],axis=-1)
    peak=np.maximum(original-tail-collision,0)
    corrected=np.divide(peak,portions[a],out=np.full(peak.shape,np.nan),where=portions[a]>1e-10)
    fraction=np.divide(comp,peak,out=np.zeros(comp.shape),where=peak>0)
    primary_support=ensemble.valid_elements[...,a] & retained & box.mask(capture.shape)
    both=primary_support&ensemble.valid_elements[...,b]
    matched=np.abs(ensemble.basis.energy.energy-LINES[target].companion)<1.8*ensemble.basis.energy.sigma(LINES[target].companion)
    companion_separate=np.all(ensemble.support[...,matched],axis=-1) if np.any(matched) else np.zeros(capture.shape,dtype=bool)
    complete=both&companion_separate
    attrs={"original_target":target,"competing_measured_family":competitor,"physical_window_kev":[minimum,maximum],
           "target_fraction_of_template_in_window":float(portions[a]),
           "competing_fraction_of_template_in_window":float(portions[b]),
           "median_naive_window_equivalent_target_counts":_average(corrected,primary_support),
           "median_joint_fit_target_counts":_average(ensemble.estimates[...,a],both),
           "median_competing_window_counts":_average(comp,both),
           "joint_original_support_cells":int(both.sum()),"native_cells_with_companion_support":int(complete.sum()),
           "competing_contribution_fraction_median":_average(fraction,both),
           "retained_detector_counting_basis":"The comparison uses the same original energy channels. It attributes observed photons using both constrained line families."}
    return Overlap(ensemble,corrected,ensemble.estimates[...,a],comp,fraction,np.abs(corrected-ensemble.estimates[...,a]),both,complete,attrs)


@dataclass(frozen=True)
class RateContrast:
    raw_first: np.ndarray
    raw_second: np.ndarray
    counted_collision_first: np.ndarray
    counted_collision_second: np.ndarray
    first_net: np.ndarray
    second_net: np.ndarray
    physically_discrepant: np.ndarray
    credible: np.ndarray
    paired_raw: np.ndarray
    dose_normalized_delta: np.ndarray
    facts: dict


def _band(estimate,band):
    raw,kept,window=continuum.observed_window(estimate.observed,estimate.support,estimate.basis.energy,band)
    artifact=estimate.paired_prediction[...,window].sum(axis=-1)
    return raw,kept,artifact


def rate_control(capture, initial, box, options):
    if capture.count<2:
        raise InputError("Rate analysis requires an independently acquired low-rate control.")
    second=capture.visit(options.get("quiet_visit",1 if initial!=1 else 0))
    if initial==second:
        raise InputError("Select distinct original observation and rate control.")
    region=box.mask(capture.shape)
    left,right,telemetry,facts=detector.matched_rate_summary(capture,initial,second,region,options)
    if not facts["same_energetic_excitation"]:
        raise InputError("Rate control requires the same independent beam energy in both acquisitions.")
    a=composition.recover(capture,initial,options)
    b=composition.recover(capture,second,options)
    physical=interval(options,"pair_window_low_kev","pair_window_high_kev",3.17,3.40)
    reason=_element(capture,options,"collision_target","k")
    c0,v0,art0=_band(a,physical)
    c1,v1,art1=_band(b,physical)
    common=telemetry&v0&v1&region
    v,v_1,noise_0,s0=a.per_dose(reason)
    u,u_1,noise_1,s1=b.per_dose(reason)
    del noise_0,noise_1,v_1,u_1
    available=common&s0&s1
    threshold=float_value(options.get("maximum_corrected_rate_gap",3.),"Maximum actual corrected counts/pC difference",.001,1e5)
    delta=v-u
    high=available&(np.abs(delta)>threshold)
    ambiguity=available&(np.abs(delta)<=threshold)
    attrs=facts|{"physical_comparison_window_kev":list(physical),"companion_material":reason,
                 "qualified_rate_control_cells":int(available.sum()),
                 "uncorrected_first_median_counts_per_pc":_average(c0/left.dose,common),
                 "uncorrected_low_median_counts_per_pc":_average(c1/right.dose,common),
                 "coincidence_first_median_counts_in_window":_average(art0,common),
                 "coincidence_low_median_counts_in_window":_average(art1,common),
                 "corrected_first_median_material_counts_per_pc":_average(v,available),
                 "corrected_low_median_material_counts_per_pc":_average(u,available),
                 "above_declared_corrected_difference_cells":int(high.sum())}
    return RateContrast(c0/left.dose,c1/right.dose,art0,art1,v,u,high,ambiguity,common,delta,attrs)


@dataclass(frozen=True)
class EscapeReport:
    model: object
    parent_lines: np.ndarray
    projected_escape: np.ndarray
    apparent: np.ndarray
    residual: np.ndarray
    candidate_lower: np.ndarray
    candidate_other: np.ndarray
    candidate_support: np.ndarray
    native: np.ndarray
    facts: dict


def escape_analysis(capture, visit, box, options):
    model=composition.recover(capture,visit,options)
    parent=_element(capture,options,"parent_element","fe")
    measured=_element(capture,options,"escape_conflict_element","cr")
    base=LINES[parent].companion-capture.detector.silicon_escape_kev
    sigma=model.basis.energy.sigma(base)
    interval_keV=interval(options,"escape_window_low_kev","escape_window_high_kev",base-1.7*sigma,base+1.7*sigma)
    counts,coverage,span=continuum.observed_window(model.observed,model.support,model.basis.energy,interval_keV)
    original=coverage&box.mask(capture.shape)
    a=model.index(parent)
    b=model.index(measured)
    projected=model.estimates[...,a]*model.basis.escape_templates[a][span].sum()
    pure=model.estimates[...,a]
    fit_target=model.estimates[...,b]
    escape_valid=original&model.valid_elements[...,a]&model.valid_elements[...,b]
    smooth=model.continuum[...,span].sum(axis=-1)
    double=model.paired_prediction[...,span].sum(axis=-1)
    purified=counts-smooth-double-projected
    negative=original&(purified<0)
    area_accept=escape_valid&(purified>=0)
    confidence=model.basis.escape.uncertainty*2.
    strength=model.shifted_evidence(parent)
    support_width=float_value(options.get("escape_warning_counts",4.),"Minimum meaningful projected escaped counts",.01,10000.)
    strong=(projected>=support_width)&escape_valid
    facts=model.basis.escape.public()|{"measured_parent_family":parent,"potential_mistaken_family":measured,
                   "original_window_kev":list(interval_keV),"actuator_parent_witness":base,
                   "original_window_counts_median":_average(counts,original),
                   "parent_family_detected_count_median":_average(pure,escape_valid),
                   "removed_parent_escape_counts_median":_average(projected,escape_valid),
                   "all_escaped_lineage_median_counts":_average(strength,escape_valid),
                   "actual_residual_window_counts_median":_average(purified,escape_valid),
                   "joint_target_line_counts_median":_average(fit_target,escape_valid),
                   "floor_crossed_without_removing_support_cells":int(negative.sum()),
                   "site_with_meaningful_escape_support":int(strong.sum()),"escape_model_two_sigma_fraction":confidence}
    return EscapeReport(model,pure,projected,counts,purified,fit_target,strong,area_accept,escape_valid,facts)
