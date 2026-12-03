"""Compare material rates separately from true acquired electron dose."""

from dataclasses import dataclass
import numpy as np

from . import composition, detector, quantification
from .native import InputError, float_value, int_value


@dataclass(frozen=True)
class DoseComparison:
    initial_rate: np.ndarray
    returned_rate: np.ndarray
    count_difference: np.ndarray
    dose_ratio: np.ndarray
    photons_fit_change: np.ndarray
    agreement: np.ndarray
    disagreement: np.ndarray
    uncertified: np.ndarray
    joint: np.ndarray
    records: dict


def _fit(capture,visit,options,element):
    item=composition.recover(capture,visit,options)
    line,sigma,support=item.net_line(element)
    return line,sigma,support,item


def independent(capture,visit,box,options):
    if capture.count<2:
        raise InputError("This measurement requires an independent dose visit on the original physical grid.")
    returning=capture.visit(options.get("quiet_visit",1 if visit==0 else 0))
    if returning==visit:
        raise InputError("Select two genuinely different recorded doses.")
    mask=box.mask(capture.shape)
    first,later,common,meta=detector.matched_rate_summary(capture,visit,returning,mask,options)
    if not meta["same_energetic_excitation"]:
        raise InputError("Comparing counts per dose requires equal recorded beam energy.")
    element=quantification.select(capture,options,"al")
    c0,s0,u0,c0all=_fit(capture,visit,options,element)
    c1,s1,u1,c1all=_fit(capture,returning,options,element)
    joined=common&u0&u1
    if np.count_nonzero(joined)<3:
        raise InputError("Too little original element and scale support remains across the two doses.")
    d0,d1=first.dose,later.dose
    rates0=c0/np.maximum(d0,1e-8)
    rates1=c1/np.maximum(d1,1e-8)
    noise=np.hypot(s0/np.maximum(d0,1e-8),s1/np.maximum(d1,1e-8))
    config=float_value(options.get("absolute_dose_rate_tolerance",3.),"Maximum true measured dose-normalized change",.001,1e6)
    mul=float_value(options.get("dose_sigma_factor",1.65),"Conditional count uncertainty multiplier",.0,10.)
    differ=abs(rates1-rates0)
    agree=joined&(differ+mul*noise<=config)
    fail=joined&(differ-mul*noise>config)
    ambiguous=joined&~(agree|fail)
    expected=rates0*d1
    ratio=np.divide(d1,d0,out=np.full(d1.shape,np.nan),where=d0>0)
    # Compare raw and rate change at independently witnessed dose intervals.
    edges=np.array([0.,.8,1.,1.2,np.inf])
    groups=[]
    for start,stop in zip(edges[:-1],edges[1:]):
        included=joined&(ratio>=start)&(ratio<stop)
        if not np.any(included):
            continue
        take=lambda values:float(np.median(values[included]))
        groups.append({"actual_return_to_initial_dose": [float(start),float(stop) if np.isfinite(stop) else None],
                       "common_native_cells":int(included.sum()),
                       "median_count_change":take(c1-c0),
                       "median_rate_change_counts_per_pc":take(rates1-rates0),
                       "median_residual_count_relative_to_recorded_dose":take(c1-expected),
                       "consistent_native_sites":int((agree&included).sum())})
    records=meta|{"physical_element":element,"independently_qualified_dose_sites":int(joined.sum()),
                  "within_original_rate_tolerance_on_both":int(agree.sum()),"incompatible_dose_response_sites":int(fail.sum()),
                  "range_overlapping_rate_tolerance":int(ambiguous.sum()),"allowed_rate_change":config,
                  "conditional_sigma_multiplier":mul,"actual_dose_ratio_groups":groups,
                  "initial_independent_standard":c0all.basis.standards[c0all.index(element)].public(),
                  "return_independent_standard":c1all.basis.standards[c1all.index(element)].public()}
    return DoseComparison(rates0,rates1,c1-c0,ratio,c1-expected,agree,fail,ambiguous,joined,records)


@dataclass(frozen=True)
class CountPrediction:
    source_dose: np.ndarray
    predicted_dose: np.ndarray
    required_dose: np.ndarray
    waiting: np.ndarray
    reliable: np.ndarray
    qualifying: np.ndarray
    default_counts_at_witness_dose: np.ndarray
    evidence: dict


def charge_bounds(capture, visit, box, options):
    element=quantification.select(capture,options,"mn")
    estimate=composition.recover(capture,visit,options)
    c,s,keep=estimate.net_line(element)
    dose=estimate.timing.dose
    target=float_value(options.get("required_line_count",80),"Required measured target-family count",.1,1e6)
    next_charge=float_value(options.get("next_comparison_dose_pc",12.),"Independent documented comparison dose",.001,1e6)
    uncertainty=float_value(options.get("charge_interval_sigma_factor",2.),"Conditional line rate allowance",.0,10.)
    rate=c/np.maximum(dose,1e-8)
    width=s/np.maximum(dose,1e-8)
    low=np.maximum(rate-uncertainty*width,0.)
    high=np.maximum(rate+uncertainty*width,0.)
    available=keep&box.mask(capture.shape)
    known=available&(low>0)
    closer=np.divide(target,high,out=np.full(capture.shape,np.nan),where=available&(high>0))
    far=np.divide(target,low,out=np.full(capture.shape,np.nan),where=known)
    # This report projects counts under a declared charge in the recorded range.
    witnessed_range=dose[available]
    if len(witnessed_range)<4:
        raise InputError("The baseline should contain four witnessed physical doses before projecting an interval.")
    physical_minimum=float(np.min(witnessed_range))
    physical_maximum=float(np.max(witnessed_range))
    inside=physical_minimum<=next_charge<=physical_maximum
    can=known&(next_charge*low>=target)&inside
    cannot=available&(next_charge*high<target)&inside
    waiting=available&~(can|cannot)
    stats={"element":element,"existing_measured_dose_range_pc":[physical_minimum,physical_maximum],
           "documented_witness_dose_pc":next_charge,"witness_dose_within_replayed_range":inside,
           "need_line_counts":target,"strong_planning_evidence_sites":int(can.sum()),"out_of_reach_inside_range":int(cannot.sum()),
           "real_supported_qualification_pending":int(waiting.sum()),
           "calibration_model":"Projected interval assumes unchanged measured amount and detector response. No hardware control is sent."}
    return CountPrediction(dose,closer,far,waiting,known,can,next_charge*rate,stats)
