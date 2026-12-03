"""Compare dose-referenced standard spectra and localize the remaining standard mismatch."""

from dataclasses import dataclass

import numpy as np

from . import composition, energy
from .native import InputError, float_value


@dataclass(frozen=True)
class Witness:
    symbols: tuple[str,...]
    names: tuple[str,...]
    earlier: np.ndarray
    current: np.ndarray
    multiplicative_delta: np.ndarray
    past_width: np.ndarray
    returned_width: np.ndarray
    comparison_complete: np.ndarray
    comparable: np.ndarray
    facts: dict


def _ratio_width(first,second):
    base=first.per_dose
    later=second.per_dose
    noise_a=np.sqrt(max(first.counts,1.))/first.raw_dose
    noise_b=np.sqrt(max(second.counts,1.))/second.raw_dose
    ratio=later/base
    sigma=ratio*np.hypot(noise_a/base,noise_b/later)
    return base,later,ratio,sigma


def _complete(first,second,options):
    old=first.counts/first.raw_dose
    new=second.counts/second.raw_dose
    if old<=0 or new<=0:
        return None
    certificate_tolerance=float_value(options.get("highest_certificate_fraction_change",.008),
                                      "Maximum actual same-reference certificate fraction difference",.000001,.10)
    if abs(first.certified_fraction-second.certified_fraction)>certificate_tolerance:
        return None
    return _ratio_width(first,second)


def compare(capture,visit,options):
    if capture.count<2:
        raise InputError("Independent reference-rate comparison needs two recorded detector visits.")
    return_visit=capture.visit(options.get("quiet_visit",1 if visit==0 else 0))
    if return_visit==visit:
        raise InputError("Use independently recorded standard rates on the two visits.")
    limit=float_value(options.get("maximum_standard_rate_error_fraction",.06),"Maximum witness rate separation",.0001,2.)
    margin=float_value(options.get("standard_interval_factor",2.),"Conditional standard Poisson width factor",0.,12.)
    physical0=capture.beam_kev(visit)
    physical1=capture.beam_kev(return_visit)
    if abs(physical0-physical1)>.01:
        raise InputError("Compare certified elemental standards at equal recorded electron excitation.")
    first=composition.basis(capture,visit,options)
    later=composition.basis(capture,return_visit,options)
    labels=tuple(capture.reference_elements)
    left={row.symbol:row for row in first.standards}
    right={row.symbol:row for row in later.standards}
    results=[]
    now=[]
    errors=[]
    direction=[]
    source_width=[]
    return_width=[]
    witnessed=[]
    row_records=[]
    entered=[]
    for symbol in labels:
        old=left.get(symbol)
        new=right.get(symbol)
        if old is None or new is None:
            entered.append(symbol)
            results.append(np.nan); now.append(np.nan); errors.append(np.nan)
            source_width.append(np.nan); return_width.append(np.nan)
            direction.append(False); witnessed.append(False)
            continue
        outputs=_complete(old,new,options)
        if outputs is None:
            entered.append(symbol)
            results.append(np.nan); now.append(np.nan); errors.append(np.nan)
            source_width.append(np.nan); return_width.append(np.nan)
            direction.append(False); witnessed.append(False)
            continue
        a,b,ratio,width=outputs
        accept=abs(ratio-1)+margin*width<=limit
        reject=abs(ratio-1)-margin*width>limit
        source_sigma=float(first.energy.sigma(old.low_energy)*2.35482)
        new_sigma=float(later.energy.sigma(new.low_energy)*2.35482)
        results.append(a); now.append(b); errors.append(ratio-1)
        source_width.append(source_sigma); return_width.append(new_sigma)
        direction.append(accept); witnessed.append(True)
        row_records.append({"element":symbol,"independent_first_standard":old.public(),
                            "independent_return_standard":new.public(),"reference_rate_difference_ratio":float(ratio-1),
                            "relative_rate_conditional_sigma":float(width),"initial_energy_width_kev":source_sigma,
                            "independent_return_energy_width_kev":new_sigma,"under_limit":bool(accept),
                            "over_limit":bool(reject),"unresolved_by_original_data":bool(not (accept or reject))})
    if not row_records:
        raise InputError("The two actual visits share no usable same-certificate elemental standards.")
    notes={"original_visit":capture.visits[visit],"independent_visit":capture.visits[return_visit],
           "same_actually_recorded_beam_kev":physical0,"compared_same_certificate_element_rates":row_records,
           "missing_same_certificate_element_rate":entered,"conditionally_supported_element_count":int(sum(direction)),
           "declared_standard_rate_allowance":limit,"conditional_width_factor":margin,
           "initial_energy_calibration":first.energy.public(energy.witness_limit(options)),
           "independent_return_energy_calibration":later.energy.public(energy.witness_limit(options)),
           "independent_first_si_escape_fraction":first.escape.fraction,
           "independent_return_si_escape_fraction":later.escape.fraction,
           "standard_response_scope":"Both visits independently correct the energy and detector escape. Reported reference rates use certified element intensity per actually recorded dose."}
    return Witness(labels,capture.visits,np.array(results),np.array(now),np.array(errors),
                   np.array(source_width),np.array(return_width),np.array(witnessed),np.array(direction),notes)
