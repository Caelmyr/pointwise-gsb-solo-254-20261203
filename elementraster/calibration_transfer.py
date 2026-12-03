"""Measure transfer of the energy scale and a spatial fit check on withheld native channels."""

from dataclasses import dataclass

import numpy as np

from . import composition, energy, quantification
from .native import InputError, float_value, points
from .physics import LINES, projected_pair, unit_sum


@dataclass(frozen=True)
class Transfer:
    energy: np.ndarray
    gain_drift: np.ndarray
    expected_width_drift: np.ndarray
    corrected_relative_energy: np.ndarray
    first_witness_count: int
    control_standard_count: int
    facts: dict


def compare(first, later, visit, options):
    if first.input_hash==later.input_hash:
        raise InputError("The energy transfer check requires a separately recorded reference acquisition.")
    if first.detector.processing_family!=later.detector.processing_family:
        raise InputError("Compare two actual acquisitions from the same detector processor family.")
    repeat=later.visit(options.get("return_visit",min(visit,later.count-1)))
    left=energy.fit(first,visit,options)
    right=energy.fit(later,repeat,options)
    current={row.identity:row for row in right.certificate}
    originals={row.identity:row for row in left.certificate}
    labels=tuple(key for key in first.standard_labels if key in current and key in originals)
    if len(labels)<3:
        raise InputError("There are fewer than three common independently recorded energy standards.")
    allowance=float_value(options.get("maximum_scale_transfer_error_kev",.02),"Maximum adopted energy transfer error",.000001,1.)
    kept=[]
    for key in labels:
        baseline=originals[key]
        actual=current[key]
        if abs(baseline.nominal-actual.nominal)>.0005:
            continue
        borrowed=left.intercept+left.gain*actual.center-actual.nominal
        fresh=right.intercept+right.gain*actual.center-actual.nominal
        combined=np.hypot(left.sigma_at(actual.center),right.sigma_at(actual.center))
        held=actual.held and baseline.held
        trusted=(abs(borrowed)+2*combined<=allowance)
        acceptable=(abs(fresh)+2*combined<=allowance)
        kept.append({"reference_id":key,"independently_known_energy_kev":actual.nominal,"estimated_raw_change_bins":actual.center-baseline.center,
                     "energy_error_using_existing_calibration_kev":float(borrowed),
                     "energy_error_using_current_calibration_kev":float(fresh),"conditional_combined_energy_sigma_kev":float(combined),
                     "independent_control":held,"can_reuse_first_on_native_standard":bool(trusted),
                     "refitted_detector_passes_native_standard":bool(acceptable)})
    witness=[item for item in kept if item["independent_control"]]
    nominal_usable=sum(item["can_reuse_first_on_native_standard"] for item in witness)
    fresh_usable=sum(item["refitted_detector_passes_native_standard"] for item in witness)
    if not witness:
        raise InputError("The two real energy calibrations do not have a common independently withheld standard.")
    n=min(first.channels,later.channels)
    channels=np.arange(n)
    novelty=right.energy[:n]-left.energy[:n]
    width_delta=right.sigma(right.energy[:n])*2.35482-left.sigma(left.energy[:n])*2.35482
    true_reference=np.interp(left.energy[:n],right.energy,right.energy-right.intercept)
    agreement={"initial_calibration_hold_error_kev":left.witness(energy.witness_limit(options))[0],
               "return_calibration_hold_error_kev":right.witness(energy.witness_limit(options))[0],
               "actual_independent_control_rows":kept,"calibration_transfer_error_limit_kev":allowance,
               "prior_calibration_can_carry_forward":len(witness)>0 and nominal_usable==len(witness),
               "new_energy_calibration_passes_own_independent_read":len(witness)>0 and fresh_usable==len(witness),
               "actual_independently_qualified_control_count":len(witness)}
    return Transfer(left.energy[:n],novelty,width_delta,true_reference,int(nominal_usable),int(fresh_usable),agreement)


@dataclass(frozen=True)
class Held:
    expected: np.ndarray
    observed: np.ndarray
    normalized_residue: np.ndarray
    withheld: np.ndarray
    trained: np.ndarray
    difference: np.ndarray
    proof: dict


def withheld_line(capture,visit,box,options):
    chosen=quantification.select(capture,options,"mn")
    control=composition.recover(capture,visit,options)
    symbol=control.index(chosen)
    target=LINES[chosen]
    coordinate=target.companion
    width=float_value(options.get("withheld_line_sigma",1.65),"Physical half-window in detector sigma",.5,4.0)
    calibration=control.basis.energy
    bands=np.abs(calibration.energy-coordinate)<calibration.sigma(coordinate)*width
    ordinary=bands.sum()
    if ordinary<4:
        raise InputError("The independent companion window contains fewer than four bins.")
    area=box.mask(capture.shape)
    withheld=np.all(control.support[...,bands],axis=-1)&area
    native=control.support&~bands
    trains=np.sum(native,axis=-1)>=20
    base=withheld&trains&control.valid_elements[...,symbol]
    shape=control.observed.shape
    observed=control.observed.astype(float)
    predicted=np.zeros(shape)
    selected=np.flatnonzero(base.ravel())
    design=control.basis.matrix
    if not len(selected):
        raise InputError("No local site has an independently supported withheld energy window.")
    for positions in np.array_split(selected,max(1,(len(selected)+192)//193)):
        direct=observed.reshape((-1,shape[-1]))[positions]
        allowed=native.reshape((-1,shape[-1]))[positions]
        foreground=composition._em(direct,allowed,design,np.zeros_like(direct),28)
        recorded_pairs=control.timing.paired.ravel()[positions]
        artifact=projected_pair(unit_sum(foreground@design.T),calibration.energy)*recorded_pairs[:,None]
        next_fit=composition._em(direct,allowed,design,artifact,70,foreground)
        predicted.reshape((-1,shape[-1]))[positions]=next_fit@design.T+artifact
    sums=predicted[...,bands].sum(axis=-1)
    observed_sum=observed[...,bands].sum(axis=-1)
    difference=observed_sum-sums
    conditional=np.divide(difference,np.sqrt(np.maximum(sums,1)),out=np.full(sums.shape,np.nan),where=base)
    tolerance=float_value(options.get("withheld_counts_sigma",2.5),"Allowed conditional witness deviation",.1,25.)
    passed=base&(np.abs(conditional)<=tolerance)
    px,py=points(options.get("point",[capture.grid.width//2,capture.grid.height//2]),capture.shape)
    report={"element":chosen,"independent_companion_energy_kev":coordinate,
            "masked_fit_excluded_original_bins":np.flatnonzero(bands).tolist(),
            "conditioned_native_sites":int(base.sum()),"stable_companion_witnesses":int(passed.sum()),
            "beta_fit_predicted_count_at_original_point":float(sums[py,px]) if base[py,px] else None,
            "actual_count_at_original_point":float(observed_sum[py,px]) if base[py,px] else None,
            "selected_original_point":[px,py],"declared_conditional_sigma_limit":tolerance,
            "training_basis":"Fit all candidate families and independent modeled detector artifacts while excluding the tested companion's original physical energy channels."}
    return Held(sums,observed_sum,conditional,base,passed,difference,report)
