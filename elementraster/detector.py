"""Measured detector blank, silicon escape and timing/rate receipts."""

from dataclasses import dataclass

import numpy as np

from . import energy
from .native import InputError, float_value, int_value
from .physics import LINES, gaussian_line, unit_sum


@dataclass(frozen=True)
class Timing:
    live_ms: np.ndarray
    real_ms: np.ndarray
    available: np.ndarray
    dose: np.ndarray
    incident: np.ndarray
    accepted: np.ndarray
    paired: np.ndarray
    raw_support: np.ndarray

    @classmethod
    def read(cls,capture,visit,options):
        raw=capture.active(visit)
        fields=capture.fields
        live=fields["live_ms"][visit]
        real=fields["real_ms"][visit]
        dose=fields["dose_pc"][visit]
        incoming=fields["input_events"][visit]
        accepted=fields["accepted_events"][visit]
        paired=fields["paired_events"][visit]
        minimum=float_value(options.get("minimum_live_fraction",.55),"Minimum recorded live fraction",.01,1.)
        limit=float_value(options.get("maximum_recorded_coincidence_rate",.30),"Maximum accepted paired fraction",.001,.75)
        seen=raw&(np.divide(live,real,out=np.zeros_like(live),where=real>0)>=minimum)
        frac=np.divide(paired,accepted,out=np.full(live.shape,np.inf),where=accepted>0)
        suitable=seen&(frac<=limit)
        return cls(live,real,suitable,dose,incoming,accepted,paired,raw)

    def divide_real(self,values):
        return np.divide(values,self.real_ms,out=np.full(self.real_ms.shape,np.nan),where=self.real_ms>0)

    def divide_accepted(self,values):
        return np.divide(values,self.accepted,out=np.full(self.real_ms.shape,np.nan),where=self.accepted>0)

    def public(self, region):
        view=self.raw_support&region
        chosen=self.available&region
        lower=np.divide(self.live_ms,self.real_ms,out=np.zeros_like(self.live_ms),where=self.real_ms>0)
        returned=self.divide_accepted(self.paired)
        report={"physical_cells_with_telemetry":int(view.sum()),"supported_cells_with_usable_live_rate":int(chosen.sum()),
                "recorded_exposure_dose_sum_pc":float(self.dose[view].sum()),
                "recorded_input_events":int(self.incident[view].sum()),"known_accepted_events":int(self.accepted[view].sum()),
                "observed_paired_pulses":int(self.paired[view].sum())}
        if np.any(chosen):
            report.update({"median_live_time_fraction":float(np.median(lower[chosen])),
                           "median_paired_fraction":float(np.median(returned[chosen])),
                           "median_input_events_per_ms":float(np.median(self.divide_real(self.incident)[chosen]))})
        return report


@dataclass(frozen=True)
class Escape:
    fraction: float
    uncertainty: float
    parent_counts: float
    escaped_counts: float
    matched_bins: int
    verified_line: float
    phantom_line: float
    training_error: float

    def public(self):
        return {"independent_detector_escape_fraction":self.fraction,
                "detector_escape_fraction_sigma":self.uncertainty,
                "native_recorded_parent_counts":self.parent_counts,
                "native_recorded_si_escape_counts":self.escaped_counts,
                "independent_fit_bins":self.matched_bins,
                "reference_parent_energy_kev":self.verified_line,
                "physical_escape_energy_kev":self.phantom_line,
                "taught_control_normalized_rms":self.training_error}


def blank_profile(capture, visit):
    raw=capture.array("blank_counts")[visit].astype(float)
    keep=capture.array("blank_support")[visit].copy()
    if np.count_nonzero(keep)<.5*len(raw) or np.sum(raw[keep])<50:
        raise InputError("The detector blank does not contain adequate original continuum evidence.")
    support=unit_sum(np.where(keep,raw,0.))
    return support,keep


def _groups(scale,parent,offset):
    primary=LINES[parent]
    basis=np.zeros(scale.energy.shape)
    escape=np.zeros_like(basis)
    for energy_value,importance in ((primary.primary,1-primary.weight),(primary.companion,primary.weight)):
        width=scale.sigma(energy_value)
        basis+=importance*gaussian_line(scale.energy,energy_value,width)
        lower=energy_value-offset
        escape+=importance*gaussian_line(scale.energy,lower,scale.sigma(lower))
    allowed=(basis>.00015)|(escape>.00015)
    return basis,escape,allowed


def read_escape(capture, visit, settings, calibration=None):
    calibrated=calibration or energy.fit(capture,visit,settings)
    measured=capture.array("escape_counts")[visit]
    actual=capture.array("escape_support")[visit]
    source_line=LINES["fe"]
    offset=capture.detector.silicon_escape_kev
    pure,scatter,possible=_groups(calibrated,"fe",offset)
    blank,blank_valid=blank_profile(capture,visit)
    window=actual & possible & blank_valid
    if np.count_nonzero(window)<15:
        raise InputError("The independent detector witness must observe both real parent and escape windows.")
    if pure[window].sum()<.85 or scatter[window].sum()<.85:
        raise InputError("An independent escape witness clipped the parent or shifted detector response.")
    design=np.column_stack([pure,scatter,blank])[window]
    observed=measured[window].astype(float)
    from scipy.optimize import nnls
    weights=1/np.sqrt(np.maximum(observed,3))
    fit=nnls(design*weights[:,None],observed*weights)[0]
    residual=(observed-design@fit)*weights
    parent,negative,_=fit
    total=parent+negative
    least=int_value(settings.get("minimum_detector_parent_counts",500),"Independent detector parent minimum",8,10000000)
    if total<least:
        raise InputError("The independent detector witness has too few actual parent events.")
    fraction=negative/total
    if fraction>.30:
        raise InputError("The measured detector escape fraction is outside the supported response.")
    sigma=np.sqrt(max(fraction*(1-fraction),1/total)/total)
    return Escape(float(fraction),float(sigma),float(parent),float(negative),int(window.sum()),source_line.primary,
                  source_line.primary-offset,float(np.sqrt(np.mean(np.square(residual)))))


def matched_rate_summary(capture, first, second, scope, options):
    start=Timing.read(capture,first,options)
    follow=Timing.read(capture,second,options)
    paired=start.available&follow.available&scope
    if not np.any(paired):
        raise InputError("Choose acquisitions with independent usable coincidence telemetry at the same site.")
    requested=capture.beam_kev(first)
    actual=capture.beam_kev(second)
    beam_match=abs(actual-requested)<=.005
    states={"first_visit":capture.visits[first],"independent_second_visit":capture.visits[second],
            "first_beam_kev":requested,"second_beam_kev":actual,"same_energetic_excitation":beam_match,
            "first_acquisition_receipt":start.public(scope),"independent_return_acquisition_receipt":follow.public(scope),
            "common_timing_qualified":int(paired.sum())}
    return start,follow,paired,states
