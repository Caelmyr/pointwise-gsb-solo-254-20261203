"""Standard-referenced Poisson composition evidence on the native pixel lattice."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import nnls

from . import continuum, detector, energy
from .native import InputError, float_value, int_value, key_value, sequence
from .physics import LINES, family_response, projected_pair, unit_sum


@dataclass(frozen=True)
class Standard:
    symbol: str
    counts: float
    raw_dose: float
    certified_fraction: float
    fit_support: int
    low_energy: float
    companion: float
    primary_template: np.ndarray
    escaped_template: np.ndarray
    normalized_rms: float

    @property
    def per_dose(self):
        return self.counts/self.raw_dose

    def public(self):
        return {"element":self.symbol,"detected_line_family_counts":self.counts,"independent_standard_dose_pc":self.raw_dose,
                "counts_per_pc":self.per_dose,"certified_standard_fraction":self.certified_fraction,
                "reported_primary_kev":self.low_energy,"reported_companion_kev":self.companion,
                "standard_observed_channels":self.fit_support,"standard_normalized_fit_rms":self.normalized_rms}


@dataclass(frozen=True)
class Basis:
    energy: object
    escape: object
    standards: tuple[Standard,...]
    matrix: np.ndarray
    primary_templates: np.ndarray
    escape_templates: np.ndarray
    signal_mask: np.ndarray
    background_columns: int

    @property
    def symbols(self):
        return tuple(point.symbol for point in self.standards)


@dataclass(frozen=True)
class Composition:
    basis: Basis
    timing: object
    observed: np.ndarray
    calibrated_singles: np.ndarray
    model: np.ndarray
    continuum: np.ndarray
    paired_prediction: np.ndarray
    estimates: np.ndarray
    count_sigma: np.ndarray
    valid_elements: np.ndarray
    poisson_deviance: np.ndarray
    support: np.ndarray
    complete_bins: np.ndarray
    valid_site: np.ndarray
    line_response_matrix: np.ndarray

    def index(self, element):
        if element not in self.basis.symbols:
            raise InputError("This acquisition contains no independently calibrated standard for the selected element.")
        return self.basis.symbols.index(element)

    def shifted_evidence(self, element):
        i=self.index(element)
        raw=self.estimates[...,i,None]*(self.basis.escape_templates[i][None,None,:])
        return raw.sum(axis=-1)

    def net_line(self, element):
        i=self.index(element)
        return self.estimates[...,i],self.count_sigma[...,i],self.valid_elements[...,i]

    def per_dose(self, element):
        index=self.index(element)
        raw,sigma,seen=self.net_line(element)
        dose=self.timing.dose
        scaled=raw/dose
        sensitivity=scaled/self.basis.standards[index].per_dose
        variation=sigma/(dose*self.basis.standards[index].per_dose)
        return scaled,sensitivity,variation,seen

    def summary(self, region):
        charge=self.timing.dose
        available=self.valid_site&region
        seen=self.support
        per_element=[]
        for i,standard in enumerate(self.basis.standards):
            field=self.valid_elements[...,i]&region
            raw=self.estimates[...,i]
            values=raw[field]
            expected=self.basis.matrix[:,i]
            alphas=self.basis.primary_templates[i]
            betas=self.basis.escape_templates[i]
            line_def={"primary_observation_center_kev":standard.low_energy,
                      "companion_observation_center_kev":standard.companion,
                      "energy_template_nonzero_channels":int(np.count_nonzero(expected>0)),
                      "direct_template_integral":float(alphas.sum()),"escape_template_integral":float(betas.sum())}
            per_element.append(standard.public()|line_def|{"usable_original_pixels":int(field.sum()),
                "fitted_line_counts_median":float(np.median(values)) if len(values) else None,
                "median_counts_per_incident_dose":float(np.median(values/charge[field])) if len(values) else None})
        return {"standard_fit_results":per_element,"qualified_original_cells":int(available.sum()),
                "native_bins_retained":int(seen.sum()),"detector_control":self.basis.escape.public(),
                "conditional_companion_structure":"Original standard counts identify paired characteristic line amplitudes and overlap."}

    def site(self, column, row):
        receipt=[]
        for index,standard in enumerate(self.basis.standards):
            keep=bool(self.valid_elements[row,column,index])
            receipt.append({"element":standard.symbol,"qualified":keep,
                            "rate_counts_per_pc":float(self.estimates[row,column,index]/self.timing.dose[row,column]) if keep else None,
                            "native_fitted_net_events":float(self.estimates[row,column,index]) if keep else None,
                            "conditional_event_sigma":float(self.count_sigma[row,column,index]) if keep else None})
        kept=self.support[row,column]
        return {"native_position":[column,row],"accepted_original_bins":np.flatnonzero(kept).tolist(),
                "energy_kev":self.basis.energy.energy.tolist(),"observed_original_counts":self.observed[row,column].tolist(),
                "predicted_physical_single_counts":self.calibrated_singles[row,column].tolist(),
                "modeled_total_detected_counts":self.model[row,column].tolist(),
                "modeled_continuum_counts":self.continuum[row,column].tolist(),
                "modeled_paired_artifact_counts":self.paired_prediction[row,column].tolist(),
                "registered_elements":receipt}


def _elements(capture, options):
    raw=sequence(options.get("elements",list(capture.reference_elements)),"Independently referenced elements",1,12)
    ids=tuple(key_value(value,"Element label") for value in raw)
    if len(set(ids))!=len(ids) or any(code not in capture.reference_elements or code not in LINES for code in ids):
        raise InputError("Choose distinct element references defined by the original acquisition and supported line library.")
    return ids


def _standard_model(capture, visit, template, calibration, escape, options, backgrounds, bins):
    what=LINES[template]
    if what.edge>=capture.beam_kev(visit):
        return None
    index=capture.reference_elements.index(template)
    primary,artifact=family_response(calibration.energy,what,calibration.intrinsic_sigma,calibration.spreading,
                                     capture.detector.silicon_escape_kev,escape.fraction)
    shape=primary+artifact
    raw=capture.array("reference_counts")[visit,index].astype(float)
    mask=capture.array("reference_support")[visit,index] & bins
    band=shape>=max(np.max(shape)*.025,1e-10)
    if np.sum(shape[mask])<.75 or np.count_nonzero(band&mask)<6:
        raise InputError(f"The independently referenced {template.upper()} line family lacks its full original calibration.")
    compose=np.column_stack((shape,backgrounds))[mask]
    observed=raw[mask]
    weights=1/np.sqrt(np.maximum(observed,3))
    coefs=nnls(compose*weights[:,None],observed*weights,maxiter=100)[0]
    prediction=compose@coefs
    error=float(np.sqrt(np.mean(((prediction-observed)*weights)**2)))
    least=float_value(options.get("minimum_line_standard_counts",180),"Minimum line counts in independent standard",10,1e8)
    if coefs[0]<least:
        raise InputError(f"The independent {template.upper()} reference has too few fitted line counts.")
    return Standard(template,float(coefs[0]),float(capture.array("reference_dose_pc")[visit,index]),
                    float(capture.array("reference_fraction")[index]),int(mask.sum()),what.primary,what.companion,
                    primary,artifact,error)


def basis(capture, visit, options, *, calibration=None, detector_escape=None):
    selected=_elements(capture,options)
    measured=calibration or energy.fit(capture,visit,options)
    escape=detector_escape or detector.read_escape(capture,visit,options,measured)
    continuum_shape=continuum.design_for(capture,visit,measured)
    apparent=measured.energy
    within=(apparent>=.26)&(apparent<capture.beam_kev(visit))
    references=[]
    for element in selected:
        result=_standard_model(capture,visit,element,measured,escape,options,continuum_shape,within)
        if result is not None:
            references.append(result)
    if not references:
        raise InputError("No selected original standard is excitable under this actual recorded beam energy.")
    smooth=np.stack([one.primary_template for one in references])
    artifact=np.stack([one.escaped_template for one in references])
    matrix=np.column_stack(((smooth+artifact).T,continuum_shape))
    return Basis(measured,escape,tuple(references),matrix,smooth,artifact,within,continuum_shape.shape[1])


def _em(data, cover, multiplied, additive, iterations, initial=None):
    # Positive Poisson block update under missing original channels.
    support=cover.astype(np.float64)
    penalty=support@multiplied
    if initial is None:
        shares=np.maximum(np.sum(np.where(cover,data,0),axis=1)/multiplied.shape[1],.02)
        test=np.broadcast_to(shares[:,None],penalty.shape).copy()
    else:
        test=np.maximum(initial,.015).copy()
    for _ in range(iterations):
        modeled=test@multiplied.T+additive
        ratio=np.divide(data,np.maximum(modeled,1e-9),out=np.zeros(data.shape),where=cover)
        expected=ratio@multiplied
        how=np.divide(expected,penalty,out=np.zeros(penalty.shape),where=penalty>0)
        test*=how
    return test


def _pair_parameters(timing, selection, include):
    if not include:
        return np.zeros(len(selection)),np.ones(len(selection))
    accepted=timing.accepted.ravel()[selection]
    pair=timing.paired.ravel()[selection].astype(float)
    fraction=np.divide(pair,accepted+pair,out=np.zeros(pair.shape),where=(accepted+pair)>0)
    return pair,np.maximum(1.-2.*fraction,.15)


def _dispersion_sigma(predicted, mask, matrix, residual):
    # Fisher information for the line families and continuum nuisance terms.
    template=matrix
    weights=np.where(mask,1/np.maximum(predicted,1),0.)
    direct=np.einsum("ic,bi,id->bcd",template,weights,template,optimize=True)
    diag=np.linalg.pinv(direct,rcond=1e-8,hermitian=True).diagonal(axis1=-2,axis2=-1)
    worst=np.maximum(1.,residual**.50)
    return np.sqrt(np.maximum(diag,1.))*worst[:,None]


def _safe_deviance(observed, expected, mask):
    total=np.maximum(expected,1e-10)
    positive=(observed>0)&mask
    contribution=np.zeros(observed.shape)
    contribution[positive]=observed[positive]*np.log(observed[positive]/total[positive])
    deviance=2*np.sum(np.where(mask,contribution+total-observed,0.),axis=-1)
    n=np.maximum(mask.sum(axis=1)-1,1)
    return np.maximum(0.,deviance/n)


def _nonoverlap(baseline, native_support, element_count):
    magnitude=np.maximum(baseline[:,:element_count],0)
    denom=np.sum(magnitude,axis=0)
    actual=native_support.astype(float)@magnitude
    return np.divide(actual,denom,out=np.zeros(actual.shape),where=denom>0)


def recover(capture, visit, settings, *, calibration=None, detector_escape=None):
    cfg=basis(capture,visit,settings,calibration=calibration,detector_escape=detector_escape)
    receiver=detector.Timing.read(capture,visit,settings)
    native,capture_mask=capture.raw(visit)
    options_min=float_value(settings.get("minimum_family_support",.78),"Supported share of each line family",.25,1.)
    iterations=int_value(settings.get("poisson_iterations",55),"Maximum Poisson fitting cycles",16,150)
    gate=int_value(settings.get("minimum_spectral_bins",30),"Minimum supported original spectral bins",12,capture.channels)
    usable=capture_mask & cfg.signal_mask
    n_pass=usable.sum(axis=-1)
    ready=receiver.available & (n_pass>=gate)
    if not ready.any():
        raise InputError("The native map lacks spectrum support and exposure telemetry for composition.")
    fit_indices=np.flatnonzero(ready.ravel())
    content=native.astype(float).reshape((-1,capture.channels))
    use=usable.reshape(content.shape)
    n_pixels=len(content)
    terms=cfg.matrix.shape[1]
    n_lines=len(cfg.standards)
    expected=np.zeros(content.shape)
    singles=np.zeros(content.shape)
    background=np.zeros(content.shape)
    coincidence=np.zeros(content.shape)
    coefficients=np.full((n_pixels,terms),np.nan)
    err_bars=np.full((n_pixels,terms),np.nan)
    deviance=np.full(n_pixels,np.nan)
    qualified=np.zeros((n_pixels,n_lines),dtype=bool)
    match=settings.get("correct_recorded_coincidence",True)
    if type(match) is not bool:
        raise InputError("Set correction for independently recorded coincidence to true or false.")
    for chunk in np.array_split(fit_indices,max(1,(len(fit_indices)+159)//160)):
        raw=content[chunk]
        support=use[chunk]
        pairs,singles_fraction=_pair_parameters(receiver,chunk,match)
        uncertain=np.zeros(raw.shape)
        comp=_em(raw,support,cfg.matrix,uncertain,max(iterations//2,16))
        if match:
            for _ in range(4):
                transferred=comp@cfg.matrix.T
                uncertain=projected_pair(unit_sum(transferred),cfg.energy.energy)*pairs[:,None]
                comp=_em(raw,support,cfg.matrix,uncertain,max(iterations//2,16),comp)
        else:
            comp=_em(raw,support,cfg.matrix,uncertain,iterations,comp)
        # Convert the apparent fitted line photons to single-event-equivalent counts.
        actual_count=comp/singles_fraction[:,None]
        observed_total=comp@cfg.matrix.T+uncertain
        diagnostics=_safe_deviance(raw,observed_total,support)
        std=_dispersion_sigma(observed_total,support,cfg.matrix,diagnostics)/singles_fraction[:,None]
        expected[chunk]=observed_total
        singles[chunk]=actual_count@cfg.matrix.T
        background[chunk]=actual_count[:,n_lines:]@cfg.matrix[:,n_lines:].T
        coincidence[chunk]=uncertain
        coefficients[chunk]=actual_count
        err_bars[chunk]=std
        qualified[chunk]=(_nonoverlap(cfg.matrix,support,n_lines)>=options_min)&np.isfinite(std[:,:n_lines])
        deviance[chunk]=diagnostics
    volume=native.shape
    mass=(*capture.shape,terms)
    successes=(*capture.shape,n_lines)
    return Composition(cfg,receiver,native,singles.reshape(volume),expected.reshape(volume),background.reshape(volume),
                       coincidence.reshape(volume),coefficients.reshape(mass),err_bars.reshape(mass),
                       qualified.reshape(successes),deviance.reshape(capture.shape),usable,n_pass,ready,cfg.matrix)
