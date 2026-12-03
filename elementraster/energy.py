"""Independent energy calibration and detector line spread from original reference spectra."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .native import InputError, float_value, int_value
from .physics import broadening, gaussian_line


@dataclass(frozen=True)
class Anchor:
    identity: str
    nominal: float
    center: float
    sigma_bin: float
    standard_error_bin: float
    net_counts: int
    used_bins: int
    held: bool

    def public(self,gain,zero):
        observed=zero+gain*self.center
        return {"standard":self.identity,"certified_energy_kev":self.nominal,"original_peak_channel":self.center,
                "peak_sigma_in_channels":self.sigma_bin,"independent_standard_error_channels":self.standard_error_bin,
                "usable_net_counts":self.net_counts,"original_fit_bin_count":self.used_bins,
                "held_out":self.held,"fitted_energy_kev":observed,"energy_error_kev":observed-self.nominal}


@dataclass(frozen=True)
class Scale:
    intercept: float
    gain: float
    energy: np.ndarray
    intrinsic_sigma: float
    spreading: float
    sigma_covariance: np.ndarray
    position_covariance: np.ndarray
    fit_rms_kev: float
    certificate: tuple[Anchor,...]
    no_source: tuple[str,...]

    def sigma(self,value):
        return broadening(value,self.intrinsic_sigma,self.spreading)

    def witness(self,threshold):
        for row in self.certificate:
            if row.held:
                observed=self.intercept+self.gain*row.center
                error=abs(row.nominal-observed)
                return error,error<=threshold
        return None,False

    def sigma_at(self, channel):
        vector=np.array([1.,float(channel)])
        return float(np.sqrt(np.maximum(vector@self.position_covariance@vector,0)))

    def public(self, limit):
        error,qualifies=self.witness(limit)
        return {"corrected_intercept_kev":self.intercept,"corrected_gain_kev_per_bin":self.gain,
                "energy_range_kev":[float(self.energy[0]),float(self.energy[-1])],
                "intrinsic_response_sigma_kev":self.intrinsic_sigma,"detector_spreading_sigma2_per_kev":self.spreading,
                "predicted_fwhm_at_5_9_kev":float(2.35482*self.sigma(5.9)),
                "effective_energy_fit_rms_kev":self.fit_rms_kev,
                "independent_witness_error_kev":error,"independent_witness_accepted":qualifies,
                "maximum_independent_energy_error_kev":limit,"retained_standard_peaks":[a.public(self.gain,self.intercept) for a in self.certificate],
                "missing_original_standard_peaks":list(self.no_source),
                "center_energy_uncertainty_kev":self.sigma_at(len(self.energy)//2)}


def _fit_peak(sample,support,expected,width,minimum):
    indices=np.arange(len(sample))
    window=(np.abs(indices-expected)<=width)
    chosen=indices[window&support]
    if len(chosen)<10 or chosen[0]>expected-2 or chosen[-1]<expected+2:
        return None
    values=sample[chosen].astype(float)
    baseline=float(np.median(np.r_[values[:3],values[-3:]]))
    signal=np.clip(values-baseline,0.,None)
    intensity=int(np.sum(signal))
    if intensity<minimum:
        return None
    relative=np.abs(chosen-expected)<width*.78
    first=float(np.sum(signal[relative]*chosen[relative])/max(signal[relative].sum(),1.))
    init=float(np.sqrt(np.sum(signal[relative]*(chosen[relative]-first)**2)/max(signal[relative].sum(),1.)))
    start=[float(np.clip(first,chosen[0]+1,chosen[-1]-1)),float(np.clip(init,.75,12)),
           max(intensity,1),max(baseline,.05)]
    full_signal=np.arange(len(sample),dtype=float)

    def residual(pars):
        fit=pars[2]*gaussian_line(full_signal,pars[0],pars[1])[chosen]+pars[3]
        return (fit-values)/np.sqrt(np.maximum(fit,1.))

    result=least_squares(residual,start,bounds=([chosen[0],.35,1,0],[chosen[-1],20,np.inf,np.inf]),
                         loss="soft_l1",max_nfev=75,x_scale="jac")
    if not result.success:
        return None
    center,spread,amount,_=result.x
    measured_edges=(np.abs(chosen-center)<=2*spread)
    if np.count_nonzero(measured_edges)<max(3,int(2.7*spread)):
        return None
    precision=max(float(spread/np.sqrt(amount)),.005)
    return center,spread,precision,int(amount),len(chosen)


def observations(capture, visit, options):
    expected=capture.array("calibration_keV")
    readings=capture.array("calibration_counts")[visit]
    support=capture.array("calibration_support")[visit]
    estimated=(expected-capture.detector.nominal_intercept)/capture.detector.nominal_gain
    window=int_value(options.get("calibration_search_bins",19),"Search interval around an energy standard",7,45)
    min_counts=int_value(options.get("minimum_calibration_counts",250),"Minimum actual energy-standard net events",25,10000000)
    ready=[]
    missing=[]
    for i,(position,value,counts,valid) in enumerate(zip(estimated,expected,readings,support)):
        got=_fit_peak(counts,valid,position,window,min_counts)
        label=capture.standard_labels[i]
        if got is None:
            missing.append(label)
            continue
        ready.append(Anchor(label,float(value),*got,i==capture.held_index))
    return ready,missing


def _linear_fit(samples, nominal_gain):
    bins=np.array([s.center for s in samples])
    energy=np.array([s.nominal for s in samples])
    precision=np.array([max(s.standard_error_bin*nominal_gain,.00007) for s in samples])
    matrix=np.column_stack((np.ones(len(bins)),bins))
    if len(samples)<3 or np.ptp(bins)<20:
        raise InputError("The energy calibration needs three reliably separated training references.")
    correction=np.ones(len(bins))
    for _ in range(4):
        support=correction/precision
        weighted=matrix*support[:,None]
        value=np.linalg.lstsq(weighted,energy*support,rcond=1e-9)[0]
        error=matrix@value-energy
        standardized=np.abs(error)/precision
        correction=np.sqrt(np.minimum(1.,2.1/np.maximum(standardized,1e-7)))
    rms=float(np.sqrt(np.mean(np.square(error))))
    error_scale=max(float(np.sum(np.square(error*support))/max(len(bins)-2,1)),1.)
    covariance=np.linalg.pinv(weighted.T@weighted)*error_scale
    return *value,covariance,rms


def _line_spread(samples, gain):
    data=np.array([s.nominal for s in samples])
    spread=np.array([(gain*s.sigma_bin)**2 for s in samples])
    weights=np.array([max(s.net_counts,1) for s in samples],dtype=float)
    X=np.column_stack((np.ones(len(data)),data))
    scale=np.sqrt(weights/weights.max())

    def objective(args):
        return scale*(X@args-spread)

    result=least_squares(objective,[.0015,.0003],bounds=([1e-6,0],[.08,.09]),max_nfev=70)
    if not result.success:
        raise InputError("The independently observed peak widths do not determine the detector response.")
    error=max(float(np.mean(result.fun**2)),1e-10)
    cov=np.linalg.pinv(result.jac.T@result.jac)*error
    return np.sqrt(result.x[0]),result.x[1],cov


def witness_limit(options):
    return float_value(options.get("maximum_energy_witness_error_kev",.018),"Independent energy witness tolerance in keV",.00001,1.)


def fit(capture, visit, settings, required=True):
    evidence,shortage=observations(capture,visit,settings)
    training=[one for one in evidence if not one.held]
    offset,gain,variance,rms=_linear_fit(training,capture.detector.nominal_gain)
    if abs(gain/capture.detector.nominal_gain-1)>.32 or abs(offset-capture.detector.nominal_intercept)>1.2:
        raise InputError("The measured energy axis is outside the admitted linear detector calibration.")
    detector,spreading,model_variation=_line_spread(training,gain)
    model=Scale(offset,gain,offset+gain*np.arange(capture.channels),detector,spreading,model_variation,variance,rms,
                tuple(evidence),tuple(shortage))
    if required and not model.witness(witness_limit(settings))[1]:
        raise InputError("The energy scale lacks a separate passing original standard.")
    return model


def control_by_term(capture, visit, options):
    refs,_=observations(capture,visit,options)
    main=[one for one in refs if not one.held]
    if len(main)<4:
        raise InputError("Leaving one terminal out requires at least four training spectra.")
    answer=[]
    for index,row in enumerate(main):
        training=main[:index]+main[index+1:]
        z,m,cov,rms=_linear_fit(training,capture.detector.nominal_gain)
        point=row.public(m,z)
        representative=np.array([1.,row.center])
        point.update({"fitted_without_reported_terminal":True,"training_rms_kev":rms,
                      "held_expected_statistical_sigma_kev":float(np.sqrt(representative@cov@representative))})
        answer.append(point)
    return answer
