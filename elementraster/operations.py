"""Normal native electron-excited spectrum imaging operations and structured measurement receipts."""

from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from . import (association, calibration_transfer, composition, continuum, detector, dose, energy, inspection,
               interference, quantification, reference_rate, reporting, returns, sensitivity, source_support, spectrum_regions)
from .geometry import Box
from .layers import Analysis, Layer, Reason
from .native import InputError, object_value, points

ENGINE = "elementraster-native/1.0"


def metric(label, value, unit):
    return {"label":label,"value":value,"unit":unit}


def raster(identity, label, unit, values, valid=None, palette="sequential", limits=None,
           invalid=Reason.MISSING_FRAME):
    data = np.asarray(values,dtype=float)
    usable = np.isfinite(data)
    if valid is not None:
        usable &= np.asarray(valid,dtype=bool)
    if limits is None:
        present = data[usable]
        if present.size:
            lower,upper = [float(v) for v in np.quantile(present,[.02,.98])]
            if palette=="diverging":
                maximum = max(abs(lower),abs(upper),1e-8)
                lower,upper = -maximum,maximum
            if lower==upper:
                tolerance = max(abs(lower)*.02,1e-6)
                lower,upper = lower-tolerance,upper+tolerance
        else:
            lower,upper = 0.,1.
        limits = lower,upper
    return Layer.build(identity,label,unit,palette,data,np.where(usable,0,int(invalid)),limits)


def source_data(capture, visit, options, box, other):
    usable=box.mask(capture.shape)&capture.active(visit)
    counts,signals=capture.raw(visit)
    span=int(capture.channels)
    observed=signals.sum(axis=-1)
    total=np.sum(np.where(signals,counts,0),axis=-1)
    kept=usable&(observed>0)
    original=points(options.get("point",[capture.grid.width//2,capture.grid.height//2]),capture.shape)
    layers=(raster("raw-detected-counts","Per-site retained original X-ray counts","counts",total,kept),
            raster("raw-observed-channel-count","Original energy channels with actual coverage","bins",observed,usable,"zones",(0,span)),
            raster("raw-dose","Independent acquired electron dose","pC",capture.array("dose_pc")[visit],usable),
            raster("raw-height","Independently observed specimen relief","µm",capture.array("topography"),
                   capture.array("topography_support")&box.mask(capture.shape)))
    detail={"native_roi":box.as_list(),"visit":capture.visits[visit],"recorded_beam_energy_kev":capture.beam_kev(visit),
            "original_spectrum_point":reporting.raw_point(capture,visit,[*original]),
            "primary_metric":metric("Original sites with observed energy channels",int(kept.sum()),"cells")}
    return layers,detail


def energy_calibration(capture, visit, options, box, other):
    scale=energy.fit(capture,visit,options,required=False)
    settings=scale.public(energy.witness_limit(options))
    settings["leave_training_standard_out_controls"]=energy.control_by_term(capture,visit,options)
    dose=detector.Timing.read(capture,visit,options)
    area=box.mask(capture.shape)&dose.raw_support
    drift=scale.energy-capture.detector.nominal(capture.channels)
    centre,width=track(drift),track(scale.sigma(scale.energy)*2.35482)
    rows=(raster("calibration-energy-shift","Corrected centre minus declared nominal per original bin","keV",centre),
          raster("measured-line-response-width","FWHM across the retained physical energy axis","keV",width),
          raster("complete-detector-source","Original detector cells with acquisition support","class",area,
                 box.mask(capture.shape),"zones",(0,1)))
    return rows,settings|{
        "primary_metric":metric("Error on the independent withheld energy line",settings["independent_witness_error_kev"],"keV")
    }


def acquired_telemetry(capture, visit, options, box, other):
    clock=detector.Timing.read(capture,visit,options)
    roi=box.mask(capture.shape)
    keep=clock.raw_support&roi
    timed=np.divide(clock.live_ms,clock.real_ms,out=np.zeros_like(clock.live_ms),where=clock.real_ms>0)
    paired=clock.divide_accepted(clock.paired)
    channels=(raster("measured-dose","Physical incident electron dose","pC",clock.dose,keep),
              raster("live-read-fraction","Relative physical live time","ratio",timed,keep),
              raster("coincidence-fraction","Independent paired-event monitor","ratio",paired,keep),
              raster("input-events-per-real-ms","Original incoming event rate","events/ms",clock.divide_real(clock.incident),keep),
              raster("qualified-live-telemetry","Qualified original count-rate condition","class",clock.available,roi,
                     "zones",(0,1)))
    receipt=clock.public(roi)
    return channels,receipt|{
        "actual_source_row_clock":[capture.row_clock(visit,row) for row in range(capture.grid.height)],
        "primary_metric":metric("Sites backed by recorded usable timing and dose",
                                receipt["supported_cells_with_usable_live_rate"],"cells")
    }


def continuum_estimate(capture, visit, options, box, other):
    control=energy.fit(capture,visit,options)
    fit=continuum.fit(capture,visit,control,options)
    keep=fit.retained_points&box.mask(capture.shape)
    n=fit.training.sum(axis=-1)
    exposed=capture.active(visit)&box.mask(capture.shape)
    result=(raster("independent-fitted-continuum","Estimated continuum over the recorded spectrum","counts",
                   fit.estimated_counts,keep),
            raster("continuum-observed-bin-count","Actually used non-line original channels","bins",n,exposed),
            raster("background-fit-residual","Normalized residual among the original continuum bins","ratio",
                   fit.normalized_error,keep),
            raster("conditional-background-variance","Conditional continuum shot variance per sampled bin","counts²",
                   fit.predicted_variance,keep))
    facts=fit.public(box.mask(capture.shape))
    point=native_location(capture,options)
    c,r=point
    facts["local_continuum_over_original_energy"]={"column":c,"row":r,
        "energy_kev":control.energy.tolist(),"expected":fit.expected[r,c].tolist(),"used":fit.training[r,c].tolist()}
    return result,facts|{
        "primary_metric":metric("Median retained fitted continuum",facts["continuum_counts_median"],"counts")
    }


def spectral_attribution(capture, visit, options, box, other):
    located=interference.represented(capture,visit,box,options)
    support=located.accepted
    layers=(raster("separated-target-counts","Target line-family counts in a joint Poisson fit","counts",located.joint,support),
            raster("window-estimate-in-isolation","Naive isolated window as equivalent target counts","counts",located.first_only,support),
            raster("interfering-family-photons","Actually fitted competing photons in the same energy window","counts",
                   located.competing,support),
            raster("competing-contribution","Window contribution attributable to the other family","ratio",
                   located.overlap_fraction,support),
            raster("associated-companion-support","Independent native coverage of the companion energy","class",located.witness_both,
                   support,"zones",(0,1)))
    model=located.model
    facts=located.facts|model.summary(box.mask(capture.shape))
    facts["native_site_spectrum"]=model.site(*native_location(capture,options))
    return layers,facts|{
        "primary_metric":metric("Joint target line-family counts",facts["median_joint_fit_target_counts"],"counts")
    }


def dose_ratio(capture, visit, options, box, other):
    result=quantification.read(capture,visit,box,options)
    valid=result.qualified
    layers=(raster("standard-referenced-k-ratio","Same-element practically measured k-ratio","ratio",result.k_ratio,valid),
            raster("line-per-actual-charge","Dose-referenced fitted elemental rate","counts/pC",result.absolute_rate,valid),
            raster("conditional-k-ratio-low","Lower bound conditional on measured standard and spectrum","ratio",result.low,valid),
            raster("conditional-k-ratio-high","Upper bound conditional on measured standard and spectrum","ratio",result.high,valid),
            raster("eligible-empirical-mixture","Indicative normalized component where reference closure passes","fraction",
                   result.apparent_mass_fraction,result.closure_support),
            raster("relative-reference-closure","Reference-weighted mixture sum","ratio",result.closure,valid))
    return layers,result.facts|{"primary_metric":metric("Median reference-normalized k-ratio",
                                                         result.facts["median_standard_referenced_k_ratio"],"ratio")}


def pileup_disposition(capture, visit, options, box, other):
    comparison=interference.rate_control(capture,visit,box,options)
    common=comparison.paired_raw
    layers=(raster("original-high-rate-window","Nominal observation window counts per acquired charge","counts/pC",
                   comparison.raw_first,common),
            raster("independent-low-rate-window","Independent low-rate counts per acquired charge","counts/pC",
                   comparison.raw_second,common),
            raster("modeled-paired-high-rate","Physical paired-photon contribution to the first original window","counts",
                   comparison.counted_collision_first,common),
            raster("modeled-paired-low-rate","Physical paired-photon contribution to the independent lower-rate window","counts",
                   comparison.counted_collision_second,common),
            raster("corrected-dose-rate-difference","Difference after separate coincidence-aware line fits","counts/pC",
                   comparison.dose_normalized_delta,common),
            raster("physical-rate-variation","Correction is consistent with independently recorded lower-rate witness","class",
                   comparison.credible,common,"zones",(0,1)))
    report=comparison.facts
    return layers,report|{"primary_metric":metric("First-window events attributed to recorded pile-up",
                                                  report["coincidence_first_median_counts_in_window"],"counts")}


def silicon_escape(capture, visit, options, box, other):
    result=interference.escape_analysis(capture,visit,box,options)
    fields=(raster("parent-detector-emissions","Physically fitted parent characteristic counts","counts",result.parent_lines,result.native),
            raster("detector-escape-window-estimate","Parent photons placed in the detector escape window","counts",
                   result.projected_escape,result.native),
            raster("observed-confounded-window","Original count window near escaped detector response","counts",result.apparent,result.native),
            raster("observed-window-after-fitted-escape","Parent-escape-adjusted observed window","counts",
                   result.residual,result.native,"diverging"),
            raster("local-interfering-target-lines","Competing family net counts after detector escape fit","counts",
                   result.candidate_lower,result.native),
            raster("qualified-escape-adjusted-counts","Observed adjusted counts stayed nonnegative","class",
                   result.candidate_support,result.native,"zones",(0,1)))
    notes=result.facts
    notes["energy_region_original_site"]=result.model.site(*native_location(capture,options))
    return fields,notes|{"primary_metric":metric("Measured independent detector escape fraction",
                                                  notes["independent_detector_escape_fraction"],"fraction")}


def trace_islands(capture, visit, options, box, other):
    result=quantification.components(capture,visit,box,options)
    area=box.mask(capture.shape)
    layers=(raster("trace-physical-connected-regions","Measured native components with both line and companion evidence",
                   "region",result.image,result.common,"zones",(0,max(1,int(result.image.max())))),
            raster("measured-trace-net","Observed trace-family counts before the region gate","counts",result.counts,result.common),
            raster("small-trace-area","Observed trace candidates below the independent component-size requirement","class",
                   result.rejected,area,"zones",(0,1)))
    facts=result.facts
    return layers,facts|{"primary_metric":metric("Observed trace-element regions",
                                                 len(facts["qualifying_connected_regions"]),"regions")}


def independent_material(capture, visit, options, box, other):
    result=returns.compare(capture,other,visit,box,options)
    area=box.mask(capture.shape)
    decision=np.where(result.change,3,np.where(result.kept,1,np.where(result.uncertain,2,0)))
    fields=(raster("independent-local-change","Signed k-ratio change at the same original physical site","ratio",
                   result.signed_ratio,result.both,"diverging"),
            raster("independent-local-uncertainty","Joint conditional uncertainty of independently recorded material rates","ratio",
                   result.uncertainty,result.both),
            raster("independent-native-verification","0 unavailable, 1 within, 2 undecided, 3 changed","class",
                   decision,area,"zones",(0,3)),
            raster("initial-native-element-rate","Initial fitted physical element rate","counts/pC",result.native_initial,result.both),
            raster("independent-native-element-rate","Independent return element rate","counts/pC",result.native_returned,result.both),
            raster("independent-native-return-gap","Source element evidence has no native witness on return","class",
                   result.missing,area,"zones",(0,1)),
            raster("independent-height-alignment","Difference of actual mapped topography controls","µm",
                   result.mapping.height_difference_um,result.mapping.height_joint&area,"diverging"))
    return fields,result.facts|{"primary_metric":metric("Independent sites within the material tolerance",
                                                         result.facts["native_cells_within_return_tolerance"],"cells")}


def native_location(capture,options):
    return points(options.get("point",[capture.grid.width//2,capture.grid.height//2]),capture.shape)


def track(values):
    # A single-row profile keeps one sample per original energy bin.
    return np.asarray(values,dtype=float)[None,:]


def spectral_pooling(capture,visit,options,box,other):
    result=spectrum_regions.pool(capture,visit,box,options)
    good=np.isfinite(result.rate)
    measured=box.mask(capture.shape)&capture.active(visit)
    fields=(raster("pooled-observed-count-rate","Region pooled original energy counts per observed dose","counts/pC",track(result.rate),track(good)),
            raster("maximum-native-energy-rate","Highest raw native local energy count rate","counts/pC",track(result.maximum_native_rate),track(good)),
            raster("joint-region-dose","Actual original observed dose per energy bin","pC",track(result.dose),track(good)),
            raster("pooled-native-spectrum-sites","Qualified contributing physical cells per energy bin","cells",track(result.actual_sites),track(good)),
            raster("aggregate-supported-spectrum","Observed energy-bin count at each original scan site","bins",result.raw_qualified,measured))
    receipt=result.facts
    area = result.sigma[good]
    receipt["median_conditional_aggregated_rate_error"] = float(np.median(area)) if len(area) else None
    return fields,receipt|{"primary_metric":metric("Measured pooled original energy bins",receipt["valid_pooled_energy_bins"],"bins")}


def current_window_support(capture,visit,options,box,other):
    result=source_support.window_cover(capture,visit,box,options)
    fresh=result.included
    fields=(raster("observed-window-support","Observed portion of required energy window","fraction",result.fraction,fresh),
            raster("observed-energy-span","Observed original bandwidth inside range","keV",result.supported_width,fresh),
            raster("missing-energy-gap","Largest unsupported consecutive energy interval","keV",result.maximum_gap,fresh),
            raster("energy-region-availability","Physical site has required original energy range","class",result.qualified,fresh,"zones",(0,1)))
    receipt=result.facts
    return fields,receipt|{"primary_metric":metric("Physically supported original energy windows",int(result.qualified.sum()),"cells")}


def photo_absorption_stability(capture,visit,options,box,other):
    result=dose.independent(capture,visit,box,options)
    joined=result.joint
    classes=np.where(result.disagreement,3,np.where(result.agreement,1,np.where(result.uncertified,2,0)))
    fields=(raster("first-dose-corrected-line","Initial native element counts per measured dose","counts/pC",result.initial_rate,joined),
            raster("second-dose-corrected-line","Independent native counts per measured dose","counts/pC",result.returned_rate,joined),
            raster("independent-charge-ratio","Actual dose ratio of the two independently recorded visits","ratio",result.dose_ratio,joined),
            raster("raw-native-net-count-change","Unnormalized fitted count change across doses","counts",result.count_difference,joined,"diverging"),
            raster("prediction-at-independent-dose","Native residual from the first recorded rate and true return dose","counts",
                   result.photons_fit_change,joined,"diverging"),
            raster("dose-comparison-disposition","0 no proof, 1 same, 2 conditional, 3 changed","class",classes,
                   box.mask(capture.shape),"zones",(0,3)))
    return fields,result.records|{"primary_metric":metric("Native sites with a stable elemental count rate",int(result.agreement.sum()),"cells")}


def dose_projection(capture,visit,options,box,other):
    result=dose.charge_bounds(capture,visit,box,options)
    bounds=result.reliable
    fields=(raster("physical-dose-needed-minimum","Optimistic dose to reach a measured line count","pC",result.predicted_dose),
            raster("physical-dose-needed-conservative","Conservative dose needed within the projected count model","pC",result.required_dose,bounds),
            raster("model-line-count-at-witness-dose","Predicted elemental count at recorded comparison charge","counts",
                   result.default_counts_at_witness_dose,bounds),
            raster("current-original-dose","Recorded independent local electron dose","pC",result.source_dose,box.mask(capture.shape)),
            raster("conditionally-proved-charge","Observed count rate supports required line count under declared dose","class",
                   result.qualifying,box.mask(capture.shape),"zones",(0,1)),
            raster("missing-definite-dose-qualification","Dose decision remains unsupported at this cell","class",
                   result.waiting,box.mask(capture.shape),"zones",(0,1)))
    return fields,result.evidence|{"primary_metric":metric("Cells with supported theoretical count under witness dose",
                                                          result.evidence["strong_planning_evidence_sites"],"cells")}


def physical_calibration_return(capture,visit,options,box,other):
    result=calibration_transfer.compare(capture,other,visit,options)
    representation=result.facts
    if len(result.energy)<16:
        raise InputError("Too few independent energy bins are common across detector calibration.")
    fields=(raster("calibration-transfer-drift","Difference between independently measured energy scales per bin","keV",
                   track(result.gain_drift),palette="diverging"),
            raster("calibration-response-width-change","Measured detector FWHM change between references","keV",
                   track(result.expected_width_drift),palette="diverging"),
            raster("calibrated-return-relative-channel","Return reference-energy response at initial physical channel","keV",
                   track(result.corrected_relative_energy)))
    representation["energy_axis_kev"]=result.energy.tolist()
    representation["native_standards_after_recalibration"]=result.control_standard_count
    return fields,representation|{"primary_metric":metric("Independent standards allowing reuse of first scale",
                                                          result.first_witness_count,"standards")}


def held_companion(capture,visit,options,box,other):
    result=calibration_transfer.withheld_line(capture,visit,box,options)
    fields=(raster("held-native-companion-expected","Prediction across a measured line omitted from fit","counts",result.expected,result.withheld),
            raster("held-native-companion-observed","Actual held original companion count","counts",result.observed,result.withheld),
            raster("held-line-count-residue","Signed actual minus predicted independently held line counts","counts",
                   result.difference,result.withheld,"diverging"),
            raster("held-line-conditional-residue","Conditional normalized actual companion error","sigma",
                   result.normalized_residue,result.withheld,"diverging"),
            raster("held-line-qualified","Actual held line supports fitted intact family","class",
                   result.trained,result.withheld,"zones",(0,1)))
    return fields,result.proof|{"primary_metric":metric("Independent companion counts consistent with fitted model",
                                                      result.proof["stable_companion_witnesses"],"cells")}


def physically_rebinned_return(capture,visit,options,box,other):
    profile,native,meta=returns.paired_local_spectra(capture,other,visit,box,options)
    present=np.isfinite(profile)
    fields=(raster("energy-conserving-spectrum-return","Independent native count rate difference on common physical bins","counts/pC",
                   track(profile),track(present),"diverging"),
            raster("native-bin-return-overlap","True contributing native pixels at each eligible energy bin","cells",
                   track(native),track(present)))
    return fields,meta|{"primary_metric":metric("Native bins with matched physical energy readings",int(present.sum()),"bins")}


def material_area_bounds(capture,visit,options,box,other):
    result=spectrum_regions.qualified_areas(capture,visit,box,options)
    evidence=result.record
    view=result.extent
    groups=(("proved-composition-area","Above measured elemental lower limit",result.passed),
            ("excluded-composition-area","Below required detectable physical amount",result.failed),
            ("uncertain-element-area","True fitted bounds straddle the elemental requirement",result.possible),
            ("missing-original-element-area","Original element spectrum unavailable",result.missing))
    fields=[raster(identity,title,"class",values,view,"zones",(0,1)) for identity,title,values in groups]
    fields.append(raster("possible-element-strength","Upper relative k-ratio at each observed map coordinate","ratio",
                         result.strongest,view&~result.missing))
    quantity=sum(row["decision"]=="proved" for row in evidence["native_area_qualifications"])
    return tuple(fields),evidence|{"primary_metric":metric("Native areas meeting the actual elemental limit",quantity,"areas")}


def _diagnostic(capture,visit,options,box,other,pair):
    report,maps=inspection.analyse(capture,other,visit,options,box,pair)
    map_value=np.asarray(maps["main"])
    mask=np.asarray(maps["support"],dtype=bool)&np.isfinite(map_value)
    layers=[raster("detector-diagnostic-frame",report["scanner_check"],"relative reading",map_value,mask)]
    for name,value in maps.items():
        if name in ("main","support") or not isinstance(value,np.ndarray) or value.shape!=map_value.shape:
            continue
        geometry=name.replace("_","-")
        title=name.replace("_"," ").capitalize()
        if value.dtype==bool:
            layers.append(raster(geometry,title,"class",value,box.mask(capture.shape),"zones",(0,1)))
        elif name in ("weights","warp_support"):
            layers.append(raster(geometry,title,"support fraction",value))
        else:
            layers.append(raster(geometry,title,"relative reading",value))
    return tuple(layers),report|{"primary_metric":metric("Original sites qualified for the selected check",int(mask.sum()),"cells")}


def detector_diagnostic(capture,visit,options,box,other):
    return _diagnostic(capture,visit,options,box,other,False)


def paired_diagnostic(capture,visit,options,box,other):
    return _diagnostic(capture,visit,options,box,other,True)


def detector_sensitivity(capture,visit,options,box,other):
    result=sensitivity.analyse(capture,visit,box,options)
    fields=(raster("systematic-k-ratio-low","Lowest conditional calibrated material ratio","ratio",result.count_low,result.support),
            raster("systematic-k-ratio-high","Highest conditional calibrated material ratio","ratio",result.count_high,result.support),
            raster("conditional-k-ratio-spread","Change across independent calibration variants","ratio",result.max_shift,result.support),
            raster("conditional-referred-ratio","Fractional change across detector hypotheses","fraction",result.relative_shift,result.support),
            raster("robust-native-reference","Material estimate survives declared detector cases","class",result.stable,
                   result.original_fit_qualified,"zones",(0,1)),
            raster("limiting-detector-knob","Index of physically dominant detector uncertainty case","class",
                   result.worst_index,result.support,"zones",(0,4)))
    return fields,result.facts|{"primary_metric":metric("Original cells stable across detector cases",
                                                         result.facts["native_locations_resistant_to_declared_uncertainty"],"cells")}


def native_residuals(capture,visit,options,box,other):
    result=sensitivity.residuals(capture,visit,box,options)
    keep=result.support
    fields=(raster("unexplained-positive-energy","Original energy of largest measurable count excess","keV",result.excess_energy,keep),
            raster("unexplained-positive-count","Largest original observed normalized excess","sigma",result.excess_normalized,keep),
            raster("unexplained-deficit-energy","Original energy of strongest measured count deficit","keV",result.undercount_energy,keep),
            raster("unexplained-deficit-count","Largest original observed normalized deficit","sigma",result.undercount_normalized,
                   keep,"diverging"),
            raster("site-model-qualified","Full measured spectrum stays below declared model residual","class",result.agreements,
                   keep,"zones",(0,1)))
    return fields,result.overview|{"primary_metric":metric("Physical sites with all bins within fitted limits",
                                                            result.overview["native_sites_with_all_bins_under_limit"],"cells")}


def measured_joint_material(capture,visit,options,box,other):
    result=association.cooccurrence(capture,visit,box,options)
    mean,count,local=association.coordinate_consistency(result.ratio,result.complete_ratio,options)
    fields=(raster("joint-native-ratio","Conditional ratio between two actually coobserved referenced elements","ratio",
                   result.ratio,result.complete_ratio),
            raster("joint-native-ratio-low","Conservative per-site lower ratio bound","ratio",result.ratio_low,result.complete_ratio),
            raster("joint-native-ratio-high","Conservative per-site upper ratio bound","ratio",result.ratio_high,result.complete_ratio),
            raster("coobserved-both-materials","Same native sites that secure both elemental families","class",
                   result.cooccurs,result.support,"zones",(0,1)),
            raster("first-excess-witness","First material confirmed without the second material being confirmed","class",
                   result.first_only,result.support,"zones",(0,1)),
            raster("second-excess-witness","Second material confirmed without the first material being confirmed","class",
                   result.second_only,result.support,"zones",(0,1)),
            raster("pair-component-index","Connected native co-observation","components",
                   result.correlation_blocks,result.support,"zones",(0,max(1,int(result.correlation_blocks.max())))),
            raster("original-neighbor-ratio","Neighboring directly supported conditional ratio","ratio",mean,local),
            raster("original-neighbor-count","Actually supported local ratio constituents","cells",count,result.support))
    return fields,result.facts|{"primary_metric":metric("Same-site evidence of both elemental families",
                                                          result.facts["confirmed_both_elements_cells"],"cells")}


def rates_by_standard(capture,visit,options,box,other):
    panel=reference_rate.compare(capture,visit,options)
    keep=track(panel.comparison_complete)
    deployed=track(panel.comparable)
    spectra=(raster("original-element-reference-rates","First actual reference rate per selected elemental standard","counts/pC",
                     track(panel.earlier),keep),
             raster("return-element-reference-rates","Independent standard rates per actual charge","counts/pC",track(panel.current),keep),
             raster("common-certified-rate-change","Relative dose-normalized standard difference","ratio",
                     track(panel.multiplicative_delta),keep,"diverging"),
             raster("reference-energy-width-initial","Measured primary line width of initial references","keV",track(panel.past_width),keep),
             raster("reference-energy-width-return","Measured primary line width of returned references","keV",track(panel.returned_width),keep),
             raster("qualified-reference-transfer","Known reference rate within the declared elemental count tolerance","class",
                     deployed,keep,"zones",(0,1)))
    info=panel.facts|{"element_symbols_in_native_reference_column_order":list(panel.symbols)}
    return spectra,info|{"primary_metric":metric("Independent material references with compatible count rate",
                                                 int(panel.comparable.sum()),"standards")}


@dataclass(frozen=True)
class Operation:
    name: str
    family: str
    run: object
    helps: str
    pair: bool=False


BASE={
    "source":Operation("Original energy-count spectrum","Source",source_data,"Read raw pixel counts on the original energy axis."),
    "energy":Operation("Independent energy calibration","Source",energy_calibration,"Measure actual reference centroids and verify a held calibration line."),
    "telemetry":Operation("Observed dose and count-rate telemetry","Source",acquired_telemetry,"Measure raw live-time, accepted count and coincident events."),
    "continuum":Operation("Estimated supported continuum","Spectra",continuum_estimate,"Fit continuum from supported original intervals away from characteristic lines."),
    "line-overlap":Operation("Separate overlapping elemental line families","Spectra",spectral_attribution,"Use the full original spectrum and standards to distinguish overlapping line families."),
    "standard-ratio":Operation("Element-specific standard k-ratio","Material",dose_ratio,"Compare actual dose-normalized, referenced element intensity."),
    "coincidence":Operation("Independent pulse pile-up control","Spectra",pileup_disposition,"Compare independently acquired rate controls with known coincidence telemetry."),
    "escape":Operation("Independent silicon escape witness","Spectra",silicon_escape,"Attribute shared-energy detector escape using an original iron control."),
    "trace-regions":Operation("Connected native trace element evidence","Material",trace_islands,"Map trace-qualified original cells and actual companion support."),
    "material-return":Operation("Independent same-material return","Compare",independent_material,"Check two separately calibrated native acquisitions on the physical lattice.",True),
}
CORE=tuple(BASE)
BASE.update({
    "pooled-spectrum":Operation("Observed and maximum regional spectra","Spectra",spectral_pooling,"Pool original counts on the independently supported physical dose."),
    "energy-coverage":Operation("Native energy-window support","Source",current_window_support,"See original detector gaps at each physical location."),
    "dose-stability":Operation("Line rate across actual doses","Material",photo_absorption_stability,"Compare native elemental count rate with independently measured charge."),
    "dose-bounds":Operation("Observed count-rate projection bounds","Material",dose_projection,"Show only the conditional count bounds under a specified recorded charge."),
    "calibration-return":Operation("Independent energy calibration return","Compare",physical_calibration_return,"Retest reuse on an independently observed energy reference.",True),
    "line-holdout":Operation("Physically withheld line companion","Spectra",held_companion,"Predict a separately excluded set of original energy channels."),
    "spectral-return":Operation("Matched physical energy spectrum return","Compare",physically_rebinned_return,"Use actual counted overlaps between independently calibrated original energy axes.",True),
    "area-bounds":Operation("Physically bounded elemental area","Material",material_area_bounds,"Bound real area above a material limit with conserved unknown support."),
    "native-diagnostic":Operation("Native raster quality measures","Source",detector_diagnostic,"Inspect the qualified original image and trace geometry."),
    "paired-diagnostic":Operation("Independent supported raster compare","Compare",paired_diagnostic,"Check actual marks and physically matched image coverage.",True),
    "detector-variants":Operation("Independent detector specification sensitivity","Verify",detector_sensitivity,"Reuse actual reference errors to test native local elemental evidence."),
    "spectral-residual":Operation("Original local spectral misfit","Spectra",native_residuals,"Locate original energy channels with unresolved positive and negative departures."),
    "joint-elements":Operation("Same-location elemental evidence","Material",measured_joint_material,"Report joint native material coverage and physically bounded relative ratio."),
    "reference-rates":Operation("Observed elemental standard rate stability","Verify",rates_by_standard,"Compare independent dose-referenced elemental standards and native response widths."),
})
OPERATIONS=MappingProxyType(BASE)


def public_operations():
    return [{"id":code,"title":op.name,"group":op.family,"hint":op.helps,"pair":op.pair,"core":code in CORE}
            for code,op in OPERATIONS.items()]


def measure(operation,capture,options,other=None):
    settings=object_value(options,"Measurement settings")
    op=OPERATIONS.get(operation)
    if op is None:
        raise InputError("Choose a supported element mapping operation.")
    if op.pair and other is None:
        raise InputError("Choose a separately recorded comparison acquisition.")
    if not op.pair and other is not None:
        raise InputError("This operation reads a single acquisition.")
    visit=capture.visit(settings.get("visit"))
    box=Box.parse(settings.get("roi"),capture.shape)
    layers,facts=op.run(capture,visit,settings,box,other)
    sources=(capture,other) if other is not None else (capture,)
    facts["acquisition_provenance"]=[v.public() for v in sources]
    return Analysis(operation,ENGINE,tuple(v.input_hash for v in sources),settings,facts,layers)
