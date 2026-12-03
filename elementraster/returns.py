"""Independent spatial and physical-energy comparison of native EDS images."""

from dataclasses import dataclass

import numpy as np

from . import composition, energy, quantification
from .native import InputError, float_value, int_value, points
from .physics import bins


@dataclass(frozen=True)
class Placement:
    x_offset: int
    y_offset: int
    x: np.ndarray
    y: np.ndarray
    supported: np.ndarray
    height_joint: np.ndarray
    height_difference_um: np.ndarray

    def bring(self,data,valid):
        result=data[self.y,self.x]
        watched=valid[self.y,self.x]
        if watched.ndim==3:
            inside=self.supported[...,None]&watched
        else:
            inside=self.supported&watched
        return result,inside

    def public(self):
        shape=self.supported
        heights=self.height_joint
        terrain=self.height_difference_um[heights]
        return {"signed_return_lattice_source_offset_px":[self.x_offset,self.y_offset],
                "physical_original_grid_intersection":int(shape.sum()),"shared_independent_height_cells":int(heights.sum()),
                "height_witness_median_absolute_difference_um":float(np.median(np.abs(terrain))) if len(terrain) else None,
                "same_datum_transform":"Integer original physical coordinates from actual origin and native pitch. Both independent height supports remain separate."}


def placement(base, later, options):
    if base.input_hash==later.input_hash:
        raise InputError("The independent follow-up needs a separately recorded original acquisition.")
    if base.specimen!=later.specimen or base.grid.datum!=later.grid.datum:
        raise InputError("Compare only scans registered to the same physical specimen and datum.")
    left,right=base.grid,later.grid
    if not np.allclose([left.dx,left.dy],[right.dx,right.dy],rtol=2e-6,atol=0):
        raise InputError("Independent exact registration requires a common actual scanner pitch.")
    raw=np.array([(left.x0-right.x0)/right.dx,(left.y0-right.y0)/right.dy])
    integer=np.rint(raw)
    tolerance=float_value(options.get("original_grid_tolerance_px",.045),"Maximum physical integer-grid mismatch",.0,.20)
    if np.any(np.abs(raw-integer)>tolerance):
        raise InputError("Fractional stage origins need a separately established physical raster transform.")
    xoff,yoff=integer.astype(int)
    Y,X=np.indices(base.shape)
    end_x=X+xoff
    end_y=Y+yoff
    enabled=(end_x>=0)&(end_y>=0)&(end_x<right.width)&(end_y<right.height)
    if not np.any(enabled):
        raise InputError("The independent scans have no shared native physical site.")
    cx=np.clip(end_x,0,right.width-1)
    cy=np.clip(end_y,0,right.height-1)
    baseline=base.array("topography_support")
    moved=later.array("topography_support")[cy,cx]
    witness=baseline&moved&enabled
    delta=later.array("topography")[cy,cx]-base.array("topography")
    upper=float_value(options.get("maximum_height_alignment_error_um",.08),"Independent height validation limit in µm",.0001,100.)
    enough=int_value(options.get("minimum_match_height_points",12),"Minimum separate height witnesses",4,2000)
    if np.count_nonzero(witness)<enough:
        raise InputError("The independently measured topography does not support the claimed overlap.")
    if np.median(np.abs(delta[witness]))>upper:
        raise InputError("Independent topography contradicts the stated physical scanner placement.")
    return Placement(int(xoff),int(yoff),cx,cy,enabled,witness,delta)


@dataclass(frozen=True)
class Return:
    both: np.ndarray
    missing: np.ndarray
    change: np.ndarray
    kept: np.ndarray
    uncertain: np.ndarray
    signed_ratio: np.ndarray
    uncertainty: np.ndarray
    native_initial: np.ndarray
    native_returned: np.ndarray
    mapping: Placement
    facts: dict


def _median(data, selection):
    return float(np.median(data[selection])) if np.any(selection) else None


def compare(base, later, visit, region, options):
    registration=placement(base,later,options)
    afterwards=later.visit(options.get("return_visit",min(visit,later.count-1)))
    if abs(base.beam_kev(visit)-later.beam_kev(afterwards))>.01:
        raise InputError("Use matched actually recorded excitation for standard k-ratio comparison.")
    selected=quantification.select(base,options,"mn")
    a=composition.recover(base,visit,options)
    b=composition.recover(later,afterwards,options)
    count0, ratio0, sigma0, valid0=a.per_dose(selected)
    count1, ratio1, sigma1, valid1=b.per_dose(selected)
    ratio_projected, independently_seen=registration.bring(ratio1,valid1)
    sigma_projected,_=registration.bring(sigma1,valid1)
    projected_raw_rate,_=registration.bring(count1,valid1)
    area=region.mask(base.shape)
    relevant=valid0&area
    shared=relevant&independently_seen
    if not shared.any():
        raise InputError("No independently referenced native element values are common to the two observations.")
    d=ratio_projected-ratio0
    sd=np.hypot(sigma0,sigma_projected)
    tolerance=float_value(options.get("maximum_return_k_ratio_delta",.07),"Maximum physical returned k-ratio difference",.001,50.)
    scale=float_value(options.get("return_uncertainty_multiplier",2.),"Conditional returned uncertainty allowance",0.,10.)
    kept=shared&(np.abs(d)+sd*scale<=tolerance)
    changed=shared&(np.abs(d)-sd*scale>tolerance)
    doubtful=shared&~(kept|changed)
    unknown=relevant&~independently_seen
    where=points(options.get("point",[base.grid.width//2,base.grid.height//2]),base.shape)
    cx,cy=where
    was=bool(shared[cy,cx])
    paired_position=[int(registration.x[cy,cx]),int(registration.y[cy,cx])] if registration.supported[cy,cx] else None
    detail=registration.public()|{
        "selected_element":selected,"initial_acquisition":base.visits[visit],"retained_independent_acquisition":later.visits[afterwards],
        "source_reference_fitted_for_each_visit":True,
        "shared_natively_qualified_cells":int(shared.sum()),"native_cells_within_return_tolerance":int(kept.sum()),
        "native_cells_with_physically_significant_change":int(changed.sum()),"conditional_tolerance_overlap":int(doubtful.sum()),
        "original_cells_missing_independent_return_proof":int(unknown.sum()),
        "source_median_counts_per_pc":_median(count0,shared),"return_median_counts_per_pc":_median(projected_raw_rate,shared),
        "joint_k_ratio_diff_median":_median(d,shared),"requirement_k_ratio":tolerance,"conditional_uncertainty_factor":scale,
        "requested_original_cell":{"original":[cx,cy],"return":paired_position,"physically_supported":was,
                                   "actual_k_ratio_delta":float(d[cy,cx]) if was else None,
                                   "physical_disposition": "change" if changed[cy,cx] else "within" if kept[cy,cx] else
                                                           "uncertain" if doubtful[cy,cx] else "missing"}
    }
    return Return(shared,unknown,changed,kept,doubtful,d,sd,count0,projected_raw_rate,registration,detail)


def _channel_overlap(source, final, tolerance):
    one=bins(source)
    two=bins(final)
    lo=np.maximum(one[:-1,None],two[None,:-1])
    hi=np.minimum(one[1:,None],two[None,1:])
    span=np.maximum(0.,hi-lo)
    influence=span/np.diff(two)[None,:]
    physical_overlap=np.sum(span,axis=1)/np.diff(one)
    return influence,physical_overlap>=tolerance


def paired_local_spectra(base,later,visit,region,options):
    geo=placement(base,later,options)
    companion=later.visit(options.get("return_visit",min(visit,later.count-1)))
    c0,s0=base.raw(visit)
    raw,candidate=later.raw(companion)
    c1,s1=geo.bring(raw,candidate)
    a=energy.fit(base,visit,options)
    b=energy.fit(later,companion,options)
    selected=region.mask(base.shape)
    border=float_value(options.get("minimum_energy_rebin_support",.995),"Required full observed bin coverage across return",.6,1.)
    change,rebin=_channel_overlap(a.energy,b.energy,border)
    backward=change.T
    permit=(backward>1e-8)
    flat_base=c0[selected].astype(float)
    flat_new=c1[selected].astype(float)
    available=s1[selected]
    support_e=np.einsum("bm,mc->bc",available.astype(float),permit.astype(float),optimize=True)
    count_e=permit.sum(axis=0)
    usable=s0[selected]&(support_e>=count_e)&rebin
    normalized0=flat_base/base.array("dose_pc")[visit][selected,None]
    charge1=later.array("dose_pc")[companion][geo.y,geo.x][selected]
    normalized1=(flat_new@backward)/np.maximum(charge1[:,None],.00001)
    native=np.sum(usable,axis=0)
    dose0=np.divide(np.sum(np.where(usable,normalized0,0.),axis=0),native,
                    out=np.full(native.shape,np.nan),where=native>0)
    dose1=np.divide(np.sum(np.where(usable,normalized1,0.),axis=0),native,
                    out=np.full(native.shape,np.nan),where=native>0)
    difference=dose1-dose0
    summary=[]
    least=int_value(options.get("minimum_rebinned_cells",min(5,region.pixel_count)),"Minimum shared directly observed cells per physical bin",1,region.pixel_count)
    for index,v in enumerate(a.energy):
        present=native[index]>=least and np.isfinite(dose0[index]) and np.isfinite(dose1[index])
        summary.append({"native_energy_kev":float(v),"joint_directly_observed_cells":int(native[index]),
                        "initial_dose_intensity":float(dose0[index]) if present else None,
                        "independent_return_dose_intensity":float(dose1[index]) if present else None,
                        "returned_difference":float(difference[index]) if present else None})
    return difference,native,geo.public()|{"physical_binned_spectral_rows":summary,
           "physical_rebin_restriction":"Integrates paired recorded spectra across original bin overlaps. Each used original return bin must have actual support."}
