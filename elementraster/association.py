"""Same-location co-observation of two real elemental families."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import label

from . import composition
from .native import InputError, float_value, int_value, key_value


@dataclass(frozen=True)
class Joint:
    ratio: np.ndarray
    ratio_low: np.ndarray
    ratio_high: np.ndarray
    correlation_blocks: np.ndarray
    cooccurs: np.ndarray
    first_only: np.ndarray
    second_only: np.ndarray
    support: np.ndarray
    complete_ratio: np.ndarray
    facts: dict


def _regions(mask, values, minimum, capture, options):
    groups,amount=label(mask,structure=[[0,1,0],[1,1,1],[0,1,0]])
    sizes=np.bincount(groups.ravel(),minlength=amount+1)
    indices=np.flatnonzero(sizes>=minimum)
    bodies=np.zeros(groups.shape,dtype=np.uint16)
    data=[]
    for next_id,old in enumerate(indices[indices!=0],1):
        local=groups==old
        bodies[local]=next_id
        measured=values[local]
        variation=float(np.median(measured[np.isfinite(measured)])) if np.isfinite(measured).any() else None
        y,x=np.nonzero(local)
        centre=capture.grid.point(x.mean(),y.mean())
        data.append({"original_joint_group":next_id,"original_cells":int(local.sum()),
                     "actual_area_um2":float(local.sum()*capture.grid.dx*capture.grid.dy),
                     "representative_xy_um":[float(q) for q in centre],"local_ratio_median":variation,
                     "native_bounds_xyxy":[int(x.min()),int(y.min()),int(x.max())+1,int(y.max())+1]})
    return bodies,data


def _estimator(a,b,a_sigma,b_sigma,gain,seen):
    denominator_low=b-gain*b_sigma
    denominator_high=b+gain*b_sigma
    valid=seen&(denominator_low>0)&np.isfinite(denominator_high)
    ratio=np.divide(a,b,out=np.full(a.shape,np.nan),where=valid)
    low=np.divide(np.maximum(0,a-gain*a_sigma),denominator_high,out=np.full(a.shape,np.nan),where=valid)
    high=np.divide(a+gain*a_sigma,denominator_low,out=np.full(a.shape,np.nan),where=valid)
    return ratio,low,high,valid


def cooccurrence(capture,visit,box,options):
    first=key_value(options.get("first_family","cr"),"First physically referenced element")
    later=key_value(options.get("second_family","mn"),"Second physically referenced element")
    if first==later:
        raise InputError("Choose two distinct element families for co-observation.")
    fit=composition.recover(capture,visit,options)
    r_a,a,u_a,v_a=fit.per_dose(first)
    r_b,b,u_b,v_b=fit.per_dose(later)
    support=box.mask(capture.shape)&v_a&v_b
    if np.count_nonzero(support)<4:
        raise InputError("Both elemental families need independently supported bins at the same native sites.")
    quant=float_value(options.get("paired_element_sigma",2.),"Conditional confidence multiple for shared elemental evidence",.1,10.)
    clips=[float_value(options.get("first_confirmed_relative_k",.20),"Minimum first element reference ratio",.00001,10.),
           float_value(options.get("second_confirmed_relative_k",.12),"Minimum second element reference ratio",.00001,10.)]
    first_witness=support&(a-quant*u_a>=clips[0])
    second_witness=support&(b-quant*u_b>=clips[1])
    qualified_both=first_witness&second_witness
    ratios,lo,hi,ratio_support=_estimator(a,b,u_a,u_b,quant,support)
    changed=first_witness&~second_witness
    early_loss=second_witness&~first_witness
    minimum=int_value(options.get("minimum_common_material_cells",7),"Smallest independently observed shared material region",1,10000)
    joined,meta=_regions(qualified_both,ratios,minimum,capture,options)
    disposition={"first_physical_element":first,"second_physical_element":later,
                 "two_family_directly_observed_cells":int(support.sum()),"confirmed_both_elements_cells":int(qualified_both.sum()),
                 "first_element_without_confirmed_second":int(changed.sum()),"second_element_without_confirmed_first":int(early_loss.sum()),
                 "ratio_qualified_when_denominator_separated_from_zero":int(ratio_support.sum()),
                 "independent_element_lower_bounds":clips,"associated_detected_regions":meta,
                 "local_summary": [float(np.median(value[support])) for value in (r_a,r_b)],
                 "ratio_convention":"Relative intensities are separately referenced. The two marginal uncertainties are bounded without assuming an independent peak fit."}
    return Joint(ratios,lo,hi,joined,qualified_both,changed,early_loss,support,ratio_support,disposition)


def coordinate_consistency(native_map, native_support, options):
    box=int_value(options.get("paired_stencil_radius",2),"Local physical component radius in pixels",1,6)
    required=int_value(options.get("minimum_joint_stencil_sites",5),"Minimum actual neighboring observations",2,121)
    from scipy.ndimage import uniform_filter
    population=uniform_filter(native_support.astype(float),size=2*box+1,mode="constant")*(2*box+1)**2
    amplitude=uniform_filter(np.where(native_support,native_map,0.),size=2*box+1,mode="constant")*(2*box+1)**2
    mean=np.divide(amplitude,population,out=np.full(native_map.shape,np.nan),where=population>=required)
    available=(population>=required)&native_support
    return mean,population,available
