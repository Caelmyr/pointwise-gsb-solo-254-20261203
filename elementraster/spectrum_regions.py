"""Pool actual energy bins over physical areas and distinguish localized evidence."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt

from . import composition, energy, quantification
from .native import InputError,float_value,int_value,key_value,object_value,points,sequence


@dataclass(frozen=True)
class Pooled:
    bins: np.ndarray
    counts: np.ndarray
    dose: np.ndarray
    rate: np.ndarray
    sigma: np.ndarray
    actual_sites: np.ndarray
    maximum_native_rate: np.ndarray
    raw_qualified: np.ndarray
    facts: dict


def _cover(capture, visit, physical):
    raw,valid=capture.raw(visit)
    joined=valid&physical[...,None]
    accepted=np.sum(np.where(joined,raw,0),axis=(0,1),dtype=np.uint64)
    spatial=np.sum(joined,axis=(0,1))
    dose=capture.array("dose_pc")[visit]
    measured=np.sum(np.where(joined,dose[...,None],0),axis=(0,1))
    return raw,joined,accepted,spatial,measured


def pool(capture, visit, box, options):
    area=box.mask(capture.shape)
    scale=energy.fit(capture,visit,options)
    cube,keep,original,count,charge=_cover(capture,visit,area)
    minimum=int_value(options.get("minimum_pooled_sites",min(8,box.pixel_count)),"Minimum physically measured spectrum pixels",1,box.pixel_count)
    enough=(count>=minimum)&(charge>0)
    if not np.any(enough):
        raise InputError("This region lacks any energy window with adequate original measurements.")
    unit=np.divide(original,charge,out=np.full(charge.shape,np.nan),where=enough)
    uncertainty=np.divide(np.sqrt(original),charge,out=np.full(charge.shape,np.nan),where=enough)
    single=cube/capture.array("dose_pc")[visit][...,None].clip(min=.0001)
    maximum=np.max(np.where(keep,single,-np.inf),axis=(0,1))
    max_rate=np.where(enough,maximum,np.nan)
    sum_joint=np.count_nonzero(keep,axis=-1)
    output=[]
    for n,e in enumerate(scale.energy):
        output.append({"original_energy_bin":n,"energy_kev":float(e),"actual_spatial_sites":int(count[n]),
                       "summed_native_counts":int(original[n]),"actually_seen_collected_charge_pc":float(charge[n]),
                       "per_dose_spectrum":float(unit[n]) if enough[n] else None,
                       "conditional_per_dose_sigma":float(uncertainty[n]) if enough[n] else None,
                       "strongest_local_raw_spectrum_per_dose":float(max_rate[n]) if enough[n] else None})
    local=points(options.get("point",[capture.grid.width//2,capture.grid.height//2]),capture.shape)
    charge_nonzero=charge[count>0]
    report={"valid_pooled_energy_bins":int(enough.sum()),"required_native_pixel_count":minimum,"declared_region":box.as_list(),
            "native_summed_and_maximal_spectrum":output,
            "independently_observed_charge_range_across_bins_pc":[float(charge_nonzero.min()),float(charge_nonzero.max())],
            "picked_cell":list(local),"source_aggregation_basis":"Each energy bin uses the sum of counts and only the dose of cells whose original bin is actually observed."}
    return Pooled(scale.energy,original,charge,unit,uncertainty,count,max_rate,sum_joint,report)


@dataclass(frozen=True)
class Areas:
    passed: np.ndarray
    failed: np.ndarray
    possible: np.ndarray
    missing: np.ndarray
    extent: np.ndarray
    strongest: np.ndarray
    record: dict


def _regions(capture,box,options):
    raw=options.get("regions",[{"name":"current-window","bbox":box.as_list()}])
    known=sequence(raw,"Physical element regions",1,10)
    from .geometry import Box
    holder=[]
    names=set()
    for item in known:
        spec=object_value(item,"Physical material region")
        label=key_value(spec.get("name"),"Physical region identifier")
        if label in names:
            raise InputError("Physical element region labels must be distinct.")
        names.add(label)
        roi=Box.parse(spec.get("bbox"),capture.shape)
        flags=roi.mask(capture.shape)&box.mask(capture.shape)
        if np.count_nonzero(flags)<4:
            raise InputError("Each physical region needs at least four sampled cells inside the working image.")
        level=float_value(spec.get("minimum_k_ratio",.18),"Per-cell reference k-ratio lower limit",.0,10.)
        agreement=float_value(spec.get("minimum_area_fraction",.70),"Required physical fraction above the local threshold",.0,1.)
        holder.append((label,roi,flags,level,agreement))
    return holder


def qualified_areas(capture, visit, box, options):
    element=quantification.select(capture,options,"ti")
    view=composition.recover(capture,visit,options)
    _,ratio,sig,known=view.per_dose(element)
    requested=_regions(capture,box,options)
    scatter=float_value(options.get("region_quantification_sigma",2.),"Conditional local ratio width multiplier",.0,10.)
    lower=ratio-sig*scatter
    upper=ratio+sig*scatter
    masks=[np.zeros(capture.shape,dtype=bool) for _ in range(5)]
    records=[]
    for name,original,extent,level,agreement in requested:
        watched=extent&known
        proven=watched&(lower>=level)
        disproven=watched&(upper<level)
        undecided=watched&~(proven|disproven)
        absent=extent&~known
        populations=np.array([proven.sum(),disproven.sum(),undecided.sum(),absent.sum()])
        candidate = int(extent.sum()-disproven.sum())
        low=float(proven.sum()/extent.sum())
        high=float(candidate/extent.sum())
        choice="proved" if low>=agreement else "excluded" if high<agreement else "uncertain"
        height_interval=distance_transform_edt(np.pad(watched,1))[1:-1,1:-1]
        maximum_support=float(height_interval.max())
        field=capture.grid.dx*capture.grid.dy
        row={"region_id":name,"original_boxes":original.as_list(),"physical_cell_area_um2":field,
             "region_proved_and_possible_area_um2":[float(proven.sum()*field),float(candidate*field)],
             "possible_fraction_bounds":[low,high],"number_missing_original_element_bins":int(absent.sum()),
             "count_by_proof_state":populations.tolist(),"required_reference_k_ratio":level,
             "actual_core_support_clearance_px":maximum_support,"required_physical_fraction":agreement,"decision":choice}
        records.append(row)
        for overall,mask in zip(masks,(proven,disproven,undecided,absent,extent)):
            overall|=mask
    return Areas(*masks,upper,{"selected_element":element,"reference_condition_sigma_multiple":scatter,
                      "native_area_qualifications":records,"basis":"Bounds count definite measured physical area in the lower limit and include unknown area only in the possible upper limit."})
