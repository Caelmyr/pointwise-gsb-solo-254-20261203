"""Lossless readout and coverage on the original raster and energy axes."""

from dataclasses import dataclass
from io import StringIO
import csv

import numpy as np

from . import energy
from .geometry import Box
from .native import InputError, compact_json,digest,float_value,int_value,npy_bytes,points,zip_bytes


@dataclass(frozen=True)
class Coverage:
    fraction: np.ndarray
    supported_width: np.ndarray
    maximum_gap: np.ndarray
    included: np.ndarray
    qualified: np.ndarray
    facts: dict


def _gap_rows(origins, resolved):
    segments=np.where(origins)[0]
    n=np.zeros(resolved.shape[:-1],dtype=np.int32)
    current=np.zeros_like(n)
    for slot in segments:
        present=resolved[...,slot]
        current=np.where(present,0,current+1)
        n=np.maximum(current,n)
    return n


def window_cover(capture,visit,box,options):
    measured=energy.fit(capture,visit,options)
    plane=capture.active(visit)&box.mask(capture.shape)
    support=capture.point_support(visit)
    low=float_value(options.get("support_energy_low_kev",5.75),"Start of physical energy range",.0,50.)
    high=float_value(options.get("support_energy_high_kev",6.6),"End of physical energy range",low,50.)
    selected=(measured.energy>=low)&(measured.energy<high)
    n=int(selected.sum())
    if not n:
        raise InputError("The physical support window does not intersect measured energy bins.")
    present=support&selected[None,None,:]
    seen=np.sum(present,axis=-1)
    fraction=seen/n
    missing=_gap_rows(selected,present)
    allowed=float_value(options.get("minimum_window_support",.92),"Original coverage required across the nominated energy range",0.,1.)
    qualifies=plane&(fraction>=allowed)
    low_count=int(np.sum(plane&~qualifies))
    qualified=np.count_nonzero(qualifies)
    sources=[]
    for row in range(capture.grid.height):
        valid=plane[row]
        if not valid.any():
            continue
        sources.append(capture.row_clock(visit,row)|{"valid_receiver_cells":int(valid.sum()),
                       "fully_observed_nominated_window":int(np.sum((seen[row]==n)&valid)),
                       "line_window_cells_pass":int(qualifies[row].sum()),
                       "maximum_consecutive_missing_energy_bins":int(missing[row,valid].max())})
    receipts={"nominated_energy_kev":[low,high],"original_channels_in_energy_window":np.flatnonzero(selected).tolist(),
              "number_required_original_channels":n,"registered_observation_visit":capture.visits[visit],
              "fraction_with_native_energy_support_limit":allowed,"locations_with_qualified_energy_support":int(qualified),
              "native_sites_with_window_gap":low_count,"original_row_coverage":sources,
              "basis":"Dense bins retain their actual acquisition mask; no zero count is supplied for a missing bin."}
    return Coverage(fraction,seen.astype(float)*measured.gain,missing.astype(float)*measured.gain,plane,qualifies,receipts)


def native_window(capture,visit,coordinates, radius, lo,hi):
    x,y=points(coordinates,capture.shape)
    radius=int_value(radius,"Original count raster radius",1,28)
    start=int_value(lo,"First original energy bin",0,capture.channels-1)
    stop=int_value(hi,"Last exclusive energy bin",start+1,capture.channels)
    crop=Box(max(0,x-radius),max(0,y-radius),min(capture.grid.width,x+radius+1),min(capture.grid.height,y+radius+1))
    stack=crop.slices()
    counts,valid=capture.raw(visit)
    channel=slice(start,stop)
    data={
        "original-counts.npy":npy_bytes(counts[(*stack,channel)]),
        "original-support.npy":npy_bytes(valid[(*stack,channel)]),
        "collected-dose.npy":npy_bytes(capture.array("dose_pc")[visit][stack]),
        "registered-live-time.npy":npy_bytes(capture.array("live_ms")[visit][stack]),
        "recorded-coincidences.npy":npy_bytes(capture.array("paired_events")[visit][stack]),
        "nominal-energy-kev.npy":npy_bytes(capture.detector.nominal(capture.channels)[channel]),
        "row-clock.npy":npy_bytes(capture.array("row_time_s")[visit,crop.top:crop.bottom]),
    }
    manifest={"format":"elementraster-original-window/1","bounds_native_xyxy":crop.as_list(),
              "independent_original":capture.input_hash,"source_visit":capture.visits[visit],
              "energy_bins":[start,stop],"original_pixel_pitch_um":[capture.grid.dx,capture.grid.dy],
              "files":{key:{"size":len(content),"sha256":digest(content)} for key,content in data.items()}}
    return zip_bytes(data|{"manifest.json":compact_json(manifest)})


def point_csv(capture,visit,position,calibrated=False):
    x,y=points(position,capture.shape)
    original,seen=capture.raw(visit)
    if calibrated:
        axis=energy.fit(capture,visit,{}).energy
    else:
        axis=capture.detector.nominal(capture.channels)
    writer_buffer=StringIO()
    write=csv.writer(writer_buffer,lineterminator="\n")
    position=capture.grid.point(x,y)
    write.writerow(["original_bin","energy_kev","original_counts","observed","physical_x_um","physical_y_um",
                    "original_row_time_s","independent_acquired_charge_pc"])
    row=capture.row_clock(visit,y)["recorded_row_time_s"]
    dose=capture.array("dose_pc")[visit,y,x]
    for j,(v,present,count) in enumerate(zip(axis,seen[y,x],original[y,x])):
        write.writerow([j,float(v),int(count) if present else "",bool(present),*position,row,float(dose)])
    return writer_buffer.getvalue().encode("utf-8")


def telemetry_csv(capture):
    out=StringIO()
    writer=csv.writer(out,lineterminator="\n")
    writer.writerow(["visit","row","column","physical_x_um","physical_y_um","native_live_ms","original_acquisition_ms",
                     "measured_dose_pc","independent_raw_triggers","accepted_events","recorded_coincident_events","original_support"])
    for visit,label in enumerate(capture.visits):
        source=capture.active(visit)
        fields=("live_ms","real_ms","dose_pc","input_events","accepted_events","paired_events")
        for row,column in np.ndindex(capture.shape):
            observed=bool(source[row,column])
            sample=[capture.array(name)[visit,row,column].item() for name in fields] if observed else [""]*len(fields)
            writer.writerow([label,row,column,*capture.grid.point(column,row),*sample,observed])
    return out.getvalue().encode("utf-8")
