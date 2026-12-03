"""Strict native electron-excited elemental count-spectrum acquisitions."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
import math
import re
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile, ZipInfo

import numpy as np
from numpy.lib import format as npformat

VERSION = "elementraster-observation/1"
MAX_ZIP = 32 * 1024**2
MAX_EXPANDED = 64 * 1024**2
MAX_CELLS = 24_000_000
KEY = re.compile(r"^[a-z][a-z0-9_-]{0,39}$")


class InputError(ValueError):
    """The caller can correct the input and try again."""


def object_value(value, label):
    if not isinstance(value, dict):
        raise InputError(f"{label} must be an object.")
    return value


def string_value(value, label, length=100):
    if not isinstance(value, str) or not value.strip():
        raise InputError(f"{label} is required.")
    cleaned = value.strip()
    if len(cleaned) > length or any(ord(ch) < 32 for ch in cleaned):
        raise InputError(f"{label} contains unsupported characters or is too long.")
    return cleaned


def key_value(value, label):
    text = string_value(value, label, 40)
    if not KEY.fullmatch(text):
        raise InputError(f"{label} must use lowercase letters, numbers, hyphens or underscores.")
    return text


def float_value(value, label, minimum, maximum):
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        raise InputError(f"{label} needs a numeric value.")
    if not minimum <= value <= maximum or not math.isfinite(value):
        raise InputError(f"{label} must be between {minimum} and {maximum}.")
    return float(value)


def int_value(value, label, minimum, maximum):
    if isinstance(value, bool) or not isinstance(value, int):
        raise InputError(f"{label} needs a whole number.")
    if not minimum <= value <= maximum:
        raise InputError(f"{label} must be between {minimum} and {maximum}.")
    return value


def points(value, shape, label="Point"):
    if not isinstance(value, list) or len(value) != 2:
        raise InputError(f"{label} needs column and row coordinates.")
    height, width = shape
    return (int_value(value[0], f"{label} column", 0, width - 1),
            int_value(value[1], f"{label} row", 0, height - 1))


def digest(data):
    return sha256(data).hexdigest()


def _json_scalar(element):
    if isinstance(element,np.generic):
        return element.item()
    raise TypeError(f"Unsupported JSON summary value {type(element).__name__}.")


def compact_json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False,default=_json_scalar).encode("utf-8")


def _reject_constant(name):
    raise InputError(f"A metadata number may not use {name}.")


def _unique_keys(items):
    record = {}
    for name, value in items:
        if name in record:
            raise InputError(f"Metadata repeats the key {name}.")
        record[name] = value
    return record


def read_json(data):
    try:
        return json.loads(data, parse_constant=_reject_constant, object_pairs_hook=_unique_keys)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise InputError("Metadata must contain valid UTF-8 JSON.") from exc


def zip_bytes(files):
    output = BytesIO()
    with ZipFile(output, mode="w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for path, payload in sorted(files.items()):
            member = ZipInfo(path, date_time=(2020, 1, 1, 0, 0, 0))
            member.compress_type = ZIP_DEFLATED
            member.external_attr = 0o100644 << 16
            archive.writestr(member, payload, compresslevel=6)
    return output.getvalue()


def npy_bytes(array):
    target=BytesIO()
    np.save(target,np.ascontiguousarray(array),allow_pickle=False)
    return target.getvalue()


def read_numerical(payload,label,cell_cap=MAX_CELLS):
    stream=BytesIO(payload)
    try:
        if npformat.read_magic(stream)!=(1,0):
            raise InputError(f"{label} needs NPY version 1.")
        shape,fortran,data_type=npformat.read_array_header_1_0(stream,max_header_size=4096)
    except InputError:
        raise
    except (ValueError,EOFError) as exc:
        raise InputError(f"{label} is not a valid numerical array.") from exc
    if not 1<=len(shape)<=4 or any(size<1 for size in shape):
        raise InputError(f"{label} uses an invalid numerical shape.")
    size=math.prod(shape)
    if data_type.kind not in "biuf" or data_type.itemsize not in (1,2,4,8) or fortran or size>cell_cap:
        raise InputError(f"{label} exceeds the supported numerical representation.")
    if size*data_type.itemsize!=len(payload)-stream.tell():
        raise InputError(f"The byte count of {label} differs from its declared extent.")
    return np.frombuffer(payload,dtype=data_type,offset=stream.tell()).reshape(shape)


FIELDS = frozenset({
    "counts","support","bin_support","live_ms","real_ms","dose_pc","input_events","accepted_events","paired_events",
    "topography","topography_support","row_time_s","calibration_counts","calibration_support","calibration_keV",
    "reference_counts","reference_support","reference_dose_pc","reference_fraction",
    "escape_counts","escape_support","blank_counts","blank_support",
})
MAX_GRID=180
MAX_BINS=2048
MAX_VISITS=10
MAX_ACCEPTED=4_294_967_295
PROVENANCE=frozenset({"procedural-inert","spectrometer-export"})


def sequence(value,label,minimum,maximum):
    if not isinstance(value,list) or not minimum<=len(value)<=maximum:
        raise InputError(f"{label} needs {minimum}–{maximum} entries.")
    return value


def _names(values,label,count):
    output=tuple(key_value(one,label) for one in sequence(values,label,count,count))
    if len(set(output))!=len(output):
        raise InputError(f"{label} entries must be distinct.")
    return output


@dataclass(frozen=True)
class Grid:
    width: int
    height: int
    dx: float
    dy: float
    x0: float
    y0: float
    datum: str

    @classmethod
    def load(cls, data, width, height):
        record=object_value(data,"Physical image grid")
        pitch=sequence(record.get("pitch_um"),"Physical image pitch",2,2)
        start=sequence(record.get("origin_um"),"Physical image origin",2,2)
        step=[float_value(value,"Pixel interval in µm",.00001,1e6) for value in pitch]
        shift=[float_value(value,"Pixel centre in µm",-1e8,1e8) for value in start]
        return cls(width,height,*step,*shift,key_value(record.get("datum"),"Spatial datum"))

    def point(self,column,row):
        return self.x0+self.dx*column,self.y0+self.dy*row

    def public(self):
        return {"width":self.width,"height":self.height,"pitch_um":[self.dx,self.dy],
                "origin_um":[self.x0,self.y0],"datum":self.datum,
                "convention":"Origin is the physical centre of the first original cell."}


@dataclass(frozen=True)
class Detector:
    name: str
    nominal_intercept: float
    nominal_gain: float
    processing_family: str
    silicon_escape_kev: float

    @classmethod
    def read(cls, item):
        row=object_value(item,"EDS detector description")
        return cls(key_value(row.get("id"),"Detector ID"),
                   float_value(row.get("nominal_intercept_kev"),"Nominal energy offset",-.5,10.),
                   float_value(row.get("nominal_gain_kev_per_bin"),"Nominal energy gain",.001,.4),
                   key_value(row.get("processing_family"),"Pulse processor mode"),
                   float_value(row.get("silicon_escape_kev"),"Detector Si escape energy",1.6,1.9))

    def nominal(self, count):
        return self.nominal_intercept+self.nominal_gain*np.arange(count)

    def public(self):
        return {"id":self.name,"nominal_intercept_kev":self.nominal_intercept,
                "nominal_gain_kev_per_bin":self.nominal_gain,"processing_family":self.processing_family,
                "silicon_escape_kev":self.silicon_escape_kev}


@dataclass(frozen=True)
class Capture:
    header: dict
    fields: dict
    input_hash: str
    grid: Grid
    detector: Detector
    visits: tuple[str,...]
    reference_elements: tuple[str,...]
    standard_labels: tuple[str,...]
    held_index: int
    title: str
    specimen: str

    @property
    def shape(self):
        return self.grid.height,self.grid.width

    @property
    def channels(self):
        return self.fields["counts"].shape[-1]

    @property
    def count(self):
        return len(self.visits)

    def array(self, name):
        return self.fields.get(name)

    def visit(self,value=None):
        if value is None:
            return 0
        if isinstance(value,str) and value in self.visits:
            return self.visits.index(value)
        return int_value(value,"Observation visit index",0,self.count-1)

    def beam_kev(self,visit):
        return float(self.header["beam_kev"][visit])

    def active(self,visit):
        return self.fields["support"][visit]& (self.fields["dose_pc"][visit]>0)

    def point_support(self,visit):
        return self.active(visit)[...,None] & self.fields["bin_support"][visit]

    def raw(self,visit):
        return self.fields["counts"][visit],self.point_support(visit)

    def frame(self,index,family="counts",low=None,high=None):
        if family=="height":
            return self.fields["topography"],self.fields["topography_support"]
        if family=="dose":
            return self.fields["dose_pc"][index],self.active(index)
        if family=="live":
            return self.fields["live_ms"][index],self.active(index)
        counts,mask=self.raw(index)
        if family=="accepted":
            return self.fields["accepted_events"][index],self.active(index)
        if family!="counts":
            raise InputError("Choose counts, measured dose, live time, accepted events or height.")
        lo=0 if low is None else int_value(low,"First original channel",0,self.channels-1)
        hi=self.channels if high is None else int_value(high,"Last exclusive energy channel",lo+1,self.channels)
        shown=counts[...,lo:hi]
        observed=mask[...,lo:hi]
        return np.sum(np.where(observed,shown,0),axis=-1),np.any(observed,axis=-1)

    def public(self):
        return {"title":self.title,"specimen":self.specimen,"source_sha256":self.input_hash,
                "provenance":self.header["provenance"],"source_note":self.header["description"],
                "physical_grid":self.grid.public(),"detector":self.detector.public(),"visits":list(self.visits),
                "beam_energy_kev":self.header["beam_kev"],"energy_bins":self.channels,
                "reference_elements":list(self.reference_elements),"calibration_standard_ids":list(self.standard_labels),
                "withheld_calibration_standard":self.standard_labels[self.held_index]}

    def row_clock(self,visit,row):
        return {"visit":self.visits[visit],"recorded_row_time_s":float(self.fields["row_time_s"][visit,row]),
                "row":row,"scan_direction":self.header["scan_direction"][visit]}


def _field(arrays,name,shape,kinds,lim=None):
    value=arrays[name]
    if value.shape!=shape or value.dtype.kind not in kinds:
        raise InputError(f"Original array {name} must have shape {shape} and the documented numerical type.")
    if value.dtype.kind=="f" and not np.all(np.isfinite(value)):
        raise InputError(f"Original array {name} contains a nonfinite value.")
    if lim is not None:
        start,end=lim
        if np.any(value<start) or np.any(value>end):
            raise InputError(f"Original array {name} violates its physical range.")
    value.flags.writeable=False
    return value


def _acquisition_arrays(header, fields, visit, height, width, channels):
    sites=(visit,height,width)
    seen=_field(fields,"support",sites,"b")
    _field(fields,"bin_support",(*sites,channels),"b")
    live=_field(fields,"live_ms",sites,"f",(0,1e7))
    real=_field(fields,"real_ms",sites,"f",(0,1e7))
    charge=_field(fields,"dose_pc",sites,"f",(0,1e7))
    if np.any(seen&((live<=0)|(real<live)|(charge<=0))):
        raise InputError("A measured site needs positive live time and dose with sufficient real time.")
    incoming=_field(fields,"input_events",sites,"u",(0,MAX_ACCEPTED))
    accepted=_field(fields,"accepted_events",sites,"u",(0,MAX_ACCEPTED))
    coincident=_field(fields,"paired_events",sites,"u",(0,MAX_ACCEPTED))
    included=fields["counts"].sum(axis=-1,dtype=np.uint64)
    if np.any(seen&((incoming<accepted)|(accepted<included)|(coincident>accepted))):
        raise InputError("Recorded trigger totals cannot account for the original spectrum or coincidence events.")
    _field(fields,"topography",(height,width),"f",(-1e5,1e5))
    _field(fields,"topography_support",(height,width),"b")
    direction=sequence(header.get("scan_direction"),"Visit travel labels",visit,visit)
    timing=_field(fields,"row_time_s",(visit,height),"f",(0,1e7))
    for label,clock in zip(direction,timing):
        if label not in ("forward","reverse"):
            raise InputError("Each visit travel label must be forward or reverse.")
        delta=np.diff(clock) if label=="forward" else -np.diff(clock)
        if np.any(delta<=0):
            raise InputError("A recorded row clock conflicts with the visit travel label.")


def _references(header,fields,visits,bins):
    expected=fields["calibration_keV"]
    if expected.ndim!=1 or not 4<=len(expected)<=14:
        raise InputError("Provide 4–14 independent certified energy standards.")
    anchors=len(expected)
    _field(fields,"calibration_keV",(anchors,),"f",(.20,50))
    if np.any(np.diff(expected)<=0):
        raise InputError("Energy certificate values must be strictly ordered.")
    labels=_names(header.get("standards"),"Energy standard",anchors)
    held=key_value(header.get("held_standard"),"Withheld energy standard")
    if held not in labels:
        raise InputError("The withheld energy standard label needs an original observation.")
    _field(fields,"calibration_counts",(visits,anchors,bins),"u",(0,MAX_ACCEPTED))
    _field(fields,"calibration_support",(visits,anchors,bins),"b")
    panel=fields["reference_counts"]
    if panel.ndim!=3 or not 3<=panel.shape[1]<=12:
        raise InputError("Provide 3–12 separately recorded elemental standard spectra.")
    elements=panel.shape[1]
    element_names=_names(header.get("element_refs"),"Element standard label",elements)
    shape=(visits,elements,bins)
    _field(fields,"reference_counts",shape,"u",(0,MAX_ACCEPTED))
    _field(fields,"reference_support",shape,"b")
    _field(fields,"reference_fraction",(elements,),"f",(.01,1.))
    _field(fields,"reference_dose_pc",(visits,elements),"f",(.001,1e8))
    _field(fields,"escape_counts",(visits,bins),"u",(0,MAX_ACCEPTED))
    _field(fields,"escape_support",(visits,bins),"b")
    _field(fields,"blank_counts",(visits,bins),"u",(0,MAX_ACCEPTED))
    _field(fields,"blank_support",(visits,bins),"b")
    return labels,labels.index(held),element_names


def validate(header, fields, payload):
    if header.get("format")!=VERSION or set(fields)!=FIELDS:
        raise InputError("The original acquisition format or required array set is incomplete.")
    title=string_value(header.get("title"),"Observation title")
    specimen=key_value(header.get("specimen"),"Physical specimen ID")
    string_value(header.get("description"),"Observation provenance description",420)
    if header.get("provenance") not in PROVENANCE:
        raise InputError("Declare the original observation as procedural or instrument export.")
    counts=fields["counts"]
    if counts.ndim!=4:
        raise InputError("Original counts are indexed by visit, row, column and energy channel.")
    visit,height,width,channels=counts.shape
    if not 1<=visit<=MAX_VISITS or not 64<=channels<=MAX_BINS or any(not 8<=v<=MAX_GRID for v in (height,width)):
        raise InputError("Original raster or energy axes exceed the supported dimensions.")
    _field(fields,"counts",counts.shape,"u",(0,MAX_ACCEPTED))
    acquired=_names(header.get("visits"),"Visit label",visit)
    beam=sequence(header.get("beam_kev"),"Recorded beam energy",visit,visit)
    for value in beam:
        float_value(value,"Recorded beam energy",1.,50.)
    detector=Detector.read(header.get("detector"))
    grid=Grid.load(header.get("grid"),width,height)
    _acquisition_arrays(header,fields,visit,height,width,channels)
    standards,held,elements=_references(header,fields,visit,channels)
    return Capture(header,fields,digest(payload),grid,detector,acquired,elements,standards,held,title,specimen)


def parse_capture(payload):
    if not isinstance(payload,bytes) or not payload or len(payload)>MAX_ZIP:
        raise InputError("Choose a native element-count ZIP of at most 32 MiB.")
    try:
        with ZipFile(BytesIO(payload),mode="r") as archive:
            contents=archive.infolist()
            paths=archive.namelist()
            expected={"observation.json"}|{f"native/{name}.npy" for name in FIELDS}
            if set(paths)!=expected or len(paths)!=len(expected) or any(data.is_dir() or data.flag_bits&1 for data in contents):
                raise InputError("The native observation ZIP has repeated, unsupported or missing members.")
            if sum(data.file_size for data in contents)>MAX_EXPANDED or archive.getinfo("observation.json").file_size>28000:
                raise InputError("The expanded acquisition exceeds the native size budget.")
            header=object_value(read_json(archive.read("observation.json")),"Observation manifest")
            arrays={name:read_numerical(archive.read(f"native/{name}.npy"),name) for name in FIELDS}
    except (BadZipFile,OSError,RuntimeError,NotImplementedError) as error:
        raise InputError("The original spectrum-count package cannot be read.") from error
    return validate(header,arrays,payload)


def build_capture(header, fields):
    info={"format":VERSION}|header
    members={"observation.json":compact_json(info)}
    members.update({f"native/{name}.npy":npy_bytes(value) for name,value in fields.items()})
    return zip_bytes(members)
