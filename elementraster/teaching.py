"""Explicitly simulated native EDS acquisitions of inert coupons and detector controls."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .native import InputError, build_capture
from .physics import LINES, broadening, continuum, family_response, gaussian_line, projected_pair, unit_sum

HEIGHT,WIDTH,CHANNELS=36,48,320
Y,X=np.indices((HEIGHT,WIDTH),dtype=float)
ELEMENTS=tuple(LINES)
ENERGY_CERTIFICATES=np.array([1.4867,1.740,3.3139,4.5108,5.4148,6.4040,7.0580])
LABELS=("al-alpha","silicon-alpha","potassium-alpha","titanium-alpha","chromium-alpha","iron-alpha","iron-beta")
ESCAPE_KEV=1.7400


@dataclass(frozen=True)
class Fixture:
    key: str
    title: str
    seed: int
    specimen: str
    mode: str
    shift: tuple[int,int]=(0,0)
    offset: float=.0
    gain: float=1.
    escape_fraction: float=.023
    extra_dose: bool=False


FIXTURES={x.key:x for x in (
    Fixture("alloy-coupon","Alloy coupon · mixed Cr, Mn and Fe",187,"alloy-a","alloy"),
    Fixture("alloy-return","Alloy coupon · separately recorded return",421,"alloy-a","alloy",(3,-2),offset=.026,gain=1.004),
    Fixture("rare-island","Feldspar surrogate · localized potassium",703,"feldspar-a","rare"),
    Fixture("rare-return","Feldspar surrogate · independently recorded inclusion",799,"feldspar-a","rare",(1,0),offset=-.017),
    Fixture("pileup-panel","Silicate laminate · independent high and low event rates",357,"silicate-a","pileup"),
    Fixture("pileup-repeat","Silicate laminate · fast renewed acquisition",433,"silicate-a","pileup",(0,0),offset=.031),
    Fixture("escape-foil","Iron teaching foil · Si-escape scan",941,"foil-a","escape",escape_fraction=.064),
    Fixture("escape-return","Iron teaching foil · new independent detector control",947,"foil-a","escape",escape_fraction=.025),
    Fixture("energy-drift","Same alloy · independent drift standards",617,"alloy-a","alloy",offset=.072,gain=1.023),
    Fixture("dose-thin","Thin inert reference · variable recorded dose",653,"dose-a","thin",extra_dose=True),
)}


def samples():
    return [{"id":row.key,"title":row.title} for row in FIXTURES.values()]


def _energy(book,visit):
    offset=.18+book.offset+visit*.018
    gain=.0255*book.gain*(1+visit*.003)
    return offset+gain*np.arange(CHANNELS)


def _coordinates(book):
    return X+book.shift[0],Y+book.shift[1]


def _layout(book):
    columns,rows=_coordinates(book)
    phase1=((columns-16)/9)**2+((rows-13)/8)**2<1
    contact=(columns>=27)&(columns<=40)&(rows>=16)&(rows<=28)
    rare=(columns-33)**2+(rows-14)**2<8
    relief=.15*np.sin(columns/5)+.15*np.cos(rows/7)+.56*contact
    return phase1,contact,rare,relief


def _amplitude(book):
    a,b,rare,_=_layout(book)
    shape=(HEIGHT,WIDTH)
    if book.mode=="alloy":
        candidates=(6+7*a,10+0*a,0*a,5+17*b,42+14*a,7+22*a,31+20*b)
    elif book.mode=="rare":
        candidates=(19+1*a,33+2*a,1.2+24*rare,.1*a,.6*a,.1*a,6+2*b)
    elif book.mode=="pileup":
        candidates=(58+21*a,69+10*b,0*a,1+2*b,2+0*a,0*a,1+0*b)
    elif book.mode=="escape":
        candidates=(5+0*a,2+0*a,0*a,.35+0*b,1+0*a,0*a,104+38*b)
    else:
        candidates=(36+13*a,22+0*b,4+12*b,1.3+0*a,0*a,0*a,8+18*a)
    return np.broadcast_to(np.stack(candidates,axis=-1),(*shape,len(ELEMENTS))).astype(float)


def _native_beam(book,visit,rng):
    columns,rows=_coordinates(book)
    dwell=8.2+1.1*np.sin(columns/11)+.9*np.cos(rows/8)
    if book.extra_dose:
        dwell*=np.clip(.2+columns/WIDTH,.2,1.2)
    phase=(columns+rows)%5
    nominal=1.06+np.where(phase==1,.09,0.)+rng.normal(0,.006,dwell.shape)
    fraction=.87 if visit==0 else .94
    presented=dwell/np.maximum(fraction-rng.uniform(0,.06,dwell.shape),.75)
    response=(1.5 if book.mode=="pileup" and visit==0 else .82 if book.mode=="pileup" else 1.0)
    dose=nominal*dwell*response
    return dwell,presented,dose


def _spectral_components(book,visit,dose):
    energy=_energy(book,visit)
    components=[]
    for item in LINES.values():
        major,escaped=family_response(energy,item,.036,.00030,ESCAPE_KEV,book.escape_fraction)
        components.append(major+escaped)
    amount=_amplitude(book)
    spectrum=amount@np.stack(components,axis=0)
    background=7.4*unit_sum(continuum(energy,12.))
    return spectrum*dose[...,None]+background[None,None,:]*dose[...,None]


def _counts(book,visit,rng):
    live,real,dose=_native_beam(book,visit,rng)
    true_spectrum=_spectral_components(book,visit,dose)
    energy=_energy(book,visit)
    rate=np.sum(true_spectrum,axis=-1)/np.maximum(live,1)
    if book.mode=="pileup":
        pile_fraction=np.clip(.0012*rate*(1.2 if visit==0 else .16),.003,.19)
    else:
        pile_fraction=np.clip(.00038*rate*(.74 if visit==0 else .36),.001,.10)
    coincidence=np.sum(true_spectrum,axis=-1)*pile_fraction
    after=projected_pair(unit_sum(true_spectrum),energy)*coincidence[...,None]
    forecast=true_spectrum*(1-2*pile_fraction[...,None])+after
    sampled=rng.poisson(forecast).astype(np.uint32)
    accepted=sampled.sum(axis=-1,dtype=np.uint32)+rng.integers(5,15,size=live.shape,dtype=np.uint32)
    lost=np.maximum(np.round(accepted*(1-live/real)).astype(np.uint32),1)
    coincidence_count=np.minimum(rng.poisson(coincidence).astype(np.uint32),accepted)
    supported=np.ones((HEIGHT,WIDTH),dtype=bool)
    supported[3:6,9:11]=False
    if book.key.endswith("return") or visit==1:
        supported[-5:,-4:]=False
    whole=np.ones(sampled.shape,dtype=bool)
    whole[9:15,20:23,134:149]=False
    if book.key=="energy-drift":
        whole[4:14,31:38,222:232]=False
    return sampled,supported,whole,live,real,dose,accepted+lost,accepted,coincidence_count


def _standards(book,visit,rng):
    energy=_energy(book,visit)
    calibration=np.stack([rng.poisson(36000*gaussian_line(energy,actual,broadening(actual,.036,.0003))+.05)
                          for actual in ENERGY_CERTIFICATES]).astype(np.uint32)
    supports=np.ones(calibration.shape,dtype=bool)
    supports[2,-12:]=False
    reference=[]
    dose=[]
    for i,kind in enumerate(LINES.values()):
        fluence=315.+8*i
        major,escaped=family_response(energy,kind,.036,.0003,ESCAPE_KEV,book.escape_fraction)
        anchors=(110+9*i)*fluence*(major+escaped)
        underlying=(25+3*i)*fluence*unit_sum(continuum(energy,12.))
        reference.append(rng.poisson(anchors+underlying))
        dose.append(fluence)
    reference=np.array(reference,dtype=np.uint32)
    calibration_mask=np.ones(reference.shape,dtype=bool)
    calibration_mask[0,-15:]=False
    background_shape=unit_sum(continuum(energy,12.)+continuum(energy,12.,mode=1)*.25)
    blank=rng.poisson(24000*background_shape).astype(np.uint32)
    blank_valid=np.ones(energy.shape,dtype=bool)
    prepared,artifact=family_response(energy,LINES["fe"],.036,.0003,ESCAPE_KEV,book.escape_fraction)
    escape=rng.poisson(36500*(prepared+artifact)+5*background_shape).astype(np.uint32)
    escape_mask=np.ones(energy.shape,dtype=bool)
    return calibration,supports,reference,calibration_mask,np.array(dose),escape,escape_mask,blank,blank_valid


@lru_cache(maxsize=3)
def observation(identity):
    first=FIXTURES.get(identity)
    if first is None:
        raise InputError("Choose a valid archived teaching acquisition.")
    rng=np.random.default_rng(first.seed)
    waves=[_counts(first,visit,rng) for visit in range(2)]
    proofs=[_standards(first,visit,rng) for visit in range(2)]
    detector={
        "id":"sdd-training-a","nominal_intercept_kev":.18,"nominal_gain_kev_per_bin":.0255,
        "processing_family":"silicon-demo","silicon_escape_kev":ESCAPE_KEV,
    }
    spatial={"pitch_um":[.24,.24],"origin_um":[v*.24 for v in first.shift],"datum":"teaching-stage"}
    meta={"title":first.title,"specimen":first.specimen,"provenance":"procedural-inert",
          "description":"Independently sampled program-generated electron-excited count rasters, stage relief, energy references, rate telemetry and detector controls of inert coupons.",
          "visits":["observed","quiet"],"beam_kev":[12.,12.],"standards":list(LABELS),
          "held_standard":"iron-beta","element_refs":list(ELEMENTS),"detector":detector,
          "scan_direction":["forward","reverse"],"grid":spatial}
    names=("counts","support","bin_support","live_ms","real_ms","dose_pc","input_events","accepted_events","paired_events")
    standards=("calibration_counts","calibration_support","reference_counts","reference_support","reference_dose_pc",
               "escape_counts","escape_support","blank_counts","blank_support")
    fields={name:np.stack(rows) for name,rows in zip(names,waves_by_column(waves))}
    fields.update({name:np.stack(rows) for name,rows in zip(standards,waves_by_column(proofs))})
    *_,physical=_layout(first)
    fields["topography"]=physical+rng.normal(0,.003,physical.shape)
    height_kept=np.ones(physical.shape,dtype=bool)
    height_kept[5:8,22:28]=False
    fields["topography_support"]=height_kept
    fields["row_time_s"]=np.stack([np.arange(HEIGHT)*1.08,75+np.arange(HEIGHT)[::-1]*1.27])
    fields["calibration_keV"]=ENERGY_CERTIFICATES
    fields["reference_fraction"]=np.array([1.,1.,.72,1.,.9,.87,.95])
    return build_capture(meta,fields)


def waves_by_column(rows):
    return zip(*rows,strict=True)
