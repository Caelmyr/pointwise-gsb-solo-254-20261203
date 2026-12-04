"""Local measurement application for electron-excited native spectrum images."""

from functools import lru_cache
from io import BytesIO
import os
from pathlib import Path
import re

from flask import Flask,Response,jsonify,request,send_file,send_from_directory
from werkzeug.exceptions import BadRequest,RequestEntityTooLarge

from . import display, exchange, inspection, operations, readout, reporting, source_support, teaching
from .native import (InputError, MAX_ZIP, compact_json, float_value,
                     int_value, key_value, npy_bytes, object_value, parse_capture, points)
from .readout_store import OrderArchive
from .storage import Library, LibraryError, MissingRecord

STATIC = Path(__file__).resolve().parent.parent/"static"
CAPTURE = re.compile(r"^cap-[a-f0-9]{28}$")
RESULT = re.compile(r"^run-[a-f0-9]{28}$")


def _data():
    return object_value(request.get_json(silent=False),"Request body")


def _selection(pattern,value):
    if not isinstance(value,str) or not pattern.fullmatch(value):
        raise InputError("Choose a valid native acquisition or measured finding.")
    return value


def _picture(data):
    return Response(data,mimetype="image/png",headers={"Cache-Control":"no-store"})


def _download(payload,name,kind):
    return send_file(BytesIO(payload),download_name=name,mimetype=kind,as_attachment=True,max_age=0)


def _upload(limit):
    raw = request.files.get("file")
    if raw is None or not raw.filename:
        raise InputError("Choose a native observation or evidence package.")
    payload = raw.stream.read(limit+1)
    if len(payload)>limit:
        raise InputError("The uploaded file exceeds the workbench package limit.")
    return payload


def _number(name,default,maximum=30000):
    value = request.args.get(name,default)
    if isinstance(value,str) and re.fullmatch(r"\d+",value):
        value = int(value)
    return int_value(value,name.replace("_"," ").capitalize(),0,maximum)


def _argfloat(name):
    value = request.args.get(name)
    if value in (None,""):
        return None
    try:
        return float_value(float(value),name,-100000000,100000000)
    except ValueError as exc:
        raise InputError(f"{name} needs a finite numerical value.") from exc


def _options(data):
    settings = object_value(data.get("options",{}),"Measurement options")
    try:
        size = len(compact_json(settings))
    except (TypeError,ValueError,RecursionError) as exc:
        raise InputError("Measurement settings must contain finite JSON values.") from exc
    if len(settings)>52 or size>32000:
        raise InputError("Too many measurement parameters were supplied.")
    return settings


def _coords():
    return [_number("column",0,223),_number("row",0,223)]


CHANNELS = ("counts","dose","live","accepted","height")


def _view_axes(capture):
    visit=capture.visit(_number("visit",0,9))
    family=request.args.get("channel","counts")
    if family not in CHANNELS:
        raise InputError("Choose an original native detector or topography channel.")
    low=_number("low",0,capture.channels-1)
    high=_number("high",capture.channels,capture.channels)
    if high<=low:
        raise InputError("The last exclusive energy channel must follow the first.")
    return visit,family,low,high


def frozen(library,identity, *, include_catalog=False):
    item,value,_ = library.result(identity)
    report = item | {"result":value.browser()}
    if include_catalog:
        report["library"] = library.catalog()
    return jsonify(report)


@lru_cache(maxsize=1)
def cover_preview():
    item = parse_capture(teaching.observation("alloy-coupon"))
    return display.preview_original(item,0)


def create_app(folder=None):
    app = Flask(__name__,static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = exchange.MAX_EXCHANGE+4*1024**2
    library = Library(folder or os.environ.get("ELEMENTRASTER_DATA","data"))
    app.config["ELEMENTRASTER_LIBRARY"] = library

    @app.errorhandler(InputError)
    @app.errorhandler(BadRequest)
    def validation_error(err):
        return jsonify(error=str(err) if isinstance(err,InputError) else "The request needs a valid JSON body."),400

    @app.errorhandler(MissingRecord)
    def missing(err):
        return jsonify(error=str(err.args[0])),404

    @app.errorhandler(LibraryError)
    def internal(err):
        return jsonify(error=str(err)),500

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_):
        return jsonify(error="This request exceeds the local observation upload limit."),413

    @app.get("/")
    def home():
        return send_from_directory(STATIC,"index.html")

    @app.get("/static/<path:resource>")
    def static_file(resource):
        return send_from_directory(STATIC,resource,max_age=0)

    @app.get("/preview.png")
    def homepage_preview():
        return _picture(cover_preview())

    @app.get("/health")
    def health():
        return jsonify(status=library.health_check())

    @app.get("/api/library")
    def listing():
        return jsonify(library.catalog() | {"samples":teaching.samples(),"operations":operations.public_operations(),"checks":inspection.gates()})

    @app.post("/api/samples")
    def sample():
        selection = key_value(_data().get("id","alloy-coupon"),"Spectrometer teaching observation")
        metadata,added = library.add_capture(teaching.observation(selection))
        return jsonify(capture=metadata,added=added)

    @app.post("/api/captures")
    def intake():
        metadata,added = library.add_capture(_upload(MAX_ZIP))
        return jsonify(capture=metadata,added=added),201 if added else 200

    @app.get("/api/captures/<identity>")
    def original_info(identity):
        return jsonify(library.capture_metadata(_selection(CAPTURE,identity)))

    @app.get("/api/captures/<identity>/original")
    def original_file(identity):
        _,_,source = library.capture(_selection(CAPTURE,identity))
        return _download(source,f"{identity}.zip","application/zip")

    @app.get("/api/captures/<identity>/preview.png")
    def original_picture(identity):
        _,capture,_=library.capture(_selection(CAPTURE,identity))
        visit, family, lo, hi=_view_axes(capture)
        if request.args.get("mask")=="1":
            return _picture(display.show_mask(capture.frame(visit,family,lo,hi)[1]))
        return _picture(display.preview_original(capture,visit,family,request.args.get("mask")!="0",lo,hi))

    @app.get("/api/captures/<identity>/plane.npy")
    def original_plane(identity):
        _,capture,_=library.capture(_selection(CAPTURE,identity))
        visit, family, lo, hi=_view_axes(capture)
        if request.args.get("cube")=="1":
            plane,support=capture.raw(visit)
        else:
            plane,support=capture.frame(visit,family,lo,hi)
        suffix="mask" if request.args.get("mask")=="1" else family
        return _download(npy_bytes(support if suffix=="mask" else plane),f"{identity}-{visit}-{suffix}.npy",
                         "application/octet-stream")

    @app.get("/api/captures/<identity>/point")
    def observation_point(identity):
        _,capture,_=library.capture(_selection(CAPTURE,identity))
        visit,_,_,_=_view_axes(capture)
        return jsonify(reporting.raw_point(capture,visit,_coords()))

    @app.get("/api/captures/<identity>/window.zip")
    def original_window(identity):
        _,capture,_=library.capture(_selection(CAPTURE,identity))
        visit,_,low,high=_view_axes(capture)
        content=source_support.native_window(capture,visit,_coords(),_number("radius",4,28),low,high)
        return _download(content,f"{identity}-window.zip","application/zip")

    @app.get("/api/captures/<identity>/spectrum.csv")
    def original_spectrum_csv(identity):
        _,capture,_=library.capture(_selection(CAPTURE,identity))
        visit,_,_,_=_view_axes(capture)
        content=source_support.point_csv(capture,visit,_coords(),request.args.get("calibrated")=="1")
        return _download(content,f"{identity}-spectrum.csv","text/csv")

    @app.get("/api/captures/<identity>/telemetry.csv")
    def original_telemetry_csv(identity):
        _,capture,_=library.capture(_selection(CAPTURE,identity))
        return _download(source_support.telemetry_csv(capture),f"{identity}-telemetry.csv","text/csv")

    @app.post("/api/measure")
    def measure():
        data = _data()
        key = key_value(data.get("operation"),"Workbench operation")
        first = _selection(CAPTURE,data.get("capture_id"))
        second = data.get("repeat_capture_id")
        if second:
            second = _selection(CAPTURE,second)
        ids = (first,second) if second else (first,)
        settings = _options(data)
        existing = library.known_preview(key,ids,settings)
        if existing:
            return frozen(library,existing)
        main = library.capture(first)[1]
        alternate = library.capture(second)[1] if second else None
        result = operations.measure(key,main,settings,alternate)
        saved = library.add_preview(result,ids)
        return frozen(library,saved["id"])

    @app.get("/api/results/<identity>")
    def result_info(identity):
        return frozen(library,_selection(RESULT,identity))

    @app.post("/api/results/<identity>/save")
    def save(identity):
        payload = _data()
        key = _selection(RESULT,identity)
        library.save(key,payload.get("label"),payload.get("notes"))
        return frozen(library,key,include_catalog=True)

    @app.post("/api/results/<identity>/reproduce")
    def reproduce(identity):
        meta,prior,_ = library.result(_selection(RESULT,identity))
        main = library.capture(meta["capture_id"])[1]
        other = library.capture(meta["repeat_capture_id"])[1] if meta["repeat_capture_id"] else None
        current = operations.measure(prior.operation,main,prior.options,other)
        return jsonify(reporting.replay_check(prior,current))

    @app.get("/api/results/<identity>/image/<layer>")
    def result_map(identity,layer):
        _,result,_ = library.result(_selection(RESULT,identity))
        frame = result.layer(key_value(layer,"Measurement image"))
        return _picture(display.png_image(display.paint(frame,_argfloat("min"),_argfloat("max"),
                                                        request.args.get("palette"))))

    @app.get("/api/results/<identity>/point/<layer>")
    def result_point(identity,layer):
        _,result,_ = library.result(_selection(RESULT,identity))
        screen = result.layer(key_value(layer,"Measurement image"))
        x,y = points(_coords(),screen.values.shape,"Measurement pixel")
        return jsonify({"layer":layer,"column":x,"row":y}|screen.point(x,y))

    @app.post("/api/results/<identity>/profile/<layer>")
    def measured_profile(identity,layer):
        metadata,result,_ = library.result(_selection(RESULT,identity))
        capture = library.capture(metadata["capture_id"])[1]
        parsed = _data()
        source = result.layer(key_value(layer,"Measurement layer"))
        profile = reporting.image_profile(capture,source,parsed.get("start"),parsed.get("end"))
        if parsed.get("download") is True:
            payload = reporting.profile_csv(profile)
            return _download(payload,f"{identity}-{layer}-profile.csv","text/csv")
        return jsonify(profile)

    @app.get("/api/results/<identity>/report.csv")
    def result_report(identity):
        _,result,_ = library.result(_selection(RESULT,identity))
        return _download(reporting.domain_csv(result),f"{identity}-report.csv","text/csv")

    @app.get("/api/results/<identity>/values.zip")
    def result_arrays(identity):
        _,_,data = library.result(_selection(RESULT,identity))
        return _download(data,f"{identity}-values.zip","application/zip")

    @app.get("/api/results/<identity>/evidence.zip")
    def result_evidence(identity):
        meta,result,blob = library.result(_selection(RESULT,identity))
        paths = [meta["capture_id"]]
        if meta["repeat_capture_id"]:
            paths.append(meta["repeat_capture_id"])
        originals = [library.capture(key)[2] for key in paths]
        content = exchange.package(meta,result,blob,originals)
        return _download(content,f"{identity}-evidence.zip","application/zip")

    @app.post("/api/exchange/inspect")
    def evidence_preview():
        return jsonify(exchange.inspect_evidence(_upload(exchange.MAX_EXCHANGE)).public())

    @app.post("/api/exchange/restore")
    def evidence_restore():
        bundle = exchange.inspect_evidence(_upload(exchange.MAX_EXCHANGE))
        meta,exists = library.restore(bundle)
        return jsonify(result=meta,already_present=exists,replay=bundle.replay,library=library.catalog())

    def _orders():
        return OrderArchive(library.path.parent)

    def _package_file(field):
        raw = request.files.get(field)
        if raw is None or not raw.filename:
            raise InputError("Choose the outer calibration or return package ZIP.")
        return raw.stream.read(MAX_ZIP)

    @app.get("/api/readout/configurations")
    def readout_configurations():
        return jsonify({"window": {"first_cell": readout.WINDOW_FIRST, "last_cell": readout.WINDOW_LAST,
                                   "cells": readout.WINDOW_CELLS, "bits": readout.WINDOW_BITS},
                        "allowed_grouping": list(readout.ALLOWED_GROUPING),
                        "allowed_bits": list(readout.ALLOWED_BITS),
                        "configurations": readout.legal_configurations()})

    @app.post("/api/readout/preview-first-order")
    def readout_first_order_preview():
        first = _package_file("fine_package")
        second = _package_file("dense_package")
        label = request.form.get("label", "Readout adoption order")
        order = readout.build_first_order([(first, "fine calibration package"),
                                           (second, "dense calibration package")])
        return jsonify(order=order, suggested_label=label)

    @app.post("/api/readout/orders")
    def readout_order_create():
        first = _package_file("fine_package")
        second = _package_file("dense_package")
        label = request.form.get("label", "Readout adoption order")
        order = readout.build_first_order([(first, "fine calibration package"),
                                           (second, "dense calibration package")])
        document = _orders().create(order, label)
        return jsonify(order=document), 201

    @app.get("/api/readout/orders")
    def readout_order_list():
        return jsonify(orders=_orders().list_orders())

    @app.get("/api/readout/orders/<identity>")
    def readout_order_get(identity):
        return jsonify(order=_orders().get(identity))

    @app.post("/api/readout/orders/<identity>/returns")
    def readout_order_return(identity):
        payload = _package_file("return_package")
        filename = request.files.get("return_package").filename
        verdict = readout.build_return_verdict(payload, filename)
        document = _orders().add_return(identity, verdict, filename)
        return jsonify(order=document, verdict=verdict), 201

    @app.post("/api/readout/inspect-return")
    def readout_inspect_return():
        payload = _package_file("return_package")
        filename = request.files.get("return_package").filename
        return jsonify(verdict=readout.build_return_verdict(payload, filename))

    return app


if __name__=="__main__":
    create_app().run(host=os.environ.get("ELEMENTRASTER_BIND","0.0.0.0"),
                     port=int(os.environ.get("PORT","8080")),threaded=True)
