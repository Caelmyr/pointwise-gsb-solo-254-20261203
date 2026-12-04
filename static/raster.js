"use strict";

const get = (id) => document.getElementById(id);
const state = {library: null, capture: null, current: null, point: null, rawSpectrum: null, view: "original", exchange: null};
const sourcePath = (id) => "/api/captures/" + encodeURIComponent(id);
const runPath = (id) => "/api/results/" + encodeURIComponent(id);
const scientific = (number) => {
  if (!Number.isFinite(number)) return "Unavailable";
  if (number !== 0 && (Math.abs(number) < .001 || Math.abs(number) >= 1000000)) return number.toExponential(4);
  return new Intl.NumberFormat("en", {maximumSignificantDigits: 6}).format(number);
};

async function api(url, options) {
  const response = await fetch(url, options);
  const body = await response.json();
  if (!response.ok) throw new Error(body.error || "The measurement request failed.");
  return body;
}
function send(url, body) {
  return api(url, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
}
function sendFile(url, field) {
  const input = get(field).files[0];
  if (!input) throw new Error("Select a local ZIP file.");
  const form = new FormData();
  form.append("file", input, input.name);
  return api(url, {method: "POST", body: form});
}
function status(message, error = false) {
  get("status").textContent = message;
  get("status").classList.toggle("error", error);
}
function action(id, callback, event = "click") {
  get(id).addEventListener(event, async (entry) => {
    entry.preventDefault();
    try {
      await callback(entry);
    } catch (error) {
      status(error.message, true);
    }
  });
}
function listOptions(id, choices, selected) {
  const box = get(id);
  box.replaceChildren(...choices.map(([value, title]) => new Option(title, value)));
  const preferred = String(selected);
  if (choices.some(([value]) => String(value) === preferred)) box.value = preferred;
}
function tile(name, active, callback) {
  const entry = document.createElement("button");
  entry.className = "tile";
  entry.textContent = name;
  entry.setAttribute("aria-current", active ? "true" : "false");
  entry.addEventListener("click", async () => {
    try { await callback(); } catch (error) { status(error.message, true); }
  });
  return entry;
}
function link(id, url) {
  const target = get(id);
  target.hidden = !url;
  if (url) target.href = url;
  else target.removeAttribute("href");
}

function renderLibrary() {
  const catalog = state.library;
  if (!catalog) return;
  listOptions("sample", (catalog.samples || []).map((record) => [record.id, record.title]), get("sample").value);
  const old = get("operation").value;
  listOptions("operation", (catalog.operations || []).map((record) => [record.id, record.title]), old);
  const captureId = state.capture?.id;
  const resultId = state.current?.id;
  get("captures").replaceChildren(...catalog.captures.map((item) =>
    tile(item.title, item.id === captureId, () => chooseCapture(item))));
  get("saved").replaceChildren(...catalog.saved.map((item) =>
    tile(item.label || item.operation, item.id === resultId, () => chooseSaved(item.id))));
  get("saved-count").textContent = catalog.saved.length;
  renderOperation();
}

async function refresh() {
  state.library = await api("/api/library");
  renderLibrary();
}
function configureCapture(record, settings = {}) {
  state.capture = record;
  const label = record.provenance === "procedural-inert" ? "Procedural teaching observation" : "Instrument export";
  get("provenance").textContent = label + " · " + record.detector.id;
  get("capture-title").textContent = record.title;
  get("capture-note").textContent = record.source_note;
  listOptions("visit", record.visits.map((name, index) => [index, name + " · " + record.beam_energy_kev[index] + " keV"]), settings.visit ?? 0);
  get("low").max = record.energy_bins-1;
  get("high").max = record.energy_bins;
  get("low").value = 0;
  get("high").value = record.energy_bins;
  listOptions("element", [["","Operation default"],...record.reference_elements.map((name) => [name,name.toUpperCase()])], settings.element ?? "");
  get("show-support").disabled = false;
  link("original-download", sourcePath(record.id) + "/original");
  link("telemetry-download", sourcePath(record.id) + "/telemetry.csv");
  link("spectrum-download", null);
  link("window-download", null);
}
function opt() {
  return state.library?.operations?.find((record) => record.id === get("operation").value);
}
function renderOperation() {
  const operation = opt();
  if (!operation) return;
  const selected = get("return-capture").value;
  const alternatives = state.library.captures.filter((record) => record.id !== state.capture?.id);
  listOptions("return-capture", alternatives.map((record) => [record.id, record.title]), selected);
  get("element-selection").hidden = !["line-overlap","standard-ratio","trace-regions","material-return",
    "dose-stability","line-holdout","spectrum-gradient","area-bounds"].includes(operation.id);
  const check=isDiagnostic(operation);
  get("check-selection").hidden=!check;
  if (check) {
    const choices=state.library.checks.filter((record) => record.pair===operation.pair);
    listOptions("check-kind",choices.map((record) => [record.id,record.title]),get("check-kind").value);
  }
  get("operation-hint").textContent = operation.hint;
  get("return-selection").hidden = !operation.pair;
  get("run-measure").disabled = !state.capture || (operation.pair && alternatives.length === 0);
}
function isDiagnostic(operation) { return ["native-diagnostic","paired-diagnostic"].includes(operation?.id); }
function clearFinding() {
  state.current = null;
  get("show-result").disabled = true;
  get("finding-wrap").hidden = true;
  get("result-detail").hidden = true;
  get("finding-status").textContent = "";
  get("finding-name").value = "";
}
async function chooseCapture(capture) {
  configureCapture(capture);
  clearFinding();
  state.point = null;
  state.rawSpectrum = null;
  get("point-readout").textContent = "Select a native measured cell to inspect its energy spectrum.";
  drawSpectrum(null);
  switchView("original");
  renderLibrary();
  status("Loaded original " + capture.source_sha256.slice(0,12) + ".");
}
function axes() {
  return new URLSearchParams({visit:get("visit").value,channel:get("channel").value,
    low:get("low").value,high:get("high").value});
}
function switchView(kind) {
  if ((kind === "result" && !state.current) || (kind === "support" && !state.capture)) return;
  state.view = kind;
  for (const key of ["original", "support", "result"]) get("show-" + key).setAttribute("aria-pressed", kind === key ? "true" : "false");
  get("result-layer-select").hidden = kind !== "result";
  get("marker").hidden = true;
  let path = "/preview.png";
  if (kind === "result") path = runPath(state.current.id) + "/image/" + get("layer").value;
  else if (state.capture) {
    const params = axes();
    if (kind === "support") params.set("mask", "1");
    path = sourcePath(state.capture.id) + "/preview.png?" + params.toString();
  }
  const selected = state.current?.result?.layers.find((one) => one.id === get("layer").value);
  get("legend").hidden = kind !== "result" || !selected || selected.palette === "zones";
  if (!get("legend").hidden) {
    const palettes = {
      sequential: "#101626,#293c6b,#49709b,#74babf,#d8f4da",
      diverging: "#0d6990,#41b9cf,#e0edf2,#ed8f6c,#a32e50",
      magnitude: "#101026,#3e2874,#a8457f,#f18e5e,#ffe2a2",
      gray: "#0d131f,#455065,#98a6be,#eff4fa",
      phase: "#ee7c63,#e1c468,#70c6a4,#5aa6de,#9378df,#c9619e,#ee7c63"
    };
    get("legend-low").textContent = scientific(selected.display_min);
    get("legend-high").textContent = scientific(selected.display_max) + " " + selected.unit;
    get("legend-gradient").style.background = "linear-gradient(to right," + palettes[selected.palette] + ")";
  }
  get("profile-download").hidden = kind !== "result" || selected?.width !== state.capture?.physical_grid.width ||
     selected?.height !== state.capture?.physical_grid.height;
  const image = get("scan-image");
  image.src = path;
  image.alt = kind === "result" ? get("layer").selectedOptions[0]?.textContent || "Processed map" : "Original measured detector raster";
  if (kind === "result") resultSpectrum();
  else {
    get("spectrum-heading").textContent="Original spectrum";
    if (state.rawSpectrum) {
      get("point-readout").textContent=state.rawSpectrum.position_um.map(scientific).join(", ") + " µm · " +
        scientific(state.rawSpectrum.retained_total_counts) + " retained photons · " +
        scientific(state.rawSpectrum.independent_collected_dose_pc) + " pC";
    }
    drawSpectrum(state.rawSpectrum);
  }
}
function showFacts(summary) {
  get("complete-facts").textContent = JSON.stringify(summary, null, 2);
  const values = Object.entries(summary).filter(([key,value]) =>
    key !== "primary_metric" && (typeof value === "number" || (typeof value === "string" && value.length < 65)));
  const items = values.slice(0,10).map(([key, value]) => {
    const card = document.createElement("div");
    card.className = "fact";
    card.textContent = key.replaceAll("_"," ");
    const reading = document.createElement("span");
    reading.textContent = typeof value === "number" ? scientific(value) : value;
    card.append(reading);
    return card;
  });
  get("key-facts").replaceChildren(...items);
}

function showFinding(data) {
  state.current = data;
  const result = data.result;
  const metric = result.summary.primary_metric;
  const base = runPath(data.id);
  get("finding-wrap").hidden = false;
  get("result-detail").hidden = false;
  get("show-result").disabled = false;
  get("metric-label").textContent = metric.label;
  get("metric-value").textContent = scientific(metric.value);
  get("metric-unit").textContent = metric.unit;
  get("finding-name").value = data.label || "";
  get("finding-status").textContent = data.status === "saved" ? "Saved with original observations." : "Preview";
  get("finding-wrap").dataset.findingId = data.id;
  listOptions("layer", result.layers.map((one) => [one.id, one.title]), result.layers[0]?.id);
  showFacts(result.summary);
  link("report-download", base + "/report.csv");
  link("values-download", base + "/values.zip");
  link("evidence-download", data.status === "saved" ? base + "/evidence.zip" : null);
  switchView("result");
}
async function chooseSaved(identity) {
  const data = await api(runPath(identity));
  const source = state.library.captures.find((item) => item.id === data.capture_id);
  if (!source) throw new Error("The saved result has no matching observation in the library.");
  configureCapture(source, data.options);
  get("operation").value = data.operation;
  get("options").value = JSON.stringify(data.options, null, 2);
  state.point = null;
  state.rawSpectrum = null;
  showFinding(data);
  renderLibrary();
  if (data.repeat_capture_id) get("return-capture").value = data.repeat_capture_id;
  if (data.options.element) get("element").value = data.options.element;
  if (data.options.check && isDiagnostic(opt())) get("check-kind").value = data.options.check;
  status("Reopened original result and observation.");
}
async function measure() {
  const chosen = opt();
  if (!state.capture || !chosen) return;
  const button = get("run-measure");
  button.disabled = true;
  status("Measuring original EDS observations…");
  try {
    const options = JSON.parse(get("options").value || "{}");
    if (!options || Array.isArray(options) || typeof options !== "object") throw new Error("Enter measurement settings as one JSON object.");
    options.visit = Number(get("visit").value);
    if (state.point && state.view !== "result") options.point = state.point;
    if (!get("element-selection").hidden && get("element").value) options.element = get("element").value;
    if (isDiagnostic(chosen)) options.check=get("check-kind").value;
    const request = {capture_id: state.capture.id, operation: chosen.id, options};
    if (chosen.pair) request.repeat_capture_id = get("return-capture").value;
    const data = await send("/api/measure", request);
    showFinding(data);
    status("Measured on retained original data.");
  } finally {
    renderOperation();
  }
}

async function inspectPixel(event) {
  if (!state.capture) return;
  const image = get("scan-image");
  if (!image.naturalWidth || !image.naturalHeight) return;
  const target = image.getBoundingClientRect();
  const x = Math.min(image.naturalWidth-1, Math.floor((event.clientX-target.x)*image.naturalWidth/target.width));
  const y = Math.min(image.naturalHeight-1, Math.floor((event.clientY-target.y)*image.naturalHeight/target.height));
  if (x < 0 || y < 0) return;
  const point = [x,y];
  const cursor = get("marker");
  cursor.hidden = false;
  cursor.style.left = ((x+.5)*100/image.naturalWidth) + "%";
  cursor.style.top = ((y+.5)*100/image.naturalHeight) + "%";
  const params = axes();
  params.set("column", x); params.set("row", y);
  if (state.view === "result") {
    const base = runPath(state.current.id);
    const result = await api(base + "/point/" + get("layer").value + "?" + params.toString());
    get("point-readout").textContent = [x,y].join(", ") + " · " +
      (result.value === null ? result.reasons.join(", ") : scientific(result.value) + " " + result.unit);

    return;
  }
  state.point = point;
  const base = sourcePath(state.capture.id);
  const reading = await api(base + "/point?" + params.toString());
  const shade = reading.acquisition_supported ? scientific(reading.retained_total_counts) + " retained photons" : "missing original";
  get("point-readout").textContent = reading.position_um.map(scientific).join(", ") + " µm · " + shade +
    " · " + scientific(reading.independent_collected_dose_pc) + " pC";
  state.rawSpectrum=reading;
  link("spectrum-download",base + "/spectrum.csv?" + params.toString());
  link("window-download",base + "/window.zip?" + params.toString());
  drawSpectrum(reading);

}

action("profile-download", async () => {
  const url = runPath(state.current.id) + "/profile/" + get("layer").value;
  const answer = await fetch(url, {method:"POST", headers:{"Content-Type":"application/json"},
                                   body:JSON.stringify({download:true})});
  if (!answer.ok) {
    const error = await answer.json();
    throw new Error(error.error || "The transect could not be downloaded.");
  }
  const file = URL.createObjectURL(await answer.blob());
  const target = document.createElement("a");
  target.href = file;
  target.download = state.current.id + "-transect.csv";
  target.click();
  window.setTimeout(() => URL.revokeObjectURL(file),2000);
});
action("open-sample", async () => {
  const data = await send("/api/samples", {id: get("sample").value});
  await refresh();
  await chooseCapture(data.capture);
});
action("upload", async () => {
  const data = await sendFile("/api/captures", "capture-file");
  get("capture-file").value = "";
  await refresh();
  await chooseCapture(data.capture);
}, "submit");
action("operation", async () => { renderOperation(); }, "change");
for (const id of ["visit","channel","low","high"]) action(id, async () => {
  get("interval").hidden=get("channel").value!=="counts";
  if (Number(get("low").value)>=Number(get("high").value)) throw new Error("The last bin must follow the first.");
  switchView("original");
}, "change");
for (const tab of ["original", "support", "result"]) action("show-" + tab, async () => {switchView(tab);});
action("layer", async () => {switchView("result");}, "change");
action("scan-image", inspectPixel);
action("run-measure", measure);
action("save", async () => {
  const current = await send(runPath(state.current.id) + "/save", {label: get("finding-name").value});
  await refresh();
  showFinding(current);
  status("Saved finding and numerical evidence.");
}, "submit");
action("reproduce", async () => {
  const replica = await send(runPath(state.current.id) + "/reproduce", {});
  if (!replica.ok) throw new Error("Reproduction differs from frozen output.");
  get("finding-status").textContent = "Reproduced from original observations.";
  status("Reproduced frozen results.");
});
action("exchange-open", async () => {get("exchange").showModal();});
action("evidence-file", async () => {get("restore-exchange").disabled = true; state.exchange = null;}, "change");
action("inspect-exchange", async () => {
  const result = await sendFile("/api/exchange/inspect", "evidence-file");
  state.exchange = result;
  get("restore-exchange").disabled = !result.replay.ok;
  get("exchange-status").textContent = "Verified " + result.label + " · " + result.sha256.slice(0,12);
});
action("restore-exchange", async () => {
  const result = await sendFile("/api/exchange/restore", "evidence-file");
  await refresh();
  await chooseSaved(result.result.id);
  get("exchange").close();
});
refresh().catch((error) => status(error.message, true));

/* Readout-strip adoption workbench: calibration layouts, saved orders and independent returns. */
const readoutState = {orders: [], selected: null, detail: null};

function formData(formId, fields) {
  const data = new FormData();
  for (const [field, inputId] of Object.entries(fields)) {
    const input = get(inputId);
    if (input.files && input.files.length) data.append(field, input.files[0], input.files[0].name);
    else if (!input.files) data.append(field, input.value);
  }
  return data;
}
async function postForm(url, data) {
  const response = await fetch(url, {method: "POST", body: data});
  const body = await response.json();
  if (!response.ok) throw new Error(body.error || "The readout request failed.");
  return body;
}
function verdictPill(value) {
  return '<span class="pill ' + value + '">' + value.toUpperCase() + "</span>";
}
function renderOrderSelect() {
  const select = get("order-select");
  select.replaceChildren(...readoutState.orders.map((order) =>
    new Option(order.label + " (" + order.id.slice(0, 10) + "…)", order.id)));
  if (readoutState.selected && readoutState.orders.some((o) => o.id === readoutState.selected)) {
    select.value = readoutState.selected;
  }
  readoutState.selected = select.value || null;
}
function renderArchive() {
  const box = get("order-archive");
  box.replaceChildren(...readoutState.orders.map((order) => {
    const wrap = document.createElement("div");
    wrap.className = "order-wrap";
    const tile = document.createElement("button");
    tile.type = "button";
    tile.className = "order-tile";
    tile.setAttribute("aria-current", order.id === readoutState.selected ? "true" : "false");
    const counts = {accept: 0, reject: 0, pending: 0};
    const detail = readoutState.detail && readoutState.detail.id === order.id ? readoutState.detail : null;
    if (detail) for (const ret of detail.returns) counts[ret.verdict] = (counts[ret.verdict] || 0) + 1;
    tile.innerHTML = '<div class="order-title"></div><div class="order-meta"></div><div class="order-summary"></div>';
    tile.querySelector(".order-title").textContent = order.label;
    tile.querySelector(".order-meta").textContent = order.id + " · created " + order.created_at +
      " · " + (order.adopted ? order.adopted.mode + " " + order.adopted.grouping + " cell/addr × " +
      order.adopted.bits + " bit" : "layout pending") + " · " + order.return_count + " return(s)";
    tile.querySelector(".order-summary").innerHTML =
      verdictPill("accept") + " " + (counts.accept || 0) +
      verdictPill("reject") + " " + (counts.reject || 0) +
      verdictPill("pending") + " " + (counts.pending || 0);
    tile.addEventListener("click", () => openOrder(order.id));
    wrap.append(tile);
    if (detail) {
      const host = document.createElement("div");
      host.className = "order-detail";
      host.dataset.order = order.id;
      host.innerHTML = orderDetailHtml(detail);
      wrap.append(host);
    }
    return wrap;
  }));
}
async function loadOrders(selectFirst = false) {
  readoutState.orders = (await api("/api/readout/orders")).orders;
  if (selectFirst && readoutState.orders.length && !readoutState.selected) {
    readoutState.selected = readoutState.orders[0].id;
  }
  renderOrderSelect();
  renderArchive();
  if (readoutState.selected) await openOrder(readoutState.selected);
}
async function openOrder(id) {
  readoutState.selected = id;
  readoutState.detail = (await api("/api/readout/orders/" + encodeURIComponent(id))).order;
  get("order-select").value = id;
  renderArchive();
}
function gateRowsHtml(review) {
  if (!review.gate_rows) return "";
  const rows = review.gate_rows.map((gate) => {
    const state = gate.available ? (gate.exact_integer_wrap ? "exact wrap" : "inconsistent") : "masked / missing";
    const eq = gate.wrap_equation || "—";
    return "<tr><td>" + gate.name + "</td><td>" + JSON.stringify(gate.addresses) + "</td><td>" +
      (gate.optical_events ?? "—") + "</td><td>" + gate.low_word_sum + "</td><td>" + eq + "</td><td>" + state + "</td></tr>";
  }).join("");
  return "<table><tr><th>Gate</th><th>Addresses</th><th>Optical events</th><th>Low words</th><th>Wrap identity</th><th>State</th></tr>" + rows + "</table>";
}
function orderDetailHtml(order) {
  const sig = order.signature_status;
  const returns = order.returns.map((ret) => {
    const review = ret.review;
    const effects = (review.other_address_effects || []).map((e) =>
      "addr " + e.address + " reads " + e.raw_read + " wraps " + JSON.stringify(e.possible_wrap_counts) +
      (e.ambiguous ? " (ambiguous)" : e.proven_wrap ? " (proven wrap)" : "")).join("<br>");
    return "<details><summary>" + verdictPill(ret.verdict) + " " + ret.package_label + " · target address " +
      ret.target_address + "</summary><div class='kv'>" +
      "<b>Watermark/header match</b><span>" + review.watermark_matches_header + "</span>" +
      "<b>Raw / photo / mask sha256</b><span>" + ret.evidence_sha256.raw_zip.slice(0, 16) + "… / " +
      ret.evidence_sha256.photo.slice(0, 16) + "… / " + ret.evidence_sha256.support_mask.slice(0, 16) + "…</span>" +
      "<b>Strip-tail veto events</b><span>" + review.global_roll_budget.strip_tail_veto_events + "</span>" +
      "<b>Global roll budget</b><span>" + review.global_roll_budget.roll_lost_events + " events = " +
      review.global_roll_budget.whole_word_rolls + " whole " + review.modulus + "-word rolls</span>" +
      "<b>Rationale</b><span>" + ret.rationale + "</span>" +
      "<b>Other-address effects</b><span>" + (effects || "none") + "</span></div>" + gateRowsHtml(review) + "</details>";
  }).join("");
  return "<div class='kv'>" +
    "<b>Adopted layout</b><span>" + order.adopted_configuration.mode + " · grouping " + order.adopted_configuration.grouping +
    " · " + order.adopted_configuration.bits + " bits · window " + order.adopted_configuration.window_id + "</span>" +
    "<b>Delivers</b><span>" + order.adopted_configuration.deliverable + "</span>" +
    "<b>Missing from this layout</b><span>" + sig.adopted_layout_missing + "</span>" +
    "<b>Double signature allowed</b><span>" + sig.dual_signature + " — " + sig.explanation + "</span></div>" +
    (returns || "<p class='hint'>No returns adjudicated on this order yet.</p>");
}
function firstOrderHtml(order) {
  const adopted = order.adopted_configuration;
  const sig = order.signature_status;
  const rows = order.calibration_reviews.map((r) =>
    "<tr><td>" + r.mode + " (window " + r.window_id + ")</td><td>" + r.grouping + " cell × " + r.bits + " bit</td><td>" +
    r.window_bits_used + "/" + r.window_bits_budget + "</td><td>" +
    (r.fine_calibration.deliverable ? "✓" : "✗") + "</td><td>" + (r.strong_gate_audit.deliverable ? "✓" : "✗") +
    "</td><td>" + r.strong_gate_audit.optical_physical_events + " vs modulus " + r.modulus + "</td></tr>").join("");
  return "<div class='kv'><b>Adopted</b><span>" + adopted.mode + " " + adopted.grouping + "×" + adopted.bits +
    " — " + adopted.deliverable + "</span><b>Double signature</b><span class='verdict-" +
    (sig.dual_signature ? "accept" : "reject") + "'>" + sig.dual_signature + "</span></div>" +
    "<table><tr><th>Package</th><th>Layout</th><th>Bits used</th><th>Fine 214/215</th><th>Strong gate whole</th><th>Strong events</th></tr>" +
    rows + "</table><p class='hint'>" + sig.explanation + "</p>";
}
action("preview-order", async () => {
  const body = await postForm("/api/readout/preview-first-order", formData("first-order-form",
    {fine_package: "fine-package", dense_package: "dense-package", label: "order-name"}));
  get("first-order-result").innerHTML = firstOrderHtml(body.order);
  status("Calibration packages decoded; review the decision before saving.");
});
action("create-order", async () => {
  const body = await postForm("/api/readout/orders", formData("first-order-form",
    {fine_package: "fine-package", dense_package: "dense-package", label: "order-name"}));
  get("first-order-result").innerHTML = firstOrderHtml({
    adopted_configuration: body.order.adopted_configuration,
    signature_status: body.order.signature_status,
    calibration_reviews: body.order.calibration_reviews});
  readoutState.selected = body.order.id;
  readoutState.detail = body.order;
  await refreshOrderList();
  status("Adoption order saved and archived; it will reopen after the workbench restarts.");
});
async function refreshOrderList() {
  readoutState.orders = (await api("/api/readout/orders")).orders;
  renderOrderSelect();
  renderArchive();
}
function returnHtml(verdict) {
  const target = verdict.target_verdict;
  return "<div class='kv'><b>Package</b><span>" + verdict.package_label + " (window " + verdict.window_id + ", " +
    verdict.mode + ")</span><b>Watermark/header</b><span>" + verdict.watermark_matches_header + "</span>" +
    "<b>Target address</b><span>" + verdict.target_address + " (strong-gate cell 228 mapped at grouping " +
    verdict.grouping + ")</span><b>Verdict</b><span class='verdict-" + target.status + "'>" + target.status.toUpperCase() +
    "</span><b>Rationale</b><span>" + target.rationale + "</span>" +
    "<b>Veto (independent point)</b><span>" + verdict.global_roll_budget.strip_tail_veto_events +
    " events; telemetry input " + verdict.evidence.telemetry.input_events + " / accepted " +
    verdict.evidence.telemetry.accepted_events + "</span></div>" + gateRowsHtml(verdict) +
    "<p class='hint'>Possible per-address rolls: " + JSON.stringify(verdict.per_address_solutions) + "</p>";
}
action("inspect-return", async () => {
  const body = await postForm("/api/readout/inspect-return", formData("return-form", {return_package: "return-package"}));
  get("return-result").innerHTML = returnHtml(body.verdict);
  status("Return package decoded from its own raw window, independent photo and mask.");
});
action("attach-return", async () => {
  if (!readoutState.selected) throw new Error("Save or open an adoption order before attaching a return.");
  const data = formData("return-form", {return_package: "return-package"});
  const body = await postForm("/api/readout/orders/" + encodeURIComponent(readoutState.selected) + "/returns", data);
  get("return-result").innerHTML = returnHtml(body.verdict);
  readoutState.detail = body.order;
  await refreshOrderList();
  status("Return verdict " + body.verdict.target_verdict.status.toUpperCase() + " attached to the order.");
});
action("order-select", async () => {
  readoutState.selected = get("order-select").value;
  await openOrder(readoutState.selected);
}, "change");
action("readout-refresh", async () => { await loadOrders(); status("Archived readout orders reloaded."); });
loadOrders(true).catch((error) => status(error.message, true));

function resultSpectrum() {
  const receipt=state.current?.result?.summary;
  const point=receipt?.native_site_spectrum || receipt?.energy_region_original_site;
  const raw=receipt?.original_spectrum_point || state.rawSpectrum;
  const background=receipt?.local_continuum_over_original_energy;
  if (point) {
    get("spectrum-heading").textContent="Original spectrum and fitted response";
    get("point-readout").textContent="Native column " + point.native_position[0] + " · row " + point.native_position[1];
    const valid=new Set(point.accepted_original_bins);
    const original=point.observed_original_counts.map((count,index)=>valid.has(index) ? count : null);
    return drawSpectrum({nominal_energy_kev:point.energy_kev,native_counts:original,calibrated:true},point.modeled_total_detected_counts);
  }
  if (background && raw) {
    get("spectrum-heading").textContent="Observed and fitted continuum";
    return drawSpectrum({...raw,nominal_energy_kev:background.energy_kev,calibrated:true},null,background.expected);
  }
  return drawSpectrum(raw);
}
function drawSpectrum(source,predicted=null,continuum=null) {
  const surface=get("spectrum");
  const ctx=surface.getContext("2d");
  const width=surface.width, height=surface.height;
  const frame=[58,18,width-19,height-53];
  ctx.clearRect(0,0,width,height);
  ctx.fillStyle="#fffefa";
  ctx.fillRect(0,0,width,height);
  const energies=source?.nominal_energy_kev || [];
  const grid=source?.native_counts || [];
  if (!grid.length || !energies.length) {
    ctx.font="18px system-ui";
    ctx.fillStyle="#536a63";
    ctx.fillText("No native point selected",frame[0],height/2);
    return;
  }
  const first=energies[0], last=energies[energies.length-1];
  const energyX=(index)=>frame[0]+(energies[index]-first)*(frame[2]-frame[0])/(last-first);
  const max=Math.max(3,...grid.filter(Number.isFinite),...(predicted||[]).filter(Number.isFinite));
  const countY=(value)=>frame[3]-value*(frame[3]-frame[1])/max;
  ctx.font="14px ui-monospace, monospace";
  ctx.strokeStyle="#e0e1d7";
  ctx.fillStyle="#435c51";
  ctx.lineWidth=1;
  for (let line=0;line<=4;line++) {
    const v=max*line/4, y=countY(v);
    ctx.beginPath(); ctx.moveTo(frame[0],y); ctx.lineTo(frame[2],y); ctx.stroke();
    ctx.fillText(scientific(v),7,y+5);
  }
  ctx.strokeStyle="#a5b2a7";
  ctx.beginPath(); ctx.moveTo(frame[0],frame[1]); ctx.lineTo(frame[0],frame[3]); ctx.lineTo(frame[2],frame[3]); ctx.stroke();
  for (let line=0;line<=5;line++) {
    const i=Math.round((grid.length-1)*line/5);
    const x=energyX(i);
    ctx.fillText(scientific(energies[i]),x-8,frame[3]+20);
  }
  ctx.fillText("Energy (keV)",(width-70)/2, height-8);
  ctx.fillStyle="#377769";
  for (let index=0;index<grid.length;index++) {
    const value=grid[index];
    if (!Number.isFinite(value)) continue;
    const x=energyX(index), y=countY(value);
    const binWidth=(frame[2]-frame[0])/grid.length;
    ctx.fillRect(x,y,Math.max(1,binWidth*.85),frame[3]-y);
  }
  for (const [series,color] of [[predicted,"#ac4c26"],[continuum,"#654884"]]) {
    if (!series) continue;
    ctx.strokeStyle=color;
    ctx.lineWidth=2;
    ctx.beginPath();
    for (let i=0;i<series.length;i++) {
      const x=energyX(i);
      const y=countY(series[i]);
      if (i===0) ctx.moveTo(x,y); else ctx.lineTo(x,y);
    }
    ctx.stroke();
  }
  get("spectrum-legend").textContent=predicted ? "Native observed counts · fitted total in rust"
    : continuum ? "Native observed counts · fitted continuum in purple"
    : source.calibrated ? "Independent calibration applied to original bins" : "Nominal original channel centres and counts";
}
drawSpectrum(null);
