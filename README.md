# ElementRaster

ElementRaster reads electron-excited energy-dispersive X-ray count images. Each native specimen pixel carries an integer spectrum, its original energy support, independently measured electron dose, event telemetry, and the physical scanner coordinates. Elemental results are conditional on observed references and detector response. The supplied acquisitions are procedure-generated scans of inert coupons.

## Start locally

Run `docker compose up --build -d` and open http://127.0.0.1:20657/. The `elementraster-257-data` volume retains uploaded originals and saved findings. Set `ELEMENTRASTER_HOST_PORT` and `ELEMENTRASTER_VOLUME` for a separate local instance. Docker can use pinned dependency wheels placed in `.wheelhouse`; it otherwise uses the versions in `requirements.lock`.

A local Python 3.11 environment with the locked dependencies can run `./start.sh`.

## Read a native count image

Open a procedural teaching acquisition or import a scanner ZIP. Choose an actual recorded visit, switch the original projection to dose or the requested bin interval, and click a physical pixel to see its measured original spectrum. Original masks, spectra, count-window ZIP, and event log are downloadable. A bin omitted by the original mask stays unavailable.

Select the measurement and an independent return when the operation requires it. Result maps carry physical units and can be read on their original pixels. Save the finding to keep its sources, conditions and calculated values. A complete evidence ZIP retains the exact original inputs plus the derived numerical bundle and preview. Evidence exchange verifies all bytes and recomputes the calculation before restoration.

The normal scanner has ten core operations.

| Operation | Result |
| --- | --- |
| Original energy-count spectrum | Integer photon counts, true bin support, dose, row clock and native positions |
| Independent energy calibration | Reference peak centroids, linear axis, measured FWHM and an excluded reference witness |
| Observed dose and count-rate telemetry | True live time, independently measured charge and actual coincidence rates |
| Estimated supported continuum | Physical background estimated outside known observed line and detector-escape neighborhoods |
| Separate overlapping elemental line families | Joint nonnegative Poisson line estimates with primary and companion support |
| Element-specific standard k-ratio | Fitted element counts per acquired charge compared to the independently measured same-element reference |
| Independent pulse pile-up control | Separate high/low rate data and additive coincident-pair evidence using actually recorded telemetry |
| Independent silicon escape witness | Parent and shifted detector contribution with its own independent control spectrum |
| Connected native trace element evidence | Same-site line confirmation including independently withheld companion channels and supported connected regions |
| Independent same-material return | Geometrically witnessed same-site composition comparison between separate native originals |

Additional operations review the original physical energy window, pooled and maximum local spectra, true dose response, fit residual channels, calibration transfer, a held energy interval, material bounds, co-observation, independently sampled reference stability, and total coverage.

## Native scanner format

Use `observation.json` and `native/*.npy` in a ZIP with format `elementraster-observation/1`. The manifest identifies the physical datum and pitch, actual scan visits and beam energies in keV, calibration IDs, the single held calibration ID, the recorded element references and the detector family. Source kinds are `procedural-inert` and `spectrometer-export`.

- `counts.npy` has uint detector events in visit, row, column, energy-bin order. `bin_support.npy` has the same shape. `support.npy` retains spatial acquisition support in visit, row, column order.
- `dose_pc.npy`, `live_ms.npy`, `real_ms.npy`, `input_events.npy`, `accepted_events.npy`, and `paired_events.npy` store independently logged acquisition quantities per original site. Physical count normalization uses measured charge in pC.
- `topography.npy` and `topography_support.npy` are independent registered images. `row_time_s.npy` records actual row time on each visit.
- `calibration_counts.npy` and `calibration_support.npy` have visit, standard, bin order. `calibration_keV.npy` contains the ordered independent line energies.
- `reference_counts.npy` and `reference_support.npy` have visit, element, bin order. `reference_dose_pc.npy` and `reference_fraction.npy` retain reference dose and certificate.
- `escape_counts.npy` and `escape_support.npy` are the independent iron parent and detector-escape control. `blank_counts.npy` and `blank_support.npy` preserve supported blank detector observations.

Packages are limited to 32 MiB compressed and 64 MiB expanded. The supported axes reach 180×180 sites, 10 visits and 2,048 bins subject to those budgets. The teaching acquisitions use 48×36 sites, 2 visits and 320 bins. The current element library covers Al, Si, K, Ti, Cr, Mn and Fe. Counts and conditional k-ratios describe the supplied images. Approximate closure is limited to declared mixes with sufficient evidence. Matrix-corrected absolute composition is outside this model.

## Teaching readout-strip adoption workbench

The measurement page includes a readout-strip adoption panel for the teaching spectrometer work card. The fixed strip window covers original zero-based energy cells 200–263 (64 cells, 512 bits). One uniform configuration is programmed per run: every address merges 1, 2 or 4 adjacent cells aligned to the zero cell, every word uses the same 8–12 bit width, and a full word wraps to zero on the next event rather than saturating.

The panel accepts the two outer calibration packages (`fine-calibration-*` and `dense-calibration-*`), decodes each nested native `raw-control.zip`, the independent gated-tally photo, its support mask and `acquisition.json`, and verifies the photo watermark (window id, grouping and width at the y25 markers) against the scan header `capture_encoder`. It lists every legal 512-bit layout, adopts a configuration that actually fits, states whether the order delivers the fine 214/215 integer calibration or the whole strong-gate count, and only permits a double signature when one configuration truly delivers both. The adopted layout, original package hashes and the deliverable native cells or addresses are saved into an archived JSON order that reopens after restart.

Return packages (`*-fixture-*` with `raw-low.zip`) are adjudicicated from their own raw window code, independent photo and support mask. The optical gray codes at the three y15 points give the two overlapping gate tallies and the independent strip-tail veto; `(gray − 6000) / 3` is the whole-event count. After subtracting the measured strip-tail rejection, only integer modular wraps (`optical = low words + k × modulus`) may explain the raw reads. The overlapping gates localize the wrap to a specific address, the global accepted-event budget removes ambiguous solutions, and each return is signed **accept** (target address proven to have no missing event), **reject** (a wrap is proven at the target, the mode mismatches, or no integer explanation remains) or **pending** (wrapped and unwrapped explanations both survive or the needed gate is masked out). Proven wrap effects at other addresses and any remaining ambiguity are recorded alongside the verdict.

Known line positions are rounded from [NIST X-ray transition energies](https://physics.nist.gov/cgi-bin/XrayTrans/search.pl?element=All&lower=0&sorttype=transition&trans=All&units=eV&upper=160000). Technical context is provided by [NIST Electron-excited EDS](https://www.nist.gov/publications/electron-excited-x-ray-microanalysis-energy-dispersive-spectrometry-50-analytical) and [NIST detector count artifacts](https://nvlpubs.nist.gov/nistpubs/Legacy/TN/nbstechnicalnote1106.pdf#page=59). Example line shapes, measurements and instrument conditions here are numerical teaching records.
