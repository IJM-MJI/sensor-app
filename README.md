# Dual-indicator H<sub>2</sub>/humidity sensor: two-photo readout in the browser

**App:** https://ijm-mji.github.io/sensor-app/

The smartphone app of the accompanying manuscript. It compares an initial photograph
of the printed dual-indicator chip with a later reaction photograph and reports the
response state (`initial`, `H2_only`, `H2O_only`, `simultaneous`), the H<sub>2</sub>
stage (nominal flow-setting concentration, 0-4 %) and the relative-humidity band.

## Using the app

1. Open the link on a phone or a desktop browser. The first visit downloads the photo
   reader (about 30 MB); later visits are faster.
2. Take, or load with **Load saved frame**, the initial photograph of the chip before
   exposure. It calibrates the reading.
3. Take, or load, the reaction photograph, framed the same way. The state, H<sub>2</sub>
   stage and RH band appear below the image.

Photographs are processed on the device; nothing is uploaded.

## What runs

The page is the manuscript's two-photo app (Supplementary Software 1): its browser
classifiers, and its Python photo reader (`py/`, the package's own code and frozen
models) run in the browser with [Pyodide](https://pyodide.org) 314.0.7 instead of a
local server. On the 320 photo pairs of the manuscript's cohort it gives the same state,
H<sub>2</sub> stage and RH band as the desktop app for all but one pair, which reads
differently because Pyodide provides OpenCV 4.11 rather than 5.0. The reported results
were computed with the desktop app; its code, the training and evaluation code and the
data are described in the manuscript's Code availability statement.

## Licence

MIT (see `LICENSE`), except `trial-opencv.js`: OpenCV.js 4.9.0 under the Apache License
2.0 (see `OPENCV_LICENSE.txt`). Pyodide is loaded from its CDN under its own licence.
