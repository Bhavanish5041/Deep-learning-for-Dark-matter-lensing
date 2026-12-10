# Dark Matter Lensing — website

Static site: project overview, lens simulator, and an upload pipeline that runs the
trained checkpoints from `../models/` entirely in the browser.

Run locally (a server is needed; opening index.html directly will not load the models):

    cd site
    python3 -m http.server 8000
    # then open http://localhost:8000

- `engine.js` – in-browser inference engine (Web Worker)
- `pipeline.js` – unpacking (zip / tar.gz / FITS / images / .npy), preprocessing, metrics
- `evaluate.js` – evaluation UI
- `models/` – converted weights (`*.json` graph + `*.b64.txt` fp16 weights)
- `samples/` – HSC pilot (.tar.gz) and Euclid Grade C (.zip), base64-encoded
- `tools/` – convert retrained `.pt` checkpoints for the site (no PyTorch needed)
