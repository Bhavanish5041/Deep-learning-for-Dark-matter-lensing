Regenerate the browser weights after retraining
------------------------------------------------
python3 tools/convert.py ../models models          # .pt -> models/<id>.json + .bin (BN folded, D4 filters expanded, fp16)
python3 -c "import base64,glob;[open(f[:-4]+'.b64.txt','w').write(base64.b64encode(open(f,'rb').read()).decode()) for f in glob.glob('models/*.bin')]"
No PyTorch needed: ptload.py reads .pt checkpoints directly.
Serve the folder with any static server, e.g.  python3 -m http.server  (opening index.html as a file:// URL will not load the models).
