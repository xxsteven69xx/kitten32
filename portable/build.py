"""Build one offline, double-clickable HTML file from local assets."""
import base64, json, gzip
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

base=Path(__file__).resolve().parent
root=base.parent
web=root/'web'
deps=base/'node_modules'
ort=deps/'onnxruntime-web'/'dist'
def b64(data):
    return base64.b64encode(data).decode()
def uri(path,mime):
    return 'data:'+mime+';base64,'+b64(path.read_bytes())

preview=root/'preview'
runtime=(ort/'ort.wasm.bundle.min.mjs').read_text().split('//# sourceMappingURL')[0]
# Keep the runtime and bootstrap in one worker. File-origin module imports are
# restricted by some browsers. The pinned bundle has a single ESM export.
body, exports=runtime.rsplit('export{',1)
names=[entry.split(' as ') for entry in exports.split('}')[0].split(',')]
members=','.join(pair[-1]+':'+pair[0] for pair in names)
runtime='const ort=(()=>{'+body.replace('import.meta.url','self.location.href')+';return {'+members+'};})();'
factory=(ort/'ort-wasm-simd-threaded.mjs').read_text().split('export default ortWasmThreaded;')[0]
loader='(await import(/*webpackIgnore:true*/e)).default'
assert loader in runtime
runtime=factory.replace('import.meta.url',repr('file:///kitten32/embedded.mjs'))+'\n'+runtime.replace(loader,'ortWasmThreaded')
assets={
    'preview':dict(**json.loads((preview/'run.json').read_text()),id='preview',
                   images=[uri(p,'image/png') for p in sorted(preview.glob('cat*.png'))]),
    'worker':(base/'worker.js').read_text(),
    'runtime':runtime,
    'model':b64((base/'kitten32.onnx').read_bytes()),
    'wasm':b64(gzip.compress((ort/'ort-wasm-simd-threaded.wasm').read_bytes(),mtime=0)),
}
css=(web/'kitten.css').read_text()
for font in ['DM.woff2','Space.woff2']:
    css=css.replace('/'+font,uri(web/font,'font/woff2'))
html=(web/'index.html').read_text()
for name in ['mascot.svg','icon.svg']:
    html=html.replace('/'+name,uri(web/name,'image/svg+xml'))
html=html.replace('<link rel="stylesheet" href="/kitten.css">','<style>'+css+'</style>')
html=html.replace('<script defer src="/kitten.js"></script>','')
html=html.replace('Local cat generator','Offline cat generator').replace('Connecting','Starting offline')
html=html.replace('Litter history','Recent litters').replace('<div id="list">','<p>Up to 20 recent litters in this browser. Save favorites before clearing browser data.</p><div id="list">')
licenses=[web/'DM-LICENSE.txt',web/'Space-LICENSE.txt',base/'ORT-LICENSE.txt',base/'ORT-NOTICES.txt',deps/'fflate'/'LICENSE']
notices='Kitten32 · Noncommercial use. Trained on resized AFHQ cats by NAVER Corporation. Choi et al., StarGAN v2, CVPR 2020. https://github.com/clovaai/stargan-v2 · https://creativecommons.org/licenses/by-nc/4.0/\n'
for f in licenses:
    notices+='\n'+f.name+'\n'+f.read_text()
def inline(code):
    return '<script>'+code.replace('</script','<\\/script')+'</script>'
parts=['<script type="text/plain" id="licenses">'+notices.replace('</script','<\\/script')+'</script>',
       inline((deps/'fflate/umd/index.js').read_text()),inline('const embedded='+json.dumps(assets)+';'),
       inline((base/'browser.js').read_text()),inline((web/'kitten.js').read_text())]
html=html.replace('</body>','\n'.join(parts)+'\n</body>')
target=root/'Kitten32.html'
target.write_text(html)
print(target.name,target.stat().st_size)
with ZipFile(root/'Kitten32-offline.zip','w',ZIP_DEFLATED) as z:
    z.write(target,target.name)
