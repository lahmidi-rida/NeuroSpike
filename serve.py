"""Start the local training server with only the web assets exposed."""
import os
from pathlib import Path
from shutil import copyfile
import tempfile

ROOT = Path(__file__).resolve().parent

def prepare(target):
    for name in ['app.min.css','neurospike.svg','study.html','Report.html','results.csv','predictions.csv']:
        copyfile(ROOT/name, target/name)
    page = (ROOT/'index.html').read_text(encoding='utf8')
    for script in ['preview.js', 'recordings.js']:
        page = page.replace(f'<script src="./{script}"></script>', '')
    (target/'index.html').write_text(page,encoding='utf8')
    script = (ROOT/'app.min.js').read_text(encoding='utf8')
    for preview, live in [('Preview mode','Connected'),('Recorded runtime','Engine online'),('CPU · saved runs','CPU runtime')]:
        script = script.replace(preview,live)
    (target/'app.min.js').write_text(script,encoding='utf8')

if __name__ == '__main__':
    import uvicorn
    from api import app
    from fastapi.staticfiles import StaticFiles
    with tempfile.TemporaryDirectory() as directory:
        prepare(Path(directory))
        app.mount('/',StaticFiles(directory=directory,html=True))
        uvicorn.run(app,host='127.0.0.1',port=8000)
