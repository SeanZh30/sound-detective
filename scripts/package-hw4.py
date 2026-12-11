"""Package the reproducible tracked project and final deliverables, not raw data."""
from pathlib import Path
import subprocess
import zipfile
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/hw4';OUT.mkdir(parents=True,exist_ok=True)
files=subprocess.check_output(['git','ls-files','-z'],cwd=ROOT).decode().split('\0')
with zipfile.ZipFile(OUT/'Sound-Detective-HW4.zip','w',zipfile.ZIP_DEFLATED) as z:
    for rel in files:
        if rel:
            path=ROOT/rel
            if path.is_file() and not path.is_symlink():z.write(path,'sound-detective/'+rel)
    for name in ['sound-detective-hw4-demo.mp4','browser-verification.json','video-metadata.json']:
        path=OUT/name
        if path.exists():z.write(path,name)
    z.write(ROOT/'training/hw4/report.pdf','HW4-report.pdf')
print(OUT/'Sound-Detective-HW4.zip')
