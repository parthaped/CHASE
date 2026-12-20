"""Copy Shiv's OAK sessions for local review without installing any calibration."""
from pathlib import Path
import shutil
here = Path(__file__).resolve().parent
app = Path.cwd()
if app.name not in ('CHASE-Mac', 'CHASE-Windows') or not (app/'chase.py').is_file():
    raise SystemExit('Run from the platform folder.')
source = here/'sessions'/'poses-1ae6e9b2ad2cca2e'
weights = list(source.glob('oak/run-*/model.pt'))
if len(weights) != 3 or any(p.stat().st_size != 206450603 for p in weights):
    raise SystemExit('Run git lfs pull before importing.')
legacy = app.parent/'CHASE-V3'
dest = (legacy if legacy.is_dir() else app)/'sessions'/source.name
if dest.exists():
    raise SystemExit(f'Already exists. Leaving {dest} untouched.')
shutil.copytree(source, dest)
print('Imported', dest)
