"""Run from the directory containing the SAVE being checked."""

from pathlib import Path
from FLQ_Read import lattice

here = Path.cwd()
lat = lattice(here / "SAVE", driven=here.name == "FS_TDSHF")
for name in ("ndb.kindx", "ns.wf_fragments_1_1"):
    if not (here / "SAVE" / name).is_file():
        raise FileNotFoundError(here / "SAVE" / name)
print(f"{here}  scalar hBN, {len(lat.ibz_kpoints)} stored k points, {len(lat.red_kpoints)} in the full zone.")
