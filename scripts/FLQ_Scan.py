"""Analyze the fixed TD-HSEX scan after all 64 array tasks finish."""

from pathlib import Path
from FLQ_Pumps import energy, pump_input
from FLQ_Read import lattice
from FLQ_Basis import basis
from FLQ_SHG import response
from FLQ_Export import export

root = Path("FS_TDSHF")
if list(energy) != [f"FLQ_{i:03d}" for i in range(64)]:
    raise ValueError("Expected FLQ_000 through FLQ_063 in CSV/pump.csv.")

lat = lattice(root / "SAVE", driven=True)
projection = basis(lat)
results = []
for record, pump in energy.items():
    folder = root / record
    # Compare the input actually used with the common template and pump table.
    if (folder / f"Y_{record}.in").read_text() != pump_input(record):
        raise ValueError(f"Unexpected input in {folder}.")
    results.append(response(folder, float(pump), lat, projection))

export("LOG", results, projection)
