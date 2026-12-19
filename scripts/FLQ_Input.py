"""Write only the TD-HSEX input for this job."""

import os
from pathlib import Path
from FLQ_Pumps import energy, pump_input

record = os.environ["FLQ_RECORD"]
folder = Path("FS_TDSHF") / record
folder.mkdir(exist_ok=True)

# Each array task writes in its own directory.
target = folder / f"Y_{record}.in"
target.write_text(pump_input(record))
print(f"{target}  {energy[record]} eV")
