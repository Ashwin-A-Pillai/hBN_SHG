"""Read the pump table and template once. Keep the original decimal precision."""

import csv
from pathlib import Path

with open("CSV/pump.csv", newline="") as stream:
    energy = {row["record"]: row["pump_eV"] for row in csv.DictReader(stream)}

template = Path("Inputs/Y_FLQ.in").read_text()


def pump_input(record):
    return template.replace("@PUMP_EV@", energy[record])
