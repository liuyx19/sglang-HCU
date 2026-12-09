"""Generate the gather and return entry points from the vendor W4A8 source."""
from pathlib import Path
import sys

from base_down_builder import patch
from direct_gate import source as gate_source
from protocol_builder import source as return_source


def generate(native):
    original = native.read_text(encoding="utf-8")
    directory = Path(__file__).resolve().parent
    programs = {
        "direct_gate.hip": gate_source(original),
        "r1_down.hip": return_source(original, "R1"),
        "r2_down.hip": return_source(original, "R2"),
        "down_return.hip": patch(original, coalesced=True),
    }
    for name, source in programs.items():
        (directory / name).write_text(source, encoding="utf-8")


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
