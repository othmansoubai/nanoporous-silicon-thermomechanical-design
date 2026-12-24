#!/usr/bin/env python3
# =============================================================================
# make_tmap_deck.py - builds in.nemd_tmap from the production NEMD deck
# -----------------------------------------------------------------------------
# in.nemd_tmap = inputs/in.nemd_porous_20bin of the repository, VERBATIM, plus
# one block (between the markers "# >>> TMAP BEGIN" and "# <<< TMAP END")
# inserted right after the 20-bin temperature-profile fix. The block only
# averages temperatures (passive): structure, potential, thermostat, NVE
# switch, Mueller-Plathe exchange, run lengths and outputs are unchanged, so
# kappa_z from these runs is computed exactly as in the paper.
#
# The block assigns every atom ONCE, at the start of production, to its unit
# cell (bin edges a/8 below the lattice planes, so never on a plane; periodic
# wrap) -> 8 x 8 x 48 bins of 8 atoms, and averages the kinetic temperature of
# each bin: one sample every 100 steps, one output block per 100 ps.
#
# Self-check: removing the inserted block gives back the original deck exactly.
#
# Usage:  python make_tmap_deck.py [path/to/in.nemd_porous_20bin]
#         (default: ~/nanoporous-silicon-thermomechanical-design/inputs/...)
# =============================================================================
import hashlib
import sys
from pathlib import Path

DEFAULT = Path.home() / "nanoporous-silicon-thermomechanical-design/inputs/in.nemd_porous_20bin"
ANCHOR = "    file temp_profile_${label}_seed${seed}.dat"     # last line of the 20-bin fix

BLOCK = """# >>> TMAP BEGIN - temperature map (added; passive, no effect on the dynamics)
# Each atom is assigned ONCE (first sample of production) to its unit cell:
# bin edges a/8 below the lattice planes, periodic wrap, 8 x 8 x 48 bins.
# Kinetic temperature of each bin: sample every 100 steps, block = 100 ps.
variable ax_uc equal lx/8
variable ay_uc equal ly/8
variable az_uc equal lz/48
variable ix_uc atom floor((x-xlo+v_ax_uc/8-lx*floor((x-xlo+v_ax_uc/8)/lx))/v_ax_uc)
variable iy_uc atom floor((y-ylo+v_ay_uc/8-ly*floor((y-ylo+v_ay_uc/8)/ly))/v_ay_uc)
variable iz_uc atom floor((z-zlo+v_az_uc/8-lz*floor((z-zlo+v_az_uc/8)/lz))/v_az_uc)
variable cid_uc atom 1+v_ix_uc+8*v_iy_uc+64*v_iz_uc
compute tcells all chunk/atom v_cid_uc nchunk once ids once
fix tmap all ave/chunk 100 1000 100000 tcells temp file tmap_${label}_seed${seed}.dat
# <<< TMAP END
"""


def strip_block(text):
    """Remove the inserted block (used by the self-check)."""
    a = text.index("# >>> TMAP BEGIN")
    b = text.index("# <<< TMAP END") + len("# <<< TMAP END\n")
    return text[:a] + text[b:]


def main():
    src = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else DEFAULT
    original = src.read_text()
    assert original.count(ANCHOR + "\n") == 1, "anchor line not found exactly once - wrong deck?"
    deck = original.replace(ANCHOR + "\n", ANCHOR + "\n" + BLOCK)
    assert strip_block(deck) == original, "self-check failed: deck differs outside the block"
    out = Path(__file__).with_name("in.nemd_tmap")
    out.write_text(deck)
    sha = lambda s: hashlib.sha256(s.encode()).hexdigest()[:16]        # noqa: E731
    print(f"source : {src}  sha256 {sha(original)}")
    print(f"written: {out}  sha256 {sha(deck)}")
    print(f"PASS: identical to the production deck outside the {BLOCK.count(chr(10))}-line TMAP block")


if __name__ == "__main__":
    main()
