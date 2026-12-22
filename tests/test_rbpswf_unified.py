"""Self-contained MPI tests for the public rbpswf and lj/cut/coul/esp styles.

Run with python3 tests/test_rbpswf_unified.py /absolute/path/to/lmp
on a machine with 8 MPI slots. No archived inputs or extra pair styles.
"""
import argparse
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile


def configuration(options="", table="", newton="on", second_lj=False):
    # A fixed, neutral two-type cell with a partial final neighbor block.
    # Type 2 carries the only LJ interaction in the packing tests.
    atoms = []
    for i in range(4):
        for j in range(4):
            for k in range(4):
                atom_type = 1 + (i + j + k) % 2
                atoms.append(f"create_atoms {atom_type} single {3*i+1} {3*j+1} {3*k+1}")
    return f"""units real
atom_style charge
newton {newton}
region cell block 0 32 0 32 0 32
create_box 2 cell
{chr(10).join(atoms)}
mass * 12
set type 1 charge 0.35
set type 2 charge -0.35
pair_style lj/cut/coul/esp 10 10
pair_coeff * * 0 0
pair_coeff 2 2 0.12 2.1
{"pair_coeff 1 1 0.10 2" if second_lj else ""}
{"pair_modify " + table if table else ""}
kspace_style rbpswf 37 0.001 {options}
thermo 100
thermo_style custom step atoms temp
"""


def run(binary, text, ranks=8, fail=None):
    with tempfile.TemporaryDirectory(prefix="rbep-test-") as d:
        root = Path(d)
        (root / "input").write_text(text)
        p = subprocess.run(
            ["mpiexec", "-n", str(ranks), str(binary), "-in", "input", "-log", "none"],
            cwd=d, env=dict(os.environ, RBPSWF_SEED="174763", OMP_NUM_THREADS="1"),
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, timeout=120, check=False)
        if fail:
            assert p.returncode != 0 and fail in p.stdout, p.stdout
            return
        assert p.returncode == 0 and "Total wall time:" in p.stdout, p.stdout
        assert not re.search(r"\b(nan|inf)\b|ERROR:|Lost atoms", p.stdout, re.I), p.stdout
        return p.stdout, (root / "forces").read_bytes()


def data(raw):
    frames = []
    for block in raw.decode().split("ITEM: TIMESTEP\n")[1:]:
        lines = block.splitlines()
        assert int(lines[2]) == 64 and len(lines) == 72
        values = []
        for i, line in enumerate(lines[8:]):
            row = line.split()
            assert int(row[0]) == i + 1
            values.extend(map(float, row[1:]))
        assert all(map(math.isfinite, values))
        frames.append(values)
    assert frames
    return frames


def relative(a, b):
    assert len(a) == len(b)
    return math.sqrt(math.fsum((x-y)**2 for x, y in zip(a, b)) / math.fsum(y*y for y in b))


def check(binary):
    observe = """dump f all custom 1 forces id fx fy fz
dump_modify f sort id format float %.17g
"""
    # For a fixed seed and D, bulk communication may only change when samples
    # arrive. Verify tails, an interrupted batch, same-step reuse, and controls.
    def sample(options="", ranks=8, steps="run 19\n", block=8):
        log, raw = run(binary, configuration(options) + observe + steps, ranks)
        assert f"mode_block={block}" in log
        assert len(data(raw)) == 20
        return log, raw

    log, default = sample()
    assert "MH thinning = 5;" in log and "RBEP near: compact" in log
    assert default == sample("1 sampler mh thin 5 prefetch 1", block=1)[1]
    assert default == sample("thin 5 prefetch auto", steps="run 9\nrun 10 pre no\n")[1]
    assert default == sample("thin 5 opt_cache yes")[1]
    assert default == sample("2 thin 5", block=1)[1]
    assert default == sample("thin 5 prefetch 4", block=1)[1]
    assert default == sample("thin 5 box_update yes", block=1)[1]
    assert sample("thin 2")[1] == sample("thin 2 prefetch 1", block=1)[1] != default
    assert sample("sampler iid", block=1)[1] != default
    sample(ranks=1, block=1)
    run(binary, configuration("thin 0") + "run 0\n", 1, fail="thin must be positive")
    run(binary, configuration("prefetch 9") + "run 0\n", 8, fail="prefetch must be in")
    # A dump each step can request tallies. Use store/state to capture a real
    # force-only call before the final step, then compare it with the full loop.
    stored = """fix hold all store/state 2 fx fy fz
run 3
write_dump all custom forces id f_hold[1] f_hold[2] f_hold[3] modify sort id format float %.17g
"""
    for kwargs, packed in [({}, True), ({"second_lj": True}, False), ({"newton": "off"}, False)]:
        log, fast = run(binary, configuration(**kwargs) + stored)
        assert ("packed 32-neighbor force loop, LJ type 2" in log) == packed
        _, full = run(binary, configuration(**kwargs) + observe + "run 3\n")
        assert relative(data(fast)[0], data(full)[2]) < 1.e-13
        log, direct = run(binary, configuration(table="table 0", **kwargs) + stored)
        assert "RBEP near: direct" in log
        assert relative(data(fast)[0], data(direct)[0]) < 1.e-8
    log, _ = run(binary, configuration(table="table 11") + stored)
    assert "RBEP near: bitmap" in log and "packed 32-neighbor" not in log
    # single() is used by pair_write. Sweep across the inner boundary and
    # the outer cutoff, using pure opposite charges (no cross LJ term).
    radial = "pair_write 1 2 9003 r 1.0 10.002 forces screened 1.0 -1.0\n"
    tables = []
    for setting in ("", "table 0"):
        _, raw = run(binary, configuration(table=setting) + radial, ranks=1)
        values = [list(map(float,row.split()[1:])) for row in raw.decode().splitlines()
                  if row.strip() and row.split()[0].isdigit()]
        assert len(values) == 9003
        tables.append(values)
    for approx, direct in zip(*tables):
        assert approx[0] == direct[0]
        if direct[0] <= 2 or direct[0] >= 10:
            assert approx == direct
        for k in (1, 2):
            assert abs(approx[k]-direct[k]) < 1.e-8

    # Check the tally path as well as total forces.
    tallies = """compute ep all pe/atom pair
compute st all stress/atom NULL pair
dump f all custom 1 forces id fx fy fz c_ep c_st[1] c_st[2] c_st[3] c_st[4] c_st[5] c_st[6]
dump_modify f sort id format float %.17g
run 2
"""
    _, approx = run(binary, configuration() + tallies)
    _, direct = run(binary, configuration(table="table 0") + tallies)
    for a, b in zip(data(approx), data(direct)):
        for lo, hi in ((0, 3), (3, 4), (4, 10)):
            assert relative([x for i,x in enumerate(a) if lo <= i % 10 < hi],
                            [x for i,x in enumerate(b) if lo <= i % 10 < hi]) < 1.e-8
    print("PASS same-D replay, default D5, numeric prefetch, force packing, fallbacks and tallies")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=Path)
    check(parser.parse_args().binary.resolve(strict=True))
