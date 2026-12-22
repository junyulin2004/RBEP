"""Release packaging checks; no LAMMPS run or new physics validation."""
import hashlib
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


class OptimizedSource(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = json.loads((ROOT / "docs/RBEP_UNIFIED_SOURCE.json").read_text())
        cls.history = json.loads((ROOT / "docs/RBEP_OPTIMIZED_SOURCE.json").read_text())
        cls.cpp = (ROOT / "LAMMPS/src/KSPACE/rbpswf.cpp").read_text(encoding="utf-8")
        cls.header = (ROOT / "LAMMPS/src/KSPACE/rbpswf.h").read_text(encoding="utf-8")
        cls.pair = (ROOT / "LAMMPS/src/KSPACE/pair_lj_cut_coul_esp.cpp").read_text(encoding="utf-8")
        cls.mh = (ROOT / "LAMMPS/src/KSPACE/rbpswf_mh.h").read_text(encoding="utf-8")
        cls.workspace = (ROOT / "LAMMPS/src/KSPACE/rbpswf_workspace.h").read_text(encoding="utf-8")

    def test_tested_module_bytes(self):
        self.assertEqual(set(self.record["source_sha256"]),
                         {"rbpswf.cpp", "rbpswf.h", "rbpswf_mh.h", "rbpswf_workspace.h",
                          "pair_lj_cut_coul_esp.cpp", "pair_lj_cut_coul_esp.h", "esp_compact_table.h"})
        for name in ("rbpswf_mh.h", "rbpswf_workspace.h"):
            self.assertEqual(self.history["source_sha256"][name], self.record["source_sha256"][name])
        for name, expected in self.record["source_sha256"].items():
            with self.subTest(file=name):
                data = (ROOT / "LAMMPS/src/KSPACE" / name).read_bytes()
                self.assertEqual(hashlib.sha256(data).hexdigest(), expected)

    def test_defaults_and_rank_bound(self):
        self.assertEqual(self.record["defaults"]["thin"], 5)
        self.assertEqual(self.record["defaults"]["prefetch"], "auto")
        self.assertIn("default_thin = 5;", self.header)
        for token in ("mh_thin(default_thin)", "mh_thin = default_thin;", "bool automatic = true;",
                      "opt_cache = opt_soa = false; prefetch_ranks = 1;",
                      "prefetch_ranks < 1 || prefetch_ranks > nprocs"):
            self.assertIn(token, self.cpp)

    def test_redraw_and_retained_legal_rejection(self):
        self.assertIn("if (!representable || candidate == Mode{0, 0, 0}) continue;", self.mh)
        self.assertIn("if (proposed_weight == 0.0) continue;", self.mh)
        self.assertIn("return accept(current, weight, log_q, candidate, proposed_weight,", self.mh)
        self.assertIn("attempt < 1000000", self.mh)
        self.assertIn("RBEP legal-proposal redraw limit exceeded", self.mh)

    def test_cache_limits_and_fallbacks(self):
        for token in ("64u * 1024u * 1024u", "max_bytes = 1024u * 1024u",
                      "if (!enabled_) return direct(m);", "virial_mode_valid.assign(p, 0);"):
            self.assertIn(token, self.workspace)

    def test_prefetch_box_safety(self):
        self.assertIn("!domain->box_change_size && !domain->box_change_shape", self.cpp)
        self.assertIn("prefetch_valid = false;", self.cpp)
        self.assertIn("MPI_Bcast(K.data(), 3 * P, MPI_INT, this_rank, world)", self.cpp)
        self.assertIn("block_count = 0;", self.cpp)
        self.assertIn("auto_width = 8;", self.header)
        self.assertIn("draw_batch(timestep + me,", self.cpp)
        self.assertIn("update->laststep - timestep + 1", self.cpp)
        self.assertNotIn("mh_thin == 2", self.cpp)

    def test_near_scope(self):
        for token in ('force->kspace_match("rbpswf",1)', 'force->pair == this',
                      'ncoultablebits == 12', 'compact && !eflag && !evflag && force->newton_pair',
                      'atom->ntypes != 2', 'cut_ljsq[a][b] != cut_coulsq'):
            self.assertIn(token, self.pair)
        self.assertNotIn("profiles/", self.pair + self.cpp)

    def test_no_new_unselected_candidates(self):
        self.assertNotIn("opt_direct_soa", self.cpp)
        self.assertNotIn("MPI_Allgather(", self.cpp)
        # The optional joint-sincos branch stays disabled in the selected build.
        self.assertNotIn("#define LMP_RBPSWF_JOINT_SINCOS", self.cpp)
        self.assertFalse(self.record["defaults"]["joint_sincos"])
        self.assertEqual(self.record["defaults"]["opt_soa"], "no")


if __name__ == "__main__":
    unittest.main()
