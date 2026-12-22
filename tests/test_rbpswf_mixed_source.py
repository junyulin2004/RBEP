"""Small source-contract test; not a replacement for the recorded cluster runs."""
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


class MixedSource(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cpp = (ROOT / 'LAMMPS/src/KSPACE/rbpswf.cpp').read_text(encoding='utf-8')
        cls.header = (ROOT / 'LAMMPS/src/KSPACE/rbpswf.h').read_text(encoding='utf-8')

    def test_vector_trig(self):
        self.assertIn('*cos_out = _mm512_cos_ps(x)', self.cpp)
        self.assertIn('return _mm512_sin_ps(x)', self.cpp)
        self.assertNotIn('#define LMP_RBPSWF_JOINT_SINCOS', self.cpp)
        self.assertEqual(self.cpp.count('#if defined(LMP_RBPSWF_JOINT_SINCOS)'), 2)
        self.assertIn('Sin = batch_sincos(Moment, &Cos);', self.cpp)
        self.assertIn('Sin = batch_sincos(moment, &Cos);', self.cpp)

    def test_precision_partition(self):
        for token in ('auto &midterm=workspace.midterm',
                      'auto &mode_k2=workspace.mode_k2', 'const BatchReal rho2',
                      'const BatchReal virial_prefactor', 'double reciprocal_energy = 0.0',
                      'MPI_Allreduce(Rho.data(), Rho_All.data(), 2 * P, BATCH_MPI_REAL'):
            self.assertIn(token, self.cpp)

    def test_support_guard(self):
        self.assertIn('64.0 * std::numeric_limits<double>::epsilon()', self.cpp)
        self.assertIn('LMP_RBPSWF_REQUIRE_RBE_MIXED', self.cpp)

    def test_box_update_opt_in(self):
        self.assertIn('box_update', self.cpp)
        self.assertIn('box_update', self.header)


if __name__ == '__main__':
    unittest.main()
