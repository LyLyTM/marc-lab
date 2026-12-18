import unittest

import numpy as np

from marc_lab.core import (
    final_loss,
    log_field,
    memory_saving,
    projection_error,
    rc_reconstruct,
    rel_err,
    rowcol_basis,
    run_quadratic,
    spectrum_capture,
    state_scalars,
    static_errors,
)


class TestCore(unittest.TestCase):
    def test_rc_exact_on_rank1_multiplicative(self):
        rng = np.random.default_rng(0)
        s = np.outer(np.exp(rng.standard_normal(30)),
                     np.exp(rng.standard_normal(40)))
        self.assertLess(rel_err(s, rc_reconstruct(s)), 1e-12)

    def test_rc_preserves_row_and_column_means(self):
        rng = np.random.default_rng(1)
        s = np.exp(rng.standard_normal((25, 35)))
        rec = rc_reconstruct(s)
        self.assertTrue(np.allclose(rec.mean(axis=1), s.mean(axis=1)))
        self.assertTrue(np.allclose(rec.mean(axis=0), s.mean(axis=0)))

    def test_rc_rejects_negative_and_handles_zero(self):
        with self.assertRaises(ValueError):
            rc_reconstruct(np.array([[1.0, -1.0]]))
        self.assertTrue(np.all(rc_reconstruct(np.zeros((3, 4))) == 0))

    def test_log_field_entry_share_controls_rc_visibility(self):
        rng = np.random.default_rng(2)
        s = np.exp(log_field(rng, 32, 32, amp=1.2, entry_share=0.0))
        self.assertLess(rel_err(s, rc_reconstruct(s)), 1e-10)
        s = np.exp(log_field(rng, 32, 32, amp=1.2, entry_share=1.0))
        self.assertGreater(rel_err(s, rc_reconstruct(s)), 0.5)

    def test_static_marc_beats_direct_when_predictable(self):
        hi = static_errors(rho=0.8, entry_share=0.5)
        self.assertLess(hi["marc_v"], 0.5 * hi["direct_v"])
        self.assertLess(hi["marc_u"], hi["direct_u"])

    def test_static_gain_shrinks_when_unpredictable(self):
        lo = static_errors(rho=0.2, entry_share=0.5)
        hi = static_errors(rho=0.8, entry_share=0.5)
        gain_lo = 1 - lo["marc_v"] / lo["direct_v"]
        gain_hi = 1 - hi["marc_v"] / hi["direct_v"]
        self.assertLess(gain_lo, gain_hi)
        self.assertLess(gain_lo, 0.15)

    def test_static_sampling_noise_erodes_both(self):
        clean = static_errors(rho=0.8, entry_share=0.25)
        noisy = static_errors(rho=0.8, entry_share=0.25, sample_window=10)
        self.assertGreater(noisy["marc_v"], clean["marc_v"])
        self.assertGreater(noisy["direct_v"], clean["direct_v"])

    def test_rowcol_basis_dimension_and_orthonormality(self):
        q = rowcol_basis(10, 12)
        self.assertEqual(q.shape, (120, 21))  # m + n - 1
        self.assertTrue(np.allclose(q.T @ q, np.eye(21), atol=1e-10))

    def test_spectrum_aligned_beats_random(self):
        cap = spectrum_capture(decay=1.0)
        self.assertGreater(cap["aligned_capture"], 0.5)
        self.assertAlmostEqual(cap["random_capture"],
                               cap["random_expected"], delta=0.05)
        self.assertAlmostEqual(cap["tail_mass"],
                               1 - cap["aligned_capture"], places=9)

    def test_projection_error_matches_tail_mass(self):
        cap = spectrum_capture(decay=1.0)
        err = projection_error(amplitude=2.0)
        self.assertAlmostEqual(err, 4.0 * cap["tail_mass"],
                               delta=0.15 * 4.0 * cap["tail_mass"])

    def test_state_scalars(self):
        self.assertEqual(state_scalars("adam", 100, 200), 40_000)
        self.assertEqual(state_scalars("marc", 100, 200), 20_300)
        self.assertEqual(state_scalars("direct", 100, 200), 20_300)
        self.assertEqual(state_scalars("sgd", 100, 200), 20_000)
        with self.assertRaises(ValueError):
            state_scalars("nope", 2, 2)

    def test_quadratic_ordering_adam_marc_direct(self):
        self.assertLess(final_loss("adam"), final_loss("marc"))
        self.assertLess(final_loss("marc"), final_loss("direct"))

    def test_quadratic_drift_hurts_direct_most(self):
        base = {k: final_loss(k) for k in ("marc", "direct")}
        drift = {k: final_loss(k, drift=True) for k in ("marc", "direct")}
        self.assertGreater(drift["direct"] / base["direct"],
                           drift["marc"] / base["marc"])

    def test_quadratic_trace_shape_and_determinism(self):
        a = run_quadratic("marc", seed=3)
        self.assertEqual(a, run_quadratic("marc", seed=3))
        self.assertEqual(len(a), 6)
        self.assertTrue(all(np.isfinite(a)))

    def test_memory_saving_arithmetic(self):
        out = memory_saving(1024, 1024, state_fraction=0.44)
        self.assertAlmostEqual(out["state_reduction"], 0.499, delta=0.001)
        self.assertAlmostEqual(out["peak_saving"], 0.22, delta=0.005)


if __name__ == "__main__":
    unittest.main()
