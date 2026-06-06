import math
import os
import sys
import unittest

sys.path.insert(0, os.getcwd())

import run_mcmc_inversion as mcmc


class MCMCInversionTests(unittest.TestCase):
    def test_fast_sse_matches_direct_field_sse(self):
        xs, ys = mcmc.build_grid()
        up = mcmc.footfall_up(xs, ys)
        down = mcmc.footfall_down(xs, ys)
        observed = mcmc.forward_field(
            {"N": 24000.0, "p_up": 0.7, "k": 2.5e-4, "H": 180.0, "env": 1.5e-4, "alpha": 0.012},
            up,
            down,
        )
        stats = mcmc.build_likelihood_stats(observed, up, down)
        candidate = {"N": 20000.0, "p_up": 0.62, "k": 3.0e-4, "H": 170.0, "env": 1.8e-4, "alpha": 0.014}

        direct = mcmc.forward_field(candidate, up, down)
        direct_sse = sum((a - b) ** 2 for a, b in zip(observed, direct))
        fast_sse = mcmc.fast_sse(candidate, stats)

        self.assertAlmostEqual(fast_sse, direct_sse, places=12)

    def test_rhat_is_one_for_identical_stationary_chains(self):
        chains = [
            [{"N": 10000.0 + i, "p_up": 0.5} for i in range(10)],
            [{"N": 10000.0 + i, "p_up": 0.5} for i in range(10)],
            [{"N": 10000.0 + i, "p_up": 0.5} for i in range(10)],
            [{"N": 10000.0 + i, "p_up": 0.5} for i in range(10)],
        ]
        rhats = mcmc.compute_rhat(chains, ["N", "p_up"])

        self.assertTrue(math.isclose(rhats["N"], 1.0, rel_tol=1e-12))
        self.assertTrue(math.isclose(rhats["p_up"], 1.0, rel_tol=1e-12))


if __name__ == "__main__":
    unittest.main()
