"""Regression tests for the router-only pilot selector."""

from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    from select_router_stability import (
        choose_parameters,
        collect_layer,
        kernel_tables,
        margin_diagnostic,
        pack_split,
        sample_positions,
    )
finally:
    sys.path.pop(0)


class RouterStabilitySelectorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        self.weight = torch.eye(4)

    def test_paired_replay_counts_signed_rank_moves_and_stable_ties(self):
        # Clean order is [0, 1, 2, 3]. At m=1, expert 2 overtakes 1 while
        # expert 0 stays ahead. At m=0.25, experts 1 and 2 tie.
        row = {
            "inputs": torch.tensor([[3.0, 2.0, 1.0, 0.0]]),
            "clean_logits": torch.tensor([[3.0, 2.0, 1.0, 0.0]]),
            "selected_ids": torch.tensor([[1, 0]]),
            "noise": torch.tensor([[0.0, -1.0, 1.0, 0.0]]) / (1.25**0.5),
        }
        count, crossing, plateau, scores, _ = collect_layer(
            row, self.weight, 2, (.25, 1.0), kernel_tables(4, (0, 1)), 13,
        )
        self.assertEqual(count.tolist(), [1, 1, 0, 0])
        self.assertEqual(crossing.tolist(), [[0, 0, 0, 0], [0, 1, 0, 0]])
        self.assertEqual(plateau[:, 1, :].tolist(), [[1, 1], [0, 1]])
        self.assertAlmostEqual(scores[1, 1, 0].item(), 0.36787944117144233)
        self.assertEqual(scores[1, 1, 1].item(), 1.0)

    def test_native_cutoff_tie_can_select_a_different_id(self):
        row = {
            "inputs": torch.tensor([[3.0, 2.0, 2.0, 0.0]]),
            "clean_logits": torch.tensor([[3.0, 2.0, 2.0, 0.0]]),
            "selected_ids": torch.tensor([[0, 2]]),
            "noise": torch.zeros(1, 4),
        }
        count, _, plateau, _, _ = collect_layer(
            row, self.weight, 2, (1.0,), kernel_tables(4, (0,)), 13,
        )
        self.assertEqual(count.tolist(), [1, 0, 1, 0])
        self.assertEqual(plateau[0, :, 0].tolist(), [1, 0, 1, 0])

    def test_fit_weights_whole_packs_equally_and_keeps_holdout_separate(self):
        def pack(count, crossing):
            hidden = torch.tensor([[3.0, 2.0, 1.0, 0.0]]).repeat(count, 1)
            noise = torch.tensor([[0.0, -1.0, 1.0, 0.0]]).repeat(count, 1) / (1.25**0.5)
            if not crossing:
                noise.zero_()
            return {"layers": {0: {"inputs": hidden, "clean_logits": hidden,
                                  "selected_ids": torch.tensor([[0, 1]]).repeat(count, 1), "noise": noise}}}

        payload = {
            "top_k": 2, "gate_weights": {0: self.weight},
            "packs": {0: pack(1, True), 1: pack(20, False), 2: pack(2, False), 3: pack(2, False)},
        }
        result = choose_parameters(payload, [0, 1], [2, 3], (.25, 1.0), (0, 1), 42, (.5,), 1)
        self.assertEqual(result["fit_winner"], {"multiplier": 1.0, "delta": 0})
        self.assertEqual(result["holdout_winner"], {"multiplier": .25, "delta": 0})
        self.assertEqual(result["status"], "tentative")
        best = next(c for c in result["candidates"] if (c["multiplier"], c["delta"]) == (1.0, 0))
        self.assertEqual(best["fit"]["objective"], .5)
        self.assertEqual(best["holdout"]["objective"], 0)
        self.assertAlmostEqual(best["fit"]["event_plateau"], 41 / 42)
        self.assertAlmostEqual(result["fit_runner_up"]["fit_paired_objective_gap"], .5)
        self.assertAlmostEqual(result["fit_runner_up"]["fit_paired_gap_standard_error"], .5)
        with self.assertRaisesRegex(ValueError, "unique and disjoint"):
            choose_parameters(payload, [0, 1], [1, 2], (.25, 1.0), (0, 1), 42, (.5,), 1)

        unresolved = choose_parameters(payload, [1, 2], [3], (.25, 1.0), (0, 1), 42, (.5,), 1)
        self.assertEqual(unresolved["status"], "insufficient_evidence")
        self.assertIsNone(unresolved["proposal"])

    def test_uninformative_holdout_does_not_confirm_fit_winner(self):
        hidden = torch.tensor([[3.0, 2.0, 1.0, 0.0]])
        row = {"inputs": hidden, "clean_logits": hidden, "selected_ids": torch.tensor([[0, 1]])}
        fit_noise = torch.tensor([[0.0, -1.0, 2.5, 0.0]]) / (1.25**0.5)
        payload = {
            "top_k": 2,
            "gate_weights": {0: self.weight},
            "packs": {
                i: {"layers": {0: {**row, "noise": fit_noise if i < 2 else torch.zeros_like(hidden)}}}
                for i in range(4)
            },
        }
        result = choose_parameters(payload, [0, 1], [2, 3], (.25, 1.0), (0, 1), 42, (.5,), 1)
        self.assertEqual(result["proposal"], {"multiplier": .25, "delta": 0})
        self.assertEqual(result["status"], "tentative")
        self.assertIn("holdout grid has no unique positive objective maximum", result["reasons"])

    def test_sampling_and_split_are_reproducible(self):
        mask = torch.tensor([0, 1, 0, 1, 1, 0, 1, 1])
        self.assertEqual(sample_positions(mask, 2).tolist(), [3, 6])
        self.assertEqual(sample_positions(mask, 8).tolist(), [1, 3, 4, 6, 7])
        fit, holdout = pack_split([6, 2, 8, 7, 1, 11], None, None, 23)
        self.assertEqual((fit, holdout), pack_split([1, 2, 6, 7, 8, 11], None, None, 23))
        self.assertEqual(len(fit), 4)
        self.assertTrue(set(fit).isdisjoint(holdout))
        with self.assertRaisesRegex(ValueError, "unique and disjoint"):
            pack_split([1, 2, 3], [1, 2], [2, 3], 23)

    def test_pairwise_margin_root_uses_mean_probability(self):
        margin = torch.tensor([[2.0, 4.0], [2.0, 4.0]], dtype=torch.float64)
        result = margin_diagnostic([margin], 8)
        self.assertEqual(result["ranks"], [4, 9])
        self.assertAlmostEqual(result["ideal_multiplier"], (2 / 1.2815515655446004)**2)
        self.assertLess(result["ideal_rank1_overtake_at_multiplier"], 0.01)


if __name__ == "__main__":
    unittest.main()
