import unittest

from simulate_strategy import run_scenarios


REQUIRED_SCENARIOS = {
    "early_unopened_preflop",
    "late_unopened_preflop",
    "facing_preflop_raise",
    "strong_postflop",
    "marginal_made_hand",
    "weak_with_initiative",
    "weak_without_initiative",
    "live_draw",
    "shallow_stack",
    "facing_small_bet",
    "facing_large_bet",
}


class TestStrategyStatistics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = run_scenarios(decisions=10_000, seed=20260827)

    def test_report_accounts_for_exactly_ten_thousand_legal_decisions(self):
        self.assertEqual(self.report["decision_count"], 10_000)
        self.assertEqual(self.report["illegal_action_count"], 0)
        scenario_total = sum(
            scenario["decision_count"]
            for scenario in self.report["scenarios"].values()
        )
        self.assertEqual(scenario_total, 10_000)

    def test_scenario_matrix_covers_every_required_poker_context(self):
        self.assertEqual(set(self.report["scenarios"]), REQUIRED_SCENARIOS)
        for scenario in self.report["scenarios"].values():
            self.assertTrue(scenario["profiles"])
            for profile in scenario["profiles"].values():
                self.assertEqual(
                    sum(profile["action_counts"].values()),
                    profile["decision_count"],
                )
                self.assertIn("sizing_frequencies", profile)

    def test_scenario_contexts_represent_the_named_poker_situations(self):
        scenarios = self.report["scenarios"]
        self.assertEqual(
            scenarios["early_unopened_preflop"]["context"]["position"], "utg"
        )
        self.assertEqual(
            scenarios["late_unopened_preflop"]["context"]["position"], "button"
        )
        self.assertEqual(
            scenarios["facing_preflop_raise"]["context"]["prior_raise_count"], 1
        )
        self.assertEqual(scenarios["strong_postflop"]["strength_group"], "strong")
        self.assertEqual(
            scenarios["marginal_made_hand"]["strength_group"], "marginal"
        )
        self.assertTrue(
            scenarios["weak_with_initiative"]["context"]["had_initiative"]
        )
        self.assertFalse(
            scenarios["weak_without_initiative"]["context"]["had_initiative"]
        )
        self.assertGreaterEqual(
            scenarios["live_draw"]["context"]["draw_strength"], 0.50
        )
        self.assertLess(
            scenarios["shallow_stack"]["context"]["effective_stack_bb"], 10.0
        )
        small = scenarios["facing_small_bet"]["context"]
        large = scenarios["facing_large_bet"]["context"]
        self.assertLess(small["pot_odds"], large["pot_odds"])

    def test_some_profiles_raise_unopened_pots_at_visible_rate(self):
        rates = self.report["unopened_preflop"]["raise_rate_by_profile"]
        self.assertTrue(any(0.12 <= rate <= 0.45 for rate in rates.values()))

    def test_action_distributions_overlap_for_each_strength_group(self):
        self.assertEqual(
            set(self.report["postflop_overlap"]), {"strong", "marginal", "weak"}
        )
        for distribution in self.report["postflop_overlap"].values():
            active = [rate for rate in distribution.values() if rate >= 0.03]
            self.assertGreaterEqual(len(active), 2)

    def test_strong_hands_sometimes_delay_and_draws_sometimes_attack(self):
        self.assertGreaterEqual(self.report["strong_hand"]["passive_rate"], 0.08)
        self.assertGreaterEqual(self.report["draw"]["aggressive_rate"], 0.12)

    def test_profiles_have_measurably_different_long_run_frequencies(self):
        vectors = list(self.report["frequency_vectors"].values())
        max_gap = max(
            abs(left[0] - right[0])
            for left in vectors
            for right in vectors
        )
        self.assertGreaterEqual(max_gap, 0.08)

    def test_report_is_reproducible_for_the_same_seed(self):
        self.assertEqual(
            self.report,
            run_scenarios(decisions=10_000, seed=20260827),
        )


if __name__ == "__main__":
    unittest.main()
