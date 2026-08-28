import unittest

import simulate_strategy
from npc_strategy import NPCDecision
from simulate_strategy import PROFILE_IDS, build_representative_scenarios, run_scenarios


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
        self.assertEqual(self.report["allocation"]["stratum_count"], 44)
        scenario_total = sum(
            scenario["decision_count"]
            for scenario in self.report["scenarios"].values()
        )
        self.assertEqual(scenario_total, 10_000)

        stratum_total = 0
        stratum_count = 0
        expected_per_stratum = {227, 228}
        for scenario in self.report["scenarios"].values():
            self.assertEqual(set(scenario["profiles"]), set(PROFILE_IDS))
            profile_total = sum(
                profile["decision_count"]
                for profile in scenario["profiles"].values()
            )
            self.assertEqual(profile_total, scenario["decision_count"])
            for profile in scenario["profiles"].values():
                self.assertIn(profile["decision_count"], expected_per_stratum)
                stratum_total += profile["decision_count"]
                stratum_count += 1
        self.assertEqual(stratum_count, 44)
        self.assertEqual(stratum_total, 10_000)

    def test_scenario_matrix_covers_every_required_poker_context(self):
        self.assertEqual(set(self.report["scenarios"]), REQUIRED_SCENARIOS)
        for scenario in self.report["scenarios"].values():
            self.assertTrue(scenario["profiles"])
            for profile in scenario["profiles"].values():
                self.assertEqual(
                    sum(profile["action_counts"].values()),
                    profile["decision_count"],
                )
                self.assertIn("final_sizing_frequencies", profile)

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

    def test_final_sizing_uses_actual_target_instead_of_sampled_bucket(self):
        scenario = next(
            item for item in build_representative_scenarios()
            if item.name == "facing_large_bet"
        )
        observation = scenario.observation("profile_1")
        sampled_small = NPCDecision(
            "raise", 300, {"sizing": {"bucket": 0.35}}
        )
        sampled_large = NPCDecision(
            "raise", 300, {"sizing": {"bucket": 1.10}}
        )
        self.assertEqual(
            simulate_strategy.final_sizing_category(sampled_small, observation),
            "large",
        )
        self.assertEqual(
            simulate_strategy.final_sizing_category(sampled_large, observation),
            "large",
        )

    def test_direct_and_converted_all_in_share_the_final_category(self):
        scenario = next(
            item for item in build_representative_scenarios()
            if item.name == "shallow_stack"
        )
        observation = scenario.observation("profile_1")
        direct = NPCDecision("all_in", None, {"sampled_action": "all_in"})
        converted = NPCDecision(
            "all_in",
            None,
            {
                "sampled_action": "raise",
                "sizing": {"final_target": 80, "conversion": "clamped_to_all_in"},
            },
        )
        self.assertEqual(
            simulate_strategy.final_sizing_category(direct, observation), "all_in"
        )
        self.assertEqual(
            simulate_strategy.final_sizing_category(converted, observation), "all_in"
        )

    def test_clamped_scenarios_report_player_visible_final_sizes(self):
        large_bet = self.report["scenarios"]["facing_large_bet"]
        for profile in large_bet["profiles"].values():
            self.assertEqual(profile["final_sizing_counts"]["small"], 0)
            self.assertEqual(profile["final_sizing_counts"]["medium"], 0)
            self.assertEqual(
                profile["final_sizing_counts"]["large"],
                profile["action_counts"]["raise"],
            )
            self.assertEqual(
                profile["final_sizing_counts"]["all_in"],
                profile["action_counts"]["all_in"],
            )

        shallow = self.report["scenarios"]["shallow_stack"]
        for profile in shallow["profiles"].values():
            self.assertEqual(profile["final_sizing_counts"]["large"], 0)
            self.assertEqual(
                profile["final_sizing_counts"]["all_in"],
                profile["action_counts"]["all_in"],
            )
            expected_denominator = (
                profile["action_counts"]["raise"]
                + profile["action_counts"]["all_in"]
            )
            self.assertEqual(
                profile["final_sizing_decision_count"], expected_denominator
            )
            self.assertEqual(
                sum(profile["final_sizing_counts"].values()), expected_denominator
            )

    def test_report_summarizes_final_sizing_by_strength_group(self):
        summaries = self.report["postflop_final_sizing_by_strength"]
        self.assertEqual(set(summaries), {"strong", "marginal", "weak"})
        for summary in summaries.values():
            self.assertGreater(summary["decision_count"], 0)
            self.assertEqual(
                sum(summary["counts"].values()), summary["decision_count"]
            )
            self.assertAlmostEqual(sum(summary["frequencies"].values()), 1.0)

    def test_profile_sizing_summary_is_explicitly_final_and_auditable(self):
        summaries = self.report["profile_final_sizing"]
        self.assertEqual(set(summaries), set(PROFILE_IDS))
        for summary in summaries.values():
            self.assertGreater(summary["decision_count"], 0)
            self.assertEqual(
                sum(summary["counts"].values()), summary["decision_count"]
            )
            self.assertAlmostEqual(sum(summary["frequencies"].values()), 1.0)

    def test_report_is_reproducible_for_the_same_seed(self):
        self.assertEqual(
            self.report,
            run_scenarios(decisions=10_000, seed=20260827),
        )


if __name__ == "__main__":
    unittest.main()
