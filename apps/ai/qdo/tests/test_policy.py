"""Deterministic unit tests for the QDO arbitration policy.

The policy is pure: every case fixes a residency/queue state and asserts the
exact decision. These are the PN-04 start-gate proofs for fairness, drain
gating, minimum residency and livelock detection.
"""

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "files"))

import policy  # noqa: E402


# Big engine n27 (sticky, high SLO weight) vs whole-card engine g20 (high volume,
# lower weight) — the two that cannot co-reside on the 24 GB B60.
def make_config(**overrides):
    cfg = dict(
        arbitrated={
            "n27": policy.ModelPolicy(priority=100),
            "g20": policy.ModelPolicy(priority=50),
        },
        min_residency_seconds=90.0,
        default_max_wait_seconds=180.0,
        livelock_window_seconds=300.0,
        livelock_max_swaps=4,
        livelock_backoff_factor=3.0,
        livelock_backoff_seconds=300.0,
        livelock_backoff_cap_seconds=600.0,
    )
    cfg.update(overrides)
    return policy.QdoConfig(**cfg)


class FreeCardTests(unittest.TestCase):
    def test_idle_card_no_demand_is_none(self):
        d = policy.decide(policy.QdoState(now=1000.0, resident=None), make_config())
        self.assertEqual(d.action, policy.NONE)

    def test_free_card_with_demand_loads_it(self):
        d = policy.decide(
            policy.QdoState(now=1000.0, resident=None, demand={"g20": 1}),
            make_config(),
        )
        self.assertEqual(d.action, policy.LOAD)
        self.assertEqual(d.target, "g20")
        self.assertEqual(d.fence, frozenset())

    def test_resident_with_no_contender_is_none(self):
        d = policy.decide(
            policy.QdoState(now=1000.0, resident="n27", resident_since=990.0),
            make_config(),
        )
        self.assertEqual(d.action, policy.NONE)


class MinResidencyTests(unittest.TestCase):
    def test_contender_inside_min_residency_is_held_and_fences_contender(self):
        # n27 loaded 10s ago (min_res 90s); g20 wants in but is lower priority.
        d = policy.decide(
            policy.QdoState(
                now=1000.0,
                resident="n27",
                resident_since=990.0,
                demand={"g20": 1},
                waiting_since={"g20": 990.0},
            ),
            make_config(),
        )
        self.assertEqual(d.action, policy.HOLD)
        self.assertEqual(d.target, "g20")
        self.assertEqual(d.reason, "min_residency_hold")
        self.assertEqual(d.fence, frozenset({"g20"}))

    def test_min_residency_elapsed_and_drained_swaps(self):
        d = policy.decide(
            policy.QdoState(
                now=1100.0,
                resident="n27",
                resident_since=1000.0,  # 100s >= 90s
                demand={"g20": 1},
                inflight={"n27": 0},
                waiting_since={"g20": 1000.0},
            ),
            make_config(),
        )
        self.assertEqual(d.action, policy.SWAP)
        self.assertEqual(d.evict, "n27")
        self.assertEqual(d.target, "g20")
        self.assertTrue(d.ready_to_unload)
        self.assertEqual(d.reason, "min_residency_elapsed")
        self.assertEqual(d.fence, frozenset({"n27"}))

    def test_swap_is_drain_gated_when_resident_still_in_flight(self):
        d = policy.decide(
            policy.QdoState(
                now=1100.0,
                resident="n27",
                resident_since=1000.0,
                demand={"g20": 1},
                inflight={"n27": 3},  # not drained
                waiting_since={"g20": 1000.0},
            ),
            make_config(),
        )
        self.assertEqual(d.action, policy.SWAP)
        self.assertFalse(d.ready_to_unload)  # controller must not unload yet
        self.assertEqual(d.fence, frozenset({"n27"}))  # drain the resident


class FairnessAndPriorityTests(unittest.TestCase):
    def test_higher_priority_starving_contender_preempts_min_residency(self):
        """Verify starving high-priority model preempts protection."""
        # g20 resident 10s ago; n27 (higher priority) has waited past max_wait.
        cfg = make_config()
        cfg.arbitrated["n27"] = policy.ModelPolicy(priority=100, max_wait_seconds=30.0)
        d = policy.decide(
            policy.QdoState(
                now=1000.0,
                resident="g20",
                resident_since=990.0,  # 10s, inside g20 min_res
                demand={"n27": 1},
                inflight={"g20": 0},
                waiting_since={"n27": 960.0},  # waited 40s >= 30s
            ),
            cfg,
        )
        self.assertEqual(d.action, policy.SWAP)
        self.assertEqual(d.target, "n27")
        self.assertEqual(d.reason, "priority_preempt_starving")

    def test_higher_priority_but_not_starving_still_holds(self):
        """Verify non-starving high-priority model respects protection."""
        cfg = make_config()
        cfg.arbitrated["n27"] = policy.ModelPolicy(priority=100, max_wait_seconds=30.0)
        d = policy.decide(
            policy.QdoState(
                now=1000.0,
                resident="g20",
                resident_since=990.0,
                demand={"n27": 1},
                inflight={"g20": 0},
                waiting_since={"n27": 985.0},  # waited 15s < 30s
            ),
            cfg,
        )
        self.assertEqual(d.action, policy.HOLD)

    def test_lower_priority_contender_cannot_preempt_min_residency(self):
        """Verify low-priority model cannot evict during protection."""
        # g20 (low priority, high volume) cannot evict the sticky n27 mid-window
        # no matter how long it has waited — protects the big engine.
        d = policy.decide(
            policy.QdoState(
                now=1000.0,
                resident="n27",
                resident_since=990.0,  # 10s, well inside 90s
                demand={"g20": 1},
                inflight={"n27": 0},
                waiting_since={"g20": 500.0},  # waited 500s
            ),
            make_config(),
        )
        self.assertEqual(d.action, policy.HOLD)

    def test_lower_priority_contender_served_once_min_residency_elapses(self):
        """Verify low-priority model swaps in after protection ends."""
        # Bounded wait for the low-priority engine: it gets the card when the
        # high-priority resident finishes its minimum residency.
        d = policy.decide(
            policy.QdoState(
                now=1081.0,
                resident="n27",
                resident_since=990.0,  # 91s >= 90s
                demand={"g20": 1},
                inflight={"n27": 0},
                waiting_since={"g20": 990.0},
            ),
            make_config(),
        )
        self.assertEqual(d.action, policy.SWAP)
        self.assertEqual(d.target, "g20")

    def test_best_contender_is_highest_priority(self):
        """Verify swap target is the highest-priority contender."""
        cfg = make_config(
            arbitrated={
                "n27": policy.ModelPolicy(priority=100),
                "g20": policy.ModelPolicy(priority=50),
                "w27": policy.ModelPolicy(priority=40),
            }
        )
        d = policy.decide(
            policy.QdoState(
                now=1200.0,
                resident="w27",
                resident_since=1000.0,  # min_res elapsed
                demand={"n27": 1, "g20": 1},
                inflight={"w27": 0},
                waiting_since={"n27": 1000.0, "g20": 1000.0},
            ),
            cfg,
        )
        self.assertEqual(d.action, policy.SWAP)
        self.assertEqual(d.target, "n27")

    def test_equal_priority_tie_broken_by_longer_wait(self):
        """Verify equal-priority tie goes to the longer-waiting model."""
        cfg = make_config(
            arbitrated={
                "n27": policy.ModelPolicy(priority=100),
                "a": policy.ModelPolicy(priority=50),
                "b": policy.ModelPolicy(priority=50),
            }
        )
        d = policy.decide(
            policy.QdoState(
                now=1200.0,
                resident="n27",
                resident_since=1000.0,
                demand={"a": 1, "b": 1},
                inflight={"n27": 0},
                waiting_since={"a": 1100.0, "b": 900.0},  # b waited longer
            ),
            cfg,
        )
        self.assertEqual(d.target, "b")


GB = 1000**3
HEADROOM = 1024**3
# Measured (qdo_model_footprint_bytes), never declared: the B60 is 25.67 GB, so
# q27 + q9 = 27.7 GB is the pair that cannot co-reside and ping-ponged.
LANE_FOOTPRINTS = {"n27": 22.1 * GB, "e9": 5.6 * GB, "t4": 3.5 * GB}
LANE_CATALOGUE = ["e9", "n27", "t4"]


def lane_admit(
    residents,
    ages,
    free_bytes,
    now=1000.0,
    min_residency=None,
    footprints=None,
    catalogue=None,
    priorities=None,
    allowed_sets=(),
):
    """Build a lane-admit table with test defaults."""
    return policy.compute_lane_admit(
        residents=frozenset(residents),
        resident_since=ages,
        now=now,
        footprints=LANE_FOOTPRINTS if footprints is None else footprints,
        free_bytes=free_bytes,
        headroom_bytes=HEADROOM,
        min_residency={m: 90.0 for m in LANE_CATALOGUE}
        if min_residency is None
        else min_residency,
        catalogue=LANE_CATALOGUE if catalogue is None else catalogue,
        priorities=priorities,
        allowed_sets=allowed_sets,
    )


class LaneAdmitTests(unittest.TestCase):
    def test_young_big_resident_refuses_the_contenders_that_do_not_fit(self):
        # The measured loop: q9 (5.6 GB) cannot join q27 (22.1 GB) in 3.5 GB of
        # measured free VRAM, and q27 is 30s into a 90s residency.
        table = lane_admit({"n27"}, {"n27": 970.0}, 3.5 * GB)
        self.assertEqual(table["e9"], 0)
        self.assertEqual(table["n27"], 1)  # resident: admitting evicts nothing
        self.assertEqual(table["t4"], 0)

    def test_measured_fit_admits_without_any_eviction(self):
        table = lane_admit({"n27"}, {"n27": 970.0}, 8.0 * GB)
        self.assertEqual(table["e9"], 1)
        self.assertEqual(table["t4"], 1)

    def test_elapsed_min_residency_admits_again(self):
        # Time-boxed, not a pin: past minResidencySeconds the lane yields.
        table = lane_admit({"n27"}, {"n27": 800.0}, 3.5 * GB)
        self.assertEqual(table["e9"], 1)

    def test_empty_card_admits_everything(self):
        table = lane_admit(set(), {}, 3.5 * GB)
        self.assertEqual(sorted(table), LANE_CATALOGUE)
        self.assertTrue(all(table.values()))

    def test_absent_vram_signal_admits(self):
        table = lane_admit({"n27"}, {"n27": 970.0}, None)
        self.assertTrue(all(table.values()))

    def test_unmeasured_footprint_admits(self):
        table = lane_admit(
            {"n27"}, {"n27": 970.0}, 3.5 * GB, footprints={"n27": 22.1 * GB}
        )
        self.assertEqual(table["e9"], 1)

    def test_unknown_resident_age_admits(self):
        # No observed load time means we cannot prove the resident is young.
        table = lane_admit({"n27"}, {}, 3.5 * GB)
        self.assertEqual(table["e9"], 1)

    def test_a_new_card_with_room_admits_everything_it_measures(self):
        # Adding a card is zero config: measured free VRAM alone opens the lane.
        table = lane_admit({"t4"}, {"t4": 999.0}, 24.0 * GB)
        self.assertEqual(table["n27"], 1)
        self.assertEqual(table["e9"], 1)

    def test_expensive_young_resident_refuses_while_a_cheap_one_yields(self):
        # Identical 30s-old residency; only the engine whose measured load cost
        # earned a longer protection still refuses the lane.
        expensive = lane_admit(
            {"n27"}, {"n27": 970.0}, 3.5 * GB, min_residency={"n27": 270.0}
        )
        self.assertEqual(expensive["e9"], 0)
        cheap = lane_admit(
            {"n27"}, {"n27": 970.0}, 3.5 * GB, min_residency={"n27": 20.0}
        )
        self.assertEqual(cheap["e9"], 1)

    def test_resident_without_a_residency_entry_admits(self):
        table = lane_admit({"n27"}, {"n27": 970.0}, 3.5 * GB, min_residency={})
        self.assertTrue(all(table.values()))

    def test_model_outside_the_catalogue_is_simply_absent(self):
        table = lane_admit({"n27"}, {"n27": 970.0}, 3.5 * GB)
        self.assertNotIn("qwen3-6-35b-a3b", table)


class LaneAdmitResidencyTests(unittest.TestCase):
    """The lane advertises what it can SERVE now, not what it could ever serve.

    Measured 2026-08-06 on the B60 lane: qwen3-6-27b (pre-3.8-swap) resident for 12,998 s with
    451 s of effective protection and 5.38 GB free, while qwythos-9b (10.71 GB
    measured) took 8,611x429 and zero completions there — the lane advertised a
    swap the executor never performs, because the resident outranks q9 in its
    own FIFO priority (100 vs 20).
    """

    LANE_PRIORITIES = {"n27": 100, "e9": 40, "t4": 10}
    ALLOWED_SETS = ({"n27", "t4"}, {"e9", "t4"})

    def admit(self, **kwargs):
        """Build a lane-admit table with priority and matrix defaults."""
        kwargs.setdefault("priorities", self.LANE_PRIORITIES)
        kwargs.setdefault("allowed_sets", self.ALLOWED_SETS)
        return lane_admit(**kwargs)

    def test_matrix_refuses_transient_fit_during_incompatible_cold_load(self):
        # Exact B60 failure shape from 2026-08-06: n27 was still starting and
        # enough VRAM was temporarily free for e9, but llama-swap's matrix does
        # not permit the pair. Advertising e9 let LiteLLM queue it on this lane,
        # which evicted n27 as soon as its warm-up request completed.
        table = self.admit(
            residents={"n27"},
            ages={"n27": 970.0},
            free_bytes=12.0 * GB,
            min_residency={"n27": 451.0},
        )
        self.assertEqual(table["e9"], 0)

    def test_matrix_conflict_admits_a_real_swap_after_resident_yields(self):
        table = self.admit(
            residents={"e9"},
            ages={"e9": 800.0},
            free_bytes=20.0 * GB,
        )
        self.assertEqual(table["n27"], 1)

    def test_target_missing_from_matrix_remains_fail_open(self):
        table = self.admit(
            residents={"n27"},
            ages={"n27": 0.0},
            free_bytes=1.0 * GB,
            catalogue=["n27", "unknown"],
            footprints={"n27": 22.1 * GB, "unknown": 20.0 * GB},
            priorities={},
        )
        self.assertEqual(table["unknown"], 1)

    def test_matrix_permitted_measured_fit_is_admitted(self):
        table = self.admit(residents={"t4"}, ages={"t4": 970.0}, free_bytes=8.0 * GB)
        self.assertEqual(table["e9"], 1)

    def test_protected_resident_refuses_the_model_that_cannot_fit(self):
        # 30 s into a 90 s protection: those bytes are not reclaimable.
        table = self.admit(residents={"n27"}, ages={"n27": 970.0}, free_bytes=3.5 * GB)
        self.assertEqual(table["e9"], 0)

    def test_past_protection_admits_the_swap_it_will_actually_do(self):
        # 20.1 GB free does not fit n27 (22.1 + 1 GB headroom), but the resident
        # e9 is past its window and outranked, so its 5.6 GB is reclaimable and
        # the lane advertises the swap it will actually do (time-boxed, no pin).
        self.assertEqual(
            self.admit(residents={"e9"}, ages={"e9": 970.0}, free_bytes=20.1 * GB)[
                "n27"
            ],
            0,
        )
        table = self.admit(residents={"e9"}, ages={"e9": 800.0}, free_bytes=20.1 * GB)
        self.assertEqual(table["n27"], 1)

    def test_outranking_resident_keeps_refusing_past_its_window(self):
        # The live regression: protection elapsed long ago, but the executor
        # will not evict a 100-priority resident for a 40-priority contender.
        table = self.admit(residents={"n27"}, ages={"n27": 0.0}, free_bytes=3.5 * GB)
        self.assertEqual(table["e9"], 0)
        self.assertEqual(table["n27"], 1)

    def test_refusal_flips_back_when_the_lane_frees_the_bytes(self):
        # Current-tick signal, never a permanent refusal: same lane, same
        # ranking, VRAM released -> admitted again.
        self.assertEqual(
            self.admit(residents={"n27"}, ages={"n27": 0.0}, free_bytes=3.5 * GB)["e9"],
            0,
        )
        self.assertEqual(
            self.admit(residents=set(), ages={}, free_bytes=25.7 * GB)["e9"], 1
        )

    def test_unmeasured_model_is_refused_beside_a_stronger_unpaired_resident(self):
        """Verify an unmeasured model is refused when unpaired with a stronger resident."""
        # B60, 2026-12-23: no footprint for t4, n27 past its window, card with
        # room on paper. The matrix does not pair them, so t4 would evict n27.
        pairs = ({"n27"}, {"e9", "t4"})
        beside_n27 = {
            "residents": {"n27"},
            "ages": {"n27": 0.0},
            "free_bytes": 5.0 * GB,
            "footprints": {"n27": 20.4 * GB},
            "allowed_sets": pairs,
        }
        self.assertEqual(self.admit(**beside_n27)["t4"], 0)
        self.assertEqual(self.admit(**beside_n27)["n27"], 1)
        # Without a rank the resident is not known to be stronger: fail open.
        unranked = {"n27": 100, "e9": 40}
        self.assertEqual(self.admit(**beside_n27, priorities=unranked)["t4"], 1)

    def test_unmeasured_model_is_admitted_where_nothing_conflicts(self):
        """Verify an unmeasured model is admitted on empty or matrix-compatible cards."""
        pairs = ({"n27"}, {"e9", "t4"})
        empty = self.admit(
            residents=set(),
            ages={},
            free_bytes=24.0 * GB,
            footprints={},
            allowed_sets=pairs,
        )
        self.assertEqual(empty["t4"], 1)
        # The B580 shape: the stronger resident e9 is paired with t4.
        beside_e9 = self.admit(
            residents={"e9"},
            ages={"e9": 0.0},
            free_bytes=1.0 * GB,
            footprints={"e9": 10.5 * GB},
            allowed_sets=pairs,
        )
        self.assertEqual(beside_e9["t4"], 1)

    def test_unmeasured_stronger_model_may_still_replace_a_weaker_resident(self):
        """Verify a higher-priority unmeasured model is admitted over a weaker resident."""
        table = self.admit(
            residents={"e9"},
            ages={"e9": 0.0},
            free_bytes=3.5 * GB,
            footprints={"e9": 10.5 * GB},
        )
        self.assertEqual(table["n27"], 1)

    def test_unmeasured_resident_footprint_admits(self):
        table = self.admit(
            residents={"n27"},
            ages={"n27": 0.0},
            free_bytes=3.5 * GB,
            footprints={"e9": 5.6 * GB, "t4": 3.5 * GB},
            priorities={"e9": 100, "n27": 40},
        )
        self.assertEqual(table["e9"], 1)

    def test_unreadable_vram_admits_despite_the_ranking(self):
        table = self.admit(residents={"n27"}, ages={"n27": 0.0}, free_bytes=None)
        self.assertTrue(all(table.values()))

    def test_unranked_models_keep_the_pre_ranking_behaviour(self):
        # Adding a card stays zero config: no priorities means no veto.
        table = lane_admit({"n27"}, {"n27": 0.0}, 3.5 * GB)
        self.assertEqual(table["e9"], 1)


class MinResidencyDerivationTests(unittest.TestCase):
    """Protection is loadCostMultiplier x MEASURED load cost, floored and capped."""

    def derive(self, load_seconds, **overrides):
        """Compute min-residency table from load costs and overrides."""
        return policy.compute_min_residency(make_config(**overrides), load_seconds)

    def test_expensive_engine_is_protected_longer_than_a_cheap_one(self):
        # n27 cost 90s of on-card compile; g20 was back in 4s. Same knobs.
        table = self.derive({"n27": 90.0, "g20": 4.0})
        self.assertEqual(table["n27"], 270.0)  # 3 x its own measured load
        self.assertEqual(table["g20"], 90.0)  # 12s < floor -> floor
        self.assertGreater(table["n27"], table["g20"])

    def test_unmeasured_engine_falls_back_to_the_flat_floor(self):
        table = self.derive({"n27": 90.0})
        self.assertEqual(table["g20"], 90.0)

    def test_no_measurement_anywhere_reproduces_the_flat_pre_change_behavior(self):
        self.assertEqual(self.derive({}), {"n27": 90.0, "g20": 90.0})

    def test_ceiling_caps_a_pathologically_slow_load(self):
        # A wedged 15-minute load must not turn into a permanent pin.
        self.assertEqual(self.derive({"n27": 900.0})["n27"], 600.0)

    def test_non_positive_or_non_finite_measurement_falls_back_to_the_floor(self):
        for bad in (0.0, -5.0, float("nan"), float("inf")):
            self.assertEqual(self.derive({"n27": bad})["n27"], 90.0)

    def test_ceiling_below_the_floor_never_shortens_protection(self):
        table = self.derive({"n27": 90.0}, max_residency_seconds=10.0)
        self.assertEqual(table["n27"], 90.0)

    def test_protection_tracks_the_measurement_between_floor_and_ceiling(self):
        self.assertEqual(self.derive({"n27": 50.0})["n27"], 150.0)


class DerivedResidencyDecisionTests(unittest.TestCase):
    """The derived table drives the same HOLD/SWAP gate the flat value did."""

    def state(self, now):
        """Build a QdoState with n27 resident and g20 contending."""
        return policy.QdoState(
            now=now,
            resident="n27",
            resident_since=1000.0,
            demand={"g20": 1},
            inflight={"n27": 0},
            waiting_since={"g20": 1000.0},
        )

    def test_expensive_resident_holds_a_swap_the_flat_floor_would_have_fired(self):
        cfg = make_config()
        derived = policy.compute_min_residency(cfg, {"n27": 90.0})
        self.assertEqual(policy.decide(self.state(1100.0), cfg).action, policy.SWAP)
        held = policy.decide(self.state(1100.0), cfg, None, None, derived)
        self.assertEqual(held.action, policy.HOLD)
        self.assertEqual(held.reason, "min_residency_hold")

    def test_resident_past_its_effective_residency_is_evictable_again(self):
        cfg = make_config()
        derived = policy.compute_min_residency(cfg, {"n27": 90.0})
        d = policy.decide(self.state(1271.0), cfg, None, None, derived)  # 271s > 270s
        self.assertEqual(d.action, policy.SWAP)
        self.assertEqual(d.evict, "n27")

    def test_cheap_resident_still_yields_at_the_floor(self):
        cfg = make_config()
        derived = policy.compute_min_residency(cfg, {"n27": 2.0})
        self.assertEqual(
            policy.decide(self.state(1091.0), cfg, None, None, derived).action,
            policy.SWAP,
        )

    def test_starving_higher_priority_contender_still_preempts_derived_protection(self):
        cfg = make_config()
        cfg.arbitrated["n27"] = policy.ModelPolicy(priority=100, max_wait_seconds=30.0)
        derived = policy.compute_min_residency(cfg, {"g20": 120.0})  # 360s protection
        d = policy.decide(
            policy.QdoState(
                now=1000.0,
                resident="g20",
                resident_since=990.0,
                demand={"n27": 1},
                inflight={"g20": 0},
                waiting_since={"n27": 960.0},
            ),
            cfg,
            None,
            None,
            derived,
        )
        self.assertEqual(d.action, policy.SWAP)
        self.assertEqual(d.reason, "priority_preempt_starving")


class LivelockTests(unittest.TestCase):
    def test_detect_livelock_true_when_over_ceiling(self):
        cfg = make_config(livelock_max_swaps=4, livelock_window_seconds=300.0)
        swaps = [1000.0, 1050.0, 1100.0, 1150.0]  # 4 within window
        self.assertTrue(policy.detect_livelock(swaps, 1200.0, cfg))

    def test_detect_livelock_false_when_swaps_age_out_of_window(self):
        cfg = make_config(livelock_max_swaps=4, livelock_window_seconds=300.0)
        swaps = [100.0, 200.0, 1050.0, 1100.0]  # only 2 within window of now=1200
        self.assertFalse(policy.detect_livelock(swaps, 1200.0, cfg))

    def test_backoff_extends_min_residency_and_holds_a_swap_that_would_fire(self):
        """Verify livelock backoff extends protection past the base."""
        cfg = make_config()
        # 100s residency > base 90s, so without backoff this would SWAP.
        without = policy.decide(
            policy.QdoState(
                now=1100.0,
                resident="n27",
                resident_since=1000.0,
                demand={"g20": 1},
                inflight={"n27": 0},
                waiting_since={"g20": 1000.0},
            ),
            cfg,
        )
        self.assertEqual(without.action, policy.SWAP)
        # With backoff active, effective min_res = 90*3 = 270s > 100s -> HOLD.
        with_backoff = policy.decide(
            policy.QdoState(
                now=1100.0,
                resident="n27",
                resident_since=1000.0,
                demand={"g20": 1},
                inflight={"n27": 0},
                waiting_since={"g20": 1000.0},
                livelock_until=2000.0,
            ),
            cfg,
        )
        self.assertEqual(with_backoff.action, policy.HOLD)
        self.assertEqual(with_backoff.reason, "livelock_backoff")
        self.assertTrue(with_backoff.livelock_backoff)

    def test_backoff_is_capped(self):
        cfg = make_config(
            min_residency_seconds=300.0,
            livelock_backoff_factor=10.0,
            livelock_backoff_cap_seconds=600.0,
        )
        eff = policy.effective_min_residency(
            policy.QdoState(now=1000.0, livelock_until=2000.0), cfg, "n27"
        )
        self.assertEqual(eff, 600.0)  # capped, not 3000


class HandoverTests(unittest.TestCase):
    """After an unload the card belongs to the model the unload was made for."""

    HANDOVER = policy.Handover(leaving="n27", target="g20", until=1030.0)

    def is_open(self, ready=(), handover=HANDOVER, **state):
        """Evaluate handover_open against default state overrides."""
        fields = dict(now=1000.0, demand={"g20": 1})
        fields.update(state)
        return policy.handover_open(handover, policy.QdoState(**fields), set(ready))

    def test_open_while_the_target_is_wanted_or_starting(self):
        """Verify handover remains open while the target is demanded or resident."""
        self.assertTrue(self.is_open())
        self.assertTrue(self.is_open(demand={}, residents=frozenset({"g20"})))

    def test_no_handover_is_never_open(self):
        """Verify a None handover reports closed."""
        self.assertFalse(self.is_open(handover=None))

    def test_ends_at_the_bound(self):
        """Verify handover closes once state.now reaches handover.until."""
        self.assertTrue(self.is_open(now=1029.9))
        self.assertFalse(self.is_open(now=1030.0))

    def test_ends_when_the_target_is_ready(self):
        """Verify handover closes once the target model reaches ready."""
        self.assertFalse(self.is_open(ready=["g20"], residents=frozenset({"g20"})))

    def test_ends_when_the_unloaded_model_is_back(self):
        """Verify handover closes if the leaving model becomes resident again."""
        self.assertFalse(self.is_open(residents=frozenset({"n27"})))

    def test_ends_when_nobody_wants_the_target(self):
        """Verify handover closes when target demand drops to zero before loading."""
        self.assertFalse(self.is_open(demand={"g20": 0}))


class LaneDrainTests(unittest.TestCase):
    """What a lane publishes in `drain` and `leaving`, and for how long."""

    SWAP = policy.Decision(policy.SWAP, "x", evict="n27", fence=frozenset({"n27"}))
    HOLD = policy.Decision(policy.HOLD, reason="x", fence=frozenset({"g20"}))
    HANDOVER = policy.Handover("n27", "g20", 1030.0)
    ATTEMPT = policy.DrainHold("n27", 1000.0)

    def leaving(self, decision, now, hold=ATTEMPT, handover=None):
        """Compute lane leaving list with a 300s drain hold window."""
        return policy.compute_lane_leaving(decision, handover, hold, now, 300.0)

    def next(self, hold, decision, now, residents=("n27",)):
        """Compute next_drain_hold with a 300s drain hold window."""
        return policy.next_drain_hold(hold, decision, residents, now, 300.0)

    def test_drain_joins_the_fenced_and_the_unloaded_model(self):
        """Verify compute_lane_drain merges decision.fence and handover.leaving."""
        self.assertEqual(policy.compute_lane_drain(self.SWAP), ["n27"])
        self.assertEqual(policy.compute_lane_drain(self.HOLD), ["g20"])
        self.assertEqual(
            policy.compute_lane_drain(self.HOLD, self.HANDOVER), ["g20", "n27"]
        )

    def test_a_waiting_contender_is_in_drain_and_does_not_leave(self):
        """Verify a held contender is excluded from leaving while handover stays listed."""
        self.assertEqual(self.leaving(self.HOLD, 1000.0), [])
        self.assertEqual(
            self.leaving(self.HOLD, 1000.0, handover=self.HANDOVER), ["n27"]
        )

    def test_a_resident_that_may_stay_is_not_leaving(self):
        """Verify HOLD with an evict field does not list the resident as leaving."""
        hold = policy.Decision(policy.HOLD, "x", evict="n27")

        self.assertEqual(self.leaving(hold, 1000.0), [])

    def test_a_resident_leaves_until_its_calls_had_the_whole_wait(self):
        """Verify SWAP lists evict in leaving only inside the first hold duration."""
        self.assertEqual(self.leaving(self.SWAP, 1299.0), ["n27"])
        self.assertEqual(self.leaving(self.SWAP, 1300.0), [])
        self.assertEqual(self.leaving(self.SWAP, 1000.0, hold=None), [])

    def test_only_a_swap_opens_an_attempt(self):
        """Verify next_drain_hold opens a new DrainHold only on SWAP."""
        self.assertIsNone(self.next(None, self.HOLD, 1000.0))
        self.assertEqual(self.next(None, self.SWAP, 1000.0), self.ATTEMPT)

    def test_an_attempt_rests_as_long_as_it_held(self):
        """Verify DrainHold persists through hold plus rest before restarting."""
        self.assertEqual(self.next(self.ATTEMPT, self.SWAP, 1599.0), self.ATTEMPT)
        self.assertEqual(
            self.next(self.ATTEMPT, self.SWAP, 1600.0),
            policy.DrainHold("n27", 1600.0),
        )

    def test_a_dropped_swap_keeps_the_start_and_then_ends_the_attempt(self):
        """Verify switching to HOLD keeps DrainHold until 2x duration elapses."""
        self.assertEqual(self.next(self.ATTEMPT, self.HOLD, 1599.0), self.ATTEMPT)
        self.assertIsNone(self.next(self.ATTEMPT, self.HOLD, 1600.0))

    def test_a_swap_of_another_model_is_a_new_attempt(self):
        """Verify swapping a different resident starts a fresh DrainHold."""
        other = policy.Decision(policy.SWAP, "x", evict="g20")
        self.assertEqual(
            self.next(self.ATTEMPT, other, 1010.0), policy.DrainHold("g20", 1010.0)
        )

    def test_an_attempt_ends_when_its_model_left_the_card(self):
        """Verify DrainHold resets once its resident leaves the card."""
        self.assertIsNone(self.next(self.ATTEMPT, self.HOLD, 1010.0, residents=()))
        self.assertEqual(
            self.next(self.ATTEMPT, self.SWAP, 1400.0, residents=()),
            policy.DrainHold("n27", 1400.0),
        )


class BatchWaitsForIdleTests(unittest.TestCase):
    """Batch-only demand never evicts a busy resident."""

    def state(self, **overrides):
        """Build a busy-resident QdoState with empty interactive set by default."""
        fields = dict(
            now=1100.0,
            resident="n27",
            resident_since=1000.0,  # 100 s >= 90 s min_res
            demand={"g20": 1, "n27": 1},
            inflight={"n27": 2},
            waiting_since={"g20": 1000.0},
            interactive=frozenset(),
        )
        fields.update(overrides)
        return policy.QdoState(**fields)

    def test_batch_only_contender_waits_while_the_resident_serves(self):
        """Verify batch-only demand holds with batch_waits_for_idle on a busy resident."""
        d = policy.decide(self.state(), make_config())

        self.assertEqual(d.action, policy.HOLD)
        self.assertEqual(d.reason, "batch_waits_for_idle")
        self.assertEqual(d.target, "g20")
        self.assertEqual(d.fence, frozenset({"g20"}))

    def test_recent_resident_demand_alone_keeps_it_busy(self):
        """Verify active resident demand without in-flight calls still holds batch work."""
        d = policy.decide(self.state(inflight={"n27": 0}), make_config())

        self.assertEqual(d.reason, "batch_waits_for_idle")

    def test_idle_resident_yields_to_batch_demand(self):
        """Verify an idle resident with zero demand swaps for batch demand."""
        d = policy.decide(
            self.state(inflight={"n27": 0}, demand={"g20": 1, "n27": 0}), make_config()
        )

        self.assertEqual(d.action, policy.SWAP)
        self.assertEqual(d.target, "g20")
        self.assertTrue(d.ready_to_unload)

    def test_interactive_contender_keeps_the_drain_gated_swap(self):
        """Verify an interactive contender proceeds with a drain-gated SWAP."""
        d = policy.decide(self.state(interactive=frozenset({"g20"})), make_config())

        self.assertEqual(d.action, policy.SWAP)
        self.assertEqual(d.reason, "min_residency_elapsed")
        self.assertFalse(d.ready_to_unload)

    def test_unreadable_class_keeps_the_class_blind_rule(self):
        """Verify interactive=None falls back to class-blind SWAP arbitration."""
        d = policy.decide(self.state(interactive=None), make_config())

        self.assertEqual(d.action, policy.SWAP)
        self.assertEqual(d.target, "g20")

    def test_starving_higher_priority_batch_contender_still_waits(self):
        """Verify starving higher-priority batch demand does not preempt a busy resident."""
        cfg = make_config()
        cfg.arbitrated["g20"] = policy.ModelPolicy(priority=120, max_wait_seconds=30.0)

        d = policy.decide(self.state(resident_since=1090.0), cfg)

        self.assertEqual(d.reason, "batch_waits_for_idle")

    def test_interactive_contender_passes_a_higher_ranked_batch_one(self):
        """Verify an interactive contender is chosen ahead of a higher-priority batch contender."""
        cfg = make_config()
        cfg.arbitrated["g20"] = policy.ModelPolicy(priority=120)
        cfg.arbitrated["q35"] = policy.ModelPolicy(priority=80)

        d = policy.decide(
            self.state(
                demand={"g20": 1, "q35": 1, "n27": 1},
                waiting_since={"g20": 1000.0, "q35": 1000.0},
                interactive=frozenset({"q35"}),
            ),
            cfg,
        )

        self.assertEqual(d.action, policy.SWAP)
        self.assertEqual(d.target, "q35")


if __name__ == "__main__":
    unittest.main(verbosity=2)
