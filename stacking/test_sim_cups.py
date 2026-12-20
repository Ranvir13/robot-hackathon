"""Offline geometry regressions. The optional physics dependencies are local."""
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
import unittest


@unittest.skipUnless(find_spec("mujoco"), "Install the optional MuJoCo package")
class CupSimulation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from stacking import sim_cups
        try:
            sim_cups.urdf_path()
        except FileNotFoundError as exc:
            raise unittest.SkipTest(str(exc)) from exc
        cls.sim = sim_cups

    def test_saved_layout_has_a_neighbour_conflict(self):
        result = self.sim.simulate(self.sim.Setup())
        self.assertFalse(result["ok"])
        self.assertTrue(any("moving finger overlaps" in issue for issue in result["issues"]))
        self.assertLess(result["drops"][1]["clearance_mm"], 0)

    def test_matched_angles(self):
        path = Path(self.sim.ROOT, "poses.json")
        before = path.read_bytes()
        result = self.sim.simulate(self.sim.CANDIDATE)
        self.assertEqual(path.read_bytes(), before)
        self.assertTrue(result["ok"], result["issues"])
        self.assertEqual([d["source"] for d in result["drops"]], ["L", "R"])
        for drop, height in zip(result["drops"], [66, 82]):
            self.assertAlmostEqual(drop["height_mm"], height, delta=3)
            self.assertGreater(drop["clearance_mm"], 10)

    def test_clipped_rim_fails_even_with_assumed_grip(self):
        cfg = replace(self.sim.CANDIDATE, error=2, seed=131, sag=7)
        result = self.sim.simulate(cfg)
        self.assertFalse(result["ok"])
        self.assertLess(result["inner_margin_mm"], 0)
        self.assertIn("R pickup: fixed finger clips the source rim", result["issues"])

    def test_unreachable_height(self):
        with self.assertRaises(ValueError):
            self.sim.Trial(replace(self.sim.CANDIDATE, carry=150, tilt=0))


if __name__ == "__main__":
    unittest.main()
