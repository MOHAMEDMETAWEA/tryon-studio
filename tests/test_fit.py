import unittest

from tryon_studio.fit import Measurements, assess_size, label_for, recommend_size

CHART = {"S": {"chest": 100}, "M": {"chest": 108}, "L": {"chest": 116}, "XL": {"chest": 126}}


class T(unittest.TestCase):
    def test_labels(self):
        self.assertEqual(label_for(-3), "too_tight")
        self.assertEqual(label_for(4), "fitted")
        self.assertEqual(label_for(12), "regular")
        self.assertEqual(label_for(30), "oversized")

    def test_recommend_regular(self):
        r = recommend_size(CHART, Measurements(chest=96), intended="regular")
        self.assertEqual(r["recommended"], "M")  # ease 12

    def test_recommend_fitted(self):
        r = recommend_size(CHART, Measurements(chest=96), intended="fitted")
        self.assertEqual(r["recommended"], "S")  # ease 4 ~ target 5

    def test_borderline_flagged_with_uncertainty(self):
        f = assess_size("M", {"chest": 104.5}, Measurements(chest=96, sigma_cm=2.0))  # ease 8.5
        self.assertTrue(f.borderline)
        self.assertIn("fitted", f.plausible_labels)
        self.assertIn("regular", f.plausible_labels)

    def test_too_small_warns(self):
        f = assess_size("S", {"chest": 92}, Measurements(chest=96))
        self.assertEqual(f.label, "too_tight")
        self.assertTrue(any("smaller than body" in w for w in f.warnings))

    def test_missing_measurement_is_not_guessed(self):
        f = assess_size("M", {"chest": 108}, Measurements())
        self.assertEqual(f.label, "unknown")
        r = recommend_size(CHART, Measurements())
        self.assertIsNone(r["recommended"])

    def test_bottom_uses_waist_and_hip_tightest_wins(self):
        f = assess_size(
            "M", {"waist": 90, "hip": 100}, Measurements(waist=80, hip=100), category="bottom"
        )
        self.assertEqual(f.label, "too_tight")  # hip ease 0


if __name__ == "__main__":
    unittest.main()
