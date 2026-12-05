import unittest

import cv2
import numpy as np
from _synth import garment, person, worn

from tryon_studio import metrics as m


class Tests(unittest.TestCase):
    def test_flatlay_mask_finds_garment(self):
        mk = m.flatlay_mask(garment((20, 30, 90)))
        self.assertAlmostEqual(mk.mean(), (200 * 200) / (300 * 300), delta=0.03)

    def test_good_render_passes(self):
        p = person()
        r = m.evaluate_pair(p, garment((20, 30, 90)), worn(p, (22, 32, 92)))
        ok, why = m.passes(r)
        self.assertTrue(ok, why)
        self.assertLess(r.metrics["delta_e00"], 3)
        self.assertGreater(r.metrics["preserve_ssim"], 0.95)

    def test_colour_drift_detected(self):
        p = person()
        r = m.evaluate_pair(p, garment((20, 30, 90)), worn(p, (120, 130, 170)))  # washed out
        ok, why = m.passes(r)
        self.assertFalse(ok)
        self.assertGreater(r.metrics["delta_e00"], 12)

    def test_unchanged_output_flagged(self):
        p = person()
        r = m.evaluate_pair(p, garment((20, 30, 90)), p.copy())
        self.assertFalse(r.metrics["region_ok"])
        self.assertFalse(m.passes(r)[0])

    def test_person_damage_detected(self):
        p = person()
        out = worn(p, (22, 32, 92))
        out[35:75, 110:180] = (10, 10, 10)  # upper face destroyed (separate from garment)
        r = m.evaluate_pair(p, garment((20, 30, 90)), out)
        self.assertLess(r.metrics["preserve_ssim"], 0.97)

    def test_colour_classes(self):
        self.assertEqual(
            m.classify_garment_color(m._to_lab(np.full((2, 2, 3), 250, np.uint8))[0, 0]), "white"
        )
        self.assertEqual(
            m.classify_garment_color(m._to_lab(np.full((2, 2, 3), 15, np.uint8))[0, 0]), "black"
        )
        self.assertEqual(
            m.classify_garment_color(
                m._to_lab(np.full((2, 2, 3), (193, 154, 107), np.uint8))[0, 0]
            ),
            "camel_beige",
        )

    def test_size_mismatch_ok(self):
        p = person()
        o = cv2.resize(worn(p, (22, 32, 92)), (576, 768))
        r = m.evaluate_pair(p, garment((20, 30, 90)), o)
        self.assertTrue(r.metrics["region_ok"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
