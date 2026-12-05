import unittest

from _synth import garment, person, worn

from tryon_studio import metrics as m
from tryon_studio.colorfix import correct_garment_color


class T(unittest.TestCase):
    def test_reduces_delta_e_and_keeps_rest(self):
        p, g = person(), garment((20, 30, 90))
        out = worn(p, (45, 55, 120))  # moderate drift
        mask = m.changed_mask(p, out)
        before = m.evaluate_pair(p, g, out, garment_mask=mask).metrics["delta_e00"]
        fixed, info = correct_garment_color(out, g, mask, strength=1.0, l_weight=1.0)
        after = m.evaluate_pair(p, g, fixed, garment_mask=mask).metrics["delta_e00"]
        self.assertTrue(info["applied"])
        self.assertLess(after, before * 0.5)
        # outside the garment region the image must be (almost) untouched
        ssim = m.preservation_ssim(out, fixed, mask)["preserve_ssim"]
        self.assertGreater(ssim, 0.98)

    def test_conservative_defaults_do_not_overshoot(self):
        p, g = person(), garment((20, 30, 90))
        out = worn(p, (22, 32, 92))  # already correct
        mask = m.changed_mask(p, out)
        fixed, _ = correct_garment_color(out, g, mask)
        de = m.evaluate_pair(p, g, fixed, garment_mask=mask).metrics["delta_e00"]
        self.assertLess(de, 3.0)

    def test_empty_region_is_noop(self):
        import numpy as np

        p, g = person(), garment((20, 30, 90))
        fixed, info = correct_garment_color(p, g, np.zeros(p.shape[:2], bool))
        self.assertFalse(info["applied"])


if __name__ == "__main__":
    unittest.main()
