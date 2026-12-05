import unittest

from _synth import garment, person, worn

from tryon_studio.refine import refine


class T(unittest.TestCase):
    def setUp(self):
        self.p, self.g = person(), garment((20, 30, 90))

    def test_retries_past_failures_then_passes(self):
        def engine(p, g, seed, steps):
            if seed == 0:
                return p.copy()  # unchanged -> must fail
            return worn(p, (22, 32, 92))  # good

        out, rep = refine(engine, self.p, self.g, seeds=(0, 1, 2))
        self.assertTrue(rep.ok)
        self.assertEqual(rep.best_index, 1)
        self.assertEqual(len(rep.attempts), 2)  # stopped early
        self.assertFalse(rep.attempts[0].passed)

    def test_colour_only_failure_is_repaired_without_retry(self):
        def engine(p, g, seed, steps):
            return worn(p, (95, 105, 170))  # strong drift, same region

        out, rep = refine(engine, self.p, self.g, seeds=(0,), color_fix=True)
        self.assertTrue(rep.attempts[0].color_fixed)
        self.assertLess(rep.attempts[0].metrics["delta_e00"], 25)

    def test_reports_best_when_all_fail(self):
        def engine(p, g, seed, steps):
            return p.copy()

        out, rep = refine(engine, self.p, self.g, seeds=(0, 1))
        self.assertFalse(rep.ok)
        self.assertEqual(len(rep.attempts), 2)
        self.assertIn("ok", rep.to_dict())

    def test_steps_schedule_is_walked(self):
        seen = []

        def engine(p, g, seed, steps):
            seen.append((seed, steps))
            return p.copy()

        refine(engine, self.p, self.g, seeds=(0,), steps_schedule=(8, 30))
        self.assertEqual(seen, [(0, 8), (0, 30)])


if __name__ == "__main__":
    unittest.main()
