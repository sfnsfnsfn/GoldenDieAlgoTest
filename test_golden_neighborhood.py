import unittest

import numpy as np

from golden_stack import build_tukey_tile


class NeighborhoodStackTest(unittest.TestCase):
    def test_five_by_five_corner_uses_reflect_without_repeating_the_edge(self):
        from golden_neighborhood import pool_neighborhood

        first = np.arange(25, dtype=np.uint8).reshape(5, 5)
        images = np.stack((first, first + 40))
        values = pool_neighborhood(images, np.s_[:1, :1], 5)[0, 0]
        corner = [12, 11, 10, 11, 12, 7, 6, 5, 6, 7, 2, 1, 0, 1, 2,
                  7, 6, 5, 6, 7, 12, 11, 10, 11, 12]
        np.testing.assert_array_equal(values[::2], corner)
        np.testing.assert_array_equal(values[1::2], np.array(corner) + 40)

    def test_flat_fields_preserve_both_die_levels_and_pool_all_25_locations(self):
        from golden_neighborhood import build_neighborhood_tile

        frames = np.broadcast_to(np.array([90, 110], dtype=np.uint8)[:, None, None],
                                 (2, 8, 8))
        result = build_neighborhood_tile(frames)
        np.testing.assert_array_equal(result['count'], 50)
        np.testing.assert_array_equal(result['min'], 90)
        np.testing.assert_array_equal(result['max'], 110)
        np.testing.assert_array_equal(result['golden'], 100)
        np.testing.assert_allclose(result['sigma'], 14.826, atol=0.00001)

    def test_one_by_one_matches_the_existing_tukey_on_aligned_inputs(self):
        from golden_neighborhood import build_neighborhood_tile

        rng = np.random.default_rng(10)
        frames = rng.integers(30, 130, (9, 19, 23), dtype=np.uint8)
        expected = build_tukey_tile(frames.astype(np.float32))
        got = build_neighborhood_tile(frames, window=1)
        for name in ('golden', 'min', 'max', 'sigma', 'count'):
            np.testing.assert_allclose(got[name], expected[name], rtol=0, atol=0.00004)


if __name__ == '__main__':
    unittest.main()
