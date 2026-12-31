import unittest

from hanlp.utils.io_util import human_bytes


class TestHumanBytes(unittest.TestCase):
    def test_below_one_mib_stays_in_kb(self):
        self.assertEqual(human_bytes(1023 * 1024), '1023 KB')
        self.assertEqual(human_bytes(1024 * 1024 - 1), '1023 KB')

    def test_one_mib_is_mb(self):
        self.assertEqual(human_bytes(1024 * 1024), '1.0 MB')
        self.assertEqual(human_bytes(1536 * 1024), '1.5 MB')

    def test_mb_that_rounds_to_1024_is_gb(self):
        self.assertEqual(human_bytes(1024 ** 3 - 1), '1.0 GB')
        self.assertEqual(human_bytes(1024 ** 3), '1.0 GB')
        self.assertEqual(human_bytes(1023 * 1024 ** 2), '1023.0 MB')

    def test_gb(self):
        self.assertEqual(human_bytes(5 * 1024 ** 3), '5.0 GB')


if __name__ == '__main__':
    unittest.main()
