import unittest

from hanlp_trie import Trie


class TestTrie(unittest.TestCase):
    def build_small_trie(self):
        return Trie({'商品': 'goods', '和': 'and', '和服': 'kimono', '服务': 'service', '务': 'business'})

    def assert_results_valid(self, text, results, trie):
        for begin, end, value in results:
            self.assertEqual(value, trie[text[begin:end]])

    def test_parse(self):
        trie = self.build_small_trie()
        text = '商品和服务'
        parse_result = trie.parse(text)
        self.assert_results_valid(text, parse_result, trie)
        self.assertEqual([(0, 2, 'goods'),
                          (2, 3, 'and'),
                          (2, 4, 'kimono'),
                          (3, 5, 'service'),
                          (4, 5, 'business')],
                         parse_result)

    def test_parse_longest(self):
        trie = self.build_small_trie()
        text = '商品和服务'
        parse_longest_result = trie.parse_longest(text)
        self.assert_results_valid(text, parse_longest_result, trie)
        self.assertEqual([(0, 2, 'goods'), (2, 4, 'kimono'), (4, 5, 'business')],
                         parse_longest_result)

    def test_items(self):
        trie = self.build_small_trie()
        items = list(trie.items())
        self.assertEqual([('商品', 'goods'), ('和', 'and'), ('和服', 'kimono'), ('服务', 'service'), ('务', 'business')], items)

    def test_items_with_falsy_values(self):
        entries = {'中': 0, '中文': 'lang', '文': False, '词': ''}
        trie = Trie(entries)
        self.assertEqual(entries, dict(trie.items()))
        self.assertEqual(len(trie), len(list(trie.items())))

    def test_delete_prefix_without_value(self):
        trie = Trie({'服务行业': 'service industry'})
        del trie['服务']
        self.assertEqual(len(trie), 1)
        self.assertEqual(trie.parse_longest('服务行业'), [(0, 4, 'service industry')])

    def test_delete_twice(self):
        trie = Trie({'中': 0})
        del trie['中']
        del trie['中']
        self.assertEqual(len(trie), 0)
        trie['中'] = 1
        self.assertEqual(len(trie), 1)

    def test_len(self):
        trie = self.build_small_trie()
        self.assertEqual(len(trie), 5)
        trie['和'] = '&'
        self.assertEqual(len(trie), 5)
        del trie['和']
        self.assertEqual(len(trie), 4)
        trie['和'] = '&'
        self.assertEqual(len(trie), 5)


if __name__ == '__main__':
    unittest.main()
