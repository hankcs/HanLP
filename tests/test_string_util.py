# -*- coding:utf-8 -*-
# Author: hankcs
# Date: 2022-03-22 17:17
import unittest

from hanlp.utils.string_util import possible_tokenization, split_long_sent


class TestStringUtility(unittest.TestCase):
    def test_enumerate_tokenization(self):
        text = '商品和服务'
        toks = possible_tokenization(text)
        assert len(set(toks)) == 2 ** (len(text) - 1)
        for each in toks:
            assert ''.join(each) == text

    def test_split_long_sent(self):
        delimiters = set('，。')
        sent = list('今天天气很好，我们去公园散步')
        self.assertListEqual([''.join(x) for x in split_long_sent(sent, delimiters, 7)],
                             ['今天天气很好，', '我们去公园散步'])
        self.assertListEqual([''.join(x) for x in split_long_sent(sent, delimiters, 14)],
                             ['今天天气很好，我们去公园散步'])


if __name__ == '__main__':
    unittest.main()
