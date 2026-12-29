# -*- coding:utf-8 -*-
# Author: hankcs
# Date: 2022-03-22 17:17
import unittest

from hanlp.utils.string_util import possible_tokenization, split_long_sentence_into


class TestStringUtility(unittest.TestCase):
    def test_enumerate_tokenization(self):
        text = '商品和服务'
        toks = possible_tokenization(text)
        assert len(set(toks)) == 2 ** (len(text) - 1)
        for each in toks:
            assert ''.join(each) == text

    def test_split_long_sentence_into_hard_constraint(self):
        tokens = ['你好', '，', '商品', '和', '服务']
        for max_seq_length in range(2, 9):
            shorter = list(split_long_sentence_into(tokens, max_seq_length, char_level=True, hard_constraint=True))
            self.assertEqual(tokens, sum(shorter, []))
            for each in shorter:
                self.assertLessEqual(len(''.join(each)), max_seq_length)
        # The remaining tokens stay together when they fit exactly
        self.assertEqual([['你好', '，'], ['商品', '和', '服务']],
                         list(split_long_sentence_into(tokens, 5, char_level=True, hard_constraint=True)))


if __name__ == '__main__':
    unittest.main()
