# -*- coding:utf-8 -*-
# Author: hankcs
# Date: 2022-03-22 17:17
import unittest

from hanlp.utils.rules import split_sentence


class TestRules(unittest.TestCase):
    def test_eos(self):
        self.assertListEqual(list(split_sentence('叶')), ['叶'])
        self.assertListEqual(list(split_sentence('他说：“加油。”谢谢')), ['他说：“加油。”', '谢谢'])
        self.assertListEqual(list(split_sentence('Go to hankcs.com. Yes.')), ['Go to hankcs.com.', 'Yes.'])

    def test_single_character_after_eos(self):
        self.assertListEqual(list(split_sentence('Hello world. A')), ['Hello world.', 'A'])
        self.assertListEqual(list(split_sentence('I am fine. 好')), ['I am fine.', '好'])

    def test_marks_in_a_row(self):
        self.assertListEqual(list(split_sentence('太好了！！！我们走吧。')), ['太好了！！！', '我们走吧。'])
        self.assertListEqual(list(split_sentence('你说什么……？我没听清。')), ['你说什么……？', '我没听清。'])
        self.assertListEqual(list(split_sentence('他说：“真的？！”我不信。')), ['他说：“真的？！”', '我不信。'])
        self.assertListEqual(list(split_sentence("What?! I don't know.")), ['What?!', "I don't know."])


if __name__ == '__main__':
    unittest.main()
