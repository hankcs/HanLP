import unittest
from importlib.util import find_spec


@unittest.skipUnless(find_spec('penman'), 'Requires the AMR extra')
class TestSeq2seqAMRParser(unittest.TestCase):
    def test_unsupported_transformer(self):
        from hanlp.components.amr.seq2seq.seq2seq_amr_parser import Seq2seq_AMR_Parser

        parser = Seq2seq_AMR_Parser(transformer='bert-base-uncased')
        message = 'Unsupported transformer bert-base-uncased'
        with self.subTest('tokenizer'), self.assertRaisesRegex(NotImplementedError, message):
            parser.build_tokenizer([])
        with self.subTest('model'), self.assertRaisesRegex(NotImplementedError, message):
            parser.build_model(training=False)
