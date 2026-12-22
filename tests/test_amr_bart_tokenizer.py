import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path


@unittest.skipUnless(find_spec('penman'), 'Requires the AMR extra')
class TestAMRBartTokenizer(unittest.TestCase):
    def test_extended_vocabulary_and_backreferences(self):
        from hanlp.components.amr.seq2seq.dataset.tokenization_bart import PENMANBartTokenizer

        with tempfile.TemporaryDirectory() as directory:
            vocab = Path(directory) / 'vocab.json'
            merges = Path(directory) / 'merges.txt'
            tokens = ['<s>', '<pad>', '</s>', '<unk>', '<mask>']
            vocab.write_text(json.dumps({token: i for i, token in enumerate(tokens)}))
            merges.write_text('#version: 0.2\n')
            tokenizer = PENMANBartTokenizer(vocab_file=str(vocab), merges_file=str(merges))
            tokenizer.init_amr_vocabulary(additions=['work-01', ':ARG0'], recategorization_tokens=None)

        # Simulate Transformers caching the original vocabulary size.
        tokenizer.total_vocab_size = len(tokens)
        ids = [0, tokenizer.encoder['Ġwork-01'], tokenizer.encoder['Ġ:ARG0'], len(tokenizer.encoder) + 1, 2, 1]
        nodes, references = tokenizer._decode_nodes(ids)
        self.assertEqual(nodes, ['work-01', ':ARG0', None])
        self.assertEqual(references, [-1, -1, 0])
