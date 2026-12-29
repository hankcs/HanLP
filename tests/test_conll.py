import os
import tempfile
import unittest

from hanlp_common.conll import CoNLLSentence
from hanlp_common.document import Document


def conllu(*rows):
    return '\n'.join('\t'.join(row.split()) for row in rows)


class TestCoNLLU(unittest.TestCase):
    def test_deps_with_subtype(self):
        text = conllu('1 buy buy VERB _ _ 0 root 0:root _',
                      '2 and and CCONJ _ _ 3 cc 3:cc _',
                      '3 sell sell VERB _ _ 1 conj 0:root|1:conj:and _')
        sent = CoNLLSentence.from_str(text, conllu=True)
        self.assertEqual([(0, 'root'), (1, 'conj:and')], sent[2].deps)
        self.assertEqual(text, str(sent))

    def test_empty_node(self):
        sent = CoNLLSentence.from_str(conllu('1 Sue Sue PROPN _ _ 2 nsubj 2:nsubj _',
                                             '2 likes like VERB _ _ 0 root 0:root _',
                                             '3 coffee coffee NOUN _ _ 2 obj 2:obj _',
                                             '4 Bill Bill PROPN _ _ 2 conj 4.1:nsubj _',
                                             '4.1 likes like VERB _ _ _ _ 2:conj _',
                                             '5 tea tea NOUN _ _ 4 orphan 4.1:obj _'), conllu=True)
        self.assertEqual([1, 2, 3, 4, 5], [word.id for word in sent])
        self.assertEqual([('4.1', 'nsubj')], sent[3].deps)
        self.assertEqual([('4.1', 'obj')], sent[4].deps)

    def test_document_to_conll_with_subtype(self):
        doc = Document(tok=['made', 'tea'], sdp=[[[0, 'root']], [[1, 'nsubj:pass']]])
        self.assertEqual([(1, 'nsubj:pass')], doc.to_conll()[1].deps)

    def test_from_file_reads_utf8(self):
        text = conllu('1 商品 商品 NOUN _ _ 0 root 0:root _')
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, 'zh.conllu')
            with open(path, 'w', encoding='utf-8') as out:
                out.write(text + '\n\n')
            self.assertEqual('商品', CoNLLSentence.from_file(path)[0][0].form)


if __name__ == '__main__':
    unittest.main()
