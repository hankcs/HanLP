import unittest

from hanlp_common.document import Document


class TestDocument(unittest.TestCase):
    tok = ['The', 'University', 'of', 'Washington', 'in', 'Seattle']

    def ner_column(self, ner):
        lines = Document(tok=self.tok, ner=ner).to_pretty().split('\n')[2:]
        self.assertEqual(len(self.tok), len(lines))
        return [line.split('\t')[1].rstrip() for line in lines]

    def test_pretty_nested_ner(self):
        outer = ['The University of Washington', 'ORG', 0, 4]
        flat = self.ner_column([outer, ['Seattle', 'LOC', 5, 6]])
        self.assertEqual(['◄─┐', '  │', '  ├►ORG', '◄─┘', '', '───►LOC'], flat)
        for inner in ['Washington', 'LOC', 3, 4], ['University', 'ORG', 1, 2], ['The University', 'ORG', 0, 2]:
            nested = self.ner_column([inner, outer, ['Seattle', 'LOC', 5, 6]])
            self.assertEqual(flat, nested)


if __name__ == '__main__':
    unittest.main()
