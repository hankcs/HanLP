# -*- coding:utf-8 -*-
import sys
import tempfile
import unittest
from unittest import mock

from hanlp.utils.component_util import load_from_meta_file
from hanlp_common.io import save_json


class TestLoadError(unittest.TestCase):
    def test_original_error_without_pkg_resources(self):
        # setuptools>=82 no longer ships pkg_resources
        with tempfile.TemporaryDirectory() as save_dir, \
                mock.patch.dict(sys.modules, {'pkg_resources': None}), \
                mock.patch('hanlp.utils.component_util.get_latest_info_from_pypi', return_value=None):
            save_json({'classpath': 'hanlp.components.classifiers.transformer_classifier.TransformerClassifier'},
                      f'{save_dir}/config.json')
            with self.assertRaises(KeyError):
                load_from_meta_file(save_dir)


if __name__ == '__main__':
    unittest.main()
