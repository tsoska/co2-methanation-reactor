import json
import unittest
from pathlib import Path

from src.workflows.pseudohomogeneous import resolve


class DimensionSelectionTests(unittest.TestCase):
    def test_profiles_reproduce_original_examples(self):
        source = Path('configs/reactor.json').read_text()
        config = json.loads(source)
        for dimension in ('1d', '2d'):
            with self.subTest(dimension=dimension):
                workflow, resolved = resolve(config, dimension)
                expected = json.loads(Path(f'configs/example_{dimension}.json').read_text())
                self.assertEqual(workflow.read_config(resolved), workflow.read_config(expected))
        self.assertEqual(config, json.loads(source))

    def test_single_model_dimension_mismatch(self):
        with self.assertRaises(ValueError):
            resolve('configs/example_1d.json', '2d')
