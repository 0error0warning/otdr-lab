import tempfile
import unittest
from pathlib import Path

from evaluate import compare, read_predictions, score


class MetricsTest(unittest.TestCase):
    def test_alarm_denominators_and_pairs(self):
        # Two background samples, three events. One false alarm, two misses.
        rows = dict(enumerate([(0, 0), (0, 1), (1, 0), (1, 0), (2, 1)]))
        result = score(rows)
        self.assertEqual(result['nar'], 1 / 2)
        self.assertEqual(result['fnr'], 2 / 3)
        self.assertEqual(result['pairs'][0]['count'], 3)
        self.assertIsNone(result['macro_f1'])
        self.assertIsNone(score({1: (0, 0)})['nar'])
        self.assertIsNone(score({1: (0, 1)})['fnr'])

    def test_six_classes(self):
        rows = {i: (i, i) for i in range(6)}
        self.assertEqual(score(rows)['macro_f1'], 1)
        rows[1] = (1, 2)
        self.assertAlmostEqual(score(rows)['macro_f1'], (4 + 2 / 3) / 6)

    def test_pairing(self):
        a = {'x': (1, 0), 'y': (2, 2)}
        b = {'y': (2, 0), 'x': (1, 1)}
        self.assertEqual(compare(a, b), {'fixed': 1, 'broken': 1, 'net_correct': 0})
        with self.assertRaises(ValueError):
            compare(a, {'x': (1, 1)})
        with self.assertRaises(ValueError):
            compare(a, dict(b, x=(0, 0)))

    def test_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'pred.csv'
            for text in ['', 'a,6,0', 'a,0,0\na,0,1', 'x,0', ',0,1']:
                path.write_text('id,true,pred\n' + text, encoding='utf-8')
                with self.assertRaises(ValueError):
                    read_predictions(path)
            path.write_text('id,true,pred\na,1,2\n', encoding='utf-8')
            self.assertEqual(read_predictions(path), {'a': (1, 2)})
