"""Publication checks that run from the aggregate-only checkout."""

import unittest

import current_results


class PublicReceiptTests(unittest.TestCase):
    def test_receipt_rejects_an_unrelated_readout(self):
        value = current_results.inspect()
        extra = {**value['files'][0], 'path': 'survival_complete/local_study/results.csv'}
        with self.assertRaisesRegex(RuntimeError, 'seven published study layouts'):
            current_results.verify_current(current_results.ROOT, {**value, 'files': [*value['files'], extra]})

    def test_current_aggregates_include_matched_tcga_folds(self):
        summary = current_results.verify_current(current_results.ROOT, current_results.inspect())
        self.assertEqual(summary['views'], 7)
        self.assertEqual(summary['tcga_cancers'], 25)
        self.assertEqual(summary['prediction_support'], 344439)


if __name__ == '__main__':
    unittest.main()
