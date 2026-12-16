"""The type ratchet: a known error may occur less often, never more, and the baseline only goes down."""
import unittest

import check

KNOWN = 'reportArgumentType: "int" is not assignable to "str"'
OTHER = 'reportCallIssue: Expected 1 positional argument'


class TypeRatchet(unittest.TestCase):
    def test_only_an_error_beyond_the_baseline_is_a_regression(self):
        baseline = {KNOWN: 3, OTHER: 2}
        self.assertEqual(check.type_regressions(baseline, {KNOWN: 3, OTHER: 1}), {})
        self.assertEqual(check.type_regressions(baseline, {KNOWN: 4}), {KNOWN: (3, 4)})

    def test_fixing_one_error_does_not_pay_for_a_different_one(self):
        new = 'reportArgumentType: "str" is not assignable to "int"'
        self.assertEqual(check.type_regressions({KNOWN: 1}, {new: 1}), {new: (0, 1)})

    def test_lowering_takes_counts_down_and_never_up(self):
        counts = {KNOWN: 5, OTHER: 1, 'reportReturnType: new': 7}
        self.assertEqual(check.lowered_baseline({KNOWN: 3, OTHER: 2, 'reportIndexIssue: gone': 1}, counts),
                         {KNOWN: 3, OTHER: 1})


if __name__ == '__main__':
    unittest.main()
