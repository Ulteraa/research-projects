import unittest

from claimlens.calculator import CalculationError, safe_calculate


class CalculatorTests(unittest.TestCase):
    def test_arithmetic(self) -> None:
        self.assertAlmostEqual(safe_calculate("(81.2 - 72.4) / 72.4 * 100"), 12.1546961)

    def test_rejects_code(self) -> None:
        with self.assertRaises(CalculationError):
            safe_calculate("__import__('os').system('id')")

    def test_rejects_unbounded_power(self) -> None:
        with self.assertRaises(CalculationError):
            safe_calculate("2 ** 9")

    def test_rejects_division_by_zero(self) -> None:
        with self.assertRaises(CalculationError):
            safe_calculate("1 / 0")


if __name__ == "__main__":
    unittest.main()
