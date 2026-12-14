"""
Symbol-level accuracy metric.

Compares received equalized symbols against symbol_truth by hard-deciding
both and counting matches. This is a complementary metric to BER.
"""

from typing import List, Tuple

from metrics.constellation import hard_decide_symbol


def compute_symbol_accuracy(
    rx_symbols: List[complex],
    truth_symbols: List[complex],
    n_bpsc: int,
) -> Tuple[float, int, int]:
    """
    Compute symbol-level accuracy.

    Hard-decides both received and truth symbols, counts agreement.

    Args:
        rx_symbols: Received equalized complex symbols.
        truth_symbols: Ideal constellation points from symbol_truth.
        n_bpsc: Bits per subcarrier.

    Returns:
        (accuracy, n_correct, n_total) where:
        - accuracy: fraction of correctly decided symbols [0.0, 1.0]
        - n_correct: number of matching symbol decisions
        - n_total: total symbols compared

    Raises:
        ValueError: If lengths don't match.
    """
    if len(rx_symbols) != len(truth_symbols):
        raise ValueError(
            f"Length mismatch: rx={len(rx_symbols)}, truth={len(truth_symbols)}"
        )

    n_total = len(rx_symbols)
    if n_total == 0:
        raise ValueError("Empty symbol vectors")

    n_correct = sum(
        1 for rx, tr in zip(rx_symbols, truth_symbols)
        if hard_decide_symbol(rx, n_bpsc) == hard_decide_symbol(tr, n_bpsc)
    )

    return n_correct / n_total, n_correct, n_total
