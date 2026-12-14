"""
metrics — Stage 5 metrics engine.

Identity resolution (SIGNAL-field codebook), pre-decode BER,
symbol accuracy, constellation mapping, and suppression accounting.

Submodules:
  engine      — MetricsEngine: identity → BER pipeline
  ber         — Raw BER computation
  codebook    — Sparse size codebook generation and lookup
  tx_encode   — Python port of 802.11 TX encoding chain
  demapper    — Bit extraction from hard-decision bytes
  constellation — Constellation mapping (bits ↔ symbols)
  symbol_accuracy — Symbol-level accuracy metric
"""
