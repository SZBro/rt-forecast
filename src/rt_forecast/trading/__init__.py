"""Simulated trading (rule 7): decide, size and record would-be trades. Nothing goes to Kalshi.

    rules.py  pure functions: fee, edge, Kelly size, fill against the book
    sim.py    SimTrader: reads prices at as_of, records predictions + trades in SQLite
    cli.py    `uv run rt-sim-trade`: replays past prices with a placeholder probability
"""
