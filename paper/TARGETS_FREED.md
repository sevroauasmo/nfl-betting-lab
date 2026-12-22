# Paper test: surprise inactive -> teammates' receiving unders

_Updated 2026-12-22 00:00 UTC. Prices snapshotted ~T-85 (after inactives); nothing is actually bet._

Games snapshotted: 224 (62 rebuilt after the fact from 1-minute Kalshi candles / odds history) · graded: 35 with a trigger, 188 without · pending: 0

| strategy | bets | fills | win rate | staked (units) | P&L (units) | ROI |
|---|---|---|---|---|---|---|
| book_best | 412 | 412 | 56.3% | 412.0 | +27.58 | +6.7% |
| exchange_best | 397 | 397 | 56.7% | 397.0 | +36.77 | +9.3% |
| kalshi_rest_mid | 399 | 325 | 57.5% | 170.4 | +15.02 | +8.8% |
| kalshi_take_all | 421 | 421 | 56.8% | 231.8 | +7.20 | +3.1% |
| kalshi_take_tight | 412 | 412 | 57.0% | 226.2 | +8.82 | +3.9% |
| novig | 369 | 369 | 56.4% | 369.0 | +31.21 | +8.5% |

Kalshi bets stake the contract cost, so ROI is per dollar risked. Book/exchange bets stake 1 unit at American odds.
