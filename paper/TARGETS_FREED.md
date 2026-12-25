# Paper test: surprise inactive -> teammates' receiving unders

_Updated 2026-12-25 17:14 UTC. Prices snapshotted ~T-85 (after inactives); nothing is actually bet._

Games snapshotted: 226 (62 rebuilt after the fact from 1-minute Kalshi candles / odds history) · graded: 36 with a trigger, 189 without · pending: 0

| strategy | bets | fills | win rate | staked (units) | P&L (units) | ROI |
|---|---|---|---|---|---|---|
| book_best | 424 | 424 | 56.6% | 424.0 | +30.33 | +7.2% |
| exchange_best | 409 | 409 | 57.0% | 409.0 | +40.08 | +9.8% |
| kalshi_rest_mid | 411 | 337 | 57.6% | 176.6 | +15.80 | +8.9% |
| kalshi_take_all | 433 | 433 | 56.8% | 238.3 | +7.68 | +3.2% |
| kalshi_take_tight | 424 | 424 | 57.1% | 232.7 | +9.30 | +4.0% |
| novig | 381 | 381 | 56.7% | 381.0 | +34.47 | +9.0% |

Kalshi bets stake the contract cost, so ROI is per dollar risked. Book/exchange bets stake 1 unit at American odds.
