# Paper test: surprise inactive -> teammates' receiving unders

_Updated 2026-12-27 23:55 UTC. Prices snapshotted ~T-85 (after inactives); nothing is actually bet._

Games snapshotted: 239 (62 rebuilt after the fact from 1-minute Kalshi candles / odds history) · graded: 37 with a trigger, 199 without · pending: 0

| strategy | bets | fills | win rate | staked (units) | P&L (units) | ROI |
|---|---|---|---|---|---|---|
| book_best | 434 | 434 | 57.1% | 434.0 | +35.59 | +8.2% |
| exchange_best | 419 | 419 | 57.5% | 419.0 | +45.39 | +10.8% |
| kalshi_rest_mid | 425 | 350 | 58.0% | 183.4 | +18.01 | +9.8% |
| kalshi_take_all | 447 | 447 | 57.3% | 246.0 | +9.97 | +4.1% |
| kalshi_take_tight | 436 | 436 | 57.8% | 239.3 | +12.66 | +5.3% |
| novig | 391 | 391 | 57.3% | 391.0 | +39.72 | +10.2% |

Kalshi bets stake the contract cost, so ROI is per dollar risked. Book/exchange bets stake 1 unit at American odds.
