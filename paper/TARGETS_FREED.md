# Paper test: surprise inactive -> teammates' receiving unders

_Updated 2026-12-20 16:55 UTC. Prices snapshotted ~T-85 (after inactives); nothing is actually bet._

Games snapshotted: 219 (62 rebuilt after the fact from 1-minute Kalshi candles / odds history) · graded: 33 with a trigger, 178 without · pending: 0

| strategy | bets | fills | win rate | staked (units) | P&L (units) | ROI |
|---|---|---|---|---|---|---|
| book_best | 392 | 392 | 56.4% | 392.0 | +26.24 | +6.7% |
| exchange_best | 377 | 377 | 56.8% | 377.0 | +35.78 | +9.5% |
| kalshi_rest_mid | 379 | 310 | 57.4% | 162.6 | +13.79 | +8.5% |
| kalshi_take_all | 401 | 401 | 56.9% | 221.0 | +6.99 | +3.2% |
| kalshi_take_tight | 392 | 392 | 57.1% | 215.4 | +8.61 | +4.0% |
| novig | 349 | 349 | 56.4% | 349.0 | +30.58 | +8.8% |

Kalshi bets stake the contract cost, so ROI is per dollar risked. Book/exchange bets stake 1 unit at American odds.
