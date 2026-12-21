# Paper test: surprise inactive -> teammates' receiving unders

_Updated 2026-12-21 00:00 UTC. Prices snapshotted ~T-85 (after inactives); nothing is actually bet._

Games snapshotted: 223 (62 rebuilt after the fact from 1-minute Kalshi candles / odds history) · graded: 34 with a trigger, 185 without · pending: 0

| strategy | bets | fills | win rate | staked (units) | P&L (units) | ROI |
|---|---|---|---|---|---|---|
| book_best | 404 | 404 | 56.4% | 404.0 | +28.01 | +6.9% |
| exchange_best | 389 | 389 | 56.8% | 389.0 | +36.97 | +9.5% |
| kalshi_rest_mid | 391 | 318 | 57.9% | 166.7 | +15.65 | +9.4% |
| kalshi_take_all | 413 | 413 | 56.9% | 227.5 | +7.49 | +3.3% |
| kalshi_take_tight | 404 | 404 | 57.2% | 221.9 | +9.11 | +4.1% |
| novig | 361 | 361 | 56.5% | 361.0 | +31.43 | +8.7% |

Kalshi bets stake the contract cost, so ROI is per dollar risked. Book/exchange bets stake 1 unit at American odds.
