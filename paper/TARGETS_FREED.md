# Paper test: surprise inactive -> teammates' receiving unders

_Updated 2026-12-08 01:50 UTC. Prices snapshotted ~T-85 (after inactives); nothing is actually bet._

Games snapshotted: 193 (62 rebuilt after the fact from 1-minute Kalshi candles / odds history) · graded: 28 with a trigger, 164 without · pending: 0

| strategy | bets | fills | win rate | staked (units) | P&L (units) | ROI |
|---|---|---|---|---|---|---|
| book_best | 338 | 338 | 58.9% | 338.0 | +38.67 | +11.4% |
| exchange_best | 323 | 323 | 59.4% | 323.0 | +47.87 | +14.8% |
| kalshi_rest_mid | 321 | 260 | 60.4% | 137.3 | +18.92 | +13.8% |
| kalshi_take_all | 343 | 343 | 59.2% | 189.5 | +13.51 | +7.1% |
| kalshi_take_tight | 337 | 337 | 59.1% | 185.7 | +13.32 | +7.2% |
| novig | 296 | 296 | 59.1% | 296.0 | +42.47 | +14.3% |

Kalshi bets stake the contract cost, so ROI is per dollar risked. Book/exchange bets stake 1 unit at American odds.
