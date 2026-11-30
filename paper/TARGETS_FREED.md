# Paper test: surprise inactive -> teammates' receiving unders

_Updated 2026-11-30 23:00 UTC. Prices snapshotted ~T-85 (after inactives); nothing is actually bet._

Games snapshotted: 178 (62 rebuilt after the fact from 1-minute Kalshi candles / odds history) · graded: 27 with a trigger, 151 without · pending: 0

| strategy | bets | fills | win rate | staked (units) | P&L (units) | ROI |
|---|---|---|---|---|---|---|
| book_best | 324 | 324 | 59.6% | 324.0 | +40.88 | +12.6% |
| exchange_best | 310 | 310 | 60.3% | 310.0 | +50.69 | +16.4% |
| kalshi_rest_mid | 307 | 246 | 61.0% | 129.5 | +19.79 | +15.3% |
| kalshi_take_all | 329 | 329 | 59.6% | 181.2 | +14.80 | +8.2% |
| kalshi_take_tight | 325 | 325 | 59.4% | 178.8 | +14.16 | +7.9% |
| novig | 283 | 283 | 60.1% | 283.0 | +45.29 | +16.0% |

Kalshi bets stake the contract cost, so ROI is per dollar risked. Book/exchange bets stake 1 unit at American odds.
