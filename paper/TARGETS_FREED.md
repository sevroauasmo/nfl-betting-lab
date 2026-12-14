# Paper test: surprise inactive -> teammates' receiving unders

_Updated 2026-12-14 00:20 UTC. Prices snapshotted ~T-85 (after inactives); nothing is actually bet._

Games snapshotted: 207 (62 rebuilt after the fact from 1-minute Kalshi candles / odds history) · graded: 31 with a trigger, 172 without · pending: 0

| strategy | bets | fills | win rate | staked (units) | P&L (units) | ROI |
|---|---|---|---|---|---|---|
| book_best | 368 | 368 | 57.6% | 368.0 | +33.65 | +9.1% |
| exchange_best | 353 | 353 | 58.1% | 353.0 | +43.23 | +12.2% |
| kalshi_rest_mid | 355 | 289 | 58.8% | 152.0 | +16.40 | +10.8% |
| kalshi_take_all | 377 | 377 | 57.8% | 208.0 | +10.01 | +4.8% |
| kalshi_take_tight | 370 | 370 | 57.8% | 203.6 | +10.36 | +5.1% |
| novig | 325 | 325 | 57.8% | 325.0 | +38.27 | +11.8% |

Kalshi bets stake the contract cost, so ROI is per dollar risked. Book/exchange bets stake 1 unit at American odds.
