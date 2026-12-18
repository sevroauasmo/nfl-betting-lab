# Paper test: surprise inactive -> teammates' receiving unders

_Updated 2026-12-18 01:55 UTC. Prices snapshotted ~T-85 (after inactives); nothing is actually bet._

Games snapshotted: 209 (62 rebuilt after the fact from 1-minute Kalshi candles / odds history) · graded: 32 with a trigger, 176 without · pending: 0

| strategy | bets | fills | win rate | staked (units) | P&L (units) | ROI |
|---|---|---|---|---|---|---|
| book_best | 380 | 380 | 57.1% | 380.0 | +31.22 | +8.2% |
| exchange_best | 365 | 365 | 57.5% | 365.0 | +40.57 | +11.1% |
| kalshi_rest_mid | 367 | 299 | 58.2% | 157.0 | +15.37 | +9.8% |
| kalshi_take_all | 389 | 389 | 57.6% | 214.5 | +9.49 | +4.4% |
| kalshi_take_tight | 380 | 380 | 57.9% | 208.9 | +11.11 | +5.3% |
| novig | 337 | 337 | 57.3% | 337.0 | +35.58 | +10.6% |

Kalshi bets stake the contract cost, so ROI is per dollar risked. Book/exchange bets stake 1 unit at American odds.
