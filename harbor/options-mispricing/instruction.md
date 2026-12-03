# Check a dividend-paying put quote

A European put is quoted at $5.90 per unit. Spot and strike are both $100, expiry is in one year, annual volatility is 0.20, the continuously compounded risk-free rate is 0.05, and the continuous dividend yield is 0.02.

Compute the theoretical put price using Black–Scholes with continuous dividends. Classify the quote as fair within $0.05 of the theoretical price, underpriced below the band, or overpriced above it.

Write `/app/answer.json` as an object that contains `answers`. Its fields are `model_price`, a number in dollars per unit to at least four decimal places, and `quote_status`, the lower-case label.
