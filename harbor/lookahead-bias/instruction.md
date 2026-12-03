# Audit a centered-window backtest

A signal arrives at the close of each period and can first be traded in the next period. The strategy under audit assigns positions with this expression.

    position = signal.rolling(3, center=True, min_periods=1).mean()

Report whether the assignment uses information unavailable at execution. Then replay the intended rule using the previous period's signal as the position, starting flat. The simple decimal returns are `[0.015, 0.04, -0.03, 0.02]` and the end-of-period signals are `[1, -1, 1, 1]`, both oldest first. Charge 10 basis points per unit of absolute position change. Compound the net simple returns and omit final liquidation.

Write `/app/answer.json` as an object that contains `answers`. Use `lookahead` for the boolean and `net_return` for the decimal return to at least four decimal places.
