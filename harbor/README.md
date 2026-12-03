# Harbor tasks

These two hand-worked cases package the option pricing and backtest checks as standalone tasks. Each container needs only Python's standard library. The oracle writes a structured answer and the verifier writes a binary reward.

```sh
harbor run -p harbor/options-mispricing -a oracle
harbor run -p harbor/lookahead-bias -a oracle
```

The pytest suite also runs each verifier against a deliberately wrong answer.
