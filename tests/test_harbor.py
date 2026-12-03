import os
import subprocess
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    ("name", "wrong"),
    [
        ("options-mispricing", '{"answers":{"model_price":5.9,"quote_status":"fair"}}'),
        ("lookahead-bias", '{"answers":{"lookahead":false,"net_return":0.087317656}}'),
    ],
)
def test_harbor_accepts_the_oracle_and_rejects_a_wrong_answer(tmp_path, name, wrong):
    task = Path("harbor", name).resolve()
    answer = tmp_path / "answer.json"
    reward = tmp_path / "reward.txt"
    env = dict(
        os.environ, LLM_REASONING_ANSWER_PATH=str(answer), LLM_REASONING_REWARD_PATH=str(reward)
    )
    verifier = ["bash", str(task / "tests" / "test.sh")]

    subprocess.run(["bash", str(task / "solution" / "solve.sh")], check=True, env=env)
    subprocess.run(verifier, check=True, env=env)
    assert reward.read_text().strip() == "1"

    answer.write_text(wrong)
    subprocess.run(verifier, check=True, env=env)
    assert reward.read_text().strip() == "0"
