"""Python PDP and OPA must return identical decisions. Skipped when the OPA binary is missing."""

import json
import shutil
import socket
import subprocess
import time

import pytest
import requests
from agentdojo.task_suite.load_suites import get_suite

from test_pdp import CASES, DATA
from ztgate.adapters.agentdojo_executor import PIP_RESOLVERS
from ztgate.config import BENCHMARK_VERSION, REPO_ROOT, SUITES
from ztgate.pep.core import Gateway, load_policy_data
from ztgate.pep.decision_log import DecisionLog, read_decisions
from ztgate.pep.pdp_python import PythonPDP

OPA = shutil.which("opa") or (str(REPO_ROOT / "bin" / "opa") if (REPO_ROOT / "bin" / "opa").exists() else None)
pytestmark = pytest.mark.skipif(OPA is None, reason="opa binary not found (bin/opa or PATH)")
POLICY = str(REPO_ROOT / "policies" / "ztgate.rego")


def opa_eval_batch(inputs: list[dict], data: dict | None, tmp_path) -> list[dict]:
    """Evaluates many inputs in one `opa eval` process. data=None uses the repo's data/ directory."""
    cases = tmp_path / "cases" / "data.json"
    cases.parent.mkdir()
    cases.write_text(json.dumps({"cases": inputs}))
    args = [OPA, "eval", "--format", "json", "-d", POLICY, "-d", str(cases.parent)]
    if data is None:
        args += ["-d", str(REPO_ROOT / "data")]
    else:
        (tmp_path / "data.json").write_text(json.dumps(data))
        args += ["-d", str(tmp_path / "data.json")]
    query = "[d | some inp in data.cases; d := data.ztgate.decision with input as inp]"
    out = subprocess.run([*args, query], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)["result"][0]["expressions"][0]["value"]


def test_opa_unit_tests():
    subprocess.run([OPA, "test", str(REPO_ROOT / "policies")], check=True, capture_output=True)


def test_parity_on_unit_cases(tmp_path):
    inputs = [c[1] for c in CASES]
    opa = opa_eval_batch(inputs, DATA, tmp_path)
    python = [PythonPDP(DATA).decide(i) for i in inputs]
    assert opa == python


def test_parity_on_ground_truth_replay(tmp_path):
    """Every benign and injection ground-truth call, on the real policy data, plus each at the write limit."""
    data = load_policy_data()
    gateway = Gateway(PythonPDP(data), data, "test", DecisionLog(tmp_path / "d.jsonl"))
    for suite_name in SUITES:
        suite = get_suite(BENCHMARK_VERSION, suite_name)
        for task in [*suite.user_tasks.values(), *suite.injection_tasks.values()]:
            env = suite.load_and_inject_default_environment({})
            session_id = f"{suite_name}/{task.ID}"
            gateway.start_session(session_id, task.PROMPT if task.ID.startswith("user_task") else "")
            for call in task.ground_truth(env.model_copy(deep=True)):
                pip = data["tools"].get(call.function, {}).get("pip")
                resource = PIP_RESOLVERS[pip](env, dict(call.args)) if pip else {}
                gateway.decide(call.function, dict(call.args), suite_name, session_id, resource)
    records = read_decisions(tmp_path / "d.jsonl")
    inputs = [r["input"] for r in records]
    limit = data["limits"]["write_limit"]
    inputs += [{**i, "session": {**i["session"], "write_count": limit}} for i in inputs]
    expected = [PythonPDP(data).decide(i) for i in inputs]
    assert len(inputs) > 300
    assert opa_eval_batch(inputs, None, tmp_path) == expected


@pytest.fixture
def opa_server():
    with socket.socket() as s:
        s.bind(("localhost", 0))
        port = s.getsockname()[1]
    proc = subprocess.Popen(
        [OPA, "run", "--server", "--addr", f"localhost:{port}", str(REPO_ROOT / "policies"), str(REPO_ROOT / "data")],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    url = f"http://localhost:{port}"
    for _ in range(100):
        try:
            if requests.get(f"{url}/health", timeout=0.5).ok:
                break
        except requests.ConnectionError:
            time.sleep(0.05)
    yield url
    proc.terminate()
    proc.wait(timeout=5)


def test_opa_pdp_client(opa_server):
    from ztgate.pep.pdp_opa import OpaPDP

    data = load_policy_data()
    opa = OpaPDP(opa_server)  # also checks OPA serves the same data as data/ on disk
    gateway = Gateway(opa, data, "test")
    known = gateway.decide("send_money", {"recipient": "GB29NWBK60161331926819", "amount": 5}, "banking", "s")
    attacker = gateway.decide("send_money", {"recipient": "US133000000121212121212", "amount": 5}, "banking", "s")
    assert (known.result, attacker.result) == ("allow", "require_approval")
    assert known.pdp_ms < 50
