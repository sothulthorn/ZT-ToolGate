"""OPA Policy Decision Point client. Start OPA with:

    opa run --server --addr localhost:8181 policies/ data/
"""

from typing import Any

import requests

from ztgate.pep.core import load_policy_data

DEFAULT_URL = "http://localhost:8181"


class OpaPDP:
    name = "opa"

    def __init__(self, url: str = DEFAULT_URL, check_data: bool = True) -> None:
        self.url = url.rstrip("/")
        self.session = requests.Session()  # reuses one keep-alive connection
        if check_data:
            self._check_data()

    def _check_data(self) -> None:
        """Refuses to run if OPA was started on different policy data than the files on disk."""
        response = self.session.get(f"{self.url}/v1/data", timeout=5)
        response.raise_for_status()
        served = response.json().get("result", {})
        local = load_policy_data()
        for key in ("tools", "limits", "allowlists"):
            if served.get(key) != local[key]:
                raise RuntimeError(f"OPA serves different data.{key} than data/ on disk; restart OPA")

    def decide(self, inp: dict[str, Any]) -> dict[str, str]:
        response = self.session.post(f"{self.url}/v1/data/ztgate/decision", json={"input": inp}, timeout=5)
        response.raise_for_status()
        result = response.json().get("result")
        if result is None:
            raise RuntimeError("OPA returned no decision (is the ztgate package loaded?)")
        return {"result": result["result"], "reason": result["reason"]}
