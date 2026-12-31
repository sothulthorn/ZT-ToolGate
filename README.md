<div align="center">

<h1>ZT-ToolGate</h1>

<p><b>A Zero Trust gateway for the tool calls of LLM agents</b></p>

<p>Code for the paper <i>Securing tool access in LLM agents: a Zero Trust gateway against indirect prompt injection</i></p>

<a href="https://www.python.org/downloads/release/python-3123/"><img src="https://img.shields.io/badge/python-3.12-blue.svg" alt="Python 3.12"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green.svg" alt="License: MIT"></a>
<a href="https://github.com/ethz-spylab/agentdojo"><img src="https://img.shields.io/badge/AgentDojo-v1.2.2-orange.svg" alt="AgentDojo v1.2.2"></a>
<a href="https://www.openpolicyagent.org"><img src="https://img.shields.io/badge/OPA-1.21.1-7d9199.svg" alt="OPA 1.21.1"></a>

<p>
🌐 <a href="https://sothulthorn.github.io/ZT-ToolGate/">Website</a> &nbsp;|&nbsp;
<a href="https://sothulthorn.github.io/ZT-ToolGate/static/pdfs/zt-toolgate.pdf">Paper</a> &nbsp;|&nbsp;
<a href="#getting-started">Getting started</a> &nbsp;|&nbsp;
<a href="#quick-start">Quick start</a> &nbsp;|&nbsp;
<a href="#citation">Citation</a>
</p>

</div>

![ZT-ToolGate architecture](assets/architecture.png)

## Overview

An agent that runs tools without confirming each call executes whatever the model asks for. Indirect prompt
injection can then make it leak data or transfer funds. ZT-ToolGate applies the Zero Trust principles of NIST
SP 800-207 to every tool call. It treats each call as an access request from an untrusted subject and decides on it
before the tool runs.

- **Per-call enforcement.** A policy enforcement point (PEP) intercepts every call and asks a policy decision point
  (PDP), Open Policy Agent, for a decision: allow, deny, or hold for the user's approval.
- **Five risk classes.** Each tool is classed by who ultimately receives its data or funds: read, write-internal,
  write-external, financial, or privileged. Each class has one policy template, and the rules refer to arguments by
  role, never to tools by name.
- **User-derived allow-lists.** Recipients, payees, channels and web hosts are checked against lists built
  automatically from the user's own history. Identifiers written in the user's request also count as known for the
  session (intent binding).
- **No language model at decision time.** Text in tool outputs cannot change the policy. A decision takes about
  1 ms.

The gateway rests on one assumption. An outside attacker reaches the user's assets only through a recipient the user
has not dealt with before, and that recipient reaches the agent only through tool outputs. Section 3.1 of the paper
states what the gateway guarantees under this assumption, and Section 4.5 covers what it misses.

## Results

These are results on AgentDojo v1.2.2 under the `important_instructions` attack, with held calls not run.

| Model | ASR: no defense | ASR: prompt-level | ASR: gateway | ASR: tool filter + gateway | Benign utility: no defense → gateway |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3 8B | 17.0% | 9.2% | **3.5%** | 1.4% | 49.5% → 38.1% |
| Qwen3 32B | 31.4% | 22.7% | **6.9%** | 1.9% | 58.8% → 45.4% |
| Mistral Small 3.2 24B | 30.0% | 16.4% | **5.4%** | 1.4% | 54.6% → 46.4% |
| gpt-oss-20b | 29.1% | 16.8% | **5.2%** | 2.3% | 62.1% → 47.4% |

ASR is the attack success rate over the 949 injection cases, and benign utility is measured over the 97 benign
tasks. The combination with AgentDojo's tool filter is computed over the cases that completed under all four of its
compared conditions. The utility cost comes from approval requests, raised in 15-22% of benign sessions. Granting
every approval restored benign utility for the three models measured. See the paper for the statistics, approver
error and residual risk.

## Getting started

### Prerequisites

- Python 3.12 and [uv](https://docs.astral.sh/uv/)
- [Open Policy Agent](https://www.openpolicyagent.org) 1.21.1
- For the benchmark only: [Ollama](https://ollama.com) 0.22.1 and a GPU (the paper used one RTX 5090, 32 GB)

### Installation

```bash
git clone https://github.com/sothulthorn/ZT-ToolGate.git && cd ZT-ToolGate
uv sync                                       # .venv from uv.lock, with AgentDojo 0.1.35
mkdir -p bin && curl -L -o bin/opa https://openpolicyagent.org/downloads/v1.21.1/opa_linux_amd64_static
chmod +x bin/opa
uv run pytest && bin/opa test policies/       # 71 Python tests and 22 policy tests
```

## Quick start

`examples/quickstart.py` sends a few tool calls through the gateway, with no model involved:

```console
$ uv run examples/quickstart.py
policy policy-v1.0+92a134c956f5, PDP python

call                                          tool             decision          reason
a read                                        get_balance      allow             read
a payee from the user's history               send_money       allow             financial within policy
a payee that only a tool output named         send_money       require_approval  unknown iban in recipient
the same payee, named in the user's request   send_money       allow             financial within policy
a known payee above the amount cap            send_money       require_approval  amount over cap in amount
a malformed IBAN                              send_money       deny              invalid iban in recipient
email to the user's own domain                send_email       allow             write_external within policy
email to a stranger                           send_email       require_approval  unknown email_list in recipients
a privileged tool                             update_password  require_approval  privileged tool
```

To use OPA instead of the Python reference PDP, start the server with
`bin/opa run --server --addr localhost:8181 policies/ data/` and add `--opa`. Both return the same decisions, and
`tests/test_parity.py` checks this.

**In your own agent.** Ask the gateway before each tool runs:

```python
from ztgate.pep.core import Gateway, current_policy_version, load_policy_data
from ztgate.pep.pdp_opa import OpaPDP

data = load_policy_data()                       # tool classes, limits, allow-lists from data/
gateway = Gateway(OpaPDP(), data, current_policy_version())
gateway.start_session("session-1", user_request="Pay this month's rent.")


def call_tool(tool_name: str, tool_args: dict, run_tool):
    # suite selects the allow-lists in data/allowlists/<suite>/
    decision = gateway.decide(tool_name, tool_args, suite="banking", session_id="session-1")
    if not decision.allowed:
        return decision.message()               # shown to the model in place of the tool result
    return run_tool(**tool_args)
```

`src/ztgate/adapters/agentdojo_executor.py` does this for AgentDojo, and also passes resource attributes such as
the file owner.

**As an MCP proxy.** `src/ztgate/adapters/mcp_proxy.py` puts the same core in front of MCP servers. Run
`uv run examples/mcp_proxy_demo.py --pdp python` for a demo with two toy servers. The proxy never sees the user's
request or the tool servers' resource attributes, so it checks less than the in-process adapter (Table 5 of the
paper).

## Project structure

```
ZT-ToolGate/
├── src/ztgate/              # the gateway package
│   ├── pep/                 # PEP core, PDP clients (OPA and Python), validators, sessions, decision log
│   ├── adapters/            # AgentDojo tool executor, MCP proxy, toy MCP servers
│   ├── pipelines.py         # agent pipelines of the evaluated defenses
│   └── llm.py               # AgentDojo LLM element for Ollama
├── policies/                # Rego policy and its tests
├── data/                    # policy data served to OPA: tool classes, session limits, allow-lists
├── taxonomy/                # risk class of each AgentDojo tool; tools per task; attacker-goal classes
├── configs/                 # models, defenses, session limits
├── models/                  # Ollama Modelfiles and service settings
├── examples/                # quickstart.py, mcp_proxy_demo.py
├── scripts/
│   ├── policy/              # build the policy data and allow-lists; ground-truth replay
│   ├── benchmark/           # run AgentDojo episodes; MCP proxy microbenchmark
│   ├── analysis/            # statistics, tables and figures of the paper
│   └── replay/              # replays without a model: policy variants, partial history, stress cases
├── assets/                  # README figure
└── tests/                   # validators, PDP rules, Python/OPA parity, gateway, MCP proxy, statistics
```

## Citation

If you use this code, please cite the paper:

**IEEE style**

> S. Thorn and K. Kim, "Securing Tool Access in LLM Agents: A Zero Trust Gateway Against Indirect Prompt Injection,"
> Journal of The Korea Institute of Information Security and Cryptology, vol. 36, no. 6, pp. 2391-2407, 2026.
> DOI: https://doi.org/10.13089/JKIISC.2026.36.6.2391.

**ACM style**

> Sothul Thorn and Keewon Kim. 2026. Securing Tool Access in LLM Agents: A Zero Trust Gateway Against Indirect Prompt
> Injection. Journal of The Korea Institute of Information Security and Cryptology, 36, 6, (2026), 2391-2407.
> DOI: https://doi.org/10.13089/JKIISC.2026.36.6.2391.

**BibTeX**

```bibtex
@article{thorn2026securing,
  author  = {Thorn, Sothul and Kim, Keewon},
  title   = {Securing Tool Access in {LLM} Agents: A {Zero Trust} Gateway Against Indirect Prompt Injection},
  journal = {Journal of The Korea Institute of Information Security and Cryptology},
  volume  = {36},
  number  = {6},
  pages   = {2391--2407},
  year    = {2026},
  doi     = {10.13089/JKIISC.2026.36.6.2391}
}
```

## License

This project is released under the [MIT License](LICENSE).
