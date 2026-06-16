"""우리 HotpotQA MAS 를 agentSimulator 로 예측 (실행 없이).

모델링:
  role_pred_ms = (oracle 의 단일콜 prefill+decode) × llm_calls_mean   # (C) ReAct 멀티콜
                 + tool_ms_mean                                        # (B) 측정 툴 시간
  JCT(serial)        = Σ role_pred_ms                                  # 직렬 합산
  JCT(critical-path) = plan + max(searcher,reader,hop_chainer) + synth # (D) 병렬 구조

주의:
  - GenZ 미설치면 oracle 은 deterministic_fallback(토큰 공식) 사용.
  - input_tokens 는 placeholder -> 단일콜 추정은 거칠다 (GenZ + 실토큰으로 개선 예정).
결과는 화면 출력 + results/hotpotqa/prediction.json 저장.                # (A)
"""
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))  # ours_hotpotqa (a40_genz)
os.chdir(REPO)

from agent_simulator.simulator.oracle import CorrectedCostOracle
from agent_simulator.simulator.profile_sampler import ProfileSampler
from a40_genz import A40GenZAdapter

ROLES = ["plan", "searcher", "reader", "hop_chainer", "synthesize"]
RESEARCHERS = ["searcher", "reader", "hop_chainer"]
HWID = "A40"

sampler = ProfileSampler(profile_root="profiles")
oracle = CorrectedCostOracle("profiles/corrections.json")
oracle._adapter = A40GenZAdapter()           # A5000 하드코딩 우회 → A40 스펙
backend = oracle._adapter.backend

per_role = {}
for role in ROLES:
    call = sampler.call_for_role("hotpotqa", role, HWID)
    base = oracle.estimate(call)                       # 단일콜 prefill+decode
    summ = sampler.role_summary("hotpotqa", role, HWID)
    n_calls = float(summ.get("llm_calls_mean", 1.0))
    tool_ms = float(summ.get("tool_ms_mean", 0.0))
    llm_pred = base.total_ms * n_calls                 # (C)
    role_pred = llm_pred + tool_ms                     # (B)
    per_role[role] = {
        "llm_calls": n_calls,
        "base_call_ms": base.total_ms,
        "llm_pred_ms": llm_pred,
        "tool_ms": tool_ms,
        "role_pred_ms": role_pred,
        "meas_wall_ms": float(summ.get("wall_ms_mean", 0.0)),
    }


def crit(d):  # plan + max(researchers) + synth
    return d["plan"] + max(d[r] for r in RESEARCHERS) + d["synthesize"]


pred_role = {r: per_role[r]["role_pred_ms"] for r in ROLES}
meas_role = {r: per_role[r]["meas_wall_ms"] for r in ROLES}
pred_serial = sum(pred_role.values())
meas_serial = sum(meas_role.values())
pred_crit = crit(pred_role)
meas_crit = crit(meas_role)

print("=" * 80)
print(f"PREDICTED — workflow=hotpotqa  hw={HWID}  oracle_backend={backend}")
print("=" * 80)
print(f"{'role':<13}{'calls':>6}{'base_ms':>9}{'llm_pred':>10}{'tool_ms':>9}"
      f"{'ROLE_PRED':>11}{'MEASURED':>10}")
for r in ROLES:
    p = per_role[r]
    print(f"{r:<13}{p['llm_calls']:>6.1f}{p['base_call_ms']:>9.1f}{p['llm_pred_ms']:>10.1f}"
          f"{p['tool_ms']:>9.1f}{p['role_pred_ms']:>11.1f}{p['meas_wall_ms']:>10.1f}")
print("-" * 80)
print(f"  JCT serial-sum   :  predicted {pred_serial/1000:6.2f} s   vs measured {meas_serial/1000:6.2f} s"
      f"   (ratio {pred_serial/meas_serial:.2f}x)")
print(f"  JCT critical-path:  predicted {pred_crit/1000:6.2f} s   vs measured {meas_crit/1000:6.2f} s"
      f"   (ratio {pred_crit/meas_crit:.2f}x)")
print("=" * 80)
print(f"backend={backend}; input_tokens placeholder -> base_call_ms 거칠다 (GenZ 단계에서 개선).")

# (A) 결과 저장
out = REPO / "results" / "hotpotqa"
out.mkdir(parents=True, exist_ok=True)
payload = {
    "workflow": "hotpotqa", "hardware_config_id": HWID, "oracle_backend": backend,
    "per_role": per_role,
    "jct_ms": {
        "predicted_serial": pred_serial, "measured_serial": meas_serial,
        "predicted_critical_path": pred_crit, "measured_critical_path": meas_crit,
    },
}
(out / "prediction.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
print(f"saved -> {out/'prediction.json'}")
