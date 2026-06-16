"""우리 HotpotQA bench jsonl -> agentSimulator profile summary.json (역할별).

입력:  personal_ma 의 bench_<job>.jsonl (timing.per_agent + researchers/pred)
출력:  agentSimulator/profiles/hotpotqa/<role>.summary.json  (5개)

측정값(wall/llm/tool)은 실측 평균을 그대로 쓴다.
토큰 수는 우리 bench 가 기록하지 않으므로:
  - output_tokens_mean : 출력 텍스트 길이/4 로 추정 (researcher.evidence / pred)
  - input_tokens_mean  : 역할별 PLACEHOLDER 상수 (TODO: 실제 토큰 수로 교체)
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BENCH = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
    "/nfs/hpc/share/kangdo/personal_ma/logs/bench_20471927.jsonl"
)
OUT = REPO / "profiles" / "hotpotqa"
OUT.mkdir(parents=True, exist_ok=True)

ROLES = ["plan", "searcher", "reader", "hop_chainer", "synthesize"]
MODEL = "Qwen/Qwen2.5-7B-Instruct"
HWID, HWNAME, TP = "A40", "a40_tp1", 1

# PLACEHOLDER 입력 토큰 추정 (질문+시스템+누적 tool 결과 규모 감안). 나중에 실측으로 교체.
INPUT_TOK_EST = {"plan": 150, "searcher": 1300, "reader": 1300,
                 "hop_chainer": 2600, "synthesize": 900}
OUT_TOK_FALLBACK = {"plan": 60, "searcher": 120, "reader": 120,
                    "hop_chainer": 160, "synthesize": 12}


def main():
    acc = {r: {"llm": 0.0, "tool": 0.0, "wall": 0.0, "tcalls": 0.0,
               "out_chars": 0.0, "n": 0, "nout": 0} for r in ROLES}

    with open(BENCH, encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            pa = row.get("timing", {}).get("per_agent", {})
            researchers = row.get("researchers", {})
            for r in ROLES:
                if r not in pa:
                    continue
                acc[r]["llm"] += pa[r].get("llm", 0.0)
                acc[r]["tool"] += pa[r].get("tool", 0.0)
                acc[r]["wall"] += pa[r].get("wall", 0.0)
                acc[r]["n"] += 1
                txt = None
                if r in researchers:
                    acc[r]["tcalls"] += researchers[r].get("tool_calls", 0)
                    txt = researchers[r].get("evidence")
                elif r == "synthesize":
                    txt = row.get("pred")
                if txt:
                    acc[r]["out_chars"] += len(txt)
                    acc[r]["nout"] += 1

    print(f"[make_summaries] input = {BENCH.name}")
    for r in ROLES:
        a = acc[r]
        if a["n"] == 0:
            print(f"  !! skip {r}: not present in this run")
            continue
        n = a["n"]
        out_tok = (a["out_chars"] / a["nout"] / 4.0) if a["nout"] else OUT_TOK_FALLBACK[r]
        # ReAct: LLM 콜 ≈ tool_calls + 1 (researcher). plan/synthesize 는 툴 없이 1콜.
        tool_calls_mean = a["tcalls"] / n
        llm_calls_mean = (tool_calls_mean + 1.0) if r in ("searcher", "reader", "hop_chainer") else 1.0
        summ = {
            "triple": {
                "workflow": "hotpotqa",
                "hardware_config_id": HWID,
                "role": r,
                "model": MODEL,
                "hardware_config_name": HWNAME,
                "tensor_parallel_size": TP,
            },
            "input_tokens_mean": INPUT_TOK_EST[r],       # PLACEHOLDER (per single call)
            "output_tokens_mean": round(out_tok, 1),     # est. from final output chars / 4
            "llm_calls_mean": round(llm_calls_mean, 2),  # (C) ReAct: 콜 여러 번
            "tool_calls_mean": round(tool_calls_mean, 2),
            "source": "live",
            "wall_ms_mean": round(a["wall"] / n * 1000, 1),
            "llm_ms_mean": round(a["llm"] / n * 1000, 1),
            "tool_ms_mean": round(a["tool"] / n * 1000, 1),  # (B) 측정 툴 시간
            "_note": "input_tokens placeholder(per-call); output est chars/4; wall/llm/tool/calls measured.",
        }
        (OUT / f"{r}.summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
        print(f"  wrote {r:<12} llm_calls={llm_calls_mean:>4.1f}  out_tok={out_tok:>5.0f}  "
              f"tool_ms={summ['tool_ms_mean']:>6.1f}  wall={summ['wall_ms_mean']:>8.1f}ms  (n={n})")


if __name__ == "__main__":
    main()
