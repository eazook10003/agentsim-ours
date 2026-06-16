"""A40 우회 어댑터.

문제: smoke.py 의 GenZSmokeAdapter._estimate_with_genz 가
      System(flops=111.4, offchip_mem_bw=768) = A5000 을 하드코딩.
      hardware_config_id 와 무관하게 항상 A5000 물리값으로 계산됨.

해결: 그 메서드 하나만 A40 스펙으로 덮어쓴다 (subclass).
      모델 정규화 / GenZ 호출 / 메모리 계산은 부모 헬퍼 그대로 재사용.
      그들 원본 코드는 수정하지 않음.
"""
from agent_simulator.genz_ext.smoke import (
    GenZSmokeAdapter,
    GenZCase,
    GenZPrediction,
    _normalize_model,
    _interchip_bw,
    _interchip_latency,
    _peak_memory_gib,
)

# NVIDIA A40 (GDDR6 48GB)
A40_FLOPS = 149.7     # FP16 tensor TFLOPS (dense)
A40_MEM_BW = 696.0    # GB/s  (A5000 은 768 — A40 이 메모리 대역폭은 더 낮음)


class A40GenZAdapter(GenZSmokeAdapter):
    def _estimate_with_genz(self, case: GenZCase) -> GenZPrediction:
        assert self._genz is not None
        tp = max(case.tensor_parallel_size, 1)
        system = self._genz.System(
            flops=A40_FLOPS,            # ← A5000(111.4) 대신 A40
            offchip_mem_bw=A40_MEM_BW,  # ← A5000(768) 대신 A40
            compute_efficiency=0.8,
            memory_efficiency=0.8,
            bits="bf16",
            interchip_link_bw=_interchip_bw(case.hardware_config_id, case.pcie_bandwidth_gbps),
            interchip_link_latency=_interchip_latency(case.hardware_config_id),
        )
        model = _normalize_model(case.model)
        prefill = self._genz.prefill_moddeling(
            model=model, batch_size=1, input_tokens=case.input_tokens,
            system_name=system, bits="bf16", tensor_parallel=tp,
            pipeline_parallel=1, debug=False,
        )
        decode = self._genz.decode_moddeling(
            model=model, batch_size=1, input_tokens=case.input_tokens,
            output_tokens=case.output_tokens, system_name=system, bits="bf16",
            tensor_parallel=tp, pipeline_parallel=1, debug=False,
        )
        return GenZPrediction(
            case_id=case.case_id,
            backend="genz_live_a40",
            prefill_ms=float(prefill["Latency"]),
            decode_ms=float(decode["Latency"]),
            peak_memory_gib=_peak_memory_gib(prefill, decode, tp),
            import_error="",
        )
