"""LLM-as-judge (§6b) — protocol and prompts.

Judge model MUST differ from the generator (self-preference bias), temperature 0,
fixed prompt. Two judgements:
  ground_claims(claims, context)  -> per-claim binary entailment  => claim-grounding rate
  score_correctness(answer, ref)  -> rubric 1-5 + binary correct   => answer correctness

The judge used in this study is Gemma-3-27B served via DeepInfra
(`backends_deepinfra:DeepInfraJudge`), which differs from the Qwen generator so there
is no self-preference bias. The deterministic metrics (hallucination, refusal) never
need the judge.
"""

from __future__ import annotations

from typing import Protocol, Sequence


class NotConfigured(RuntimeError):
    pass


class JudgeBackend(Protocol):
    def ground_claims(self, claims: Sequence[str], context: str) -> list[bool]: ...
    def score_correctness(self, answer: str, reference: str) -> dict: ...


# --- prompts (pre-registered wording) --------------------------------------
GROUND_SYS = (
    "คุณเป็นกรรมการตรวจการอ้างอิง (entailment) พิจารณาว่าข้อความแต่ละข้อ "
    "'ได้รับการสนับสนุน' จากบริบทตัวบทที่ให้หรือไม่ ตัดสินเฉพาะจากบริบทที่ให้เท่านั้น"
)
GROUND_SCHEMA = {
    "type": "object",
    "properties": {"verdicts": {"type": "array", "items": {"type": "boolean"}}},
    "required": ["verdicts"], "additionalProperties": False,
}
CORRECT_SYS = (
    "คุณเป็นกรรมการให้คะแนนความถูกต้องของคำตอบกฎหมายอาญาไทย เทียบกับคำตอบอ้างอิง "
    "ให้คะแนน 1-5 (5=ถูกต้องครบถ้วน, 1=ผิด) และธง correct (true ถ้าถูกต้องในสาระสำคัญ)"
)
CORRECT_SCHEMA = {
    "type": "object",
    "properties": {
        "score": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
        "correct": {"type": "boolean"},
        "rationale": {"type": "string"},
    },
    "required": ["score", "correct", "rationale"], "additionalProperties": False,
}


def default_judge():
    class _Stub:
        def __getattr__(self, _):
            raise NotConfigured(
                "Judge not configured. Set generation/config.json backends.judge to "
                "'backends_deepinfra:DeepInfraJudge' (Gemma-3-27B via DeepInfra; needs "
                "DEEPINFRA_API_KEY), or your own JudgeBackend. Judge MUST differ from "
                "the Thai generator.")
    return _Stub()
