"""Generation + LLM-judge layer (design §6b).

Deterministic metrics (hallucination, refusal) run with no LLM. Generation needs
a Generator backend (the Thai open model); the LLM-judge metrics need a
JudgeBackend (a DIFFERENT model — DeepInfraJudge / Gemma-3-27B ships ready to use).
"""
