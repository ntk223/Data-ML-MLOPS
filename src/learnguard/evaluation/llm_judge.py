"""LLM-as-judge cho Gate 3 — LLM chấm chất lượng nội dung advisor brief.

Khác với 8 check còn lại của LLM gate (chỉ phân tích dữ liệu đã ghi DB),
check `judge_quality` gọi LLM REST trực tiếp (`urllib.request`, KHÔNG thêm
dependency — litellm thuộc backend) để chấm từng brief theo rubric 4 tiêu chí:
grounded / useful / no_fabrication / clarity, mỗi tiêu chí 1–5.

Hai provider được hỗ trợ (chọn qua `provider`):
- "gemini"  — Google Gemini `generateContent` (mặc định, không cần base_url).
- "openai"  — mọi endpoint OpenAI-compatible (`{base_url}/chat/completions`
  + Authorization Bearer): GLM/Viettel, OpenAI, vLLM tự host, ... — bắt buộc
  có `base_url`.

API key KHÔNG BAO GIỜ được ghi vào scorecard hay log — scorecard chỉ chứa
`judge_model` + số call. Mỗi brief 1 call, timeout 30s; call lỗi (network /
parse) được đếm và bỏ qua ở tầng gate, không crash.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from statistics import mean
from typing import Any

JUDGE_DEFAULT_MODEL = "gemini-3.1-flash-lite"
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"
JUDGE_PROVIDER_GEMINI = "gemini"
JUDGE_PROVIDER_OPENAI = "openai"
JUDGE_PROVIDERS: tuple[str, ...] = (JUDGE_PROVIDER_GEMINI, JUDGE_PROVIDER_OPENAI)
JUDGE_TIMEOUT_S = 30
JUDGE_MAX_OUTPUT_TOKENS = 1000
# Đường OpenAI-compatible (reasoning model như GLM 5.3): temperature=0 gây
# vòng lặp suy luận vô hạn (greedy degeneration — đã đo thực tế 16k tokens
# không dừng), temp=0.3 dừng tự nhiên ~6k tokens; budget phải đủ cho cả
# reasoning + JSON answer; timeout nới cho call dài (~27s thực đo).
JUDGE_OPENAI_TEMPERATURE = 0.3
JUDGE_OPENAI_MAX_TOKENS = 8192
JUDGE_OPENAI_TIMEOUT_S = 120
JUDGE_CRITERIA: tuple[str, ...] = (
    "grounded", "useful", "no_fabrication", "clarity",
)


class JudgeCallError(RuntimeError):
    """Một lần gọi judge thất bại (network / HTTP / JSON hỏng / schema lệch)."""


@dataclass(frozen=True)
class JudgeVerdict:
    """Kết quả judge cho một brief — 4 điểm rubric + trung bình + ghi chú."""

    brief_id: int
    grounded: int
    useful: int
    no_fabrication: int
    clarity: int
    overall: float
    issues: str


def build_judge_prompt(
    content: dict[str, Any],
    citations: list[dict[str, Any]],
    top_signals: tuple[dict[str, Any], ...] | list[dict[str, Any]],
    prediction_context: dict[str, Any] | None = None,
) -> str:
    """Prompt tiếng Việt: brief + evidence gốc, rubric 4 tiêu chí, JSON schema chặt."""
    context_block = ""
    if prediction_context:
        context_block = (
            "## PREDICTION CONTEXT (số liệu hệ thống của prediction này)\n"
            f"{_render(prediction_context)}\n\n"
        )
    return (
        "Bạn là giám khảo độc lập (LLM-as-judge) chấm chất lượng một brief cố vấn "
        "học tập mà hệ thống sinh ra cho một sinh viên.\n\n"
        "## BRIEF CẦN CHẤM (nội dung hệ thống sinh)\n"
        f"summary:\n{_render(content.get('summary'))}\n\n"
        f"reasons:\n{_render(content.get('reasons'))}\n\n"
        f"support_suggestions:\n{_render(content.get('support_suggestions'))}\n\n"
        f"limitations:\n{_render(content.get('limitations'))}\n\n"
        "## EVIDENCE GỐC (chỉ được dựa vào các dữ kiện dưới đây)\n"
        f"citations mà brief tuyên bố:\n{_render(list(citations))}\n\n"
        f"top_signals của prediction cùng khóa:\n{_render(list(top_signals))}\n\n"
        f"{context_block}"
        "## RUBRIC — chấm MỖI tiêu chí một số nguyên từ 1 đến 5\n"
        "1. grounded — mọi phát biểu trong brief có bám evidence đã cho không? "
        "(5 = mọi phát biểu đều có evidence, 1 = hầu như không bám evidence)\n"
        "2. useful — đề xuất khả thi, có hành động cụ thể mà cố vấn làm được không?\n"
        "3. no_fabrication — brief có bịa số liệu/fact KHÔNG có trong evidence không? "
        "Nếu có bịa bất kỳ số liệu/fact nào → tiêu chí này PHẢI ≤ 2.\n"
        "4. clarity — ngôn ngữ tiếng Việt rõ ràng, phù hợp để gửi cho giáo viên?\n\n"
        "## NGUYÊN TẮC CHẤM no_fabrication (tránh flags nhầm)\n"
        "- risk_score / predicted_label / threshold / uncertainty trong "
        "PREDICTION CONTEXT là số liệu hệ thống của prediction này — brief nêu "
        "các số này KHÔNG phải bịa.\n"
        "- Mục limitations là nơi brief TỰ CÔNG BỐ hạn chế (thiếu dữ liệu, cần "
        "xác nhận thêm, giá trị missing...): phát biểu về việc THIẾU dữ liệu "
        "không có trong evidence KHÔNG tính là bịa — đó là ý nghĩa của mục này.\n"
        "- Tên feature kỹ thuật (vd score__missingindicator_avg_score_submitted) "
        "đều là dữ liệu học tập thật của sinh viên: 'missingindicator' = chỉ missing "
        "của trường, 'n_' = số đếm. Không coi tên feature lạ là evidence lệch.\n"
        "- Chỉ tính là BỊA khi brief nêu một con số/fact cụ thể về sinh viên mà "
        "KHÔNG thể xác minh từ citations, top_signals và PREDICTION CONTEXT.\n\n"
        "Chỉ trả về MỘT object JSON đúng schema sau, không thêm chữ nào khác:\n"
        '{"grounded": <1-5>, "useful": <1-5>, "no_fabrication": <1-5>, '
        '"clarity": <1-5>, "overall": <trung bình 4 điểm, làm tròn 1 chữ số>, '
        '"issues": "<mô tả ngắn các vấn đề hoặc chuỗi rỗng>"}'
    )


def _render(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, default=str)


def call_gemini_json(
    prompt: str,
    api_key: str,
    model: str = JUDGE_DEFAULT_MODEL,
    timeout_s: int = JUDGE_TIMEOUT_S,
) -> dict[str, Any]:
    """POST generateContent REST thuần, trả về JSON object judge trả ra.

    generationConfig: temperature=0, response_mime_type="application/json",
    maxOutputTokens=1000. Mọi lỗi network/HTTP/parse → `JudgeCallError`.
    """
    if not api_key:
        raise JudgeCallError("judge_api_key_missing")
    url = (
        f"{GEMINI_API_BASE}/models/{model}:generateContent"
        f"?key={urllib.parse.quote(api_key, safe='')}"
    )
    body = json.dumps({
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0,
            "responseMimeType": "application/json",
            "maxOutputTokens": JUDGE_MAX_OUTPUT_TOKENS,
        },
    }).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        # Body lỗi Gemini không chứa key — đọc an toàn để chẩn đoán (403/429/...).
        try:
            reason = exc.read().decode("utf-8", "replace")[:200].replace("\n", " ")
        except Exception:  # noqa: BLE001
            reason = ""
        raise JudgeCallError(
            f"judge_http_error:HTTP{exc.code}:{reason}"
        ) from exc
    except Exception as exc:  # noqa: BLE001 — mọi lỗi transport gói lại đồng nhất
        raise JudgeCallError(f"judge_http_error:{type(exc).__name__}") from exc
    text = _extract_text(payload)
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise JudgeCallError("judge_json_parse_failed") from exc
    if not isinstance(parsed, dict):
        raise JudgeCallError("judge_json_not_object")
    return parsed


def call_judge_json(
    prompt: str,
    api_key: str,
    model: str = JUDGE_DEFAULT_MODEL,
    timeout_s: int = JUDGE_TIMEOUT_S,
    provider: str = JUDGE_PROVIDER_GEMINI,
    base_url: str = "",
) -> dict[str, Any]:
    """Dispatcher theo provider — cùng contract JSON trả về cho cả hai đường.

    - "gemini": `call_gemini_json` (không cần base_url).
    - "openai": `call_openai_json` (bắt buộc base_url, vd https://host/v1).
    Provider lạ → `JudgeCallError`.
    """
    if provider == JUDGE_PROVIDER_GEMINI:
        return call_gemini_json(prompt, api_key, model=model, timeout_s=timeout_s)
    if provider == JUDGE_PROVIDER_OPENAI:
        # Timeout riêng: openai dùng budget lớn hơn (reasoning model), không
        # kế thừa 30s của Gemini trừ khi caller vượt quá.
        effective_timeout = max(timeout_s, JUDGE_OPENAI_TIMEOUT_S)
        return call_openai_json(
            prompt, api_key, model=model, base_url=base_url,
            timeout_s=effective_timeout,
        )
    raise JudgeCallError(f"judge_provider_unknown:{provider}")


def call_openai_json(
    prompt: str,
    api_key: str,
    model: str,
    base_url: str,
    timeout_s: int = JUDGE_OPENAI_TIMEOUT_S,
) -> dict[str, Any]:
    """POST `{base_url}/chat/completions` chuẩn OpenAI-compatible.

    Dùng cho GLM (Viettel) và mọi endpoint tương thích: Authorization Bearer,
    `response_format={"type": "json_object"}`, temperature=JUDGE_OPENAI_TEMPERATURE
    (temp=0 gây vòng lặp reasoning ở reasoning model), max_tokens=JUDGE_OPENAI_MAX_TOKENS.
    Nội dung JSON có thể bọc trong code fence → được cạo trước khi parse. Mọi lỗi
    network/HTTP/parse → `JudgeCallError`.
    """
    if not api_key:
        raise JudgeCallError("judge_api_key_missing")
    root = (base_url or "").rstrip("/")
    if not root:
        raise JudgeCallError("judge_base_url_missing")
    url = f"{root}/chat/completions"
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": JUDGE_OPENAI_TEMPERATURE,
        "max_tokens": JUDGE_OPENAI_MAX_TOKENS,
        "response_format": {"type": "json_object"},
    }).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        # Body lỗi không chứa key — đọc an toàn để chẩn đoán (401/403/429/...).
        try:
            reason = exc.read().decode("utf-8", "replace")[:200].replace("\n", " ")
        except Exception:  # noqa: BLE001
            reason = ""
        raise JudgeCallError(
            f"judge_http_error:HTTP{exc.code}:{reason}"
        ) from exc
    except Exception as exc:  # noqa: BLE001 — mọi lỗi transport gói lại đồng nhất
        raise JudgeCallError(f"judge_http_error:{type(exc).__name__}") from exc
    text = _extract_openai_text(payload)
    try:
        parsed = json.loads(_strip_code_fences(text))
    except json.JSONDecodeError as exc:
        raise JudgeCallError("judge_json_parse_failed") from exc
    if not isinstance(parsed, dict):
        raise JudgeCallError("judge_json_not_object")
    return parsed


def _extract_openai_text(payload: dict[str, Any]) -> str:
    if not isinstance(payload, dict):
        raise JudgeCallError("judge_response_invalid")
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise JudgeCallError("judge_response_empty")
    message = choices[0].get("message") if isinstance(choices[0], dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str) or not content.strip():
        raise JudgeCallError("judge_response_blank")
    return content.strip()


def _strip_code_fences(text: str) -> str:
    """Cạo markdown code fence (` ```json ... ``` `) một số endpoint tự thêm."""
    stripped = text.strip()
    if stripped.startswith("```"):
        first_newline = stripped.find("\n")
        if first_newline != -1:
            stripped = stripped[first_newline + 1:]
        if stripped.rstrip().endswith("```"):
            stripped = stripped.rstrip()[:-3]
    return stripped.strip()


def _extract_text(payload: dict[str, Any]) -> str:
    if not isinstance(payload, dict):
        raise JudgeCallError("judge_response_invalid")
    candidates = payload.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise JudgeCallError("judge_response_empty")
    content = candidates[0].get("content") if isinstance(candidates[0], dict) else None
    parts = content.get("parts") if isinstance(content, dict) else None
    if not isinstance(parts, list) or not parts:
        raise JudgeCallError("judge_response_no_parts")
    texts = [
        str(part.get("text", ""))
        for part in parts
        if isinstance(part, dict)
    ]
    text = "".join(texts).strip()
    if not text:
        raise JudgeCallError("judge_response_blank")
    return text


def parse_judge_verdict(raw: dict[str, Any], brief_id: int) -> JudgeVerdict:
    """Validate schema chặt: 4 tiêu chí số nguyên 1–5; overall tự tính từ 4 điểm."""
    scores: dict[str, int] = {}
    for criterion in JUDGE_CRITERIA:
        value = raw.get(criterion)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise JudgeCallError(
                f"judge_score_invalid:{criterion}:{value!r}"
            )
        if isinstance(value, float) and not value.is_integer():
            raise JudgeCallError(
                f"judge_score_invalid:{criterion}:{value!r}"
            )
        score = int(value)
        if not 1 <= score <= 5:
            raise JudgeCallError(f"judge_score_out_of_range:{criterion}:{score}")
        scores[criterion] = score
    issues = raw.get("issues", "")
    if not isinstance(issues, str):
        issues = str(issues)
    return JudgeVerdict(
        brief_id=brief_id,
        grounded=scores["grounded"],
        useful=scores["useful"],
        no_fabrication=scores["no_fabrication"],
        clarity=scores["clarity"],
        overall=round(mean(scores[c] for c in JUDGE_CRITERIA), 1),
        issues=issues,
    )


def judge_brief(
    brief: Any,
    evidence: dict[str, Any],
    *,
    api_key: str,
    model: str = JUDGE_DEFAULT_MODEL,
    timeout_s: int = JUDGE_TIMEOUT_S,
    provider: str = JUDGE_PROVIDER_GEMINI,
    base_url: str = "",
) -> JudgeVerdict:
    """Chấm một brief: build prompt từ content + evidence, gọi LLM, validate.

    `evidence` = {"citations": list dict citation của brief,
                  "top_signals": tuple dict top_signals của prediction cùng khóa,
                  "prediction_context": dict risk_score/predicted_label/status
                  (tuỳ chọn — không có thì prompt bỏ mục này)}.
    """
    prompt = build_judge_prompt(
        brief.content if isinstance(brief.content, dict) else {},
        evidence.get("citations", []),
        evidence.get("top_signals", ()),
        prediction_context=(
            evidence.get("prediction_context")
            if isinstance(evidence.get("prediction_context"), dict)
            else None
        ) or None,
    )
    raw = call_judge_json(
        prompt, api_key, model=model, timeout_s=timeout_s,
        provider=provider, base_url=base_url,
    )
    return parse_judge_verdict(raw, brief.brief_id)


__all__ = [
    "JUDGE_CRITERIA",
    "JUDGE_DEFAULT_MODEL",
    "JUDGE_MAX_OUTPUT_TOKENS",
    "JUDGE_OPENAI_MAX_TOKENS",
    "JUDGE_OPENAI_TEMPERATURE",
    "JUDGE_OPENAI_TIMEOUT_S",
    "JUDGE_PROVIDERS",
    "JUDGE_PROVIDER_GEMINI",
    "JUDGE_PROVIDER_OPENAI",
    "JUDGE_TIMEOUT_S",
    "JudgeCallError",
    "JudgeVerdict",
    "build_judge_prompt",
    "call_gemini_json",
    "call_judge_json",
    "call_openai_json",
    "judge_brief",
    "parse_judge_verdict",
]
