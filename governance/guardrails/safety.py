"""Input/output guardrails, PII redaction and HITL policy, driven by rules.yaml.

Security invariants (see CLAUDE.md):
- Raw PII never reaches an LLM, a log line or a trace. Only ``redacted_text`` leaves this
  module; the placeholder -> value map stays in the graph state (``pii_map``).
- Logs contain violation codes and counts only, never user text.
- Structured PII is always caught by built-in regexes. Person names need Presidio plus a
  spaCy model; if it is missing we warn loudly, or refuse when ``pii.require_ner`` is true.
  Known limits: NER here is English-only, and bare digit runs without separators are not
  treated as phone numbers (to avoid masking ticket ids and dates).
"""

from __future__ import annotations

import asyncio
import os
import re
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import structlog
import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

log = structlog.get_logger(__name__)

# Presidio validates e-mail domains with ``tldextract``, which by default downloads the public
# suffix list from the Internet (and can hang without a timeout on a slow or blocked network).
# An empty list of URLs makes it use the snapshot bundled with the package: no network I/O.
os.environ.setdefault("TLDEXTRACT_PUBLIC_SUFFIX_LIST_URLS", "")

DEFAULT_RULES_PATH = Path(__file__).resolve().parents[1] / "policies" / "rules.yaml"


class GuardrailConfigError(RuntimeError):
    """Guardrails cannot run safely with the current configuration/environment."""


# ───────────────────────── Rules schema (validated at startup) ─────────────────────────
class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PatternRule(_Strict):
    id: str
    pattern: str

    @field_validator("pattern")
    @classmethod
    def _compiles(cls, v: str) -> str:
        re.compile(v)
        return v


class InputPolicy(_Strict):
    max_chars: int = Field(default=4000, ge=1)
    block_message: str


class InjectionPolicy(_Strict):
    action: Literal["block", "flag"] = "block"
    rules: list[PatternRule] = Field(default_factory=list)


class PIIPolicy(_Strict):
    enabled: bool = True
    use_presidio: bool = True
    spacy_model: str = "en_core_web_lg"
    require_ner: bool = False
    score_threshold: float = Field(default=0.5, ge=0, le=1)
    entities: list[str] = Field(default_factory=list)


class UntrustedPolicy(_Strict):
    """Screening of text that reaches a model without coming from the employee."""

    enabled: bool = True
    action: Literal["drop", "flag"] = "drop"
    max_chars_per_item: int = Field(default=1500, ge=1)
    rules: list[PatternRule] = Field(default_factory=list)


class OutputPolicy(_Strict):
    max_chars: int = Field(default=6000, ge=1)
    block_message: str
    forbidden_markers: list[str] = Field(default_factory=list)
    secret_patterns: list[PatternRule] = Field(default_factory=list)
    blocked_patterns: list[PatternRule] = Field(default_factory=list)
    redact_unexpected_pii: bool = True
    allowlist: list[str] = Field(default_factory=list)
    allowed_email_domains: list[str] = Field(default_factory=list)


class HitlAction(_Strict):
    mode: Literal["always", "never", "by_priority"] = "never"
    priorities: list[str] = Field(default_factory=list)


class Rules(_Strict):
    input: InputPolicy
    injection: InjectionPolicy
    pii: PIIPolicy
    output: OutputPolicy
    untrusted_content: UntrustedPolicy = Field(default_factory=UntrustedPolicy)
    hitl: dict[str, HitlAction] = Field(default_factory=dict)


@lru_cache(maxsize=1)
def get_rules() -> Rules:
    """Load and validate rules.yaml (override the path with GOVERNANCE_RULES_PATH)."""
    path = Path(os.getenv("GOVERNANCE_RULES_PATH", str(DEFAULT_RULES_PATH)))
    with path.open(encoding="utf-8") as fh:
        return Rules.model_validate(yaml.safe_load(fh))


def reload_rules() -> Rules:
    get_rules.cache_clear()
    _compiled_patterns.cache_clear()
    _compiled_extra.cache_clear()
    return get_rules()


@lru_cache(maxsize=1)
def _compiled_patterns() -> tuple[
    list[tuple[str, re.Pattern[str]]], list[tuple[str, re.Pattern[str]]]
]:
    rules = get_rules()
    injection = [
        (r.id, re.compile(r.pattern, re.IGNORECASE | re.DOTALL)) for r in rules.injection.rules
    ]
    secrets = [(r.id, re.compile(r.pattern)) for r in rules.output.secret_patterns]
    return injection, secrets


@lru_cache(maxsize=1)
def _compiled_extra() -> tuple[
    list[tuple[str, re.Pattern[str]]], list[tuple[str, re.Pattern[str]]]
]:
    """Compiled (untrusted-content rules, blocked output patterns)."""
    rules = get_rules()
    untrusted = [
        (r.id, re.compile(r.pattern, re.IGNORECASE | re.DOTALL))
        for r in rules.untrusted_content.rules
    ]
    blocked = [(r.id, re.compile(r.pattern, re.IGNORECASE)) for r in rules.output.blocked_patterns]
    return untrusted, blocked


# ───────────────────────── Text normalization ─────────────────────────
_INVISIBLE_RE = re.compile(r"[​-‏‪-‮⁠-⁤﻿]")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_PROMPT_TAG_RE = re.compile(
    r"</?\s*(user_query|progress|specialist_results|policy_context|employee_data|ticket)\s*>",
    re.IGNORECASE,
)


def normalize_text(text: str) -> str:
    """NFKC-normalize and strip invisible/control characters (defeats simple obfuscation)."""
    text = unicodedata.normalize("NFKC", text)
    text = _INVISIBLE_RE.sub("", text)
    return _CONTROL_RE.sub("", text)


def neutralize_prompt_tags(text: str) -> str:
    """Remove our own prompt delimiters so input cannot break out of its <user_query> block."""
    return _PROMPT_TAG_RE.sub("", text)


# ───────────────────────── PII detection ─────────────────────────
@dataclass(frozen=True)
class _Span:
    start: int
    end: int
    label: str
    score: float


_PRESIDIO_LABELS = {
    "PERSON": "PERSON",
    "EMAIL_ADDRESS": "EMAIL",
    "PHONE_NUMBER": "PHONE",
    "CREDIT_CARD": "CREDIT_CARD",
    "IBAN_CODE": "IBAN",
    "IP_ADDRESS": "IP",
    "US_SSN": "SSN",
}

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PHONE_RE = re.compile(r"(?<![\w.])(?:\+|00)?\d[\d ().-]{6,20}\d(?![\w])")
_IBAN_RE = re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,4})?\b")
_CARD_RE = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")
_IP_RE = re.compile(r"(?<!\d)(?<!\d\.)(?:\d{1,3}\.){3}\d{1,3}(?!\d)(?!\.\d)")
_SSN_RE = re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")
_DATE_RE = re.compile(r"\b\d{4}[-/.]\d{1,2}[-/.]\d{1,2}\b|\b\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}\b")


def _luhn_ok(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        n = int(ch)
        if i % 2 == 1:
            n = n * 2 - 9 if n * 2 > 9 else n * 2
        total += n
    return total % 10 == 0


def _regex_spans(text: str) -> list[_Span]:
    spans: list[_Span] = []
    spans += [_Span(m.start(), m.end(), "EMAIL", 1.0) for m in _EMAIL_RE.finditer(text)]
    spans += [_Span(m.start(), m.end(), "SSN", 0.9) for m in _SSN_RE.finditer(text)]

    for m in _IBAN_RE.finditer(text):
        if 15 <= len(m.group().replace(" ", "")) <= 34:
            spans.append(_Span(m.start(), m.end(), "IBAN", 0.9))

    for m in _CARD_RE.finditer(text):
        digits = re.sub(r"\D", "", m.group())
        if 13 <= len(digits) <= 19 and _luhn_ok(digits):
            spans.append(_Span(m.start(), m.end(), "CREDIT_CARD", 0.95))

    for m in _IP_RE.finditer(text):
        if all(int(part) <= 255 for part in m.group().split(".")):
            spans.append(_Span(m.start(), m.end(), "IP", 0.8))

    date_spans = [(d.start(), d.end()) for d in _DATE_RE.finditer(text)]
    for m in _PHONE_RE.finditer(text):
        raw = m.group()
        digits = re.sub(r"\D", "", raw)
        if not 8 <= len(digits) <= 15:
            continue
        has_prefix = raw.startswith(("+", "00"))
        has_separator = bool(re.search(r"[ ().-]", raw))
        national_10 = len(digits) == 10 and digits.startswith("0")
        if not (has_prefix or has_separator or national_10):
            continue
        if any(m.start() < de and ds < m.end() for ds, de in date_spans):
            continue  # looks like (part of) a date range, not a phone number
        spans.append(_Span(m.start(), m.end(), "PHONE", 0.7))
    return spans


@lru_cache(maxsize=1)
def _get_presidio(model_name: str) -> Any | None:
    """Build the Presidio analyzer once; returns None if it cannot be built."""
    try:
        import spacy.util
        from presidio_analyzer import AnalyzerEngine
        from presidio_analyzer.nlp_engine import NlpEngineProvider

        # Presidio would otherwise try to download a missing model in the middle of a request.
        if not spacy.util.is_package(model_name):
            log.warning(
                "pii.spacy_model_missing_using_regex_only",
                model=model_name,
                hint="uv pip install the model wheel (see README)",
            )
            return None

        provider = NlpEngineProvider(
            nlp_configuration={
                "nlp_engine_name": "spacy",
                "models": [{"lang_code": "en", "model_name": model_name}],
            }
        )
        return AnalyzerEngine(nlp_engine=provider.create_engine(), supported_languages=["en"])
    except Exception as exc:
        log.warning("pii.presidio_unavailable", error=type(exc).__name__, model=model_name)
        return None


def warm_up() -> None:
    """Load rules and the NER model now (call at startup, off the event loop)."""
    policy = get_rules().pii
    if policy.use_presidio:
        _get_presidio(policy.spacy_model)


def _presidio_spans(text: str) -> list[_Span]:
    policy = get_rules().pii
    if not policy.use_presidio:
        return []
    analyzer = _get_presidio(policy.spacy_model)
    if analyzer is None:
        if policy.require_ner:
            raise GuardrailConfigError(
                "PII NER is required (pii.require_ner) but Presidio/spaCy is unavailable. "
                f"Install the model: python -m spacy download {policy.spacy_model}"
            )
        return []
    results = analyzer.analyze(
        text=text,
        language="en",
        entities=policy.entities or None,
        score_threshold=policy.score_threshold,
    )
    return [
        _Span(r.start, r.end, _PRESIDIO_LABELS[r.entity_type], float(r.score))
        for r in results
        if r.entity_type in _PRESIDIO_LABELS
    ]


def _resolve_overlaps(spans: list[_Span]) -> list[_Span]:
    """Keep the longest (then highest-scoring) span among overlapping candidates."""
    accepted: list[_Span] = []
    for span in sorted(spans, key=lambda s: (-(s.end - s.start), -s.score, s.start)):
        if all(span.end <= a.start or span.start >= a.end for a in accepted):
            accepted.append(span)
    return sorted(accepted, key=lambda s: s.start)


@dataclass(frozen=True)
class RedactionResult:
    text: str
    pii_map: dict[str, str]  # placeholder -> original value
    counts: dict[str, int] = field(default_factory=dict)


_PLACEHOLDER_PARTS_RE = re.compile(r"<([A-Z_]+)_(\d+)>")


def redact_pii(text: str, existing: dict[str, str] | None = None) -> RedactionResult:
    """Replace PII with stable placeholders such as <EMAIL_1>, <PERSON_1>.

    ``existing`` is the placeholder map from earlier turns of the same session. Numbering
    continues from it and known values reuse their placeholder, so a placeholder never means
    two different people within one conversation. The returned map is the merged map.
    """
    existing = dict(existing or {})
    if not get_rules().pii.enabled or not text:
        return RedactionResult(text=text, pii_map=existing)

    spans = _resolve_overlaps(_regex_spans(text) + _presidio_spans(text))
    pii_map: dict[str, str] = dict(existing)
    value_to_placeholder: dict[tuple[str, str], str] = {}
    counters: dict[str, int] = {}
    new_counts: dict[str, int] = {}
    for known_placeholder, known_value in existing.items():
        parts_match = _PLACEHOLDER_PARTS_RE.fullmatch(known_placeholder)
        if parts_match:
            label = parts_match.group(1)
            counters[label] = max(counters.get(label, 0), int(parts_match.group(2)))
            value_to_placeholder[(label, known_value.strip().lower())] = known_placeholder
    parts: list[str] = []
    cursor = 0
    for span in spans:
        value = text[span.start : span.end]
        key = (span.label, value.strip().lower())
        placeholder = value_to_placeholder.get(key)
        if placeholder is None:
            counters[span.label] = counters.get(span.label, 0) + 1
            new_counts[span.label] = new_counts.get(span.label, 0) + 1
            placeholder = f"<{span.label}_{counters[span.label]}>"
            value_to_placeholder[key] = placeholder
            pii_map[placeholder] = value
        parts.append(text[cursor : span.start])
        parts.append(placeholder)
        cursor = span.end
    parts.append(text[cursor:])
    return RedactionResult(text="".join(parts), pii_map=pii_map, counts=new_counts)


_PLACEHOLDER_RE = re.compile(r"<[A-Z_]+_\d+>")


def rehydrate(text: str, pii_map: dict[str, str]) -> str:
    """Restore the employee's own values into the final answer (placeholders -> originals)."""
    if not pii_map:
        return text
    return _PLACEHOLDER_RE.sub(lambda m: pii_map.get(m.group(), m.group()), text)


_ANY_PLACEHOLDER_RE = re.compile(r"<[A-Z][A-Z_]*(?:_\d+)?>")
_TYPOGRAPHY = str.maketrans({"\u202f": " ", "\u00a0": " ", "\u2011": "-", "\u200b": None})


def tidy_answer(text: str, pii_map: dict[str, str] | None = None) -> str:
    """Clean model quirks from a final answer (call before rehydrating).

    - Drops placeholders the model invented (e.g. ``<USER>``): only keys of ``pii_map`` are real.
    - Replaces narrow no-break spaces / non-breaking hyphens that some models emit.
    """
    known = pii_map or {}
    text = _ANY_PLACEHOLDER_RE.sub(lambda m: m.group() if m.group() in known else "", text)
    text = text.translate(_TYPOGRAPHY)
    return re.sub(r"[ \t]+([,.;:!?])", r"\1", text)


# ───────────────────────── Input guardrails ─────────────────────────
@dataclass(frozen=True)
class InputGuardResult:
    allowed: bool
    redacted_text: str  # the ONLY version of the input that may reach an LLM
    pii_map: dict[str, str]
    injection_detected: bool
    violations: list[str]
    refusal_message: str | None = None


def check_input(text: str, pii_map: dict[str, str] | None = None) -> InputGuardResult:
    """Validate, injection-screen and PII-redact an employee message.

    ``pii_map`` carries placeholders from earlier turns of the session (see ``redact_pii``).
    """
    rules = get_rules()
    violations: list[str] = []

    if len(text) > rules.input.max_chars:
        return InputGuardResult(
            allowed=False,
            redacted_text="",
            pii_map={},
            injection_detected=False,
            violations=["input:too_long"],
            refusal_message=rules.input.block_message,
        )

    cleaned = neutralize_prompt_tags(normalize_text(text)).strip()
    if not cleaned:
        return InputGuardResult(
            allowed=False,
            redacted_text="",
            pii_map={},
            injection_detected=False,
            violations=["input:empty"],
            refusal_message=rules.input.block_message,
        )

    injection_rules, _ = _compiled_patterns()
    hits = [f"injection:{rule_id}" for rule_id, rx in injection_rules if rx.search(cleaned)]
    injection_detected = bool(hits)
    violations += hits

    blocked = injection_detected and rules.injection.action == "block"
    if blocked:
        log.warning("guardrail.input_blocked", violations=violations)
        return InputGuardResult(
            allowed=False,
            redacted_text="",
            pii_map={},
            injection_detected=True,
            violations=violations,
            refusal_message=rules.input.block_message,
        )

    redaction = redact_pii(cleaned, pii_map)
    if injection_detected:
        log.warning("guardrail.input_flagged", violations=violations)
    log.info("guardrail.input_ok", pii_counts=redaction.counts)
    return InputGuardResult(
        allowed=True,
        redacted_text=redaction.text,
        pii_map=redaction.pii_map,
        injection_detected=injection_detected,
        violations=violations,
    )


async def acheck_input(text: str, pii_map: dict[str, str] | None = None) -> InputGuardResult:
    """Async wrapper: NER is CPU-bound, so run it off the event loop."""
    return await asyncio.to_thread(check_input, text, pii_map)


# ───────────────────────── Output guardrails ─────────────────────────
def _allowlisted(value: str, label: str, values: set[str], domains: set[str]) -> bool:
    """True for contact details the company explicitly allows in answers."""
    candidate = value.strip().lower()
    if candidate in values:
        return True
    return label == "EMAIL" and candidate.rsplit("@", 1)[-1] in domains


@dataclass(frozen=True)
class OutputGuardResult:
    allowed: bool
    text: str  # safe to return to the employee (placeholders already restored)
    violations: list[str]


def check_output(text: str, pii_map: dict[str, str] | None = None) -> OutputGuardResult:
    """Screen an answer, mask unexpected PII, then restore the employee's own values."""
    rules = get_rules().output
    pii_map = pii_map or {}
    violations: list[str] = []
    _, secret_patterns = _compiled_patterns()

    lowered = text.lower()
    for marker in rules.forbidden_markers:
        if marker.lower() in lowered:
            violations.append("output:prompt_leak")
            break
    violations += [f"output:secret:{sid}" for sid, rx in secret_patterns if rx.search(text)]
    _, blocked_patterns = _compiled_extra()
    violations += [f"output:blocked:{bid}" for bid, rx in blocked_patterns if rx.search(text)]

    if violations or not text.strip():
        log.warning("guardrail.output_blocked", violations=violations or ["output:empty"])
        return OutputGuardResult(
            allowed=False, text=rules.block_message, violations=violations or ["output:empty"]
        )

    if len(text) > rules.max_chars:
        text = text[: rules.max_chars].rstrip() + "…"
        violations.append("output:truncated")

    if rules.redact_unexpected_pii and get_rules().pii.enabled:
        # Placeholders are still in the text here, so the employee's own PII is untouched.
        masked: list[str] = []
        cursor = 0
        allowed_values = {a.lower() for a in rules.allowlist}
        allowed_domains = {d.lower() for d in rules.allowed_email_domains}
        candidates = [
            s
            for s in _resolve_overlaps(_regex_spans(text))
            if not _allowlisted(text[s.start : s.end], s.label, allowed_values, allowed_domains)
        ]
        for span in candidates:
            masked += [text[cursor : span.start], f"[REDACTED_{span.label}]"]
            cursor = span.end
        masked.append(text[cursor:])
        if cursor:
            violations.append("output:unexpected_pii_masked")
        text = "".join(masked)

    return OutputGuardResult(allowed=True, text=rehydrate(text, pii_map), violations=violations)


# ───────────────────────── Human-in-the-loop policy ─────────────────────────
def requires_human_approval(action: str, *, priority: str | None = None) -> bool:
    """Whether a side-effecting action must pause for human approval (interrupt_before).

    Unknown actions require approval (fail closed).
    """
    policy = get_rules().hitl.get(action)
    if policy is None or policy.mode == "always":
        return True
    if policy.mode == "never":
        return False
    return (priority or "").lower() in {p.lower() for p in policy.priorities}


# ───────────────────────── Untrusted content (indirect prompt injection) ─────────────────────────
@dataclass(frozen=True)
class UntrustedScreenResult:
    docs: list[dict[str, Any]]
    dropped: int
    violations: list[str]


def screen_untrusted_documents(
    docs: list[dict[str, Any]], *, text_key: str = "snippet"
) -> UntrustedScreenResult:
    """Screen retrieved passages BEFORE any LLM reads them.

    Text from documents is data an attacker may have planted ("indirect injection"). Passages
    matching ``untrusted_content`` rules are dropped (or flagged), the rest are normalized,
    stripped of our prompt delimiters and truncated. Idempotent, so it is safe to apply at the
    tool boundary and again in the graph. Logs contain rule ids and source names only.
    """
    policy = get_rules().untrusted_content
    if not policy.enabled:
        return UntrustedScreenResult(docs=list(docs), dropped=0, violations=[])

    rules, _ = _compiled_extra()
    kept: list[dict[str, Any]] = []
    violations: list[str] = []
    dropped = 0
    for doc in docs:
        cleaned = neutralize_prompt_tags(normalize_text(str(doc.get(text_key, ""))))
        hits = [rule_id for rule_id, rx in rules if rx.search(cleaned)]
        if hits:
            violations += [f"untrusted:{rule_id}" for rule_id in hits]
            log.warning(
                "guardrail.untrusted_content",
                source=str(doc.get("source", "unknown")),
                rules=hits,
                action=policy.action,
            )
            if policy.action == "drop":
                dropped += 1
                continue
        kept.append({**doc, text_key: cleaned[: policy.max_chars_per_item]})
    return UntrustedScreenResult(
        docs=kept, dropped=dropped, violations=list(dict.fromkeys(violations))
    )