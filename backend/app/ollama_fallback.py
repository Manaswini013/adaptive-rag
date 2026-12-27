"""A question-only, local second opinion after document retrieval has finished."""
from __future__ import annotations

import re
import time
import uuid

import httpx

from .generation import GenerationError, local_endpoint, require_installed
from .text_utils import looks_like_injection

SYSTEM = (
    "Answer the user's question concisely using general knowledge. You have no files, conversation "
    "history, web access or live data. Never claim to have read a document. Do not include citations, "
    "source numbers, links or page numbers. If the question requires private information, a specific "
    "document, missing context or a current fact that you cannot verify, or you do not know, "
    "reply exactly INSUFFICIENT. Otherwise answer in the user's language."
)

# Keep the original question for this test. Normalization can remove filenames and requests to cite.
_SOURCE = re.compile(
    r"\b(?:pdfs?|documents?|uploads?|uploaded|attached|attachments?|sources?|citations?|cite|"
    r"chapters?|pages?|slides?|screenshots?|passages?|excerpts?|worksheets?|spreadsheets?|"
    r"according to|verbatim|quote|quotations?|my files?|my notes|knowledge base|"
    r"as per|the author|(?:as|where|is it|is that) (?:stated|mentioned|written|given|shown|discussed)|"
    r"(?:only|strictly) (?:from|using|based on) (?:the |my |our )?(?:content|material|data)|"
    r"(?:the|my|our|these|those|available|selected|given|provided) (?:files?|notes|manual|"
    r"handbook|guide|book|text|paper|report|image|chart|table|figure|diagram|dataset)|"
    r"(?:from|in|using) (?:the )?(?:file|notes|docs?|book|text|image|report)|"
    r"(?:pgs?\.?|p\.|section|figure|example|exercise|shortcut|trick|table|question)\s*#?\s*\d+)"
    r"\b|\.(?:docx?|pptx?|xlsx?|csv|md|txt|png|jpe?g|webp|bmp|tiff?)\b", re.I,
)
_DEPENDENT = re.compile(
    r"\b(?:this|these|those|above|earlier|previous|aforementioned|the (?:first|second|last) one|"
    r"that (?:method|formula|example|code|one|result|process)|our (?:project|team|company))\b"
    r"|^\s*(?:what about|how about|again|continue|explain further|and then)\b"
    r"|^\s*(?:(?:what|how|where|why|when|who)\s+(?:does|do|is|was|are|were|did|can)\s+"
    r"|explain\s+|describe\s+)(?:it|its|they|them|their|that|he|she)\b", re.I,
)
_FALSE_SOURCE = re.compile(
    r"\[\[\s*\d+\s*\]\]|(?<![\w.])\[(?:source\s*)?\d+\](?!\()|#cite-\d+|"
    r"\b(?:according to|as (?:stated|mentioned|shown|described) in) (?:your |the )?(?:uploaded )?"
    r"(?:document|pdf|file|passage)|\b(?:your|the uploaded|the provided) (?:pdf|documents?|files?)\b",
    re.I,
)


def enabled(settings) -> bool:
    return settings.ollama_fallback and local_endpoint(settings)


def eligible(engine, question, selection, result):
    """An abstention is necessary but not sufficient. Never replace a partial or a clarification."""
    d = result["details"]
    if (not result.get("abstained") or d.get("route") != "abstain" or result.get("citations")
            or result.get("error") or result.get("general_knowledge")
            or d.get("route_attempted") in {"summary", "page_reading", "shortcut_lookup", "document_overview",
                                            "image_overview", "study_calculation", "multipart", "field_lookup"}
            or d.get("resolved_query") or _SOURCE.search(question) or _DEPENDENT.search(question)
            or looks_like_injection(question)):
        return False
    # Missing selections, incomplete indexes and failed uploads are not evidence of absence.
    states = {row["id"]: row["status"] for row in engine.db.query("SELECT id,status FROM documents")}
    selected = [states.get(uid) for uid in selection] if selection else states.values()
    if any(state != "indexed" for state in selected):
        d["ollama_fallback_reason"] = (
            "Ollama fallback paused. Wait for indexing or select only fully indexed documents."
        )
        return False
    return True


def _generate(settings, question):
    base = settings.local_llm_url.rstrip("/")
    model = settings.local_llm_model.strip()
    # Check the precise installed tag before sending even the question. No model pulls, redirects,
    # environment proxies, file excerpts, stored chat messages or API keys on this path.
    with httpx.Client(trust_env=False, follow_redirects=False) as client:
        tags = client.get(base + "/api/tags", timeout=3)
        tags.raise_for_status()
        installed = tags.json().get("models", [])
        tag = model if ":" in model.rsplit("/", 1)[-1] else model + ":latest"
        entry = next((m for m in installed if (m.get("name") or m.get("model")) in {model, tag}), None)
        if entry is None:
            raise GenerationError("The configured model is missing. Check ollama list.", "missing_model", 0)
        if entry.get("remote_model") or entry.get("remote_host"):
            raise GenerationError("Choose an installed local model for fallback.", "remote_model", 0)
        response = client.post(base + "/api/generate", timeout=settings.local_llm_timeout_s, json={
            "model": model, "system": SYSTEM, "prompt": question, "stream": False,
            "keep_alive": settings.local_llm_keep_alive,
            "options": {"temperature": 0, "num_ctx": settings.local_llm_num_ctx,
                        "num_predict": settings.local_llm_max_tokens},
        })
        response.raise_for_status()
        data = response.json()
    answer = data.get("response")
    if (not isinstance(answer, str) or not answer.strip() or data.get("error")
            or data.get("done") is False or data.get("done_reason") == "length"
            or re.match(r"(?i)^[\s*_\x60]*INSUFFICIENT\b", answer) or _FALSE_SOURCE.search(answer)):
        raise GenerationError("Ollama could not give a usable independent answer.", "invalid_output", 0)
    return answer.strip()


def offer(engine, question, selection, result):
    """Report eligibility only. The retrieval path never requests a general answer."""
    if enabled(engine.settings) and eligible(engine, question, selection, result):
        result["details"]["ollama_offer"] = {
            "id": uuid.uuid4().hex, "model": engine.settings.local_llm_model,
        }


def resolve(engine, question, selection, result, action):
    """Resolve a validated stored offer once. Retry and cancel do not call a generator."""
    details = result["details"]
    details.pop("ollama_offer")
    details.pop("ollama_fallback_reason", None)
    details.pop("ollama_fallback_error", None)
    if action == "cancel":
        return result
    if action == "search_again":
        retry = engine.answer(question, document_ids=selection, broaden=True, local_only=True,
                              allow_local_llm=False, allow_ollama_fallback=False)
        # Roll up the two searches, so statistics still represent a single question.
        new = retry["details"]
        for key in ("external_api_calls", "estimated_cost_usd", "retrieval_ms", "generation_ms",
                    "cost_units", "rounds", "hop_count"):
            new[key] = (new.get(key) or 0) + (details.get(key) or 0)
        new["steps"] = [*details.get("steps", []),
                        {"stage": "search_again", "reason": "Wider local search of the original selection."},
                        *new.get("steps", [])]
        new["broadened"] = True
        if retry["abstained"]:
            offer(engine, question, selection, retry)
        return retry
    if action != "use_ollama":
        raise ValueError("Unknown fallback choice")
    response = _confirmed_answer(engine.settings, question, result)
    if response["abstained"]:
        # A failed model call needs fresh confirmation before retrying.
        offer(engine, question, selection, response)
    return response


def _confirmed_answer(settings, question, result):
    previous = result["details"]
    started = time.perf_counter()
    try:
        answer = _generate(settings, question)
    except (GenerationError, httpx.HTTPError, httpx.InvalidURL, ValueError, AttributeError, TypeError) as exc:
        if isinstance(exc, GenerationError):
            kind, reason = exc.kind, str(exc)
        elif isinstance(exc, httpx.TimeoutException):
            kind, reason = "timeout", "Ollama timed out. Try again when the model is ready."
        elif isinstance(exc, httpx.HTTPError):
            kind, reason = "unavailable", "Ollama is unavailable. Open Ollama and try again."
        else:
            kind, reason = "invalid_output", "Ollama returned an unreadable response."
        previous.update(ollama_fallback_error=kind, ollama_fallback_reason=reason)
        return result

    elapsed = round((time.perf_counter() - started) * 1000, 1)
    # Preserve search diagnostics, never inherit confidence, citations, study state or a grounding score.
    details = {k: previous[k] for k in (
        "question_type", "retrieval_ms", "rounds", "hop_count", "chunks_retrieved", "chunks_added_by_expansion",
        "external_api_calls", "estimated_cost_usd", "cost_units", "embedding_model"
    ) if k in previous}
    details.update(
        mode="general", route="ollama_fallback", answer_type="local_general_knowledge",
        model=settings.local_llm_model, generation_ms=elapsed,
        ollama_confirmed=True, document_abstained=True, document_route=previous.get("route_attempted") or "abstain",
        document_score=(previous.get("sufficiency") or {}).get("score"),
        steps=[*previous.get("steps", []), {"stage": "ollama_fallback",
               "reason": "You approved a general answer. Ollama received only the question."}],
        verification={"method": "General knowledge. No document verification.", "grounding": None},
    )
    return {"answer": answer, "general_knowledge": True, "abstained": False,
            "details": details, "citations": [], "segments": [], "suggestions": [],
            "question_type": result.get("question_type"), "missing_information": []}
