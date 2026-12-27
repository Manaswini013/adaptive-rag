"""Explicit local tools for arithmetic and deep search."""

from __future__ import annotations

import ast
import re
import time
from decimal import Decimal, DecimalException, Inexact, Underflow, localcontext

from .generation import GenerationError


def calculate(expression):
    """Evaluate a small decimal arithmetic grammar. No code execution or variables."""
    expr = expression.strip().replace("×", "*").replace("÷", "/").replace("−", "-").replace("^", "**")
    if len(expr) > 256 or not re.fullmatch(r"[0-9+*/().\- \tqsrt]+", expr):
        raise ValueError
    tree = ast.parse(expr, mode="eval")
    if sum(1 for _ in ast.walk(tree)) > 96:
        raise ValueError

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return Decimal(ast.get_source_segment(expr, node))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = visit(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "sqrt"
            and len(node.args) == 1
            and not node.keywords
        ):
            return visit(node.args[0]).sqrt()
        if isinstance(node, ast.BinOp):
            a, b = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Add):
                return a + b
            if isinstance(node.op, ast.Sub):
                return a - b
            if isinstance(node.op, ast.Mult):
                return a * b
            if isinstance(node.op, ast.Div):
                return a / b
            if isinstance(node.op, ast.Pow) and b == int(b) and abs(b) <= 100:
                return a ** int(b)
        raise ValueError

    with localcontext() as ctx:
        ctx.prec, ctx.Emax, ctx.Emin = 32, 100, -100
        result = visit(tree.body)
        if not result.is_finite() or abs(result.adjusted()) > 100 or ctx.flags[Underflow]:
            raise ValueError
        rounded = ctx.flags[Inexact]
        shown = format(result, "f")
        if "." in shown:
            shown = shown.rstrip("0").rstrip(".")
        return ("≈ " if rounded else "= ") + shown


def deep_search(engine, req, details):
    """Bounded local search. Work on each part independently, retry gaps and preserve source numbering."""
    from .question_types import classify_question

    parts = [q.strip() for q in re.split(r"(?:\n+|;\s*|(?<=\?)\s+)", req.message) if q.strip()]
    if len(parts) == 1:
        profile = classify_question(req.message)
        if len(profile.sub_questions) >= 2 and not re.search(
            r"(?i)\b(?:he|his|she|her|it|its|their|that)\b", req.message
        ):
            parts = list(profile.sub_questions)
    if not 1 <= len(parts) <= 5:
        raise GenerationError("Ask up to five questions at a time.", "limit", 0)
    answers, sources, missing, trace = [], [], [], []
    start = time.perf_counter()
    for i, part in enumerate(parts):
        if i and time.perf_counter() - start > max(1, engine.settings.latency_budget_ms / 1000) * 3:
            missing.extend(parts[i:])
            break
        for wider in [False, True]:
            result = engine.answer(
                part, document_ids=req.document_ids, broaden=wider, local_only=True, allow_local_llm=False
            )
            d = result["details"]
            trace.append(
                {
                    "stage": d["route"],
                    "reason": ("Wider search · " if wider else "") + part,
                    "chunks": d.get("chunks_retrieved", 0),
                    "sufficient": not result["abstained"],
                }
            )
            for name in ("rounds", "chunks_retrieved", "cost_units"):
                details[name] += d.get(name, 0) or 0
            details["hop_count"] = max(details["hop_count"], d.get("hop_count") or 0)
            if (
                not result["abstained"]
                or d["route"] == "clarify"
                or "broaden" not in result.get("suggestions", [])
            ):
                break
        if result["abstained"] or not result["citations"]:
            missing.append(part)
            if d["route"] == "clarify":
                answers.append(result["answer"])
            continue
        missing.extend(result.get("missing_information") or [])
        if d["route"] == "source_conflict":
            details["has_conflicts"] = True
        offset = len(sources)
        text = re.sub(
            r"\[\[(\d+)\]\]", lambda m, offset=offset: "[[" + str(offset + int(m[1])) + "]]", result["answer"]
        )
        for fig in d.get("formula_figures") or []:
            details.setdefault("formula_figures", []).append(dict(fig, citation=fig["citation"] + offset))
        sources.extend(dict(c, n=offset + c["n"]) for c in result["citations"])
        answers.append(f"**{i + 1}. {engine._escape_md(part)}**\n\n{text}")
    details.update(
        steps=trace,
        retrieval_ms=round((time.perf_counter() - start) * 1000, 1),
        verification={"method": "Per-question local source checks", "grounding": None},
    )
    text = "\n\n".join(answers) or "I couldn't find a cited answer to these questions."
    if missing:
        text += "\n\n**Still unresolved**\n\n" + "\n".join("- " + engine._escape_md(x) for x in missing)
    return engine._respond(text, sources, [], details, missing, abstained=not sources, suggestions=[])


def answer(engine, req):
    details = {
        "mode": req.mode,
        "route": req.mode,
        "external_api_calls": 0,
        "cost_units": 0,
        "steps": [],
        "retrieval_ms": 0,
        "generation_ms": 0,
        "estimated_cost_usd": 0,
        "rounds": 0,
        "hop_count": 0,
        "chunks_retrieved": 0,
    }
    try:
        if req.mode == "research":
            return deep_search(engine, req, details)
        if req.mode == "calculator":
            try:
                reply = calculate(req.message)
            except (SyntaxError, ValueError, DecimalException, ArithmeticError, RecursionError):
                raise GenerationError(
                    "Enter a numerical expression such as 1000 * (1 - 100/1000)^5. "
                    "Division by zero and powers above 100 are unsupported.",
                    "expression",
                    0,
                ) from None
        else:
            raise GenerationError("Unknown local tool.", "mode", 0)
    except GenerationError as exc:
        details.update(error_kind=exc.kind, external_api_calls=exc.calls)
        return engine._respond(str(exc), [], [], details, [], abstained=True, suggestions=[])
    return engine._respond(reply, [], [], details, [], suggestions=[])
