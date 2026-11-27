"""Deterministic Russian Markdown rendering and source/code provenance."""

import hashlib
import json
import subprocess
from datetime import datetime, timezone, timedelta
from pathlib import Path

from . import __version__
from .document import Document, normalized
from .schema import COLLECTION, INDIVIDUAL, Assessment, Finding, Requirement, SetReview, Skipped

STATUS = {"pass": "соответствует", "fail": "нарушение", "unknown": "недостаточно данных", "na": "неприменимо"}
SEVERITY = {"critical": "критичный", "major": "существенный", "minor": "незначительный"}


def code_hash(root: Path) -> str:
    h = hashlib.sha256()
    paths = [*sorted((root / "validator").glob("*.py")), root / "requirements.txt"]
    for p in paths:
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def version(root: Path) -> str:
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root,
                                capture_output=True, text=True, check=True, timeout=5).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=root,
                               capture_output=True, text=True, check=True, timeout=5).stdout.strip()
        return f"{__version__}; commit {commit}{' (изменён)' if dirty else ''}; code SHA-256 {code_hash(root)}"
    except (OSError, subprocess.SubprocessError):
        return f"{__version__}; code SHA-256 {code_hash(root)} (Git-коммит отсутствует)"


def cell(text: object) -> str:
    # Prevent untrusted input from injecting Markdown tables/HTML/links.
    s = str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    for ch in ("\\", "`", "*", "_", "[", "]", "#"):
        s = s.replace(ch, "\\" + ch)
    return s.replace("|", "&#124;").replace("\r", " ").replace("\n", " ")


def all_findings(assessments: list[Assessment], global_review: SetReview) -> list[tuple[str, Finding, str]]:
    result = []
    seen = {}
    for scope, findings in [("требование", [f for a in assessments for f in a.findings]), ("набор", global_review.findings)]:
        for f in findings:
            key = (f.criterion, tuple(sorted(f.requirement_ids)), tuple(sorted((e.block_id, normalized(e.quote)) for e in f.evidence)))
            if key in seen:
                index = seen[key]
                old = result[index]
                if list(SEVERITY).index(f.severity) < list(SEVERITY).index(old[1].severity):
                    result[index] = (old[0], f, scope)
                continue
            seen[key] = len(result)
            result.append((f"D-{len(result)+1:04d}", f, scope))
    return result


def build_report(doc: Document, requirements: list[Requirement], excluded: list[Skipped],
                 assessments: list[Assessment], global_review: SetReview, calls: list[dict],
                 provider: str, model: str, agent_version: str) -> tuple[str, dict]:
    findings = all_findings(assessments, global_review)
    blocks = {b.id: b for b in doc.blocks}
    counts = {s: sum(f.severity == s for _, f, _ in findings) for s in SEVERITY}
    unknown = sum(c.status == "unknown" for a in assessments for c in a.checks) + sum(c.status == "unknown" for c in global_review.checks)
    if counts["critical"] or counts["major"]:
        decision = "Начинать разработку и приёмочное тестирование по текущему документу не рекомендуется: сначала устранить критичные и существенные дефекты."
    elif unknown:
        decision = "Готовность условная: подтверждённых блокирующих дефектов не найдено, но до начала разработки и приёмочного тестирования нужно разрешить перечисленные неопределённости."
    else:
        decision = "По результатам доступной статической проверки можно начинать разработку и подготовку тестирования с учётом перечисленных замечаний."
    passport = dict(document=doc.name, title=doc.title, document_sha256=doc.sha256,
                    date=datetime.now(timezone(timedelta(hours=5), "Asia/Qyzylorda")).isoformat(timespec="seconds"),
                    provider=provider, model=model, returned_models=sorted({c.get("model", model) for c in calls}),
                    agent_version=agent_version)
    metrics = dict(requirements=len(requirements), violations=len(findings), severity=counts, unknown_checks=unknown,
                   source_blocks=len(doc.blocks), classified_blocks=len({r.block_id for r in requirements}), excluded_blocks=len(excluded))
    out = [f"# Отчёт: {cell(doc.title)}", "", "## Паспорт прогона", "",
           *[f"- {cell(k)}: {cell(v)}" for k, v in {
               "Документ": doc.name, "Название": doc.title, "SHA-256 входного файла": doc.sha256,
               "Дата (Asia/Qyzylorda, UTC+05:00)": passport["date"], "Провайдер": provider,
               "Запрошенная модель": model, "Модели из ответов API": ", ".join(passport["returned_models"]),
               "Версия агента": agent_version, "Обращения к LLM (включая повторы)": sum(not c.get("cached") for c in calls),
               "Повторно использованные ответы LLM": sum(bool(c.get("cached")) for c in calls),
           }.items()], "", "## Методика и границы проверки", "",
           "Статическое ревью формулировок до разработки. Практическая интерпретация ISO/IEC/IEEE 29148:2018 (§5.2.5–5.2.6) и IEEE 830-1998 (§4.3), не сертификационный аудит. "
           "Необходимость, корректность и осуществимость без внешних источников могут остаться неподтверждёнными. "
           "LLM может ошибаться; наличие цитаты подтверждает источник, но не истинность вывода.", "",
           "Документ целиком передан в контекст каждой проверки; обрезка не применяется. "
           "Цитаты и ID проверены кодом. При сопоставлении допускаются различия пробелов и маркеров Markdown **, __, `; "
           "в отчёте сохраняется соответствующая непрерывная выдержка из исходного текста. "
           "Все содержательные блоки классифицированы. Классификация не гарантирует, что модель распознала все обязательства внутри блока. "
           "Строки PDF относятся к извлечённому тексту указанной физической страницы; DOCX — к извлечённым абзацам. "
           "Дубликаты дефектов с одинаковыми критерием, ID требований и цитатами считаются один раз.", "",
           "## Сводка", "", f"- Требований: **{len(requirements)}**.", f"- Уникальных нарушений: **{len(findings)}**.",
           f"- Критичных: **{counts['critical']}**, существенных: **{counts['major']}**, незначительных: **{counts['minor']}**.",
           f"- Оценок с недостатком данных: **{unknown}**.",
           f"- Блоков источника: {len(doc.blocks)}; с требованиями: {metrics['classified_blocks']}; контекстных: {len(excluded)}.", "",
           "### Критичные дефекты", ""]
    out += [f"- **{i}** — {cell(f.title)} ({', '.join(f.requirement_ids)})." for i, f, _ in findings if f.severity == "critical"] or ["Критичных дефектов модель не выявила."]
    out += ["", "## Как выделены требования", "", "| ID отчёта | ID документа | Краткая формулировка | Место |", "|---|---|---|---|"]
    for r in requirements:
        out.append(f"| {r.id} | {cell(r.source_id or 'без номера')} | {cell(r.summary)} | {r.block_id}: {cell(blocks[r.block_id].location)} |")
    out += ["", "## Проверка каждого требования", ""]
    by_id = {a.requirement_id: a for a in assessments}
    for r in requirements:
        a = by_id[r.id]
        out += [f"### {r.id} — {cell(r.summary)}", "", f"Источник: {r.block_id}; {cell(blocks[r.block_id].location)}.", "",
                f"> {cell(r.quote)}", "", "| Критерий | Оценка | Обоснование |", "|---|---|---|"]
        for c in a.checks:
            out.append(f"| {cell(INDIVIDUAL[c.criterion])} | {STATUS[c.status]} | {cell(c.reason)} |")
        related = [i for i, f, _ in findings if r.id in f.requirement_ids]
        out += ["", "Дефекты: " + (", ".join(related) if related else "не выявлены по доступному тексту") + ".", ""]
    out += ["## Проверка всего набора", "", "| Критерий | Оценка | Обоснование |", "|---|---|---|"]
    for c in global_review.checks:
        out.append(f"| {cell(COLLECTION[c.criterion])} | {STATUS[c.status]} | {cell(c.reason)} |")
    out += ["", "## Реестр нарушений", ""]
    for i, f, scope in findings:
        criteria = COLLECTION if scope == "набор" else INDIVIDUAL
        out += [f"### {i} — {cell(f.title)}", "", f"Серьёзность: **{SEVERITY[f.severity]}**. Уровень: {scope}. "
                f"Критерий: {cell(criteria[f.criterion])}. Требования: {', '.join(f.requirement_ids)}.", "",
                cell(f.explanation), "", "Доказательства:", ""]
        for ev in f.evidence:
            out.append(f"- {ev.block_id}; {cell(blocks[ev.block_id].location)}: «{cell(ev.quote)}».")
        out += ["", "Исправление / вопрос: " + cell(f.recommendation), ""]
    if not findings:
        out += ["Подтверждённых нарушений модель не выявила.", ""]
    out += ["## Итог и порядок исправлений", "", decision, ""]
    ranked = sorted(findings, key=lambda item: list(SEVERITY).index(item[1].severity))
    if ranked:
        out.extend(f"{n}. **{i}** ({SEVERITY[f.severity]}): {cell(f.recommendation)}" for n, (i, f, _) in enumerate(ranked, 1))
    else:
        out.append("Если есть оценки «недостаточно данных», подтвердить их у владельца требований и повторить ревью.")
    out += ["", "## Приложение: блоки, не выделенные как требования", "", "| Блок | Место | Причина |", "|---|---|---|"]
    for s in sorted(excluded, key=lambda s: s.block_id):
        out.append(f"| {s.block_id} | {cell(blocks[s.block_id].location)} | {cell(s.reason)} |")
    out += ["", "## Источники методики", "",
            "- [ISO/IEC/IEEE 29148:2018](https://www.iso.org/standard/72089.html), §5.2.5–5.2.6.",
            "- [IEEE 830-1998](https://standards.ieee.org/ieee/830/1222/), §4.3 (исторический стандарт).", ""]
    data = dict(passport=passport, metrics=metrics, decision=decision, requirements=[r.model_dump() for r in requirements],
                assessments=[a.model_dump() for a in assessments], set_review=global_review.model_dump(),
                findings=[dict(id=i, scope=scope, **f.model_dump()) for i, f, scope in findings],
                excluded=[s.model_dump() for s in excluded], source_map=doc.context(), calls=calls)
    return "\n".join(out), data
