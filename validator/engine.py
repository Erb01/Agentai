"""Orchestration and deterministic cross-checks of model evidence and coverage."""

import json
import re
from collections import Counter
from typing import Callable

from . import prompts
from .document import Document, normalized, source_quote
from .llm import Client
from .schema import (COLLECTION, INDIVIDUAL, Assessment, Check, Extraction, Finding,
                     Requirement, Review, SetReview, Skipped, extraction_contract, unpack_extraction)


def pack(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


class Engine:
    def __init__(self, document: Document, client: Client, log: Callable[[str], None] = print):
        self.doc = document
        self.client = client
        self.log = log
        self.blocks = {b.id: b for b in document.blocks}
        self.requirements: list[Requirement] = []

    def validate_extraction(self, result: Extraction, expected: set[str]) -> None:
        included = {r.block_id for r in result.requirements}
        excluded = [s.block_id for s in result.excluded]
        if included | set(excluded) != expected or included & set(excluded) or len(excluded) != len(set(excluded)):
            seen = included | set(excluded)
            raise ValueError("Нарезка: учти каждый target block ровно в одной категории. "
                             f"Пропущены: {sorted(expected - seen)}. "
                             f"Чужие ID: {sorted(seen - expected)}. "
                             f"В обеих категориях: {sorted(included & set(excluded))}. "
                             f"Повторные excluded: {sorted(k for k, v in Counter(excluded).items() if v > 1)}.")
        seen = set()
        for r in result.requirements:
            r.quote = self.evidence(r.block_id, r.quote)
            if r.source_id and normalized(r.source_id) not in normalized(self.blocks[r.block_id].text):
                raise ValueError(f"Исходный идентификатор не найден в {r.block_id}; используй пустую строку, если номера нет.")
            key = (r.block_id, normalized(r.quote))
            if key in seen:
                raise ValueError(f"Повтор одной цитаты в нарезке {r.block_id}.")
            seen.add(key)

    def evidence(self, block_id: str, quote: str) -> str:
        if block_id not in self.blocks:
            raise ValueError(f"Неизвестный block_id: {block_id}.")
        raw = source_quote(self.blocks[block_id].text, quote, markdown=self.doc.format in {".md", ".markdown"})
        if raw is None:
            raise ValueError(f"Цитата в {block_id} не совпадает с исходным текстом; нужна дословная непрерывная выдержка.")
        return raw

    def checks(self, checks: list[Check], criteria: dict) -> None:
        counts = Counter(c.criterion for c in checks)
        if set(counts) != set(criteria) or any(v != 1 for v in counts.values()):
            raise ValueError("Каждый критерий нужно оценить ровно один раз: " + ", ".join(criteria))

    def finding(self, finding: Finding, criteria: dict, current: str | None = None) -> None:
        if finding.criterion not in criteria:
            raise ValueError("Неизвестный критерий дефекта: " + finding.criterion)
        requirements = {r.id: r for r in self.requirements}
        if not finding.requirement_ids or len(set(finding.requirement_ids)) != len(finding.requirement_ids) or not set(finding.requirement_ids) <= requirements.keys():
            raise ValueError("У дефекта должны быть неповторяющиеся существующие requirement_ids.")
        if current and current not in finding.requirement_ids:
            raise ValueError("Локальный дефект должен ссылаться на текущее требование.")
        for ev in finding.evidence:
            ev.quote = self.evidence(ev.block_id, ev.quote)
        cited_blocks = {ev.block_id for ev in finding.evidence}
        if current:
            if requirements[current].block_id not in cited_blocks:
                raise ValueError("Нужна цитата из блока оцениваемого требования.")
        elif not cited_blocks & {requirements[r].block_id for r in finding.requirement_ids}:
            raise ValueError("Цитаты дефекта не связаны ни с одним из указанных требований.")
        if finding.criterion == "consistent" and len({(e.block_id, normalized(e.quote)) for e in finding.evidence}) < 2:
            raise ValueError("Противоречие требует минимум двух разных цитат.")

    def review(self, result: Review, expected: set[str]) -> None:
        ids = [a.requirement_id for a in result.assessments]
        if set(ids) != expected or len(ids) != len(expected):
            raise ValueError("Нужно проверить каждое target_requirement ровно один раз, без чужих ID.")
        for a in result.assessments:
            self.checks(a.checks, INDIVIDUAL)
            for f in a.findings:
                self.finding(f, INDIVIDUAL, a.requirement_id)
            failed = {c.criterion for c in a.checks if c.status == "fail"}
            if failed != {f.criterion for f in a.findings}:
                raise ValueError("Локальные fail и критерии findings должны совпадать.")

    def set_review(self, result: SetReview, existing: list[Finding]) -> None:
        self.checks(result.checks, COLLECTION)
        req_ids = {r.id for r in self.requirements}
        for c in result.checks:
            refs = re.findall(r"\b(?:B\d{4,}|R-\d{4,})\b", c.reason)
            if not refs or not set(refs) <= self.blocks.keys() | req_ids:
                raise ValueError(f"Обоснование критерия {c.criterion} должно содержать существующий "
                                 f"Bxxxx или R-xxxx. Неизвестные ссылки: {sorted(set(refs) - (self.blocks.keys() | req_ids))}. "
                                 "Если ссылок нет, добавь хотя бы одну подходящую из full_document/all_requirements.")
        for f in result.findings:
            self.finding(f, COLLECTION)
        failed = {c.criterion for c in result.checks if c.status == "fail"}
        new = {f.criterion for f in result.findings}
        if not new <= failed or not failed <= new | {f.criterion for f in existing}:
            raise ValueError(f"Критерии новых findings без статуса fail: {sorted(new - failed)} — "
                             "поставь соответствующим checks статус fail. "
                             f"Статус fail без нового/существующего дефекта: {sorted(failed - new - {f.criterion for f in existing})} — "
                             "добавь обоснованный finding либо исправь статус. Остальные критерии и ссылки сохрани.")

    def run(self) -> tuple[list[Requirement], list[Skipped], list[Assessment], SetReview]:
        context = self.doc.context()
        chunks: list[list[dict]] = []
        current: list[dict] = []
        size = 0
        for b in context:
            if current and (size + len(b["text"]) > self.client.settings.extraction_chars or len(current) >= 24):
                chunks.append(current)
                current, size = [], 0
            current.append(b)
            size += len(b["text"])
        if current:
            chunks.append(current)
        drafts, excluded = [], []
        for i, chunk in enumerate(chunks, 1):
            self.log(f"[1/3] Нарезка: пакет {i}/{len(chunks)} ({len(chunk)} блоков)")
            expected = {b["id"] for b in chunk}
            contract = extraction_contract([b["id"] for b in chunk])
            keyed = self.client.ask(f"extract-{i}", prompts.SYSTEM + prompts.EXTRACT,
                                   pack(dict(document_title=self.doc.title, target_blocks=chunk)), contract,
                                   lambda r: self.validate_extraction(unpack_extraction(r), expected))
            result = unpack_extraction(keyed)
            drafts.extend(result.requirements)
            excluded.extend(result.excluded)
        if not drafts:
            raise ValueError("Модель не выделила ни одного требования. Проверьте документ; успешный отчёт не создан.")
        order = {b.id: i for i, b in enumerate(self.doc.blocks)}
        # Keep split requirements in original quote order, not arbitrary model order.
        drafts.sort(key=lambda r: (order[r.block_id], normalized(self.blocks[r.block_id].text).find(normalized(r.quote))))
        self.requirements = [Requirement(id=f"R-{i:04d}", **d.model_dump()) for i, d in enumerate(drafts, 1)]
        assessments = []
        batch_size = self.client.settings.batch_size
        for offset in range(0, len(self.requirements), batch_size):
            targets = self.requirements[offset:offset+batch_size]
            self.log(f"[2/3] Проверка требований: {offset+1}–{offset+len(targets)}/{len(self.requirements)}")
            expected = {r.id for r in targets}
            result = self.client.ask(f"review-{offset//batch_size+1}", prompts.SYSTEM + prompts.REVIEW,
                                     pack(dict(target_requirements=[r.model_dump() for r in targets], full_document=context,
                                               all_requirements=[r.model_dump() for r in self.requirements])),
                                     Review, lambda r: self.review(r, expected))
            assessments.extend(result.assessments)
        assessments.sort(key=lambda a: a.requirement_id)
        existing = [f for a in assessments for f in a.findings]
        self.log("[3/3] Проверка полного набора, дочерних разделов и критериев приёмки")
        result = self.client.ask("set-review", prompts.SYSTEM + prompts.SET_REVIEW,
                                 pack(dict(full_document=context, all_requirements=[r.model_dump() for r in self.requirements],
                                           existing_findings=[f.model_dump() for f in existing])),
                                 SetReview, lambda r: self.set_review(r, existing))
        return self.requirements, excluded, assessments, result
