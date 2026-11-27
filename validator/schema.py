"""LLM contracts. No unvalidated dictionary reaches the report."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Evidence(Strict):
    block_id: str = Field(min_length=1)
    quote: str = Field(min_length=8)


class Draft(Strict):
    block_id: str
    source_id: str = Field(description="Номер из оригинала, либо пустая строка")
    quote: str = Field(min_length=8)
    summary: str = Field(min_length=5)


class Skipped(Strict):
    block_id: str
    reason: str = Field(min_length=5)


class Extraction(Strict):
    requirements: list[Draft]
    excluded: list[Skipped]


class Requirement(Draft):
    id: str


class Check(Strict):
    criterion: str
    status: Literal["pass", "fail", "unknown", "na"]
    reason: str = Field(min_length=8)


class Finding(Strict):
    criterion: str
    severity: Literal["critical", "major", "minor"]
    requirement_ids: list[str]
    title: str = Field(min_length=5)
    explanation: str = Field(min_length=15)
    recommendation: str = Field(min_length=10)
    evidence: list[Evidence] = Field(min_length=1)


class Assessment(Strict):
    requirement_id: str
    checks: list[Check]
    findings: list[Finding]


class Review(Strict):
    assessments: list[Assessment]


class SetReview(Strict):
    checks: list[Check]
    findings: list[Finding]


# Operational interpretation, not a claim of standards certification.
INDIVIDUAL = {
    "necessary": "Необходимость: связь с целью и областью документа",
    "appropriate": "Уместность: нужный уровень абстракции, оправданность проектных ограничений",
    "unambiguous": "Однозначность: термины, условия, величины допускают одно прочтение",
    "complete": "Полнота: достаточно условий и ожидаемых результатов для данного поведения",
    "singular": "Атомарность: одно обязательство, независимо проверяемое",
    "feasible": "Осуществимость: реалистичность в заданных ограничениях",
    "verifiable": "Проверяемость: объективный способ подтвердить выполнение",
    "correct": "Корректность: согласие с указанными источниками и целью",
    "conforming": "Соответствие правилам: форма и идентификация требования",
}
COLLECTION = {
    "complete": "Полнота набора: сценарии, границы, ошибки, внешние зависимости",
    "consistent": "Согласованность: противоречия в условиях, числах, примерах, интерфейсах",
    "feasible": "Осуществимость набора при заявленных ограничениях",
    "comprehensible": "Понятность: единая терминология и структура",
    "validatable": "Валидируемость: соответствие набора заявленной потребности",
    "correct": "Корректность относительно доступных исходных сведений",
    "verifiable": "Проверяемость набора и критерии приёмки",
    "ranked": "Приоритеты и стабильность требований",
    "modifiable": "Модифицируемость: структура, дублирование и зависимости",
    "traceable": "Прослеживаемость: идентификаторы, источники и связи",
}
