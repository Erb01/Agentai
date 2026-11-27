import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import httpx
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from validator.document import read_document, source_quote
from validator.engine import Engine
from validator.llm import Client, LLMError, Settings
from validator.report import all_findings, build_report
from validator.schema import (COLLECTION, INDIVIDUAL, Assessment, Check, Draft, Evidence,
                              Extraction, Finding, Requirement, Review, SetReview, Skipped)


def settings(**kwargs):
    return replace(Settings("gemini", "test-model", "SECRET-TEST-KEY", "http://localhost:11434", 2, 2, 0,
                            100000, 7000, 5, 32768), **kwargs)


def checks(criteria, failed=None):
    return [Check(criterion=k, status="fail" if k == failed else "unknown", reason="Недостаточно внешних сведений.") for k in criteria]


class TempTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.source = self.root / "input.md"
        self.source.write_text("# Документ\n\n## Правила\n\n* **Ф-1.** Отправить ответ за 1 секунду.\n\n"
                               "* **Ф-2.** Отправить ответ за 2 секунды.\n", encoding="utf-8")
        self.doc = read_document(self.source)

    def tearDown(self):
        self.temp.cleanup()


class DocumentTests(TempTest):
    def test_unicode_location_and_hash(self):
        self.assertEqual(self.doc.title, "Документ")
        self.assertEqual(self.doc.blocks[2].line_start, 5)
        self.assertEqual(self.doc.blocks[2].section, "Документ / Правила")
        self.assertEqual(len(self.doc.sha256), 64)
        self.assertEqual(self.source.read_text(encoding="utf-8").count("Ф-1"), 1)

    def test_table_rows_and_fenced_code_preserve_lines(self):
        self.source.write_text("# D\n| A | B |\n|---|---|\n| 1 | 2 |\n\n```json\n{\"x\":1}\n```\n", encoding="utf-8")
        blocks = read_document(self.source).blocks
        self.assertEqual(len(blocks), 5)
        self.assertEqual(blocks[-1].line_start, 6)
        self.assertEqual(blocks[-1].line_end, 8)
        self.assertIn('{"x":1}', blocks[-1].text)

    def test_reject_empty_and_oversize_text(self):
        with self.assertRaisesRegex(ValueError, "Обрезка"):
            read_document(self.source, max_chars=5)
        self.source.write_text(" \n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "пустой"):
            read_document(self.source)

    def test_rendered_markdown_quote_maps_to_verbatim_source(self):
        original = '**401.** Ответ при отсутствии авторизации.  \n**403.** Доступ запрещён.'
        result = source_quote(original, '401. Ответ при отсутствии авторизации.', markdown=True)
        self.assertEqual(result, '**401.** Ответ при отсутствии авторизации.')
        self.assertIn(result, original)
        self.assertIsNone(source_quote(original, '401. Ответ при наличии авторизации.', markdown=True))
        self.assertIsNone(source_quote(original, '401. Ответ при отсутствии авторизации.', markdown=False))

    def test_docx_reading_does_not_modify_original(self):
        path = self.root / "input.docx"
        with ZipFile(path, "w") as z:
            z.writestr("word/document.xml", '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>Требование первое.</w:t></w:r></w:p><w:tbl><w:tr><w:tc><w:p><w:r><w:t>Ответ за секунду.</w:t></w:r></w:p></w:tc></w:tr></w:tbl></w:body></w:document>')
        before = path.read_bytes()
        self.assertEqual(len(read_document(path).blocks), 2)
        self.assertEqual(before, path.read_bytes())

    def test_text_pdf_and_unreadable_page(self):
        path = self.root / "input.pdf"
        writer = PdfWriter()
        page = writer.add_blank_page(width=612, height=792)
        stream = DecodedStreamObject()
        stream.set_data(b"BT /F1 12 Tf 72 720 Td (REQ-1: Send response within 1 second.) Tj ET")
        font = DictionaryObject({NameObject("/Type"): NameObject("/Font"), NameObject("/Subtype"): NameObject("/Type1"), NameObject("/BaseFont"): NameObject("/Helvetica")})
        page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): DictionaryObject({NameObject("/F1"): writer._add_object(font)})})
        page[NameObject("/Contents")] = writer._add_object(stream)
        writer.write(path)
        doc = read_document(path)
        self.assertEqual(doc.blocks[0].page, 1)
        self.assertIn("Send response", doc.blocks[0].text)
        writer.add_blank_page(width=612, height=792)
        writer.write(path)
        with self.assertRaisesRegex(ValueError, "страница 2"):
            read_document(path)

    def test_encrypted_pdf(self):
        path = self.root / "input.pdf"
        writer = PdfWriter()
        writer.add_blank_page(width=100, height=100)
        writer.encrypt("test-password")
        writer.write(path)
        with self.assertRaisesRegex(ValueError, "паролем"):
            read_document(path)


class EvidenceTests(TempTest):
    def setUp(self):
        super().setUp()
        self.client = Client(settings(), log=lambda _: None)
        self.engine = Engine(self.doc, self.client)
        self.req = Requirement(id="R-0001", block_id="B0003", source_id="Ф-1", quote="Отправить ответ за 1 секунду.", summary="Время ответа")
        self.engine.requirements = [self.req]

    def tearDown(self):
        self.client.close()
        super().tearDown()

    def finding(self, **kwargs):
        data = dict(criterion="verifiable", severity="major", requirement_ids=["R-0001"], title="Нет условий измерения",
                    explanation="Не указано, при какой нагрузке измерять время ответа.", recommendation="Уточнить нагрузку и точку отсчёта.",
                    evidence=[Evidence(block_id="B0003", quote=self.req.quote)])
        return Finding(**(data | kwargs))

    def test_reject_fabricated_quote_and_unknown_block(self):
        for block, quote in [("B0003", "Ответ должен быть мгновенным."), ("B9999", self.req.quote)]:
            with self.assertRaises(ValueError):
                self.engine.evidence(block, quote)
        self.engine.evidence("B0003", "Отправить  ответ\nза 1 секунду.")

    def test_reject_uncovered_extraction_and_invented_number(self):
        result = Extraction(requirements=[Draft(**self.req.model_dump(exclude={"id"}))], excluded=[])
        with self.assertRaises(ValueError):
            self.engine.validate_extraction(result, {"B0003", "B0004"})
        result.requirements[0].source_id = "Ф-99"
        with self.assertRaisesRegex(ValueError, "идентификатор"):
            self.engine.validate_extraction(result, {"B0003"})

    def test_reject_duplicate_requirement_and_double_classification(self):
        draft = Draft(**self.req.model_dump(exclude={"id"}))
        for result in [Extraction(requirements=[draft, draft], excluded=[]),
                       Extraction(requirements=[draft], excluded=[Skipped(block_id="B0003", reason="Контекст.")])]:
            with self.assertRaises(ValueError):
                self.engine.validate_extraction(result, {"B0003"})

    def test_exact_criterion_and_requirement_coverage(self):
        result = Review(assessments=[Assessment(requirement_id="R-0001", checks=checks(INDIVIDUAL), findings=[])])
        self.engine.review(result, {"R-0001"})
        result.assessments[0].checks.pop()
        with self.assertRaises(ValueError):
            self.engine.review(result, {"R-0001"})
        with self.assertRaises(ValueError):
            self.engine.review(Review(assessments=[]), {"R-0001"})

    def test_fail_requires_finding_and_finding_requires_fail(self):
        a = Assessment(requirement_id="R-0001", checks=checks(INDIVIDUAL, "verifiable"), findings=[])
        with self.assertRaisesRegex(ValueError, "fail"):
            self.engine.review(Review(assessments=[a]), {"R-0001"})
        a.findings = [self.finding()]
        self.engine.review(Review(assessments=[a]), {"R-0001"})
        a.checks = checks(INDIVIDUAL)
        with self.assertRaises(ValueError):
            self.engine.review(Review(assessments=[a]), {"R-0001"})

    def test_contradiction_requires_two_distinct_citations(self):
        f = self.finding(criterion="consistent")
        with self.assertRaisesRegex(ValueError, "двух"):
            self.engine.finding(f, COLLECTION)
        f.evidence.append(Evidence(block_id="B0004", quote="Отправить ответ за 2 секунды."))
        self.engine.finding(f, COLLECTION)

    def test_reject_unrelated_citation_and_unknown_requirement(self):
        f = self.finding(evidence=[Evidence(block_id="B0004", quote="Отправить ответ за 2 секунды.")])
        with self.assertRaises(ValueError):
            self.engine.finding(f, INDIVIDUAL, "R-0001")
        with self.assertRaises(ValueError):
            self.engine.finding(self.finding(requirement_ids=["R-9999"]), INDIVIDUAL)

    def test_metrics_dedup_and_conservative_decision(self):
        f = self.finding()
        assessments = [Assessment(requirement_id=self.req.id, checks=checks(INDIVIDUAL, "verifiable"), findings=[f])]
        global_review = SetReview(checks=checks(COLLECTION, "verifiable"), findings=[f])
        self.assertEqual(len(all_findings(assessments, global_review)), 1)
        markdown, data = build_report(self.doc, [self.req], [], assessments, global_review, [], "test", "test-model", "test-version")
        self.assertEqual(data["metrics"]["violations"], 1)
        self.assertIn("не рекомендуется", data["decision"])
        self.assertIn("Ф-1", markdown)
        self.assertIn("строки 5", markdown)


class LLMTests(TempTest):
    def client(self, handler, **kwargs):
        client = Client(settings(), log=lambda _: None, **kwargs)
        client.http.close()
        client.http = httpx.Client(transport=httpx.MockTransport(handler))
        self.addCleanup(client.close)
        return client

    def response(self, content, **kwargs):
        return httpx.Response(200, json=dict(candidates=[dict(finishReason="STOP", content=dict(parts=[dict(text=content)]))], **kwargs))

    def test_auth_failure_never_leaks_secret(self):
        client = self.client(lambda _: httpx.Response(401, json={"error": "SECRET-TEST-KEY"}))
        with self.assertRaises(LLMError) as ctx:
            client.ask("test", "system", "prompt", Extraction, lambda _: None)
        self.assertNotIn("SECRET-TEST-KEY", str(ctx.exception))

    def test_malformed_json_is_retried_and_cached_results_are_revalidated(self):
        responses = iter([self.response("not json"), self.response('{"requirements":[],"excluded":[]}')])
        client = self.client(lambda _: next(responses), cache_dir=self.root / "cache", resume=True)
        result = client.ask("test", "s", "p", Extraction, lambda _: None)
        self.assertEqual(result.requirements, [])
        self.assertEqual(len(client.calls), 2)
        client.ask("test", "s", "p", Extraction, lambda _: None)
        self.assertTrue(client.calls[-1]["cached"])

    def test_transient_429_retried(self):
        responses = iter([httpx.Response(429), self.response('{"requirements":[],"excluded":[]}')])
        client = self.client(lambda _: next(responses))
        with patch("validator.llm.time.sleep"):
            client.ask("test", "s", "p", Extraction, lambda _: None)
        self.assertEqual(len(client.calls), 2)

    def test_retry_retains_all_previous_validation_feedback(self):
        prompts = []
        def handler(request):
            prompts.append(json.loads(request.content)['contents'][0]['parts'][0]['text'])
            return self.response('{"requirements":[],"excluded":[]}')
        client = self.client(handler)
        client.settings = settings(retries=3)
        failures = iter(['missing reference B0003', 'missing fail for complete', None])
        def validate(_):
            error = next(failures)
            if error:
                raise ValueError(error)
        client.ask('test', 's', 'p', Extraction, validate)
        self.assertIn('missing reference B0003', prompts[2])
        self.assertIn('missing fail for complete', prompts[2])

    def test_cross_version_cache_requires_identical_request_and_revalidation(self):
        cache = self.root / 'cache'
        old = self.client(lambda _: self.response('{"requirements":[],"excluded":[]}'),
                          cache_dir=cache, fingerprint='old')
        old.ask('test', 's', 'p', Extraction, lambda _: None)
        called = []
        new = self.client(lambda _: self.fail('Compatible cache should avoid HTTP'),
                          cache_dir=cache, fingerprint='new', resume=True, compatible_fingerprints=('old',))
        new.ask('test', 's', 'p', Extraction, lambda _: called.append(True))
        self.assertEqual(called, [True])
        self.assertEqual(new.calls[-1]['cached_code_sha256'], 'old')
        def reject(_):
            raise ValueError('New validation rejects response')
        new.http.close()
        new.http = httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(401)))
        with self.assertRaises(LLMError):
            new.ask('test', 's', 'p', Extraction, reject)

    def test_output_truncation_is_not_accepted(self):
        client = self.client(lambda _: httpx.Response(200, json={"candidates": [{"finishReason": "MAX_TOKENS"}]}))
        with self.assertRaises(LLMError):
            client.ask("test", "s", "p", Extraction, lambda _: None)

    def test_config_rejects_placeholder(self):
        with patch.dict(os.environ, {"LLM_PROVIDER": "gemini", "GEMINI_API_KEY": "your_gemini_api_key_here"}, clear=True):
            with self.assertRaises(ValueError):
                Settings.from_env()


class PipelineTests(TempTest):
    def test_full_pipeline_with_explicit_test_double(self):
        # A test double tests plumbing only. Its output is never a submission report.
        doc = self.doc

        class ScriptedClient:
            settings = settings()
            calls = []

            def ask(self, stage, system, prompt, contract, validate):
                payload = json.loads(prompt)
                if contract.__name__ == "ExtractionBatch":
                    result = contract.model_validate({
                        b["id"]: dict(requirements=[] if b["id"] in {"B0001", "B0002"} else
                                      [dict(source_id="", quote=b["text"], summary="Проверяемое правило")],
                                      context_reason="Заголовок раздела." if b["id"] in {"B0001", "B0002"} else "")
                        for b in payload["target_blocks"]})
                elif contract is Review:
                    result = Review(assessments=[Assessment(requirement_id=r["id"], checks=checks(INDIVIDUAL), findings=[]) for r in payload["target_requirements"]])
                else:
                    set_checks = checks(COLLECTION)
                    for check in set_checks:
                        check.reason = "B0003: для подтверждения нужны внешние сведения."
                    result = SetReview(checks=set_checks, findings=[])
                validate(result)
                return result

        original = self.source.read_bytes()
        reqs, excluded, assessments, global_review = Engine(doc, ScriptedClient(), log=lambda _: None).run()
        self.assertEqual([r.id for r in reqs], ["R-0001", "R-0002"])
        self.assertEqual(len(assessments), 2)
        self.assertEqual(len(excluded), 2)
        self.assertEqual(self.source.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
