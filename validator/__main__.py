import argparse
import json
import re
import sys
import tempfile
from pathlib import Path

from dotenv import load_dotenv

from . import __version__
from .document import read_document
from .engine import Engine
from .llm import Client, LLMError, Settings
from .report import build_report, code_hash, version

ROOT = Path(__file__).resolve().parent.parent


def write_outputs(output: Path, markdown: str, data: dict) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temps: list[tuple[Path, Path]] = []
    try:
        for dest, text in [(output.with_suffix(".json"), json.dumps(data, ensure_ascii=False, indent=2)), (output, markdown)]:
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=dest.parent, delete=False, suffix=".tmp") as f:
                f.write(text)
                temps.append((Path(f.name), dest))
        for temp, dest in temps:
            temp.replace(dest)
    finally:
        for temp, _ in temps:
            temp.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Статическая проверка требований через Gemini или Ollama.")
    parser.add_argument("--input", "-i", required=True, type=Path, help="PDF / MD / TXT / DOCX")
    parser.add_argument("--output", "-o", type=Path, help="Отчёт Markdown (.md), рядом появится JSON")
    parser.add_argument("--env-file", type=Path, default=ROOT / ".env", help="Конфиг .env (по умолчанию корень проекта)")
    parser.add_argument("--resume", action="store_true", help="Использовать проверенные ответы LLM из кеша")
    parser.add_argument("--resume-cache-version", action="append", default=[], metavar="CODE_SHA256",
                        help="Допустить кеш указанной версии кода при полном совпадении запроса и повторной валидации")
    parser.add_argument("--force", action="store_true", help="Перезаписать существующие выходные MD/JSON")
    parser.add_argument("--inspect", action="store_true", help="Проверить чтение и показать блоки без LLM и без отчёта")
    parser.add_argument("--version", action="version", version=__version__)
    args = parser.parse_args(argv)
    client = None
    try:
        load_dotenv(args.env_file, override=False, encoding="utf-8-sig")
        if args.inspect:
            doc = read_document(args.input.resolve())
            print(json.dumps(dict(document=doc.name, title=doc.title, sha256=doc.sha256, blocks=doc.context()), ensure_ascii=False, indent=2))
            return 0
        if args.output is None:
            parser.error("--output обязателен, если не указан --inspect")
        source, output = args.input.resolve(), args.output.resolve()
        if output.suffix.lower() != ".md":
            raise ValueError("Выходной отчёт должен иметь расширение .md.")
        if source in {output, output.with_suffix(".json")}:
            raise ValueError("Входной документ и выходные файлы должны различаться.")
        if not args.force and any(p.exists() for p in (output, output.with_suffix(".json"))):
            raise ValueError("Выходной MD или JSON уже существует. Укажите другой путь либо --force.")
        settings = Settings.from_env()
        if args.resume_cache_version and (not args.resume or any(not re.fullmatch(r"[0-9a-f]{64}", fp) for fp in args.resume_cache_version)):
            raise ValueError("--resume-cache-version требует --resume и SHA-256 кода из 64 строчных hex-символов.")
        doc = read_document(source, settings.max_chars)
        print(f"Документ: {doc.title}; блоков: {len(doc.blocks)}. LLM: {settings.provider}/{settings.model}")
        agent_version = version(ROOT)
        client = Client(settings, cache_dir=output.parent / ".cache", resume=args.resume, fingerprint=code_hash(ROOT),
                        compatible_fingerprints=tuple(args.resume_cache_version))
        reqs, excluded, assessments, global_review = Engine(doc, client).run()
        markdown, data = build_report(doc, reqs, excluded, assessments, global_review, client.calls,
                                      settings.provider, settings.model, agent_version)
        write_outputs(output, markdown, data)
        print(f"Готово: {output}\nДанные и трассировка: {output.with_suffix('.json')}")
        print(f"Требований: {len(reqs)}; нарушений: {data['metrics']['violations']}.")
        return 0
    except KeyboardInterrupt:
        print("\nПрогон прерван. Используйте --resume для продолжения по проверенному кешу.", file=sys.stderr)
        return 130
    except (ValueError, OSError, LLMError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 2
    finally:
        if client:
            client.close()


if __name__ == "__main__":
    sys.exit(main())
