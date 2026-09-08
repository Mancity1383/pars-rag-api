"""FarsNet lexicon and relational synonym adapter for deterministic Text-to-SQL planning.

Supports:
- Authorized FarsNet exports (WN-LMF XML, JSON/JSONL, TSV/CSV/TXT)
- Precompiled fast JSON caches (``farsnet.cache.json``)
- Structured external seed synset index (``resources/relational_synsets.json``)

Only direct same-synset membership is exposed as synonymy. Hypernyms, hyponyms,
and broader ontological links are intentionally omitted to avoid semantic drift
in deterministic rule-based planning.
"""

from __future__ import annotations

import json
import os
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Iterator

from src.rag.retrieval.text_to_sql.resources import load_relational_synsets
from src.rag.retrieval.text_to_sql.sql_policy import _normalize


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].rsplit(":", 1)[-1]


def _first_attr(element: ET.Element, names: Iterable[str]) -> str | None:
    wanted = {name.casefold() for name in names}
    for key, value in element.attrib.items():
        if _local_name(key).casefold() in wanted and str(value).strip():
            return str(value).strip()
    return None


def _split_lemmas(value: object) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        out: list[str] = []
        for item in value:
            out.extend(_split_lemmas(item))
        return out
    text = str(value).strip()
    if not text:
        return []
    return [item.strip() for item in re.split(r"[|;,\n]+", text) if item.strip()]


@dataclass(frozen=True)
class FarsNetStats:
    source: str | None
    words: int
    synsets: int
    memberships: int


class FarsNetLexicon:
    """In-memory synset index built from FarsNet exports + relational seeds."""

    def __init__(
        self,
        synset_to_words: dict[str, tuple[str, ...]],
        word_to_synsets: dict[str, tuple[str, ...]],
        *,
        source: str | None = None,
    ) -> None:
        self.synset_to_words = synset_to_words
        self.word_to_synsets = word_to_synsets
        self.source = source

    @classmethod
    def empty(cls, *, source: str | None = None) -> "FarsNetLexicon":
        return cls.from_builtin(source=source)

    @classmethod
    def from_builtin(cls, *, source: str | None = "builtin") -> "FarsNetLexicon":
        pairs: list[tuple[str, str]] = []
        for sid, words in load_relational_synsets():
            for word in words:
                pairs.append((sid, word))
        return cls.from_pairs(pairs, source=source)

    @classmethod
    def from_pairs(
        cls,
        pairs: Iterable[tuple[str, str]],
        *,
        source: str | None = None,
        include_builtin: bool = True,
    ) -> "FarsNetLexicon":
        synset_to_words: dict[str, set[str]] = defaultdict(set)
        word_to_synsets: dict[str, set[str]] = defaultdict(set)

        all_pairs: list[tuple[str, str]] = []
        if include_builtin:
            for sid, words in load_relational_synsets():
                for word in words:
                    all_pairs.append((sid, word))
        all_pairs.extend(pairs)

        for synset_id, raw_word in all_pairs:
            sid = str(synset_id or "").strip()
            word = _normalize(raw_word)
            if not sid or len(word) < 2:
                continue
            synset_to_words[sid].add(word)
            word_to_synsets[word].add(sid)

        return cls(
            {sid: tuple(sorted(words)) for sid, words in synset_to_words.items()},
            {word: tuple(sorted(sids)) for word, sids in word_to_synsets.items()},
            source=source,
        )

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> "FarsNetLexicon":
        source = Path(path).expanduser().resolve()
        if not source.exists():
            return cls.from_builtin(source=str(source))

        suffix = source.suffix.casefold()
        if suffix in {".xml", ".lmf"}:
            pairs = _iter_lmf_pairs(source)
        elif suffix in {".json", ".jsonl", ".ndjson"}:
            pairs = _iter_json_pairs(source)
        elif suffix in {".tsv", ".csv", ".txt"}:
            pairs = _iter_delimited_pairs(source)
        else:
            try:
                pairs = list(_iter_lmf_pairs(source))
            except (ET.ParseError, UnicodeDecodeError):
                pairs = list(_iter_delimited_pairs(source))
        return cls.from_pairs(pairs, source=str(source), include_builtin=True)

    def stats(self) -> FarsNetStats:
        return FarsNetStats(
            source=self.source,
            words=len(self.word_to_synsets),
            synsets=len(self.synset_to_words),
            memberships=sum(len(words) for words in self.synset_to_words.values()),
        )

    def synsets(self, term: str) -> tuple[str, ...]:
        return self.word_to_synsets.get(_normalize(term), ())

    @lru_cache(maxsize=8192)
    def synonyms(
        self,
        term: str,
        *,
        max_seed_senses: int = 6,
        max_candidate_senses: int = 10,
        limit: int = 48,
    ) -> tuple[str, ...]:
        """Return conservative direct FarsNet synonyms for ``term``.

        Bounded to same-synset members without exploring hypernyms/hyponyms
        to prevent semantic drift.
        """
        normalized = _normalize(term)
        synset_ids = self.word_to_synsets.get(normalized, ())
        if not synset_ids or len(synset_ids) > max_seed_senses:
            return ()

        candidates: set[str] = set()
        for synset_id in synset_ids:
            for candidate in self.synset_to_words.get(synset_id, ()):
                if candidate == normalized or len(candidate) < 2:
                    continue
                if len(self.word_to_synsets.get(candidate, ())) > max_candidate_senses:
                    continue
                candidates.add(candidate)

        return tuple(sorted(candidates, key=lambda item: (len(item), item))[:limit])

    def to_cache(self, path: str | os.PathLike[str]) -> None:
        """Write a compact normalized JSON cache for instant production startup."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": "farsnet-synset-cache-v1",
            "source": self.source,
            "synsets": [
                {"synset_id": sid, "lemmas": list(words)}
                for sid, words in sorted(self.synset_to_words.items())
            ],
        }
        destination.write_text(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )


def _iter_lmf_pairs(path: Path) -> Iterator[tuple[str, str]]:
    """Parse standard WN-LMF XML exports and LMF-like structures."""
    lexical_entry_names = {"lexicalentry", "entry"}
    lemma_names = {"lemma", "lexeme", "wordform", "form"}
    sense_names = {"sense", "wordsense"}
    synset_names = {"synset", "synonymset"}
    member_names = {"member", "synsetmember", "lemma", "lexeme", "word"}

    for _event, element in ET.iterparse(path, events=("end",)):
        name = _local_name(element.tag).casefold()

        if name in lexical_entry_names:
            lemma: str | None = None
            synset_ids: set[str] = set()
            for child in element.iter():
                child_name = _local_name(child.tag).casefold()
                if child_name in lemma_names and lemma is None:
                    lemma = _first_attr(
                        child,
                        ("writtenForm", "written_form", "value", "lemma", "name", "word"),
                    )
                    if lemma is None and child.text and child.text.strip():
                        lemma = child.text.strip()
                if child_name in sense_names:
                    sid = _first_attr(
                        child,
                        ("synset", "synsetId", "synset_id", "synsetRef", "target"),
                    )
                    if sid:
                        synset_ids.add(sid)
            if lemma:
                for sid in synset_ids:
                    yield sid, lemma
            element.clear()
            continue

        if name in synset_names:
            sid = _first_attr(element, ("id", "synsetId", "synset_id", "ID"))
            if sid:
                for child in element.iter():
                    if child is element:
                        continue
                    child_name = _local_name(child.tag).casefold()
                    if child_name not in member_names:
                        continue
                    value = _first_attr(
                        child,
                        ("writtenForm", "written_form", "value", "lemma", "name", "word"),
                    )
                    if value is None and child.text and child.text.strip():
                        value = child.text.strip()
                    if value:
                        yield sid, value
            element.clear()


def _iter_json_pairs(path: Path) -> Iterator[tuple[str, str]]:
    def consume(record: object) -> Iterator[tuple[str, str]]:
        if not isinstance(record, dict):
            return
        sid = (
            record.get("synset_id")
            or record.get("synsetId")
            or record.get("synset")
            or record.get("id")
        )
        if not sid:
            return
        values = (
            record.get("lemmas")
            or record.get("words")
            or record.get("members")
            or record.get("lemma")
            or record.get("word")
            or record.get("member")
        )
        for lemma in _split_lemmas(values):
            yield str(sid), lemma

    if path.suffix.casefold() in {".jsonl", ".ndjson"}:
        with path.open("r", encoding="utf-8") as stream:
            for raw_line in stream:
                line = raw_line.strip()
                if line:
                    yield from consume(json.loads(line))
        return

    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and "synsets" in payload:
        payload = payload["synsets"]
    if isinstance(payload, dict):
        for sid, values in payload.items():
            if isinstance(values, (list, tuple, set, str)):
                for lemma in _split_lemmas(values):
                    yield str(sid), lemma
        return
    if isinstance(payload, list):
        for record in payload:
            yield from consume(record)


def _iter_delimited_pairs(path: Path) -> Iterator[tuple[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        for raw_line in stream:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = [p.strip() for p in line.split("\t") if p.strip()]
            if len(parts) >= 3 and parts[1].lower() in {"lemma", "def", "exe"}:
                if parts[1].lower() == "lemma":
                    yield parts[0], parts[2]
            elif len(parts) >= 2:
                yield parts[0], parts[1]


@lru_cache(maxsize=1)
def load_farsnet_from_env() -> FarsNetLexicon:
    """Load FarsNet once from ``FARSNET_DATA_PATH``, conventional paths, or built-in."""
    candidates: list[Path] = []
    configured = os.environ.get("FARSNET_DATA_PATH")
    if configured:
        candidates.append(Path(configured))

    candidates.extend(
        Path(value)
        for value in (
            "data/farsnet/farsnet.cache.json",
            "data/farsnet/wn-data-fas.tab",
            "data/farsnet/farsnet.xml",
            "data/farsnet/farsnet.lmf",
            "data/farsnet/farsnet.json",
            "data/farsnet/farsnet.tsv",
        )
    )
    for candidate in candidates:
        if candidate.expanduser().exists():
            return FarsNetLexicon.load(candidate)
    return FarsNetLexicon.from_builtin(source=configured or "builtin")
