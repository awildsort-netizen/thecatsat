"""Frozen behavioral probes and controlled teaching interventions.

This measures transparent, narrow regex criteria, not general semantic ability.
Final fixture wording must remain withheld from development until code freeze.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, is_dataclass
from difflib import SequenceMatcher
import hashlib
import json
from pathlib import Path
import re
import sys
import time

from .app import answer, train
from .corpus import Corpus, Document, read
from .heap import Heap
from .model import load


_DIRECTORY = Path(__file__).parent / "evaluation"
_FROZEN = {
    "heldout.json": "47d01b430467d1da069c433a49609ca06384f871c719c5785e95e56d21201fc0",
    "controls.json": "65cae228104c3f818279b04e761b38f07680c8cc2107e7d25d38fa2be7f64cfb",
    "confirmation.json": "5616f6ea1e045b224d047d5fc33708d1c20ef5aca404b21f64bcda49728c187c",
    "confirmation-controls.json": "729191e2da80dc2932cc03086bc3c30963caea4d7440473635a7b186715f89e8",
}


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _normalized(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def _stored_strings(value):
    """Conservative text exposure from comparison provenance of any shape."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _stored_strings(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _stored_strings(item)


def _rank_source_audit(pool, records, formats=()):
    errors, used, used_formats = [], set(), set()
    for number, record in enumerate(records):
        index = record.get("source_index")
        if record.get("collection") == "supplied format-teaching sequence":
            if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < len(formats):
                errors.append({"record": number, "field": "source_index", "error": "outside format-teaching pool"})
                continue
            used_formats.add(index)
            example = formats[index]
            def native_at(path):
                value = example["value"]
                for part in path:
                    if isinstance(value, dict):
                        value = value[part]
                    elif isinstance(value, list) and str(int(part)) == part:
                        value = value[int(part)]
                    else:
                        raise ValueError("invalid native path")
                return value
            def rendered(path):
                return ".".join(path) + ": " + str(native_at(path))
            try:
                path = tuple(record.get("path", ()))
                if not path:
                    raise ValueError("member path is empty")
                expected = {"query": " ".join(path), "candidate": rendered(path),
                            "source": example["source"], "alternative_source": example["source"]}
                operation = record.get("operation")
                if operation == "native-projection-whole":
                    if record.get("alternative") not in {example["source"], str(example["value"])}:
                        errors.append({"record": number, "field": "alternative", "error": "not an indexed whole-format rendering"})
                elif operation == "native-projection-other":
                    other_path = tuple(record.get("alternative_path", ()))
                    if not other_path or other_path == path:
                        raise ValueError("other member path is empty or identical")
                    expected["alternative"] = rendered(other_path)
                elif operation == "native-projection-appended":
                    extra = record.get("extra_index")
                    if not isinstance(extra, int) or isinstance(extra, bool) or not 0 <= extra < len(pool):
                        raise ValueError("extra source outside rank-training pool")
                    used.add(extra)
                    bases = {"candidate": expected["candidate"], "source": example["source"]}
                    expected["alternative"] = bases[record["appended_base"]] + " " + pool[extra]["assistant"]
                else:
                    raise ValueError("unknown native operation")
                for field, value in expected.items():
                    if record.get(field) != value:
                        errors.append({"record": number, "field": field, "error": "does not reconstruct from indexed native example"})
                if record.get("history") or record.get("candidate") == record.get("alternative"):
                    errors.append({"record": number, "field": "native_context", "error": "unexpected history or identical preference outcomes"})
            except (KeyError, ValueError, TypeError, IndexError) as exc:
                errors.append({"record": number, "field": "native_path_or_base", "error": str(exc)})
            continue
        if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < len(pool):
            errors.append({"record": number, "field": "source_index", "error": "outside supplied rank-training pool"})
            continue
        used.add(index)
        original = pool[index]
        if "substitutions" in record:
            token = re.compile(r"[^\W_]+(?:['’][^\W_]+)*|[^\w\s]", re.UNICODE)
            mapping, alternative = dict(record["substitutions"]), dict(record.get("alternative_substitutions", ()))
            def substituted(text, replacements):
                return token.sub(lambda match: replacements.get(match.group().casefold(), match.group()), text)
            expected = {"query": substituted(original["user"], mapping),
                        "candidate": substituted(original["assistant"], mapping),
                        "alternative": substituted(original["assistant"], alternative)}
            expected["source"] = expected["candidate"]
            operation = record.get("operation")
            if operation == "source-rebound":
                tokens = lambda text: re.findall(r"[\w]+(?:['’][\w]+)?|[.!?,;:]", text.lower(), re.UNICODE)
                words = lambda text: re.findall(r"[\w]+(?:['’][\w]+)?", text.lower(), re.UNICODE)
                other = record.get("displaced_index")
                if isinstance(other, int) and not isinstance(other, bool) and 0 <= other < len(pool):
                    displaced_source = pool[other]
                    expected["alternative"] = displaced_source["assistant"]
                    expected["alternative_source"] = expected["candidate"]
                    changes = [item for item in SequenceMatcher(None, words(original["user"]), words(displaced_source["user"]), autojunk=False).get_opcodes() if item[0] != "equal"]
                    material = {word for row in pool for word in words(row["assistant"])}
                    lexicon = {word for row in pool for text in (row["user"],) + tuple(row.get("history", ())) for word in words(text)}
                    valid_mapping = len(mapping) == 1 and len(changes) == 1 and changes[0][0] == "replace" and changes[0][2]-changes[0][1] == changes[0][4]-changes[0][3] == 1
                    valid_mapping = valid_mapping and all(old in words(original["assistant"]) and new in lexicon-material for old, new in mapping.items())
                    if not valid_mapping or tokens(expected["query"]) != tokens(displaced_source["user"]) or list(original.get("history", ())) != list(displaced_source.get("history", ())) or tokens(expected["candidate"]) == tokens(displaced_source["assistant"]):
                        errors.append({"record": number, "field": "source_rebinding", "error": "does not satisfy declared one-word known-input/unanswered-outcome relation"})
            elif operation == "source-irrelevant":
                tokens = lambda text: re.findall(r"[\w]+(?:['’][\w]+)?|[.!?,;:]", text.lower(), re.UNICODE)
                expected["source"] = original["user"] if tokens(original["user"]) == tokens(original["assistant"]) else ""
                other = record.get("displaced_index")
                if isinstance(other, int) and not isinstance(other, bool) and 0 <= other < len(pool):
                    expected["alternative"] = pool[other]["assistant"]
                    expected["alternative_source"] = expected["alternative"]
                    valid = {tuple(tokens(row["assistant"])) for row in pool
                             if tokens(row["user"]) == tokens(original["user"]) and list(row.get("history", ())) == list(original.get("history", ()))}
                    if tuple(tokens(expected["alternative"])) in valid:
                        errors.append({"record": number, "field": "alternative", "error": "is a taught valid outcome for the original context"})
            elif operation == "source-expanded":
                extra = record.get("extra_index")
                if isinstance(extra, int) and not isinstance(extra, bool) and 0 <= extra < len(pool):
                    used.add(extra)
                    expected["source"] = expected["candidate"] + record.get("source_joiner", "") + pool[extra]["assistant"]
                    expected["alternative"] = expected["source"]
                    expected["alternative_source"] = expected["source"]
                else:
                    errors.append({"record": number, "field": "extra_index", "error": "outside supplied rank-training pool"})
            elif operation == "source-removed":
                expected["alternative_source"] = ""
            elif operation == "source-displaced":
                other = record.get("displaced_index")
                if isinstance(other, int) and 0 <= other < len(pool):
                    expected["alternative_source"] = pool[other]["assistant"]
            elif operation in ("source-renamed", "source-value-changed"):
                expected["alternative_source"] = expected["candidate"]
            else:
                errors.append({"record": number, "field": "operation", "error": "unknown declared substitution operation"})
            for field, value in expected.items():
                if record.get(field) != value:
                    errors.append({"record": number, "field": field, "error": "does not match declared substitution of indexed source"})
            expected_history = list(original.get("history", ())) if operation == "source-rebound" else [substituted(text, mapping) for text in original.get("history", ())]
            if list(record.get("history", ())) != expected_history:
                errors.append({"record": number, "field": "history", "error": "does not match declared substitution of indexed source history"})
        else:
            for field, source_field in (("query", "user"), ("candidate", "assistant")):
                if field in record and record[field] != original[source_field]:
                    errors.append({"record": number, "field": field, "error": "does not match indexed source"})
        if "supporting_history" in record and list(record["supporting_history"]) != list(original.get("history", ())):
            errors.append({"record": number, "field": "supporting_history", "error": "does not match indexed source"})
        displaced = record.get("displaced_index")
        if displaced is not None:
            if not isinstance(displaced, int) or isinstance(displaced, bool) or not 0 <= displaced < len(pool):
                errors.append({"record": number, "field": "displaced_index", "error": "outside supplied rank-training pool"})
                continue
            used.add(displaced)
            other = pool[displaced]
            expected = list(other.get("history", ())) or [other["user"], other["assistant"]]
            if "counterfactual_history" in record and list(record["counterfactual_history"]) != expected:
                errors.append({"record": number, "field": "counterfactual_history", "error": "does not match indexed displaced source"})
    return {"valid": not errors, "errors": errors, "pool_size": len(pool),
            "pool_recipe": "authored pairs, then plain-sentence identity pairs in document order, then generated rehearsals",
            "pool_data_sha256": hashlib.sha256(json.dumps(pool, sort_keys=True).encode()).hexdigest(),
            "referenced_source_data_sha256": {str(index): hashlib.sha256(json.dumps(pool[index], sort_keys=True).encode()).hexdigest() for index in sorted(used)},
            "format_pool_size": len(formats),
            "format_pool_data_sha256": hashlib.sha256(json.dumps(formats, sort_keys=True).encode()).hexdigest(),
            "referenced_format_indices": sorted(used_formats)}


def _source_hashes():
    directory = Path(__file__).parent
    return {p.name: _digest(p) for p in sorted(directory.glob("*.py")) if p.name != "evaluate.py"}


def _fixture(path):
    path = Path(path)
    digest = _digest(path)
    expected = _FROZEN.get(path.name)
    if expected and digest != expected:
        raise ValueError(f"Frozen fixture was changed: {path.name}; expected {expected}, got {digest}")
    return json.loads(path.read_text()), digest


def _sample(model, user, history, heap):
    started = time.monotonic()
    try:
        search = answer(model, user, history=history, heap=heap)
        candidate = search.choose()
        memory_views = []
        for index, node in enumerate(search.nodes):
            selection = getattr(node.value, "selection", None)
            if node.active and selection is not None and is_dataclass(selection):
                memory_views.append({"object": index, "selected_history": list(getattr(node.value, "history", ())),
                                     "selection": asdict(selection), "score": node.score, "route": list(node.route)})
        return {"reply": candidate.value, "error": None, "score": candidate.score,
                "route": list(candidate.route), "evidence": list(candidate.evidence),
                "candidate_count": len(search.candidates), "search_complete": search.complete,
                "candidates": [{"reply": c.value, "score": c.score, "route": list(c.route),
                                "evidence": list(c.evidence)} for c in search.candidates],
                "events": dict(Counter(e["kind"] for e in search.events)),
                "heap_scope": heap.scope, "heap_objects": len(heap.nodes),
                "memory_views": memory_views,
                "elapsed_seconds": time.monotonic() - started}
    except Exception as exc:
        return {"reply": None, "error": f"{type(exc).__name__}: {exc}",
                "score": None, "route": [], "evidence": [], "candidates": [],
                "heap_scope": heap.scope, "elapsed_seconds": time.monotonic() - started}


def _checks(reply, expect, previous_reply):
    failures = []
    if not isinstance(reply, str) or not reply.strip():
        return ["no_reply"]
    for pattern in expect.get("all", []):
        if not re.search(pattern, reply, re.I):
            failures.append("missing_required_regex:" + pattern)
    if expect.get("any") and not any(re.search(pattern, reply, re.I) for pattern in expect["any"]):
        failures.append("none_of_required_regexes")
    for pattern in expect.get("none", []):
        if re.search(pattern, reply, re.I):
            failures.append("matched_forbidden_regex:" + pattern)
    if expect.get("avoid_previous_assistant") and previous_reply and _normalized(reply) == _normalized(previous_reply):
        failures.append("repeated_previous_assistant")
    return failures


def evaluate_conversations(model, fixture, exposed_inputs=()):
    teaching_users = {_normalized(pair.user) for pair in model.pairs}
    rehearsals = tuple(getattr(model, "rehearsals", ()))
    rehearsal_users = {_normalized(pair.user) for pair in rehearsals}
    policy = getattr(model, "memory", None)
    episodes = tuple(getattr(policy, "episodes", ()))
    memory_queries = {_normalized(episode.query) for episode in episodes} | {_normalized(text) for text in getattr(policy, "probes", ())}
    context_inputs = {_normalized(text) for pair in tuple(model.pairs) + rehearsals for text in getattr(pair, "history", ())}
    context_inputs.update(_normalized(text) for episode in episodes for text in episode.history)
    ranking_text = {_normalized(text) for text in _stored_strings(getattr(model, "ranking_sources", ()))}
    format_text = {_normalized(text) for text in _stored_strings(getattr(model, "grammar_sources", ()))}
    plain_identity_users = {_normalized(sentence) for document in model.documents
                            if Path(document.path.split(":", 1)[0]).suffix.lower() not in {".json", ".jsonl"}
                            for sentence in re.split(r"(?<=[.!?])\s+|\n+", document.text) if sentence.strip()}
    effective_training_users = teaching_users | rehearsal_users | plain_identity_users | memory_queries | context_inputs | ranking_text | format_text
    exposed_users = {_normalized(text) for text in exposed_inputs}
    teaching_replies = {_normalized(pair.assistant) for pair in model.pairs}
    teaching_sentences = set()
    corpus_token_sequences = [_normalized(document.text).split() for document in model.documents]
    for text in (document.text for document in model.documents):
        teaching_sentences.update(_normalized(s) for s in re.split(r"(?<=[.!?])\s+", text))
    conversations, all_turns = [], []
    for conversation in fixture["conversations"]:
        history = list(conversation.get("history", ()))
        heap = Heap()
        records = []
        for index, turn in enumerate(conversation["turns"]):
            record = {"turn": index, "user": turn["user"], "expected": turn.get("expect", {}),
                      "history_before": list(history)}
            record.update(_sample(model, turn["user"], history, heap))
            previous = history[-1] if len(history) % 2 == 0 and history else None
            reply = record["reply"] or ""
            record["failures"] = _checks(record["reply"], turn.get("expect", {}), previous)
            record["passed"] = not record["failures"]
            record["exact_training_input"] = _normalized(turn["user"]) in teaching_users
            record["exact_rehearsal_input"] = _normalized(turn["user"]) in rehearsal_users
            record["exact_plain_identity_input"] = _normalized(turn["user"]) in plain_identity_users
            record["exact_memory_training_query"] = _normalized(turn["user"]) in memory_queries
            record["exact_training_context_utterance"] = _normalized(turn["user"]) in context_inputs
            record["exact_rank_provenance_text"] = _normalized(turn["user"]) in ranking_text
            record["exact_format_demonstration_text"] = _normalized(turn["user"]) in format_text
            record["exact_effective_training_input"] = _normalized(turn["user"]) in effective_training_users
            record["previously_exposed_user_regression"] = _normalized(turn["user"]) in exposed_users
            record["fresh_input"] = not record["exact_effective_training_input"] and not record["previously_exposed_user_regression"]
            record["exact_training_reply_copy"] = _normalized(reply) in teaching_replies
            record["exact_training_sentence_copy"] = _normalized(reply) in teaching_sentences
            reply_tokens = _normalized(reply).split()
            longest_copy = max((SequenceMatcher(None, reply_tokens, tokens, autojunk=False).find_longest_match(0, len(reply_tokens), 0, len(tokens)).size
                                for tokens in corpus_token_sequences), default=0)
            record["longest_corpus_token_span"] = longest_copy
            record["longest_corpus_token_span_fraction"] = longest_copy / max(1, len(reply_tokens))
            record["whole_reply_is_contiguous_corpus_span"] = bool(reply_tokens and longest_copy == len(reply_tokens))
            prior_assistants = history[1::2]
            record["repeated_previous_assistant"] = bool(previous and _normalized(reply) == _normalized(previous))
            record["repeated_any_assistant"] = bool(reply and any(_normalized(reply) == _normalized(old) for old in prior_assistants))
            records.append(record)
            all_turns.append(record)
            history.extend((turn["user"], reply))
        conversations.append({"id": conversation["id"], "category": conversation.get("category", "unspecified"),
                              "passed": all(r["passed"] for r in records), "turns": records})
    summary = {"conversations": len(conversations), "passed_conversations": sum(c["passed"] for c in conversations),
               "turns": len(all_turns), "passed_turns": sum(t["passed"] for t in all_turns),
               "errors": sum(t["error"] is not None for t in all_turns),
               "exact_training_input_overlaps": sum(t["exact_training_input"] for t in all_turns),
               "exact_rehearsal_input_overlaps": sum(t["exact_rehearsal_input"] for t in all_turns),
               "exact_plain_identity_input_overlaps": sum(t["exact_plain_identity_input"] for t in all_turns),
               "exact_memory_training_query_overlaps": sum(t["exact_memory_training_query"] for t in all_turns),
               "exact_training_context_utterance_overlaps": sum(t["exact_training_context_utterance"] for t in all_turns),
               "exact_rank_provenance_text_overlaps": sum(t["exact_rank_provenance_text"] for t in all_turns),
               "exact_format_demonstration_text_overlaps": sum(t["exact_format_demonstration_text"] for t in all_turns),
               "exact_effective_training_input_overlaps": sum(t["exact_effective_training_input"] for t in all_turns),
               "previously_exposed_user_regressions": sum(t["previously_exposed_user_regression"] for t in all_turns),
               "fresh_input_turns": sum(t["fresh_input"] for t in all_turns),
               "exact_training_reply_copies": sum(t["exact_training_reply_copy"] for t in all_turns),
               "exact_training_sentence_copies": sum(t["exact_training_sentence_copy"] for t in all_turns),
               "whole_reply_contiguous_corpus_copies": sum(t["whole_reply_is_contiguous_corpus_span"] for t in all_turns),
               "mean_longest_corpus_span_fraction": sum(t["longest_corpus_token_span_fraction"] for t in all_turns) / max(1, len(all_turns)),
               "immediate_repeats": sum(t["repeated_previous_assistant"] for t in all_turns),
               "any_prior_repeats": sum(t["repeated_any_assistant"] for t in all_turns),
               "unique_normalized_replies": len({_normalized(t["reply"]) for t in all_turns if t["reply"]})}
    for name in ("exact_training_reply_copies", "exact_training_sentence_copies", "whole_reply_contiguous_corpus_copies", "immediate_repeats", "any_prior_repeats"):
        summary[name + "_rate"] = summary[name] / max(1, len(all_turns))
    summary["categories"] = {category: {"turns": sum(len(c["turns"]) for c in conversations if c["category"] == category),
                                       "passed_turns": sum(t["passed"] for c in conversations if c["category"] == category for t in c["turns"])}
                             for category in sorted({c["category"] for c in conversations})}
    return {"summary": summary, "conversations": conversations}


def _teach(rows, *, remove_conditioning=False):
    if remove_conditioning:
        document = Document("unconditioned.txt", "\n".join(row["assistant"] for row in rows))
    else:
        document = Document("teaching.jsonl", "\n".join(json.dumps(row) for row in rows))
    model, report = train(Corpus((document,), (), ()))
    return model, {"training_pairs": len(model.pairs), "replay_exact_candidates": sum(row["exact"] for row in report)}


def _control_samples(model, tests, marker_key, require_name=False):
    records = []
    for test in tests:
        sample = {"user": test["user"], "expected_marker": test[marker_key]}
        sample.update(_sample(model, test["user"], (), Heap()))
        text = (sample["reply"] or "").casefold()
        marker = test[marker_key].casefold()
        sample["marker_present"] = bool(re.search(r"\b" + re.escape(marker) + r"\b", text))
        other_key = "swapped_marker" if marker_key == "expected_marker" else "expected_marker"
        other = test.get(other_key, "").casefold()
        sample["other_marker_absent"] = not other or not re.search(r"\b" + re.escape(other) + r"\b", text)
        sample["name_preserved"] = not require_name or bool(re.search(r"\b" + re.escape(test["name"].casefold()) + r"\b", text))
        sample["required_terms_preserved"] = all(re.search(r"\b" + re.escape(term.casefold()) + r"\b", text) for term in test.get("required_terms", ()))
        pattern_key = "expected_pattern" if marker_key == "expected_marker" else "swapped_pattern"
        sample["expected_pattern_matched"] = not test.get(pattern_key) or bool(re.search(test[pattern_key], (sample["reply"] or "").strip(), re.I))
        sample["passed"] = bool(sample["marker_present"] and sample["other_marker_absent"] and sample["name_preserved"]
                                and sample["required_terms_preserved"] and sample["expected_pattern_matched"] and not sample["error"])
        sample["novel_training_reply"] = _normalized(sample["reply"] or "") not in {_normalized(p.assistant) for p in model.pairs}
        records.append(sample)
    return {"passed": sum(r["passed"] for r in records), "total": len(records), "records": records}


def evaluate_controls(fixture):
    results = {}
    for name in ("symbol_mapping", "linked_slot"):
        control = fixture[name]
        rows = control["pairs"]
        normal, normal_training = _teach(rows)
        if "counterfactual_pairs" in control:
            changed_rows = control["counterfactual_pairs"]
        else:
            replies = list(dict.fromkeys(row["assistant"] for row in rows))
            mapping = dict(zip(replies, reversed(replies)))
            changed_rows = [dict(row, assistant=mapping[row["assistant"]]) for row in rows]
        changed, changed_training = _teach(changed_rows)
        unconditioned, unconditioned_training = _teach(rows, remove_conditioning=True)
        require_name = name == "linked_slot"
        normal_result = _control_samples(normal, control["tests"], "expected_marker", require_name)
        changed_result = _control_samples(changed, control["tests"], "swapped_marker", require_name)
        ablation_result = _control_samples(unconditioned, control["tests"], "expected_marker", require_name)
        against_original = _control_samples(changed, control["tests"], "expected_marker", require_name)
        switched = sum(_normalized(a["reply"] or "") != _normalized(b["reply"] or "")
                       for a, b in zip(normal_result["records"], changed_result["records"]))
        results[name] = {"normal": normal_result, "counterfactual_expected": changed_result,
                         "counterfactual_against_original": against_original,
                         "conditioning_removed": ablation_result, "changed_replies": switched,
                         "ablation_scope": "User/assistant pairings removed; assistant text remains plain material. Any configured plain-text denoising curriculum remains active, so this is not removal of every conditional objective.",
                         "training": {"normal": normal_training, "counterfactual": changed_training,
                                      "conditioning_removed": unconditioned_training}}
        if control.get("paraphrase_challenges"):
            results[name]["paraphrase_challenges"] = _control_samples(normal, control["paraphrase_challenges"], "expected_marker", require_name)
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run frozen narrow conversation probes; retain raw evidence for manual review.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--model", type=Path, help="evaluate an existing JSON model without retraining")
    source.add_argument("--roots", nargs="+", type=Path, help="train on explicit roots; defaults to vessel/samples")
    parser.add_argument("--fixtures", type=Path, default=_DIRECTORY / "heldout.json")
    parser.add_argument("--controls", type=Path, default=_DIRECTORY / "controls.json")
    parser.add_argument("--skip-controls", action="store_true")
    parser.add_argument("--exposed-inputs", type=Path, default=_DIRECTORY / "user-development.jsonl",
                        help="reported user probes to label as exposed regressions (default: evaluation/user-development.jsonl when present)")
    parser.add_argument("-o", "--output", type=Path, default=_DIRECTORY / "result.json")
    args = parser.parse_args(argv)
    sources_before = _source_hashes()
    fixture, fixture_digest = _fixture(args.fixtures)
    training_corpus = None if args.model else read(args.roots or [Path(__file__).parent / "samples"])
    model = load(args.model) if args.model else train(training_corpus)[0]
    result = {"limitations": "Regex criteria are transparent narrow probes, not proof of semantic competence; manual review is required.",
              "fixture_sha256": fixture_digest, "source_sha256": sources_before,
              "fixture_exposure": fixture.get("exposure"),
              "model_file_sha256": _digest(args.model) if args.model else None,
              "training_corpus_sha256": hashlib.sha256(json.dumps([(d.path, d.text) for d in training_corpus.documents], sort_keys=True).encode()).hexdigest() if training_corpus else None,
              "training_document_sha256": {d.path: hashlib.sha256(d.text.encode()).hexdigest() for d in training_corpus.documents} if training_corpus else None,
              "model_pairs": len(model.pairs), "training_roots": list(model.roots),
              "model_pair_data_sha256": hashlib.sha256(json.dumps([asdict(p) for p in model.pairs], sort_keys=True).encode()).hexdigest()}
    rehearsals = getattr(model, "rehearsals", ())
    provenance = list(getattr(model, "rehearsal_sources", ()))
    document_hashes = {d.path: hashlib.sha256(d.text.encode()).hexdigest() for d in model.documents}
    policy = getattr(model, "memory", None)
    memory_episodes = [asdict(episode) for episode in getattr(policy, "episodes", ())]
    memory_source_indices = sorted({index for episode in memory_episodes for index in episode.get("sources", ())})
    memory_source_hashes = {str(index): hashlib.sha256(json.dumps(asdict(model.pairs[index]), sort_keys=True).encode()).hexdigest()
                            for index in memory_source_indices if 0 <= index < len(model.pairs)}
    ranking_provenance = list(getattr(model, "ranking_sources", ()))
    format_provenance = list(getattr(model, "grammar_sources", ()))
    grammar = getattr(model, "grammar", None)
    grammar_data = asdict(grammar) if grammar is not None and is_dataclass(grammar) else None
    unit_weights = {key: value for key, value in getattr(model, "ranking", {}).items() if key.startswith("unit/")}
    plain_sentences = [sentence.strip() for document in model.documents
                       if Path(document.path.split(":", 1)[0]).suffix.lower() not in {".json", ".jsonl"}
                       for sentence in re.split(r"(?<=[.!?])\s+|\n+", document.text) if sentence.strip()]
    rank_pool = [asdict(pair) for pair in model.pairs] + [{"user": sentence, "assistant": sentence, "history": ()} for sentence in plain_sentences] + [asdict(pair) for pair in rehearsals]
    result["effective_training"] = {
        "authored_pairs": len(model.pairs), "generated_rehearsals": len(rehearsals),
        "plain_sentence_identity_examples": len(plain_sentences),
        "rehearsal_data_sha256": hashlib.sha256(json.dumps([asdict(p) for p in rehearsals], sort_keys=True).encode()).hexdigest(),
        "rehearsal_provenance": provenance,
        "rehearsal_operation_counts": dict(Counter(item.get("operation", "unspecified") for item in provenance)),
        "rehearsal_source_content_sha256": {item["source"]: document_hashes.get(item["source"]) for item in provenance if "source" in item},
        "ranking_comparisons": {
            "provenance_records": len(ranking_provenance),
            "operation_counts": dict(Counter(item.get("operation", "unspecified") for item in ranking_provenance)),
            "data_sha256": hashlib.sha256(json.dumps(ranking_provenance, sort_keys=True).encode()).hexdigest(),
            "ledger": ranking_provenance,
            "source_audit": _rank_source_audit(rank_pool, ranking_provenance, format_provenance),
            "note": "Comparison-level provenance, not additional human-authored pairs. All stored query/history/candidate text is conservatively included in exposure checks."
        },
        "sentence_compatibility": {
            "unit_parameter_count": len(unit_weights),
            "unit_parameter_sha256": hashlib.sha256(json.dumps(unit_weights, sort_keys=True).encode()).hexdigest(),
            "objective": "If present: per-sentence compatibility fitted from existing reply units versus wrong units; aggregate preference uses generic sentence measurements fitted from pairwise outcomes. No new conversational input wording is implied by this parameter block."
        },
        "native_format_training": {
            "source_native_demonstrations": len(format_provenance), "ledger": format_provenance,
            "data_sha256": hashlib.sha256(json.dumps(format_provenance, sort_keys=True).encode()).hexdigest(),
            "learned_grammar_sha256": hashlib.sha256(json.dumps(grammar_data, sort_keys=True).encode()).hexdigest(),
            "learned_grammar": grammar_data,
            "note": "Source/native-value examples are format supervision, separate from conversational pairs and language-model material."
        },
        "memory_training": {
            "episodes": len(memory_episodes), "kind_counts": dict(Counter(episode["kind"] for episode in memory_episodes)),
            "episode_data_sha256": hashlib.sha256(json.dumps(memory_episodes, sort_keys=True).encode()).hexdigest(),
            "episode_ledger": memory_episodes, "probe_queries": list(getattr(policy, "probes", ())),
            "source_pair_indices": memory_source_indices, "source_pair_data_sha256": memory_source_hashes,
            "policy_weight_sha256": hashlib.sha256(json.dumps({"retention": getattr(policy, "retention", {}), "recall": getattr(policy, "recall", {})}, sort_keys=True).encode()).hexdigest(),
            "max_retained": getattr(policy, "max_retained", None), "max_pairs": getattr(policy, "max_pairs", None)
        },
        "note": "Overlap checks conservatively include authored inputs, generated rehearsal inputs, plain-sentence identity inputs, memory episode/probe queries, stored training-context utterances and rank-comparison provenance text. Memory episodes and rank comparison records are separate training situations, not additional human-authored dialogue pairs. Historical models may not have stored all implicit training objectives."
    }
    exposed_inputs = []
    if args.exposed_inputs.exists():
        exposed_inputs = [json.loads(line)["user"] for line in args.exposed_inputs.read_text().splitlines() if line.strip()]
        result["exposed_inputs_sha256"] = _digest(args.exposed_inputs)
    result.update(evaluate_conversations(model, fixture, exposed_inputs))
    if not args.skip_controls:
        controls, controls_digest = _fixture(args.controls)
        result["controls_sha256"] = controls_digest
        result["teaching_controls"] = evaluate_controls(controls)
    sources_after = _source_hashes()
    result["source_unchanged_during_run"] = sources_before == sources_after
    if sources_before != sources_after:
        result["source_sha256_after"] = sources_after
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))
    if result.get("teaching_controls"):
        print(json.dumps({name: {"normal": f"{row['normal']['passed']}/{row['normal']['total']}",
                                "counterfactual": f"{row['counterfactual_expected']['passed']}/{row['counterfactual_expected']['total']}",
                                "conditioning_removed": f"{row['conditioning_removed']['passed']}/{row['conditioning_removed']['total']}",
                                "changed_replies": row["changed_replies"]}
                          for name, row in result["teaching_controls"].items()}, indent=2))
    print(f"Saved raw replies, candidate scores, routes and evidence to {args.output}")
    return 0 if result["summary"]["passed_turns"] == result["summary"]["turns"] and result["source_unchanged_during_run"] else 1


if __name__ == "__main__":
    sys.exit(main())
