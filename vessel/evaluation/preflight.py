"""Static JSON metadata audit. Never imports or runs the conversational model."""
from collections import Counter
from difflib import SequenceMatcher
import argparse
import hashlib
import json
from pathlib import Path
import re


def normalized(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from strings(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from strings(item)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def rank_source_audit(pool, records, formats=()):
    errors = []
    used, used_formats = set(), set()
    for number, record in enumerate(records):
        index = record.get("source_index")
        if record.get("collection") == "supplied format-teaching sequence":
            if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < len(formats):
                errors.append({"record": number, "field": "format_source_index"})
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
                        errors.append({"record": number, "field": "alternative"})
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
                        errors.append({"record": number, "field": field})
                if record.get("history") or record.get("candidate") == record.get("alternative"):
                    errors.append({"record": number, "field": "native_context"})
            except (KeyError, ValueError, TypeError, IndexError):
                errors.append({"record": number, "field": "native_path_or_base"})
            continue
        if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < len(pool):
            errors.append({"record": number, "field": "source_index"})
            continue
        used.add(index)
        source = pool[index]
        if "substitutions" in record:
            token = re.compile(r"[^\W_]+(?:['’][^\W_]+)*|[^\w\s]", re.UNICODE)
            mapping, alternative = dict(record["substitutions"]), dict(record.get("alternative_substitutions", ()))
            def substituted(text, replacements):
                return token.sub(lambda match: replacements.get(match.group().casefold(), match.group()), text)
            expected = {"query": substituted(source["user"], mapping),
                        "candidate": substituted(source["assistant"], mapping),
                        "alternative": substituted(source["assistant"], alternative)}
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
                    changes = [item for item in SequenceMatcher(None, words(source["user"]), words(displaced_source["user"]), autojunk=False).get_opcodes() if item[0] != "equal"]
                    material = {word for row in pool for word in words(row["assistant"])}
                    lexicon = {word for row in pool for text in (row["user"],) + tuple(row.get("history", ())) for word in words(text)}
                    valid_mapping = len(mapping) == 1 and len(changes) == 1 and changes[0][0] == "replace" and changes[0][2]-changes[0][1] == changes[0][4]-changes[0][3] == 1
                    valid_mapping = valid_mapping and all(old in words(source["assistant"]) and new in lexicon-material for old, new in mapping.items())
                    if not valid_mapping or tokens(expected["query"]) != tokens(displaced_source["user"]) or list(source.get("history", ())) != list(displaced_source.get("history", ())) or tokens(expected["candidate"]) == tokens(displaced_source["assistant"]):
                        errors.append({"record": number, "field": "source_rebinding"})
            elif operation == "source-irrelevant":
                tokens = lambda text: re.findall(r"[\w]+(?:['’][\w]+)?|[.!?,;:]", text.lower(), re.UNICODE)
                expected["source"] = source["user"] if tokens(source["user"]) == tokens(source["assistant"]) else ""
                other = record.get("displaced_index")
                if isinstance(other, int) and not isinstance(other, bool) and 0 <= other < len(pool):
                    expected["alternative"] = pool[other]["assistant"]
                    expected["alternative_source"] = expected["alternative"]
                    valid = {tuple(tokens(row["assistant"])) for row in pool
                             if tokens(row["user"]) == tokens(source["user"]) and list(row.get("history", ())) == list(source.get("history", ()))}
                    if tuple(tokens(expected["alternative"])) in valid:
                        errors.append({"record": number, "field": "alternative"})
            elif operation == "source-expanded":
                extra = record.get("extra_index")
                if isinstance(extra, int) and not isinstance(extra, bool) and 0 <= extra < len(pool):
                    used.add(extra)
                    expected["source"] = expected["candidate"] + record.get("source_joiner", "") + pool[extra]["assistant"]
                    expected["alternative"] = expected["source"]
                    expected["alternative_source"] = expected["source"]
                else:
                    errors.append({"record": number, "field": "extra_index"})
            elif operation == "source-removed":
                expected["alternative_source"] = ""
            elif operation == "source-displaced":
                other = record.get("displaced_index")
                if isinstance(other, int) and 0 <= other < len(pool):
                    expected["alternative_source"] = pool[other]["assistant"]
            elif operation in ("source-renamed", "source-value-changed"):
                expected["alternative_source"] = expected["candidate"]
            else:
                errors.append({"record": number, "field": "operation"})
            for field, value in expected.items():
                if record.get(field) != value:
                    errors.append({"record": number, "field": field})
            expected_history = list(source.get("history", ())) if operation == "source-rebound" else [substituted(text, mapping) for text in source.get("history", ())]
            if list(record.get("history", ())) != expected_history:
                errors.append({"record": number, "field": "history"})
        else:
            for field, source_field in (("query", "user"), ("candidate", "assistant")):
                if field in record and record[field] != source[source_field]:
                    errors.append({"record": number, "field": field})
        if "supporting_history" in record and list(record["supporting_history"]) != list(source.get("history", ())):
            errors.append({"record": number, "field": "supporting_history"})
        other = record.get("displaced_index")
        if other is not None:
            if not isinstance(other, int) or isinstance(other, bool) or not 0 <= other < len(pool):
                errors.append({"record": number, "field": "displaced_index"})
                continue
            used.add(other)
            displaced = pool[other]
            expected = list(displaced.get("history", ())) or [displaced["user"], displaced["assistant"]]
            if "counterfactual_history" in record and list(record["counterfactual_history"]) != expected:
                errors.append({"record": number, "field": "counterfactual_history"})
    return {"valid": not errors, "errors": errors, "pool_size": len(pool),
            "pool_recipe": "authored pairs, then plain-sentence identity pairs in document order, then generated rehearsals",
            "pool_data_sha256": digest(json.dumps(pool, sort_keys=True).encode()),
            "referenced_indices": sorted(used), "format_pool_size": len(formats),
            "format_pool_data_sha256": digest(json.dumps(formats, sort_keys=True).encode()),
            "referenced_format_indices": sorted(used_formats)}


def main():
    directory = Path(__file__).parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--fixture", type=Path, default=directory / "confirmation.json")
    parser.add_argument("--exposed", type=Path, default=directory / "user-development.jsonl")
    parser.add_argument("-o", "--output", type=Path, default=directory / "confirmation-preflight-working.json")
    args = parser.parse_args()
    model_data = args.model.read_bytes()
    model = json.loads(model_data)
    fixture_data = args.fixture.read_bytes()
    fixture = json.loads(fixture_data)
    exposed_data = args.exposed.read_bytes() if args.exposed.exists() else b""
    exposed = [json.loads(line) for line in exposed_data.decode().splitlines() if line.strip()]
    policy = model.get("memory") or {}
    pair_rows, rehearsal_rows = model.get("pairs", ()), model.get("rehearsals", ())
    ranking_rows = model.get("ranking_sources", ())
    unit_weights = {key: value for key, value in model.get("ranking", {}).items() if key.startswith("unit/")}
    plain_sentences = [sentence.strip() for row in model.get("documents", ())
                       if Path(row["path"].split(":", 1)[0]).suffix.lower() not in {".json", ".jsonl"}
                       for sentence in re.split(r"(?<=[.!?])\s+|\n+", row["text"]) if sentence.strip()]
    pool = list(pair_rows) + [{"user": sentence, "assistant": sentence, "history": []} for sentence in plain_sentences] + list(rehearsal_rows)
    inputs = {
        "authored_current": {normalized(row["user"]) for row in pair_rows},
        "authored_history": {normalized(text) for row in pair_rows for text in row.get("history", ())},
        "rehearsal_current": {normalized(row["user"]) for row in rehearsal_rows},
        "rehearsal_history": {normalized(text) for row in rehearsal_rows for text in row.get("history", ())},
        "memory_query": {normalized(row["query"]) for row in policy.get("episodes", ())} | {normalized(text) for text in policy.get("probes", ())},
        "memory_history": {normalized(text) for row in policy.get("episodes", ()) for text in row.get("history", ())},
        "ranking_provenance_text": {normalized(text) for text in strings(ranking_rows)},
        "format_demonstration_text": {normalized(text) for text in strings(model.get("grammar_sources", ()))},
        "plain_identity": {normalized(sentence) for row in model.get("documents", ())
                           if Path(row["path"].split(":", 1)[0]).suffix.lower() not in {".json", ".jsonl"}
                           for sentence in re.split(r"(?<=[.!?])\s+|\n+", row["text"]) if sentence.strip()},
        "exposed_user_regression": {normalized(row["user"]) for row in exposed},
    }
    turns = [turn for conversation in fixture["conversations"] for turn in conversation["turns"]]
    collisions = {name: sum(normalized(turn["user"]) in values for turn in turns) for name, values in inputs.items()}
    indices = sorted({index for row in policy.get("episodes", ()) for index in row.get("sources", ())})
    report = {
        "scope": "Static metadata-only preflight; no conversational inference or confirmation response generated.",
        "model_path": str(args.model), "model_sha256": digest(model_data),
        "fixture_sha256": digest(fixture_data), "exposed_user_sha256": digest(exposed_data),
        "authored_pairs": len(pair_rows), "generated_rehearsals": len(rehearsal_rows),
        "rehearsal_operations": dict(Counter(row.get("operation", "unspecified") for row in model.get("rehearsal_sources", ()))),
        "memory_episodes": len(policy.get("episodes", ())),
        "memory_episode_kinds": dict(Counter(row.get("kind", "unspecified") for row in policy.get("episodes", ()))),
        "memory_episode_data_sha256": digest(json.dumps(policy.get("episodes", ()), sort_keys=True).encode()),
        "memory_source_indices_valid": all(0 <= index < len(pair_rows) for index in indices),
        "memory_source_pair_count": len(indices),
        "rank_comparison_records": len(ranking_rows),
        "rank_comparison_operations": dict(Counter(row.get("operation", "unspecified") for row in ranking_rows)),
        "rank_comparison_data_sha256": digest(json.dumps(ranking_rows, sort_keys=True).encode()),
        "rank_source_audit": rank_source_audit(pool, ranking_rows, model.get("grammar_sources", ())),
        "sentence_unit_parameter_count": len(unit_weights),
        "sentence_unit_parameter_sha256": digest(json.dumps(unit_weights, sort_keys=True).encode()),
        "native_format_demonstrations": len(model.get("grammar_sources", ())),
        "native_format_data_sha256": digest(json.dumps(model.get("grammar_sources", ()), sort_keys=True).encode()),
        "learned_grammar_sha256": digest(json.dumps(model.get("grammar"), sort_keys=True).encode()),
        "exposed_user_records": len(exposed), "confirmation_turns": len(turns),
        "exact_input_collisions": collisions, "roots": model.get("roots", ()),
        "evaluation_files_reachable_from_live_roots": any(args.fixture.resolve().is_relative_to(Path(root).resolve()) for root in model.get("roots", ())),
        "ranking_schema": model.get("ranking_schema"), "version": model.get("version"),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return int(any(collisions.values()) or report["evaluation_files_reachable_from_live_roots"] or not report["rank_source_audit"]["valid"])


if __name__ == "__main__":
    raise SystemExit(main())
