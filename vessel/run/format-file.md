# Reading an actual JSON-shaped file with learned conventions

This is an earlier record. The [current combined proof](format-learning.md)
revalidates the same file after the learner's ambiguity-admission checks and
records current source fingerprints. The fingerprints below preserve this
earlier run.

This isolated run uses the format-convention learner, not the supplied JSON automaton. The runtime path imports no JSON parser or JSON library. Native examples reveal the supported type family; sixteen shallow demonstrations teach all textual conventions.

## Learned conventions

```python
{'string': {'prefix': '"', 'suffix': '"'},
 'integer': {'prefix': '', 'suffix': ''},
 'sequence': {'prefix': '[', 'separator': ',', 'suffix': ']'},
 'mapping': {'prefix': '{', 'separator': ',', 'key_separator': ':', 'suffix': '}'},
 'literals': ({'source': 'true', 'value': True},
              {'source': 'false', 'value': False},
              {'source': 'null', 'value': None}),
 'evidence': ({'production': 'literal:True', 'examples': (5,)},
              {'production': 'literal:False', 'examples': (6,)},
              {'production': 'literal:None', 'examples': (7,)},
              {'production': 'string', 'examples': (0, 1, 2)},
              {'production': 'integer', 'examples': (3, 4)},
              {'production': 'sequence', 'examples': (8, 9, 10, 11)},
              {'production': 'mapping', 'examples': (12, 13, 14, 15)})}
```

The grammar retains delimiter rules and supporting example indices. The teaching leaf strings and integers are not an answer table in the runtime grammar. Teaching containers were flat; the file below introduces mixed nesting, new keys, a new string value and a new negative integer.

## Actual file and initial situation

A temporary permitted root contained `meteor.observation`, an unfamiliar suffix. The initial heap supplied only `World`, `Compass("meteor")` and the learned `Grammar`. It supplied no source text, `FileRegion`, parser `State` or expected native result. The composer was asked for `Native`.

```json
{"meteor":[{"visible":true,"count":-17},null],"station":"new ridge","empty":[]}
```

Limits: 2048 file bytes, 16-object horizon, one-candidate reading beam, 8192 applications, and the learned-format reader's separate 32-frame nesting bound. Directory observation and text recognition remain bounded world capabilities.

## Actual result

```python
{'meteor': [{'visible': True, 'count': -17}, None], 'station': 'new ridge', 'empty': []}
```

The visited document read 79 bytes and its learned byte recognizer assigned text probability 0.972617 with `utf-8` interpretation.

The trace recorded **86 successful applications** and **64 re-entry events**, covering all explored applications in this run.

| Capability | Successful applications |
| --- | ---: |
| `browse` | 1 |
| `child_file` | 1 |
| `document` | 1 |
| `enter` | 1 |
| `finish` | 1 |
| `integer` | 1 |
| `key_separator` | 5 |
| `literal` | 2 |
| `mapping_close` | 2 |
| `mapping_item` | 5 |
| `mapping_open` | 2 |
| `mapping_separator` | 3 |
| `recognizer` | 1 |
| `root_value` | 1 |
| `sequence_close` | 2 |
| `sequence_item` | 2 |
| `sequence_open` | 2 |
| `sequence_separator` | 1 |
| `state` | 1 |
| `string_character` | 39 |
| `string_end` | 1 |
| `string_key` | 5 |
| `string_open` | 6 |

## What this establishes

One composition discovered a permitted file, recognized its text, used a tiny `DocumentView → State` capability, and reached a native nested result by applying format-neutral grammar operations parameterized by learned conventions. The bridge opens no file and supplies no syntax rules.

The experiment learns delimiters, separators, quotation and primitive spellings within an authored recursive delimited-collection family. It does not infer that structural family or arbitrary grammar machinery. Safe unescaped strings, canonical decimal integers, fixed demonstrated whitespace and lexically separable boundaries are the tested scope. Escapes, floats and some digit-adjacent or non-injective conventions remain unsupported. General conversation competence is a separate, unfinished goal.

## Source fingerprints

| File | SHA-256 |
| --- | --- |
| `vessel/formatlearn.py` | `7b82208d34adce23345c1a0e57df7b547011a60306ec874f99ddce40c0d35f67` |
| `vessel/formatflow.py` | `ac56c6f8b5a81b61ca058c5ab41035bf601c07c383054ab23310f53cbd1b27a8` |
| `vessel/formatfile.py` | `4be828f5273290c367701ad32c91d80d38ff9f1b958e9ee571475408bd02dfdc` |
| `vessel/world.py` | `958eedf7eefa6a8c0dbf30673bab901ed7e4f78477530044c58711c5c5b6ddc6` |
| `vessel/recognize.py` | `45a601ca252905f1fd26b1ed0ab848c1d5023b2a215f18eecefacd34f05c5718` |
| `vessel/compose.py` | `226a4ebbf5716ccdef0cdc4721312195409c4d1af09f908de98d1201e2ec8d47` |
| `vessel/heap.py` | `73850423f7a85334d0a2eefc7acc4328cc646857bc9d150be862d6be68973cb7` |
