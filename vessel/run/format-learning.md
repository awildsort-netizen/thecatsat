# Learning format conventions: independent third-format check

The implementation was written and tested on two conventions before this third convention was chosen. The learner received only the following 16 shallow text/native-value examples; all held-out nesting and its keys/values are new. No JSON parser or existing supplied JSON grammar was used.

| Teaching text | Native target |
| --- | --- |
| `@<elm>@` | `'elm'` |
| `@<pine>@` | `'pine'` |
| `@<low cloud>@` | `'low cloud'` |
| `n(5)` | `5` |
| `n(-11)` | `-11` |
| `ON` | `True` |
| `OFF` | `False` |
| `EMPTY` | `None` |
| `L{}L` | `[]` |
| `L{n(5)}L` | `[5]` |
| `L{n(5) / n(-11)}L` | `[5, -11]` |
| `L{@<elm>@ / ON / EMPTY}L` | `['elm', True, None]` |
| `M[]M` | `{}` |
| `M[@<elm>@ == n(5)]M` | `{'elm': 5}` |
| `M[@<elm>@ == n(5) & @<pine>@ == n(-11)]M` | `{'elm': 5, 'pine': -11}` |
| `M[@<pine>@ == OFF]M` | `{'pine': False}` |

Learned productions and support indices:

```python
{'string': {'prefix': '@<', 'suffix': '>@'},
 'integer': {'prefix': 'n(', 'suffix': ')'},
 'sequence': {'prefix': 'L{', 'separator': ' / ', 'suffix': '}L'},
 'mapping': {'prefix': 'M[',
             'separator': ' & ',
             'key_separator': ' == ',
             'suffix': ']M'},
 'literals': ({'source': 'ON', 'value': True},
              {'source': 'OFF', 'value': False},
              {'source': 'EMPTY', 'value': None}),
 'evidence': ({'production': 'literal:True', 'examples': (5,)},
              {'production': 'literal:False', 'examples': (6,)},
              {'production': 'literal:None', 'examples': (7,)},
              {'production': 'string', 'examples': (0, 1, 2)},
              {'production': 'integer', 'examples': (3, 4)},
              {'production': 'sequence', 'examples': (8, 9, 10, 11)},
              {'production': 'mapping', 'examples': (12, 13, 14, 15)})}
```

Unseen input:

```text
M[@<crater>@ == L{M[@<north>@ == n(-73) & @<flag>@ == ON]M / L{}L / EMPTY}L & @<parcel>@ == M[@<label>@ == @<amber star>@ & @<count>@ == n(908)]M]M
```

Actual result:

```python
{'crater': [{'north': -73, 'flag': True}, [], None],
 'parcel': {'label': 'amber star', 'count': 908}}
```

Exact recursive value/type checks passed, including bool versus int. Search events: `{'add': 545, 'move': 93, 'neighborhood': 438, 'reject': 320, 'missing': 5, 'apply': 91, 'reenter': 74, 'stop': 1}`. These count all explored events, not only selected ancestry.

The learned conventions cover string/integer affixes, list/map boundaries, separators and true/false/null spellings. Native structural types and a recursive delimited-collection hypothesis family are supplied. This is restricted format-convention induction, not unrestricted grammar or algorithm discovery. Escapes, floats, arbitrary whitespace and strings containing delimiters are outside this experiment; the richer supplied JSON automaton is separate. Neither experiment is automatically used by conversational chat.

## Actual permitted JSON-shaped file with separately learned conventions

The same unchanged learner was separately fitted to sixteen shallow JSON-shaped examples (`teaching(FIRST)` in `tests/test_formatlearn.py`). This uses a different learned Grammar from the third convention above. A fresh temporary root then contained `meteor.observation`:

```json
{"meteor":[{"visible":true,"count":-17},null],"station":"new ridge","empty":[]}
```

Initial heap: `World`, `Compass("meteor")` and that learned `Grammar` only. No source text, FileRegion, parser State or expected result was supplied. The requested type was `Native`. The selected result was:

```python
{'meteor': [{'visible': True, 'count': -17}, None], 'station': 'new ridge', 'empty': []}
```

The file observation read 79 bytes; learned prefix text probability was 0.972617 with `utf-8`. Limits: 2048 file bytes, 16-object horizon, one-candidate reading beam, 8192 applications and 32 grammar frames. Successful applications: 86; re-entry events: 64. These include explored alternatives.

Observed trail: `root:<temporary permitted root>` → `visit:.` → `discovered:meteor.observation` → `choose:meteor.observation` → `read:meteor.observation`.

The tiny formatfile capability turns an observed DocumentView into a formatflow.State. It supplies no grammar, opens no files and imports no JSON automaton. World discovery, learned text recognition, learned format rules and generic native-value interactions compose into this result.

The unchanged third-format fixtures and this actual-file result were revalidated after conservative ambiguity-admission guards were added. Primitive literal/integer collisions are now rejected as ambiguous. Digit-leading integer suffixes and unbounded digit-adjacent collection separators/closers are outside this reader family and rejected at fitting. No final conversational claim follows from these parser results.

Source hashes:

- `formatlearn.py`: `58fcee87e68aea9927d39eab00b171e461b8c8a5043050c36801dd4bc19a180b`
- `formatflow.py`: `ac56c6f8b5a81b61ca058c5ab41035bf601c07c383054ab23310f53cbd1b27a8`
- `formatfile.py`: `4be828f5273290c367701ad32c91d80d38ff9f1b958e9ee571475408bd02dfdc`
- `compose.py`: `226a4ebbf5716ccdef0cdc4721312195409c4d1af09f908de98d1201e2ec8d47`
- `heap.py`: `73850423f7a85334d0a2eefc7acc4328cc646857bc9d150be862d6be68973cb7`
- `world.py`: `958eedf7eefa6a8c0dbf30673bab901ed7e4f78477530044c58711c5c5b6ddc6`
- `recognize.py`: `45a601ca252905f1fd26b1ed0ab848c1d5023b2a215f18eecefacd34f05c5718`
