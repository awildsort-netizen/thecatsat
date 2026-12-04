# Composed JSON reading: recorded example

This records a fresh, bounded file containing mixed nested JSON. The source was not one of the numeric teaching examples. The parsing path imports no JSON library; the grammar atoms are authored.

## File and requested outcome

A temporary permitted root contained one unfamiliar-suffix file, `meteor.observation`. The initial heap supplied `World` and `Compass("meteor")`, with no `State`, `FileRegion`, file text, or parsed answer supplied. The composer was asked for `ParsedJSON`.

```json
{"station":"Lumen Ridge","weather":{"sky":"clear","temperature":-4.25,"wind":{"speed":12,"gusts":[8,11,15]}},"meteors":[{"time":"23:14","trail":"\u03bb-east","visible":true},null],"notes":"cold\nquiet","empty":[]}
```

Limits for this run: 213 source characters, 4096 file bytes, 916 derivation depth, 8192 applications, a 16-object candidate horizon, and a one-candidate reading beam after numeric example replay. The grammar separately limits nesting to 64 frames.

## Actual parsed value

```python
{'station': 'Lumen Ridge',
 'weather': {'sky': 'clear',
             'temperature': -4.25,
             'wind': {'speed': 12, 'gusts': [8, 11, 15]}},
 'meteors': [{'time': '23:14', 'trail': 'λ-east', 'visible': True}, None],
 'notes': 'cold\nquiet',
 'empty': []}
```

The file observation read 213 bytes. The learned byte recognizer assigned text probability 0.972617 and selected `utf-8`. This is prefix evidence followed by full bounded decoding, not a filename extension rule.

Observed provenance:

- `root:<temporary permitted root>`
- `visit:.`
- `discovered:meteor.observation`
- `choose:meteor.observation`
- `read:meteor.observation`

## Actual composition activity

The search recorded **224 successful applications** and **198 re-entry events**. These counts cover explored applications in this run, including alternatives; they are not a claim that every explored application belongs to the selected ancestry.

| Capability | Successful applications |
| --- | ---: |
| `array_close` | 3 |
| `array_item` | 5 |
| `array_open` | 3 |
| `array_separator` | 3 |
| `browse` | 1 |
| `child_file` | 1 |
| `colon` | 13 |
| `document` | 1 |
| `enter` | 1 |
| `finish` | 1 |
| `floating` | 5 |
| `integer` | 4 |
| `null` | 1 |
| `object_close` | 4 |
| `object_member` | 13 |
| `object_open` | 4 |
| `object_separator` | 9 |
| `recognizer` | 1 |
| `root_value` | 1 |
| `state` | 1 |
| `string_character` | 110 |
| `string_end` | 5 |
| `string_escape` | 1 |
| `string_key` | 13 |
| `string_open` | 18 |
| `string_unicode` | 1 |
| `true` | 1 |

The outcome was reached through metadata observation, learned text recognition, a `DocumentView`-to-`State` capability, guarded grammar atoms, changed cursors/frames, and `finish`. No central parsing step chooses a syntax branch or recursively invokes the parser. The composer supplies application scheduling and re-entry; the supplied guards encode which grammar interactions are legal.

## Numeric teaching intervention

The code and unseen input `19` were fixed. One executable observation on input `7` was changed:

| Teaching output type | Result on `19` | Result type |
| --- | --- | --- |
| `int` | `19` | `int` |
| `float` | `19.0` | `float` |

This is learned preference between two compatible numeric interpretations. It does not teach quotation rules, container syntax, Unicode rules, or the JSON grammar.

## Scope and limits

Authored mechanisms include the JSON number regex, literal words, delimiters, string escapes and Unicode handling, frame/expectation states, aggregation semantics, resource limits, and available functions. The composer discovers a viable trajectory through that supplied parsing machine. It does not infer JSON syntax or synthesize the parser algorithm from arbitrary examples.

The prototype supports bounded source strings, nested arrays/objects, escapes, Unicode, booleans, null and finite numbers. Duplicate object keys retain the last value. Non-finite numbers, overly deep/large input, invalid syntax and exhausted budgets are rejected. Production persistence and training JSON loaders remain separate and unchanged by this experiment.

## Source fingerprints

| File | SHA-256 |
| --- | --- |
| `vessel/jsonlang.py` | `362829f4591d115f56a78b7cb55d22014e4e2abd0a7efa0b34436f1495e56792` |
| `vessel/jsonread.py` | `490459f3c7cfc29185c397d843a9aab3f308e19978818a72abe0226e1bf6a191` |
| `vessel/jsonfile.py` | `5de1107ca58355da523a9679649b0ccd79f3b187a63df31c4160e00448dbb893` |
| `vessel/compose.py` | `226a4ebbf5716ccdef0cdc4721312195409c4d1af09f908de98d1201e2ec8d47` |
| `vessel/heap.py` | `73850423f7a85334d0a2eefc7acc4328cc646857bc9d150be862d6be68973cb7` |
| `vessel/world.py` | `958eedf7eefa6a8c0dbf30673bab901ed7e4f78477530044c58711c5c5b6ddc6` |
| `vessel/recognize.py` | `45a601ca252905f1fd26b1ed0ab848c1d5023b2a215f18eecefacd34f05c5718` |
