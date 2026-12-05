# Observational fixed point

Verdict: **stable**.

Two cycles reabsorbed the same marked source. Observations are
compared as semantic records. Routes and heap identities are traces,
kept beside the record, and are not required to match.

## Normal form

- Templates: ['Hello {name}']
- Held-out render: 'Hello Joel' (passed: True)
- Indexed: ['lesson.py']
- Unmarked, not indexed: ['held.py']
- Credit entries: 20
- Marked-test structure is an AST dump. Whitespace is not part of it.
- `{left|right}` is a retained slot when two names share one value. The experiment does not pick one.

## Cycles

- Cycle 1: reabsorbed ['Hello Ada'], held 'Hello Joel', templates 1, seen ['template:Hello {name}'], snapshot warm True / cold True, form recorded.
  - reabsorb: called lessons_of -> open_lesson -> render -> inks -> fill -> speak -> start_json; winner render; ancestry string <- template <- template <- ink <- lesson <- document
  - held-out: called render -> fill -> speak; winner render; ancestry string <- template <- template <- ink
  - snapshot: {"held":"Hello Joel","indexed":["lesson.py"],"passed":true,"templates":["Hello {name}"],"unmarked":["held.py"]}
- Cycle 2: reabsorbed ['Hello Ada'], held 'Hello Joel', templates 1, seen ['template:Hello {name}'], snapshot warm True / cold True, form unchanged.
  - reabsorb: called lessons_of -> open_lesson -> render -> inks -> fill -> speak -> start_json; winner render; ancestry string <- template <- template <- ink <- lesson <- document
  - held-out: called render -> fill -> speak; winner render; ancestry string <- template <- template <- ink
  - snapshot: {"held":"Hello Joel","indexed":["lesson.py"],"passed":true,"templates":["Hello {name}"],"unmarked":["held.py"]}

## Dynamics that did not fire

- Oscillation period: None. A later run whose form returns to an earlier one is reported as that period, and both forms are kept.
- Reproduction: None. A text that gains one copy of itself each cycle would be a self-reproducing fixed point, not a duplicate to delete.
- Departures: none. A name absent because the source no longer contains it is not-reabsorbed. A name absent while its source remains is removed-by-rewrite.

## Claims

- source_reabsorption: True
- template_transfer: True
- snapshot_round_trip: True
- warm_reconstruction: True
- cold_bootstrap: False
- composer_self_hosting: False

## Trusted, and not claimed

- Trusted: the AST cutter that finds @train and punches slots
- Trusted: the reference fill that states the expected held-out string
- Trusted: host file I/O
- Trusted: stdlib json, used only to compare observations outside the route
- Not claimed: cold bootstrap of the vessel from the snapshot
- Not claimed: the composer hosting its own cutter or grammar

The snapshot is the templates, the held-out render, and the index. Credit and the AST form are compared in memory; writing them out would only repeat the same record in a larger shape. The snapshot is read back warm (with this cycle's credit) and cold (with none). That is a round trip of the record. It is not a cold start of the vessel, and the cutter that cut the lesson is still trusted code.
