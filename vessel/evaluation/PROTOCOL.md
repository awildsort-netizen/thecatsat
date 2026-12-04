# Behavioral evaluation protocol

Teaching, development, and final evaluation have different roles.

- `samples/conversations.jsonl`, `samples/dialogue.jsonl`, and `samples/garden.txt`
  are teaching material. The dialogue addition has 55 records, including six
  with explicit alternating user/assistant history. These are hand-authored
  examples, not hand-authored application intent rules.
- `evaluation/development.json` has 14 turns in nine conversations. It uses
  different wordings and novel variable values; two current-turn follow-up
  strings deliberately recur with new histories and require new bindings.
  It is available for debugging and design iteration, so its score is a
  development result.
- An independent evaluation owner creates and freezes the final conversation
  fixtures before implementation changes. The implementation and teaching-data
  owners do not inspect those fixtures before code/data freeze. The final report
  records the fixture hash, raw outputs, and failures. A final failure cannot be
  fixed and then reported on the same fixture as a fresh held-out success.

The teaching data includes ordinary social exchanges, acknowledgments, feelings,
topic changes, uncertainty, and closings. Several groups contain three distinct
examples of the same input/output structure with correlated variable values:
activities, learning subjects, projects, possessions, and found objects. Two
follow-up questions occur with different histories and require different echoed
values. This permits a general learning algorithm to discover variable binding
and history dependence without naming these conversational cases in code.

The reported user inputs `Hello, how are you?` and `Okay that's great` are not
teaching records. The exact failure can be a regression probe, but it cannot be
counted as an unseen final conversation after the developer has seen it.

Regex assertions are transparent, narrow behavioral checks. A response passing
them may still be awkward or unhelpful. Record the entire conversation for
manual review; do not equate a passing regex score with general conversational
competence. Exact teaching-reply copies, contiguous corpus copies, newly
realized outputs, selected function routes, and repeated replies must be
reported separately. Successful novel variable substitution is stronger than
selecting a stored reply for a differently worded greeting, but it is still a
limited form of structural transfer.

Counterfactual teaching controls must keep application code and evaluation
inputs fixed while changing which outputs the teaching examples support.
Removing or shuffling input/output pairings should also be tested. These
controls distinguish learning the supplied relation from a fixed conversational
response policy, prompt word overlap, and answer retrieval alone.

Conversation preference replay uses the already-ingested teaching objects with
live roots disabled in its temporary model situation. The returned snapshot
retains the configured roots. Replaying a dialogue lesson therefore does not
re-read the filesystem or acquire unlabelled source material for that lesson.
Actual file discovery is verified separately through the ordinary chat API/CLI,
with temporary permitted roots and winner ancestry. Generated source comparisons
and native format projection lessons must retain their source pools, operations
and expected-value provenance separately from authored conversation counts.

The architecture audit in `AUDIT.md` records authored algorithms/features and
learned parameters/patterns separately. Neither that audit nor this protocol
asserts a final evaluation result. If final failures motivate a change, freeze a
new evaluation set before making a new held-out claim.
