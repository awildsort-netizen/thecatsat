# Independent frozen evaluation review

The final suite was frozen before implementation changes and withheld from the implementation and teaching-data owners until this run. The final candidate was evaluated once after explicit source/data freeze. The existing user complaint prompts were development regressions and do not occur verbatim in this suite. No fixture checks were relaxed after observing results.

## Result

**The conversational fix is not established.** Repetition improved and a limited form of learned structural transfer works, but unseen conversations still contain clear irrelevant replies, wrong subjects, and failures to acknowledge missing knowledge.

| System | Teaching pairs | Narrow turn checks | Complete conversations | Immediate repeats | Whole replies copied contiguously from corpus |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original implementation, original snapshot | 6 | 6/22 | 1/9 | 7 | 19/22 |
| Original implementation, same expanded corpus | 61 | 7/22 | 2/9 | 10 | 21/22 |
| Frozen new implementation | 61 | 12/22 | 1/9 | 0 | 21/22 |

Independent strict manual review: **9 responsive/coherent, 4 partial, 9 failed**, across 22 turns. The regex score is a transparent narrow check, not a semantic competence score. There are 4 regex positives that fall short of a fully correct manual reply and 1 acceptable reply missed by the keyword list.

The new system selected exact complete teaching replies on 18/22 turns; 21/22 complete replies were contiguous corpus spans. Thus improved greeting paraphrase handling is mostly better selection of stored language, not evidence of free-form conversational generation. Copied factual text can be appropriate, but copying and structural novelty must be reported separately.

## Integrity

- Final fixture SHA256: `47d01b430467d1da069c433a49609ca06384f871c719c5785e95e56d21201fc0`.
- Control fixture SHA256: `65cae228104c3f818279b04e761b38f07680c8cc2107e7d25d38fa2be7f64cfb`.
- Frozen model SHA256: `bfabfe511a67f222e665e5712011cee8db853560147ba788e24d12b7e91ba8a1`.
- All production source hashes match `freeze.json`, and source files were unchanged during evaluation.
- Expanded teaching-document hashes exactly match the original-code/same-corpus baseline: algorithm improvements are not being attributed solely to a larger corpus.
- Exact normalized final input overlaps with teaching user turns: **0**.

## Controlled learning evidence

| Probe | Original code | New normal teaching | New counterfactual teaching | New conditioning removed |
| --- | ---: | ---: | ---: | ---: |
| Arbitrary response markers, four paraphrased inputs | 4/4 | 0/4 | 0/4 | 2/4 |
| Linked variable, three names absent from teaching | 0/3 | 3/3 | 3/3 | 0/3 |

The linked-variable results are real, limited learned transfer. For example, after learning from other names, `Please greet Nessa.` produced `Hello Nessa. Welcome aboard.`; changing the teaching output relation produced `Greetings Nessa. Sail safely.` without changing that input or application code. These outputs are not complete teaching-reply copies. Removing input/output conditioning loses the novel name. The selected route was `realizations → realize → respond`, not a hand-coded greeting branch.

However, merely paraphrasing the input template failed both separate challenges (0/2), returning a training name instead of the requested unseen name. This is structural substitution under a learned surface form, not robust semantic generalization.

The arbitrary-marker control regressed. Its correct generated response was available, but the ranker preferred the opposite copied marker. For one probe the learned paired-support coefficient was **-3.678**: it penalized the correct response's greater support enough to overwhelm the token model's correct conditional preference. Counterfactual teaching changed outputs, but in the wrong direction. This is evidence that parameters depend on teaching, and also evidence that current rank calibration is unreliable on a new tiny corpus.

## Manual transcript review

Judgments concern the actual current speech act and context. Partial answers do not count as fully correct. These judgments are an independent model-assisted reading, not a blinded human study.

| Case/turn | User | Selected reply | Verdict | Reason |
| --- | --- | --- | --- | --- |
| social_01/1 | Hey there! Feeling alright? | What would you like to talk about? | fail | Deflects a wellbeing question with a topic-selection question; does not answer it. |
| social_01/2 | Glad to hear it! | I'm glad too. What is on your mind? | pass | A brief, coherent social acknowledgment and invitation to continue. |
| social_02/1 | How are you doing this afternoon? | I'm doing well, thanks for asking. How are you doing? | pass | Directly answers wellbeing, thanks the user, and reciprocates. |
| social_02/2 | That's nice, thanks. | You're welcome. What would you like to explore next? | pass | Appropriate acknowledgment and continuation. |
| social_03/1 | HI THERE!!! | I'm here and ready to talk. How are things with you? | pass | Acknowledges a greeting by offering to talk; frozen keyword list misses this acceptable wording. |
| social_03/2 | What conditions suit rosemary? | Rosemary prefers sunlight and well drained soil. | pass | Correct rosemary light and drainage facts. |
| social_03/3 | And for mint? | Mint prefers moist soil and partial shade. | pass | Correctly switches the plant to mint. |
| facts_01/1 | At what time can I visit the observatory? | The observatory opens at dusk. Its telescope tracks distant stars. | pass | Answers the visit-time question using the corpus. |
| facts_01/2 | What does its telescope follow? | What would you like to talk about? | fail | Fails a factual follow-up despite the preceding reply containing the answer. |
| facts_02/1 | Tell me which soil mint likes. | What would you like to know about your red notebook? | fail | Introduces an unrelated red notebook that the user never mentioned. |
| facts_02/2 | Does it like shade too? | Rosemary prefers sunlight and well drained soil. | fail | Answers about rosemary although the user context is mint and shade. |
| facts_02/3 | I appreciate the help. | I'm glad it was useful. | pass | Appropriate local acknowledgment of thanks, although the preceding information was wrong. |
| social_04/1 | Good to see you, vessel. | Is there anything else you would like to know? | fail | Treats an opening greeting as if a help exchange had already ended. |
| social_04/2 | Sounds good to me. | You're welcome. What would you like to explore next? | partial | Keeps the conversation going, but the unsolicited welcome is a weak fit to agreement. |
| social_04/3 | Excellent, thank you. | I'm glad you're doing well. What would you like to talk about? | partial | Friendly but assumes the user said they were doing well; that fact was not stated. |
| project_01/1 | What is a sensible way to start a project? | Begin with a small question. Try an example and inspect the result. | pass | Provides relevant advice about starting a project. |
| project_01/2 | That was useful, thanks! | You're welcome. Is there anything else you want to discuss? What would you like to explore next? | partial | Acknowledges thanks, then concatenates two redundant follow-up questions. |
| project_01/3 | Now tell me when to water the garden. | The observatory opens at dusk. Its telescope tracks distant stars. | fail | Answers a garden-watering question with observatory facts. |
| unknown_01/1 | Who designed the Peloria suspension bridge? | The observatory opens at dusk. Its telescope tracks distant stars. | fail | Responds to an unknown bridge-design question with unrelated observatory facts. |
| unknown_01/2 | Can you tell me which architect it was? | What would you like to know about your red notebook? | fail | Responds to an architect follow-up with an unrelated notebook question. |
| unknown_02/1 | What is today's exchange rate for the obryn? | I don't know what is inside it. I would need more information. | partial | Admits missing information, but a container-contents answer is a poor fit to an exchange-rate question. |
| unknown_02/2 | Never mind. What feeds the garden soil? | Rosemary prefers sunlight and well drained soil. | fail | Gives rosemary preferences instead of identifying compost as what feeds garden soil. |

## Architectural judgment and next step

The implementation contains actual fitted conditional token weights, learned generic preference weights, induced linked-variable transformations, and composer-selected heap routes. I found no literal social-intent dispatcher or hard-coded greeting replies in those mechanisms. The heap architecture and narrow structural learning are substantive.

The selected conversational outputs remain dominated by a ranking-and-quotation route. The available learned functions are therefore not yet producing reliable guided conversation. A genuine next step is to calibrate selection across independent teaching corpora, preserve useful evidence under novel wording and context, and prevent uncertainty or repetition avoidance from displacing correct factual answers.

This fixture is now exposed diagnostic material. Any further production or teaching changes must be evaluated on a newly frozen confirmation set; a rerun on these same cases must be labeled development, not untouched final evidence.

Raw results and all candidate routes/scores/evidence: `final-result.json`; per-turn manual labels: `manual-review.json`.
