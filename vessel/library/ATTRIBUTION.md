# Library

Plain-text extracts for the vessel to read. Each file is one English
Wikipedia article, kept under 64KB so a conversation can open it.
Text is from Wikipedia and is available under the
[Creative Commons Attribution-ShareAlike 4.0 International License](https://creativecommons.org/licenses/by-sa/4.0/).
Retrieved 2026-12-05. Longer articles are the opening of the page,
cut at a sentence.

| File | Article |
| --- | --- |
| `science/physics.txt` | [Physics](https://en.wikipedia.org/wiki/Physics) |
| `science/chemistry.txt` | [Chemistry](https://en.wikipedia.org/wiki/Chemistry) |
| `science/biology.txt` | [Biology](https://en.wikipedia.org/wiki/Biology) |
| `science/astronomy.txt` | [Astronomy](https://en.wikipedia.org/wiki/Astronomy) |
| `science/geology.txt` | [Geology](https://en.wikipedia.org/wiki/Geology) |
| `science/mathematics.txt` | [Mathematics](https://en.wikipedia.org/wiki/Mathematics) |
| `science/evolution.txt` | [Evolution](https://en.wikipedia.org/wiki/Evolution) (opening) |
| `science/atom.txt` | [Atom](https://en.wikipedia.org/wiki/Atom) |
| `science/dna.txt` | [DNA](https://en.wikipedia.org/wiki/DNA) |
| `science/photosynthesis.txt` | [Photosynthesis](https://en.wikipedia.org/wiki/Photosynthesis) |
| `science/plate-tectonics.txt` | [Plate tectonics](https://en.wikipedia.org/wiki/Plate_tectonics) |
| `science/solar-system.txt` | [Solar System](https://en.wikipedia.org/wiki/Solar_System) (opening) |
| `science/climate-change.txt` | [Climate change](https://en.wikipedia.org/wiki/Climate_change) (opening) |
| `science/scientific-method.txt` | [Scientific method](https://en.wikipedia.org/wiki/Scientific_method) (opening) |
| `science/periodic-table.txt` | [Periodic table](https://en.wikipedia.org/wiki/Periodic_table) (opening) |
| `science/gravity.txt` | [Gravity](https://en.wikipedia.org/wiki/Gravity) |
| `science/cell.txt` | [Cell (biology)](https://en.wikipedia.org/wiki/Cell_(biology)) |
| `science/ecosystem.txt` | [Ecosystem](https://en.wikipedia.org/wiki/Ecosystem) |
| `science/quantum-mechanics.txt` | [Quantum mechanics](https://en.wikipedia.org/wiki/Quantum_mechanics) |
| `science/thermodynamics.txt` | [Thermodynamics](https://en.wikipedia.org/wiki/Thermodynamics) |
| `history/history.txt` | [History](https://en.wikipedia.org/wiki/History) |
| `history/ancient-egypt.txt` | [Ancient Egypt](https://en.wikipedia.org/wiki/Ancient_Egypt) (opening) |
| `history/roman-empire.txt` | [Roman Empire](https://en.wikipedia.org/wiki/Roman_Empire) (opening) |
| `history/ancient-greece.txt` | [Ancient Greece](https://en.wikipedia.org/wiki/Ancient_Greece) |
| `history/silk-road.txt` | [Silk Road](https://en.wikipedia.org/wiki/Silk_Road) |
| `history/middle-ages.txt` | [Middle Ages](https://en.wikipedia.org/wiki/Middle_Ages) (opening) |
| `history/renaissance.txt` | [Renaissance](https://en.wikipedia.org/wiki/Renaissance) (opening) |
| `history/industrial-revolution.txt` | [Industrial Revolution](https://en.wikipedia.org/wiki/Industrial_Revolution) (opening) |
| `history/world-war-i.txt` | [World War I](https://en.wikipedia.org/wiki/World_War_I) (opening) |
| `history/world-war-ii.txt` | [World War II](https://en.wikipedia.org/wiki/World_War_II) (opening) |
| `history/printing-press.txt` | [Printing press](https://en.wikipedia.org/wiki/Printing_press) |
| `history/age-of-discovery.txt` | [Age of Discovery](https://en.wikipedia.org/wiki/Age_of_Discovery) (opening) |
| `history/ottoman-empire.txt` | [Ottoman Empire](https://en.wikipedia.org/wiki/Ottoman_Empire) (opening) |
| `history/ming-dynasty.txt` | [Ming dynasty](https://en.wikipedia.org/wiki/Ming_dynasty) (opening) |
| `history/mali-empire.txt` | [Mali Empire](https://en.wikipedia.org/wiki/Mali_Empire) |
| `history/scientific-revolution.txt` | [Scientific Revolution](https://en.wikipedia.org/wiki/Scientific_Revolution) |
| `history/american-revolution.txt` | [American Revolution](https://en.wikipedia.org/wiki/American_Revolution) (opening) |
| `history/french-revolution.txt` | [French Revolution](https://en.wikipedia.org/wiki/French_Revolution) (opening) |
| `history/history-of-science.txt` | [History of science](https://en.wikipedia.org/wiki/History_of_science) (opening) |
| `history/bronze-age.txt` | [Bronze Age](https://en.wikipedia.org/wiki/Bronze_Age) |

## Conversations

`conversations/oasst1.jsonl` is English threads from
[OpenAssistant Conversations (OASST1)](https://huggingface.co/datasets/OpenAssistant/oasst1),
the ready trees released 2023-04-12. Each line is one turn,
`{"user": …, "assistant": …}`, taken along the highest-ranked reply at each
step. 3,670 conversations, 5,403 turns. Other languages in that release were
left out. The dataset card lists the license as Apache 2.0. Retrieved
2026-12-05. See the [paper](https://arxiv.org/abs/2304.07327).
