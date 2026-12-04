"""Collection results open local compositions without domain-specific wiring."""
import unittest

from vessel import Composer, Heap
from vessel.tests.test_compose import module


class CollectionCompositionTests(unittest.TestCase):
    def test_directory_like_functions_reenter_and_reach_a_hidden_leaf(self):
        library = module('''
@dataclass(frozen=True)
class Branch:
    path: str
@dataclass(frozen=True)
class Leaf:
    path: str
@dataclass(frozen=True)
class Result:
    text: str
VISITS = []
def branches(branch: Branch) -> tuple[Branch, ...]:
    VISITS.append(branch.path)
    children = {"root": ("decoy", "near"), "near": ("deep",)}
    return tuple(Branch(path) for path in children.get(branch.path, ()))
def leaves(branch: Branch) -> list[Leaf]:
    return [Leaf("beacon")] if branch.path == "deep" else []
def finish(leaf: Leaf) -> Result:
    assert leaf.path == "beacon"
    return Result("found " + leaf.path)
''')
        search = Composer(library, width=1, horizon=8, max_depth=12).explore(library.finish,
                    {"branch": library.Branch("root")}, stop=lambda _: True)
        self.assertEqual(search.choose().value.text, "found beacon")
        self.assertIn("deep", library.VISITS)
        self.assertTrue(any(event["kind"] == "reenter" for event in search.events))
        self.assertTrue(any(event["kind"] == "project" for event in search.events))

    def test_reversing_a_local_collection_changes_the_explored_path(self):
        library = module('''
@dataclass(frozen=True)
class Branch:
    path: str
@dataclass(frozen=True)
class Leaf:
    path: str
ORDER = ("left", "right")
def branches(branch: Branch) -> list[Branch]:
    return [Branch(path) for path in ORDER] if branch.path == "root" else []
def leaves(branch: Branch) -> tuple[Leaf, ...]:
    return () if branch.path == "root" else (Leaf(branch.path),)
def finish(leaf: Leaf) -> bytes:
    return leaf.path.encode()
''')
        engine = Composer(library, width=1, horizon=8, max_depth=10)
        first = engine.solve(library.finish, {"branch": library.Branch("root")}, stop=lambda _: True)
        library.ORDER = tuple(reversed(library.ORDER))
        second = engine.solve(library.finish, {"branch": library.Branch("root")}, stop=lambda _: True)
        self.assertNotEqual(first, second)
        self.assertEqual({first, second}, {b"left", b"right"})

    def test_collection_provider_prevents_fabricated_element_constructor(self):
        library = module('''
@dataclass(frozen=True)
class Item:
    label: str
def items(seed: str) -> tuple[Item, ...]:
    return (Item("derived"),)
def finish(item: Item) -> str:
    return item.label
''')
        search = Composer(library, width=1).explore(library.finish, {"seed": "unrelated"}, stop=lambda _: True)
        self.assertEqual(search.choose().value, "derived")
        self.assertFalse(any(event["kind"] == "apply" and event["function"] == "Item" for event in search.events))

    def test_unrequested_collection_fields_remain_unopened(self):
        library = module('''
@dataclass(frozen=True)
class Item:
    value: int
@dataclass(frozen=True)
class Ledger:
    items: list[Item]
''')
        class Unopened(list):
            def __iter__(self):
                raise AssertionError("Do not iterate an unrequested collection")
            def __repr__(self):
                raise AssertionError("Do not eagerly render collection contents")
        medium = Heap()
        medium.provide("ledger", library.Ledger(Unopened([library.Item(index) for index in range(10000)])))
        self.assertFalse(any(isinstance(node.value, library.Item) for node in medium.nodes))

    def test_projection_is_paged_typed_and_preserves_identity_and_causality(self):
        library = module('''
@dataclass(frozen=True)
class Item:
    value: int
''')
        objects = [library.Item(index) for index in range(100)]
        medium = Heap()
        collection = medium.add("items", objects, annotation=list[library.Item])
        self.assertEqual(len(medium.nodes), 1)
        projected = medium.project_near(library.Item, "item", "", limit=3)
        self.assertEqual(len(projected), 3)
        for index, object in zip(projected, objects):
            self.assertIs(medium.nodes[index].value, object)
            self.assertIn(collection.index, medium.nodes[index].parents)
        self.assertEqual(sum(isinstance(n.value, library.Item) for n in medium.nodes), 3)
        medium.update(collection, [library.Item(999)])
        self.assertTrue(all(not medium.nodes[index].active for index in projected))
        fresh = medium.project_near(library.Item, "item", "", limit=3)
        self.assertEqual([medium.nodes[index].value.value for index in fresh], [999])

    def test_large_returned_collection_observation_stays_within_local_prefix(self):
        library = module('''
@dataclass(frozen=True)
class Item:
    value: int
def items() -> list[Item]:
    return DATA
''')
        class Counted(list):
            reads = []
            def __iter__(self):
                raise AssertionError("No full collection validation")
            def __repr__(self):
                raise AssertionError("No full collection rendering")
            def __getitem__(self, index):
                self.reads.append(index)
                return super().__getitem__(index)
        library.DATA = Counted([library.Item(index) for index in range(10000)])
        search = Composer(library, width=1, horizon=4, max_calls=2).explore(library.Item, stop=lambda _: True)
        self.assertIsInstance(search.choose().value, library.Item)
        self.assertLessEqual(len(set(library.DATA.reads)), 4)
        self.assertLessEqual(len(library.DATA.reads), 8)
        self.assertLessEqual(sum(isinstance(node.value, library.Item) for node in search.nodes), 4)

    def test_spent_high_score_interaction_does_not_starve_a_viable_neighbor(self):
        library = module('''
def finish(number: int) -> str:
    assert number == 9, "this value cannot finish"
    return "finished"
''')
        search = Composer(library, width=1, horizon=4, max_depth=8).explore(library.finish,
                    {"number": 1, "other": 9}, stop=lambda _: True)
        self.assertEqual(search.choose().value, "finished")
        self.assertTrue(any(event["kind"] == "reject" for event in search.events))

    def test_returned_dataclass_collection_field_supplies_a_consumer(self):
        library = module('''
@dataclass(frozen=True)
class Item:
    text: str
@dataclass(frozen=True)
class Page:
    items: tuple[Item, ...]
def page(seed: bytes) -> Page:
    return Page((Item(seed.decode()),))
def finish(item: Item) -> str:
    return item.text
''')
        self.assertEqual(Composer(library, width=1).solve(library.finish, {"seed": b"through a field"}, stop=lambda _: True), "through a field")

    def test_supplied_object_does_not_open_unused_constructor_dependencies(self):
        library = module('''
@dataclass(frozen=True)
class Request:
    text: str
@dataclass(frozen=True)
class Elsewhere:
    text: str
CALLS = []
def unrelated(seed: str) -> Elsewhere:
    CALLS.append(seed)
    return Elsewhere(seed)
def finish(request: Request) -> bytes:
    return request.text.encode()
''')
        result = Composer(library).solve(library.finish, {"request": library.Request("provided")})
        self.assertEqual(result, b"provided")
        self.assertEqual(library.CALLS, [])

    def test_a_mixed_tuple_does_not_discard_other_typed_affordances(self):
        library = module('''
@dataclass(frozen=True)
class Left:
    label: str
@dataclass(frozen=True)
class Right:
    label: str
''')
        left, right = library.Left("left"), library.Right("right")
        medium = Heap()
        medium.add("pair", (left, right), annotation=tuple[library.Left, library.Right])
        medium.project_near(library.Right, "right", "", limit=1)
        projected = medium.project_near(library.Right, "right", "", limit=1)
        self.assertTrue(any(medium.nodes[index].value is right for index in projected))
        nearby, _ = medium.nearby(library.Left, "left", "", limit=4)
        self.assertTrue(any(medium.nodes[index].value is left for index in nearby))

    def test_union_collection_return_is_an_ordinary_provider(self):
        library = module('''
@dataclass(frozen=True)
class Item:
    text: str
def items() -> list[Item] | None:
    return [Item("optional collection")]
def finish(item: Item) -> str:
    return item.text
''')
        self.assertEqual(Composer(library, width=1).solve(library.finish, stop=lambda _: True), "optional collection")

    def test_optional_role_does_not_open_every_collection_containing_absence(self):
        library = module('''
class Helper:
    pass
@dataclass(frozen=True)
class Cell:
    text: str
    note: str | None = None
@dataclass(frozen=True)
class Ledger:
    cells: tuple[Cell, ...]
def finish(seed: bytes, helper: Helper | None = None) -> str:
    return seed.decode()
''')
        search = Composer(library, width=1, horizon=4).explore(library.finish,
            {"seed": b"done", "ledger": library.Ledger(tuple(library.Cell(str(i)) for i in range(100)))})
        self.assertEqual(search.choose().value, "done")
        self.assertFalse(any(isinstance(node.value, library.Cell) for node in search.nodes))

    def test_other_collection_types_keep_their_own_progress_budget(self):
        library = module('''
@dataclass(frozen=True)
class Record:
    number: int
@dataclass(frozen=True)
class Cache:
    records: tuple[Record, ...]
@dataclass(frozen=True)
class Branch:
    number: int
@dataclass(frozen=True)
class Leaf:
    label: str
@dataclass(frozen=True)
class Probe:
    ready: bool
def branches(branch: Branch) -> tuple[Branch, ...]:
    return tuple(Branch(number) for number in range(1, 13)) if branch.number == 0 else ()
def leaves(branch: Branch) -> tuple[Leaf, ...]:
    return (Leaf("reachable"),) if branch.number == 12 else ()
def probe(record: Record) -> Probe:
    return Probe(True)
def finish(leaf: Leaf, probe: Probe) -> str:
    assert probe.ready
    return leaf.label
''')
        search = Composer(library, width=1, horizon=4, max_depth=16).explore(library.finish,
            {"cache": library.Cache(tuple(library.Record(index) for index in range(200))),
             "branch": library.Branch(0)}, stop=lambda _: True)
        self.assertEqual(search.choose().value, "reachable")
        self.assertLess(sum(isinstance(node.value, library.Record) for node in search.nodes), 200)
        self.assertTrue(any(event["kind"] == "projection_horizon" for event in search.events))


if __name__ == "__main__":
    unittest.main()
