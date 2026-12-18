import unittest

from tutor_agent import PERMISSION, build_workflow, solve


class FakeIndex:
    def __init__(self):
        self.queries = []
        self.sync_calls = 0

    def sync(self):
        self.sync_calls += 1

    def search(self, query):
        self.queries.append(query)
        if query == "merge intervals":
            return [{"title": "Merge Intervals", "source": "notes/merge.md", "excerpt": "Sort and merge."}]
        return []


class TutorWorkflowTests(unittest.TestCase):
    def test_search_then_returns_answer_with_source(self):
        index = FakeIndex()
        replies = iter([
            {"action": "search", "query": "merge intervals"},
            {
                "action": "answer",
                "answer": "Use a sweep.",
                "sources": [0],
                "topic": "Sorting",
            },
        ])
        result = solve(
            "combine ranges",
            index=index,
            model=lambda _system, _payload: next(replies),
        )

        self.assertEqual(result["kind"], "answer")
        self.assertEqual(result["sources"], ["Merge Intervals · notes/merge.md"])
        self.assertEqual(index.queries, ["combine ranges", "merge intervals"])

    def test_invalid_citation_returns_permission(self):
        index = FakeIndex()
        result = solve(
            "unknown",
            index=index,
            model=lambda _system, _payload: {
                "action": "answer",
                "answer": "Unsupported by notes.",
                "sources": [0],
            },
        )

        self.assertEqual(result, PERMISSION)

    def test_search_budget_stops_after_two_extra_searches(self):
        index = FakeIndex()
        replies = iter([
            {"action": "search", "query": "first"},
            {"action": "search", "query": "second"},
            {"action": "search", "query": "third"},
        ])
        result = solve(
            "unknown",
            index=index,
            model=lambda _system, _payload: next(replies),
        )

        self.assertEqual(result, PERMISSION)
        self.assertEqual(index.queries, ["unknown", "first", "second"])

    def test_general_mode_skips_note_index(self):
        index = FakeIndex()

        result = solve(
            "Explain two pointers",
            general=True,
            index=index,
            model=lambda _system, _payload: {
                "answer": "Move one pointer at a time.",
                "topic": "Two pointers",
            },
        )

        self.assertEqual(result["mode"], "General DSA knowledge")
        self.assertEqual(index.queries, [])
        self.assertEqual(index.sync_calls, 0)

    def test_reused_graph_starts_each_request_with_fresh_state(self):
        index = FakeIndex()
        replies = iter([
            {"action": "search", "query": "merge intervals"},
            {"action": "answer", "answer": "Sort and merge.", "sources": [0]},
            {"action": "answer", "answer": "No matching note.", "sources": [0]},
        ])
        workflow = build_workflow(index, lambda _system, _payload: next(replies))

        first = workflow.invoke({"problem": "combine ranges"})["result"]
        second = workflow.invoke({"problem": "unknown"})["result"]

        self.assertEqual(first["kind"], "answer")
        self.assertEqual(second, PERMISSION)
        self.assertEqual(index.queries, ["combine ranges", "merge intervals", "unknown"])


if __name__ == "__main__":
    unittest.main()
