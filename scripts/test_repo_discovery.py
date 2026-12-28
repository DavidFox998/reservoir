#!/usr/bin/env python3
"""Unit tests for partitioned Lake-manifest discovery (`utils.repo`).

Run from the `scripts` directory: `python3 -m unittest test_repo_discovery`
No network access: `query_github_api` is replaced with a fake code search
that enforces GitHub's 1,000-result-per-query cap.
"""
import re
import unittest
from unittest import mock

from utils import repo as repo_mod

SIZE_RE = re.compile(r"size:(?:>=(\d+)|(\d+)\.\.(\d+))")

class FakeCodeSearch:
  """Fake `search/code` over `(node_id, manifest_size)` pairs."""

  def __init__(self, entries):
    self.entries = entries
    self.queries = []

  def __call__(self, endpoint, fields=None, method="GET"):
    assert endpoint == "search/code"
    query = fields["q"]
    self.queries.append(query)
    match = SIZE_RE.search(query)
    if match is None:
      lo, hi = 0, None
    elif match.group(1) is not None:
      lo, hi = int(match.group(1)), None
    else:
      lo, hi = int(match.group(2)), int(match.group(3))
    matched = [node_id for node_id, size in self.entries
               if size >= lo and (hi is None or size <= hi)]
    # GitHub serves at most the first 1,000 results of any one query.
    reachable = matched[:repo_mod.CODE_SEARCH_MAX_RESULTS]
    page, per_page = fields["page"], fields["per_page"]
    start = (page - 1) * per_page
    items = [{"repository": {"node_id": node_id}}
             for node_id in reachable[start:start + per_page]]
    return {"total_count": len(matched),
            "incomplete_results": False, "items": items}

def discover(entries, limit=-1):
  fake = FakeCodeSearch(entries)
  with mock.patch.object(repo_mod, "query_github_api", fake):
    return repo_mod.query_lake_repos(limit), fake

class TestPartitionedDiscovery(unittest.TestCase):
  def test_unbounded_query_exceeds_single_query_cap(self):
    # 2,500 manifests spread across sizes: one query could only ever
    # return 1,000 of them; partitioning must return all, deduplicated.
    entries = [(f"R{i}", 100 + (i % 4000)) for i in range(2500)]
    repo_ids, _ = discover(entries)
    self.assertEqual(len(repo_ids), 2500)
    self.assertEqual(len(set(repo_ids)), 2500)

  def test_clustered_sizes_are_bisected(self):
    # A dense cluster inside one seed bucket (2,048..4,095).
    entries = [(f"R{i}", 3000 + (i % 500)) for i in range(3000)]
    repo_ids, fake = discover(entries)
    self.assertEqual(len(set(repo_ids)), 3000)
    self.assertTrue(any("size:" in q for q in fake.queries))

  def test_single_size_overflow_is_truncated_not_silent(self):
    # 1,500 manifests of exactly the same size cannot be partitioned
    # further by size; the first 1,000 are taken (and logged).
    entries = [(f"R{i}", 128) for i in range(1500)]
    with self.assertLogs(level="WARNING") as logs:
      repo_ids, _ = discover(entries)
    self.assertEqual(len(repo_ids), 1000)
    self.assertTrue(any("cannot partition further" in line
                        for line in logs.output))

  def test_bounded_limit_needs_no_partitioning(self):
    entries = [(f"R{i}", 128) for i in range(5000)]
    repo_ids, fake = discover(entries, limit=100)
    self.assertEqual(len(repo_ids), 100)
    self.assertTrue(all("size:" not in q for q in fake.queries))

  def test_limit_above_cap_uses_partitions(self):
    entries = [(f"R{i}", 100 + (i % 4000)) for i in range(2500)]
    repo_ids, _ = discover(entries, limit=1500)
    self.assertEqual(len(repo_ids), 1500)
    self.assertEqual(len(set(repo_ids)), 1500)

  def test_zero_limit_queries_nothing(self):
    repo_ids, fake = discover([("R0", 128)], limit=0)
    self.assertEqual(repo_ids, [])
    self.assertEqual(fake.queries, [])

  def test_empty_universe(self):
    repo_ids, _ = discover([])
    self.assertEqual(repo_ids, [])

if __name__ == "__main__":
  unittest.main()
