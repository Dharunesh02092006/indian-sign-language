# Graph Report - sign  (2026-07-22)

## Corpus Check
- 4 files · ~1,239 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 17 nodes · 24 edges · 5 communities (4 shown, 1 thin omitted)
- Extraction: 100% EXTRACTED · 0% INFERRED · 0% AMBIGUOUS
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- dedact.py
- hand_quality_ok
- sign

## God Nodes (most connected - your core abstractions)
1. `collect_gesture()` - 10 edges
2. `hand_quality_ok()` - 4 edges
3. `enhance_image()` - 2 edges
4. `detect_motion()` - 2 edges
5. `compute_roi()` - 2 edges
6. `process_full_frame()` - 2 edges
7. `process_roi_frame()` - 2 edges
8. `get_hand_label()` - 2 edges
9. `all_landmarks_visible()` - 2 edges
10. `estimate_hand_angle()` - 2 edges

## Surprising Connections (you probably didn't know these)
- `collect_gesture()` --calls--> `hand_quality_ok()`  [EXTRACTED]
  dedact.py → dedact.py  _Bridges community 1 → community 0_

## Import Cycles
- None detected.

## Communities (5 total, 1 thin omitted)

### Community 0 - "dedact.py"
Cohesion: 0.38
Nodes (9): collect_gesture(), compute_roi(), detect_motion(), enhance_image(), get_hand_label(), get_next_sample_id(), process_full_frame(), process_roi_frame() (+1 more)

### Community 1 - "hand_quality_ok"
Cohesion: 0.67
Nodes (3): all_landmarks_visible(), estimate_hand_angle(), hand_quality_ok()

## Knowledge Gaps
- **1 isolated node(s):** `sign`
  These have ≤1 connection - possible missing edges or undocumented components.
- **1 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `collect_gesture()` connect `dedact.py` to `hand_quality_ok`?**
  _High betweenness centrality (0.150) - this node is a cross-community bridge._
- **Why does `hand_quality_ok()` connect `hand_quality_ok` to `dedact.py`?**
  _High betweenness centrality (0.013) - this node is a cross-community bridge._
- **What connects `sign` to the rest of the system?**
  _1 weakly-connected nodes found - possible documentation gaps or missing edges._