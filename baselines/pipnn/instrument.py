"""Instrument a build-local copy of the pinned upstream headers used by PiPNN."""

from pathlib import Path
import hashlib
import shutil
import sys

source, target = map(Path, sys.argv[1:])
expected = {
    "pipnn.h": "43d30d9959dbad6c4736e9d6d942cb8a5a7aeab3db389249865cd9f96c7d2ebd",
    "pipnn_utils.h": "ee2048738ad4462f21bdfea4a1cf7c2ac140f72fbd8875d869bc4f613d93db53",
}
target.mkdir(parents=True, exist_ok=True)
for name, hash_value in expected.items():
    if hashlib.sha256((source / "algorithms/PipNN" / name).read_bytes()).hexdigest() != hash_value:
        raise ValueError("unexpected upstream header: " + name)
shutil.copytree(source / "algorithms", target / "algorithms", dirs_exist_ok=True)


def mark(name, old, new):
    path = target / "algorithms/PipNN" / name
    text = path.read_text()
    if text.count(old) != 1:
        raise ValueError("missing or ambiguous upstream hook: " + old)
    path.write_text(text.replace(old, new))


mark("pipnn_utils.h", "#include <math.h>", '#include "diagnostics.hpp"\n#include <math.h>')
mark(
    "pipnn.h",
    "size_t fixed_leaders) {\n    size_t num_leaders",
    "size_t fixed_leaders) {\n    GGM_SCOPE(Partition);\n    size_t num_leaders",
)
mark(
    "pipnn.h",
    "COMPARISONS.fetch_add(num_leaders * ids.size()",
    "GGM_SCORES(uint64_t(num_leaders)*ids.size());\n    COMPARISONS.fetch_add(num_leaders * ids.size()",
)
mark(
    "pipnn_utils.h",
    "auto N = active_indices.size();",
    "GGM_SCOPE(Leaf);\n  auto N = active_indices.size();\n  GGM_SCORES(uint64_t(N)*(N+1)/2);",
)
mark(
    "pipnn_utils.h",
    "G.merge_neighbors(u, span_f);",
    "GGM_SET(Hash);\n    G.merge_neighbors(u, span_f);",
)
mark("pipnn.h", "    graph.finalize();", "    GGM_SCOPE(Final);\n    graph.finalize();")
mark(
    "pipnn.h",
    "        utils::robustPrune(graph.Neighbors(i)",
    "        GGM_SCOPE(Final);\n        utils::robustPrune(graph.Neighbors(i)",
)
mark(
    "pipnn_utils.h",
    "const auto dist_starprime =",
    "GGM_SCORES(1);\n        const auto dist_starprime =",
)
