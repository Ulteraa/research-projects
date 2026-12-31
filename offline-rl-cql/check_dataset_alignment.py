"""Check that every action of the training data is paired with the state in which it was taken.

The loader of this project (walker_cql_utils.load_aligned_minari) is compared with the recorded
episodes, one by one. The exit code is 0 if all episodes agree, and 1 if not. For comparison, the
loader of the installed d3rlpy version is tested in the same way.
"""
import sys
from pathlib import Path

import minari
from d3rlpy.datasets import get_minari

from walker_cql_utils import DATASET_ID, count_aligned_episodes, load_aligned_minari, resolve_dataset_root


def main() -> int:
    resolve_dataset_root(Path(__file__).resolve().parent)

    episodes = list(minari.load_dataset(DATASET_ID, download=True))
    n_states = sum(len(ep.observations) for ep in episodes)
    n_actions = sum(len(ep.actions) for ep in episodes)
    print(f"{DATASET_ID}: {len(episodes):,} episodes, {n_states:,} states, {n_actions:,} actions")

    library_dataset, library_env = get_minari(DATASET_ID)
    library_env.close()
    library_aligned = count_aligned_episodes(library_dataset, episodes)
    print(f"d3rlpy get_minari:   {library_aligned:,} of {len(episodes):,} episodes have the right states")

    try:
        dataset, env = load_aligned_minari(DATASET_ID)
    except RuntimeError as error:  # the loader checks its own result
        print(f"load_aligned_minari: {error}\nFAIL")
        return 1
    env.close()
    aligned = count_aligned_episodes(dataset, episodes)
    print(f"load_aligned_minari: {aligned:,} of {len(episodes):,} episodes have the right states")

    passed = aligned == len(episodes)
    print("PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
