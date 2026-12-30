"""Offline, order-preserving KoPL recovery targets for a replayed handoff.

As in reports/thesis_review_20261229/dag/check_lcs.py, gaps are allowed on
both sides. Only original successful handles participate in the one-to-one
matching. A dependency can still refer to the same mapped handle repeatedly.
"""
from __future__ import annotations

from copy import copy

from experiments.agent_feedback.environment import Episode, call_message
from experiments.agent_feedback.recovery import append_action
from experiments.recovery_ace import repair_dag as base


def _lcs(matches: list[list[bool]]) -> tuple[tuple[int, int], ...]:
    """Longest chain of (reference index, history handle), lexicographically first."""
    previous = [()] * (len(matches[0]) + 1)
    for i, compatible in enumerate(matches):
        row = [()]
        for j, match in enumerate(compatible):
            # Skip one side, or consume both. Store the chain for deterministic ties.
            choices = [row[j], previous[j + 1]]
            if match:
                choices.append(previous[j] + ((i, j),))
            row.append(min(choices, key=lambda pairs: (-len(pairs), pairs)))
        previous = row
    return previous[-1]


def repair(state: Episode, reference_state: Episode, k: int, answer) -> dict:
    """Append a verified LCS suffix to a private copy of a handoff.

    Pass the same state, completed reference, shared prefix length and gold
    answer as for repair_dag.repair. The returned calls include finish. If
    fits is false, no suffix is executed or emitted. Otherwise events,
    messages and supervise cover only the suffix, including a supervised
    final Done. message. Prepend the original masked history for SFT.
    """
    ref = reference_state.handles
    base.require(not state.done and state.calls == len(state.events), "Invalid or terminal handoff")
    base.require(ref and reference_state.done and reference_state.selected == len(ref) - 1,
                 "Expected a completed reference")
    base.require(0 <= k <= base.common(state.events, reference_state.events), "Invalid shared prefix")

    pool = base.Expressions()
    observed = pool.build(state.handles)
    wanted = pool.build(ref)
    matches = [[wanted[i] == observed[j] and base.equal(r.value, h.value)
                for j, h in enumerate(state.handles)] for i, r in enumerate(ref)]
    pairs = _lcs(matches)
    calls = len(ref) - len(pairs) + 1
    budget = min(base.MAX_CALLS, state.max_calls)
    result = {"calls": calls, "fits": state.calls + calls <= budget,
              "pairs": [list(p) for p in pairs], "cached": 0,
              "late": sum(i >= k and j >= k for i, j in pairs)}
    if not result["fits"]:
        return result

    # As in repair_dag, KoPL reads existing handles and appends new ones.
    # Execute the exact serialized assistant actions that will receive labels.
    ep = copy(state)
    ep.events, ep.handles = state.events.copy(), state.handles.copy()
    messages, supervise = [], []

    def append(tool, arguments):
        text = call_message(tool, arguments)["content"]
        observation = append_action(messages, supervise, ep, text, train=True)
        base.require(observation["ok"], f"LCS {tool} failed")
        return observation

    chosen = dict(pairs)
    mapping, witness = [], []
    for i, node in enumerate(ref):
        if i in chosen:
            handle = chosen[i]
            origin = "prefix" if i < k else "late"
        else:
            deps = [mapping[d] for d in node.dependencies]
            obs = append("step", {"function": node.function, "inputs": node.inputs,
                                  "dependencies": deps})
            handle = obs["handle"]
            base.require(handle == len(observed), "Unexpected new handle")
            observed.append(pool.add(ep.handles[handle], observed))
            origin = "new"
        base.require(observed[handle] == wanted[i] and base.equal(ep.handles[handle].value, node.value),
                     "LCS expression or typed value mismatch")
        mapping.append(handle)
        witness.append([i, handle, origin])

    append("finish", {"answer_handle": mapping[-1]})
    base.require(ep.done and ep.selected == mapping[-1] and observed[ep.selected] == wanted[-1]
                 and ep.prediction == reference_state.prediction and base.compare_answers(answer, ep.prediction),
                 "LCS finish, expression or answer mismatch")
    events = ep.events[state.calls:]
    base.require(len(events) == calls == ep.calls - state.calls and ep.calls <= budget,
                 "LCS call tally mismatch")
    messages.append({"role": "assistant", "content": "Done."})
    supervise.append(True)
    return dict(result, witness=witness, suffix_sha256=base.key(events), events=events,
                messages=messages, supervise=supervise, prediction=ep.prediction)
