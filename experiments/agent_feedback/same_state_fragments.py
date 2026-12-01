"""Gold-free validation and fixed assembly of same-state output fragments.

These functions perform no I/O. The controller owns file/job identity, the
registered prefix counts, and the full source inventory. Recorded token counts
are checked arithmetically; execution replay does not retokenize generation.
"""
from copy import deepcopy

from .compare import validate_prediction
from .environment import compact
from .inference import execute_response
from .same_state import CONDITIONS, FIELDS, restore
from .same_state_inference import ARMS, validate_inventory


def state_keys(states):
    keys = []
    for state in states:
        if (not isinstance(state, dict) or set(state) != FIELDS
                or type(state.get("id")) not in (str, int) or state.get("condition") not in CONDITIONS):
            raise ValueError("Only registered reference-free starting states are accepted")
        keys.append((state["id"], state["condition"]))
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate starting-state keys")
    return keys


def ordered_rows(rows, expected_keys, arm):
    if arm not in ARMS or len(rows) != len(expected_keys):
        raise ValueError("Registered arm and complete fragment coverage required")
    for row, expected in zip(rows, expected_keys):
        if (not isinstance(row, dict) or type(row.get("id")) not in (str, int)
                or (row.get("id"), row.get("condition")) != expected or row.get("arm") != arm):
            raise ValueError("Missing, extra, duplicated, reordered or wrong-arm fragment row")


def validate_fragment(executor, states_slice, rows, arm):
    """Replay exactly the supplied slice, which may contain a single condition.

    Successful and failed-to-finish rows are equally required. The caller must
    not shorten the slice after a validation error or use reference correctness
    to decide which complete rows to retain.
    """
    keys = state_keys(states_slice)
    ordered_rows(rows, keys, arm)
    for state, row in zip(states_slice, rows):
        validate_prediction(row, arm)
        if (row.get("initial_state_sha256") != state["state_sha256"]
                or type(row.get("prefix_calls")) is not int or row["prefix_calls"] != state["prefix_calls"]
                or type(row.get("remaining_calls")) is not int or row["remaining_calls"] != state["remaining_calls"]):
            raise ValueError("Fragment does not bind to its frozen starting state")
        count = row.get("continuation_calls")
        if (type(count) is not int or not 0 <= count <= state["remaining_calls"]
                or row["calls"] != state["prefix_calls"] + count
                or row["generated_tokens"] > state["remaining_generated_tokens"]
                or type(row.get("total_tokens")) is not int
                or row["total_tokens"] != row["input_tokens"] + row["generated_tokens"]
                or count == 0 and (row["input_tokens"] != 0 or row["generated_tokens"] != 0)
                or count > 0 and row["input_tokens"] == 0):
            raise ValueError("Fragment call/token accounting or remaining budget differs")
        messages, events = row.get("messages"), row.get("events")
        prefix_length = len(state["messages"])
        if (not isinstance(messages, list) or not isinstance(events, list)
                or messages[:prefix_length] != state["messages"]
                or len(messages) != prefix_length + 2 * count
                or events[:state["prefix_calls"]] != state["events"]
                or len(events) != row["calls"]):
            raise ValueError("Fragment history differs from the fixed prefix or turn count")
        episode = restore(executor, state)
        for index in range(count):
            assistant, tool = messages[prefix_length + 2 * index:prefix_length + 2 * index + 2]
            if (episode.done or not isinstance(assistant, dict)
                    or set(assistant) != {"role", "content"} or assistant["role"] != "assistant"
                    or not isinstance(assistant["content"], str)):
                raise ValueError("Malformed continuation or action after termination")
            actual = execute_response(episode, assistant["content"])
            if tool != {"role": "tool", "content": compact(actual)}:
                raise ValueError("Fragment tool observation differs on replay")
        if episode.events != events or episode.prediction != row["prediction"]:
            raise ValueError("Fragment events or final prediction differ on replay")
        if sum(not e["observation"]["ok"] for e in episode.events[state["prefix_calls"]:]) != row["invalid_calls"]:
            raise ValueError("Invalid calls must count continuation actions only")
        reason = row["stop_reason"]
        if reason not in {"finished", "call_budget", "context_budget", "generation_budget"}:
            raise ValueError("Unregistered fragment stop reason")
        if episode.done:
            expected = "finished" if episode.prediction is not None else "call_budget"
            if reason != expected or expected == "call_budget" and count != state["remaining_calls"]:
                raise ValueError("Fragment terminal state and stop reason disagree")
        elif reason not in {"context_budget", "generation_budget"}:
            raise ValueError("Unfinished fragment requires an actual non-call-budget stop")
        if reason == "generation_budget" and row["generated_tokens"] != state["remaining_generated_tokens"]:
            raise ValueError("Generation-budget stop has unused generation tokens")


def assemble_rows(full_states, prefix_rows, segment_rows, arm):
    """Keep the entire original prefix and the fixed nonoverlapping suffix.

    The new segment starts at the preceding clean/divergent pair boundary. Any
    duplicate clean row is reported and discarded without looking at gold or
    preferring either prediction. Every full source state must remain present.
    """
    validate_inventory(full_states)
    keys = state_keys(full_states)
    prefix_count = len(prefix_rows)
    if prefix_count > len(keys):
        raise ValueError("Original prefix exceeds the complete frozen inventory")
    pair_start = prefix_count - prefix_count % 2
    overlap = prefix_count % 2
    ordered_rows(prefix_rows, keys[:prefix_count], arm)
    ordered_rows(segment_rows, keys[pair_start:], arm)
    overlap_equal = prefix_rows[-1] == segment_rows[0] if overlap else None
    assembled = deepcopy(list(prefix_rows) + list(segment_rows[overlap:]))
    ordered_rows(assembled, keys, arm)
    return assembled, {"prefix_rows": prefix_count, "pair_start": pair_start,
                       "skip_overlap": overlap, "selected_suffix_count": len(segment_rows) - overlap,
                       "overlap_equal": overlap_equal}
