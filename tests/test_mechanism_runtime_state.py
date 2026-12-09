from copy import deepcopy
from types import SimpleNamespace
import unittest

from experiments.agent_feedback.same_state import object_sha, state_sha
from experiments.radar_domain.mechanism_runtime_state_20261209 import logical_payload


class RuntimeStatePortabilityTests(unittest.TestCase):
    def episode(self):
        handle = SimpleNamespace(function="FilterStr", inputs=["field", "value"], dependencies=[0],
            value=(["b", "a"], [{"key": "field", "value": "B"}, {"key": "field", "value": "A"}]))
        return SimpleNamespace(calls=1, done=False, prediction=None, selected=None, events=[], handles=[handle])

    def test_only_joint_entity_fact_reordering_is_normalized(self):
        source = self.episode(); reordered = deepcopy(source)
        ids, facts = reordered.handles[0].value
        reordered.handles[0].value = (list(reversed(ids)), list(reversed(facts)))
        self.assertNotEqual(state_sha(source), state_sha(reordered))
        self.assertEqual(object_sha(logical_payload(source)), object_sha(logical_payload(reordered)))

    def test_changed_alignment_value_multiplicity_or_control_is_detected(self):
        original = self.episode(); expected = object_sha(logical_payload(original))
        changed = deepcopy(original); ids, facts = changed.handles[0].value
        changed.handles[0].value = (list(reversed(ids)), facts)
        self.assertNotEqual(expected, object_sha(logical_payload(changed)))
        changed = deepcopy(original); changed.handles[0].value[1][0]["value"] = "different"
        self.assertNotEqual(expected, object_sha(logical_payload(changed)))
        changed = deepcopy(original); changed.handles[0].value[0].append("a"); changed.handles[0].value[1].append({"key":"field","value":"A"})
        self.assertNotEqual(expected, object_sha(logical_payload(changed)))
        changed = deepcopy(original); changed.calls = 2
        self.assertNotEqual(expected, object_sha(logical_payload(changed)))

    def test_fact_length_mismatch_is_rejected(self):
        changed = self.episode(); changed.handles[0].value[1].pop()
        with self.assertRaises(ValueError): logical_payload(changed)

    def test_outer_container_type_change_is_rejected(self):
        changed = self.episode(); changed.handles[0].value = list(changed.handles[0].value)
        with self.assertRaisesRegex(ValueError, "tuple type"): logical_payload(changed)


if __name__ == "__main__": unittest.main()
