"""Pure simulation of a single external cohort. No I/O, no credentials, no score function.

The event list represents a complete, ordered log from the trusted custodian.
Real enforcement requires durable shared state and independent acknowledgement.
All names here are synthetic. No E005/E007 product can be opened by this example.
"""
from hashlib import sha256
import json

# Shared cohort, not one slot per method, orbit, renamed run, seed or prediction.
SCOPE = "synthetic/external/site-A"
PLAN = "plan-and-code-v1"
KEYS = ("day1/1", "day1/2", "day2/1")
TASK = "mock-cross-mission"
DEADLINE = 20  # inclusive, synthetic clock ticks
LABELS = ("day1-source-v1", "day2-source-v1")


def digest(value):
    return sha256(json.dumps(value, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def cache_key(key):
    # The plan commitment covers code, seeds, model, reference, masks and both cameras.
    return (TASK, SCOPE, "external", "predict", PLAN, "pair-v1", key)


def commitment(rows):
    return digest((TASK, SCOPE, PLAN, KEYS, LABELS, DEADLINE, rows))


def state(events):
    """Reject a whole inconsistent log. A claim is consumed even if evaluation crashes."""
    prior = -1
    phase = "predict"
    sealed = None
    slot = None
    outputs = []
    for tick, scope, op, item in events:
        if type(tick) is not int or tick <= prior or scope != SCOPE:
            raise ValueError("time or cohort mismatch")
        prior = tick
        if phase in ("reported", "closed_missing"):
            raise ValueError("terminal state")
        if tick > DEADLINE and phase in ("predict", "sealed", "waiting"):
            if op != "close_missing" or item is not None or phase != "waiting":
                raise ValueError("late or incomplete")
            phase = "closed_missing"
        elif op == "output" and phase == "predict" and len(outputs) < len(KEYS):
            key = KEYS[len(outputs)]
            binding, status, payload = item
            if binding != cache_key(key) or type(payload) is not str or not payload:
                raise ValueError("order, source or cache namespace changed")
            if status == "ok":
                if len(payload) != 64 or any(c not in "0123456789abcdef" for c in payload):
                    raise ValueError("need content commitment")
            elif status != "failed" or payload not in ("geometry", "invalid_support"):
                raise ValueError("unregistered failure")
            outputs.append(item)
        elif op == "seal" and phase == "predict" and len(outputs) == len(KEYS):
            sealed = commitment(outputs)
            if sealed != item:
                raise ValueError("wrong commitment")
            phase = "sealed"
        elif op == "witness" and phase == "sealed" and item == sealed:
            phase = "waiting"
        elif op == "claim" and phase == "waiting" and item == (sealed, LABELS):
            # This event precedes the first restricted-field read. Never roll it back.
            slot = digest((SCOPE, sealed, LABELS, tick))
            phase = "claimed"
        elif op == "report" and phase == "claimed" and item == slot:
            phase = "reported"
        else:
            raise ValueError("unexpected transition")
    return phase
