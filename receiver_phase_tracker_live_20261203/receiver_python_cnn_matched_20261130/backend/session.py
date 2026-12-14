"""
Session state machine for the backend controller.

States:   IDLE → STARTING → RUNNING → STOPPING → IDLE
                                     ↘             ↗
                                      ERROR → IDLE

The backend is the only component that transitions session state.
"""

from contracts.enums import SessionState

# Valid transitions: from-state → set of allowed to-states
_VALID_TRANSITIONS: dict[SessionState, set[SessionState]] = {
    SessionState.IDLE:     {SessionState.STARTING},
    SessionState.STARTING: {SessionState.RUNNING, SessionState.ERROR},
    SessionState.RUNNING:  {SessionState.STOPPING, SessionState.ERROR},
    SessionState.STOPPING: {SessionState.IDLE, SessionState.ERROR},
    SessionState.ERROR:    {SessionState.IDLE},
}


class InvalidTransitionError(Exception):
    pass


class SessionStateMachine:
    def __init__(self) -> None:
        self._state = SessionState.IDLE

    @property
    def state(self) -> SessionState:
        return self._state

    def transition(self, new_state: SessionState) -> None:
        """
        Move to new_state. Raises InvalidTransitionError if the transition
        is not allowed from the current state.
        """
        allowed = _VALID_TRANSITIONS.get(self._state, set())
        if new_state not in allowed:
            raise InvalidTransitionError(
                f"Cannot transition {self._state.value!r} → {new_state.value!r}. "
                f"Allowed from {self._state.value!r}: "
                f"{[s.value for s in allowed] or 'none'}"
            )
        self._state = new_state
