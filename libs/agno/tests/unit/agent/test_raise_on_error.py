"""Tests for ``Agent.raise_on_error`` / ``Team.raise_on_error``.

By default a failed run returns a ``RunOutput`` with ``status=RunStatus.error``
and the exception's ``str()`` placed in ``content``. That is convenient for
chat-style surfaces, but it means a caller that reads ``run.content`` and moves
on cannot distinguish a real answer from a provider rejection -- an
``invalid_request_error`` arrives looking exactly like model output.

``raise_on_error=True`` opts into re-raising the underlying exception instead.
The run is still persisted and, on streaming paths, the error event is still
yielded before the raise, so enabling the flag loses no existing signal.

The default must stay unchanged: ``test_default_returns_error_in_content``
is the regression guard for existing callers.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENAI_API_KEY", "test-key-for-testing")

import pytest

from agno.agent import Agent
from agno.models.base import Model
from agno.run.base import RunStatus
from agno.team import Team


class BoomError(RuntimeError):
    """Sentinel so tests assert on this exact exception, not any RuntimeError."""


class BoomModel(Model):
    """A model whose every entry point raises."""

    def __init__(self, **kwargs):
        super().__init__(id="boom-model", **kwargs)

    def invoke(self, *args, **kwargs):
        raise BoomError("model exploded")

    async def ainvoke(self, *args, **kwargs):
        raise BoomError("model exploded")

    def invoke_stream(self, *args, **kwargs):
        raise BoomError("model exploded")

    async def ainvoke_stream(self, *args, **kwargs):
        raise BoomError("model exploded")

    def _parse_provider_response(self, *args, **kwargs):
        raise BoomError("model exploded")

    def _parse_provider_response_delta(self, *args, **kwargs):
        raise BoomError("model exploded")


class TestAgentRaiseOnError:
    def test_default_returns_error_in_content(self):
        """Default behaviour is unchanged -- this guards existing callers."""
        agent = Agent(model=BoomModel())

        run = agent.run("hello")

        assert run.status == RunStatus.error
        assert run.content is not None
        assert "model exploded" in str(run.content)

    def test_defaults_to_false(self):
        assert Agent(model=BoomModel()).raise_on_error is False

    def test_raises_when_enabled(self):
        agent = Agent(model=BoomModel(), raise_on_error=True)

        with pytest.raises(Exception) as exc_info:
            agent.run("hello")

        assert "model exploded" in str(exc_info.value)

    def test_stream_raises_when_enabled(self):
        agent = Agent(model=BoomModel(), raise_on_error=True)

        with pytest.raises(Exception) as exc_info:
            list(agent.run("hello", stream=True))

        assert "model exploded" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_arun_raises_when_enabled(self):
        agent = Agent(model=BoomModel(), raise_on_error=True)

        with pytest.raises(Exception) as exc_info:
            await agent.arun("hello")

        assert "model exploded" in str(exc_info.value)

    def test_successful_run_unaffected(self, monkeypatch):
        """The flag must not disturb the happy path."""
        agent = Agent(model=BoomModel(), raise_on_error=True)

        def ok(*args, **kwargs):
            from agno.run.agent import RunOutput

            return RunOutput(run_id="r1", content="fine", status=RunStatus.completed)

        monkeypatch.setattr(Agent, "run", ok)
        run = agent.run("hello")

        assert run.status == RunStatus.completed
        assert run.content == "fine"


class TestTeamRaiseOnError:
    def test_default_returns_error_in_content(self):
        member = Agent(name="M", role="helper", model=BoomModel())
        team = Team(model=BoomModel(), members=[member])

        run = team.run("hello")

        assert run.status == RunStatus.error
        assert run.content is not None

    def test_defaults_to_false(self):
        member = Agent(name="M", role="helper", model=BoomModel())
        assert Team(model=BoomModel(), members=[member]).raise_on_error is False

    def test_raises_when_enabled(self):
        member = Agent(name="M", role="helper", model=BoomModel())
        team = Team(model=BoomModel(), members=[member], raise_on_error=True)

        with pytest.raises(Exception):
            team.run("hello")
