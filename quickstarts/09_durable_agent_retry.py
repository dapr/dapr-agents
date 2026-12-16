#
# Copyright 2026 The Dapr Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

"""Durable agent with a workflow retry policy.

The LLM client below fails its first two calls on purpose, to simulate a
temporary LLM outage. Each failure fails the agent's ``call_llm`` activity, and
the workflow engine retries that activity using the ``WorkflowRetryPolicy``:
it waits 2 seconds, then 4 seconds, and the third attempt succeeds.

Note: the ``DAPR_API_MAX_RETRIES`` environment variable, if set, overrides
``max_attempts``. Leave it unset for this example.
"""

import asyncio
import logging
import time
from typing import Any

from pydantic import PrivateAttr

from dapr_agents import AgentRunner, DurableAgent
from dapr_agents.agents.configs import (
    AgentMemoryConfig,
    AgentStateConfig,
    WorkflowRetryPolicy,
)
from dapr_agents.llm import DaprChatClient
from dapr_agents.memory import ConversationDaprStateMemory
from dapr_agents.storage.daprstores.stateservice import StateStoreService
from function_tools import slow_weather_func


class FlakyChatClient(DaprChatClient):
    """A DaprChatClient whose first ``failures`` calls raise an error.

    For demonstration only: it simulates a temporary LLM outage.
    """

    failures: int = 2
    _calls: int = PrivateAttr(default=0)

    def generate(self, *args: Any, **kwargs: Any) -> Any:
        self._calls += 1
        now = time.strftime("%H:%M:%S")
        if self._calls <= self.failures:
            print(f"{now} LLM call {self._calls}: simulated outage", flush=True)
            raise ConnectionError("Simulated LLM outage")
        print(f"{now} LLM call {self._calls}: OK", flush=True)
        return super().generate(*args, **kwargs)


async def main() -> None:
    logging.basicConfig(level=logging.INFO)

    retry_policy = WorkflowRetryPolicy(
        max_attempts=3,  # first try + up to 2 retries per activity
        initial_backoff_seconds=2,  # wait before the first retry
        backoff_multiplier=2.0,  # each later wait is 2x longer: 2s, 4s, ...
        max_backoff_seconds=10,  # never wait longer than this
        retry_timeout=None,  # no overall time limit across attempts
    )

    weather_agent = DurableAgent(
        name="WeatherAgent",
        role="Weather Assistant",
        instructions=["Help users with weather information"],
        tools=[slow_weather_func],
        llm=FlakyChatClient(component_name="llm-provider", failures=2),
        memory=AgentMemoryConfig(
            store=ConversationDaprStateMemory(
                store_name="agent-memory",
            )
        ),
        state=AgentStateConfig(
            store=StateStoreService(store_name="agent-workflow"),
        ),
        retry_policy=retry_policy,
    )

    runner = AgentRunner()
    try:
        prompt = "What is the weather in London?"
        await runner.run(weather_agent, payload={"task": prompt})
    finally:
        runner.shutdown(weather_agent)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nInterrupted by user. Exiting gracefully...")
