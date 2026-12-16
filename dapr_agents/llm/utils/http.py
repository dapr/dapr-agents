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

from typing import Union

from openai import Timeout


class HTTPHelper:
    """
    HTTP operations helper.
    """

    @staticmethod
    def configure_timeout(timeout: Union[int, float, dict]) -> Timeout:
        """
        Configure the timeout setting for the OpenAI SDK's HTTP client.

        The timeout is built with the SDK's own ``openai.Timeout``, which is ``httpx.Timeout``
        before openai 3 and ``httpx2.Timeout`` from openai 3 on: the SDK rejects the other one.

        :param timeout: Timeout in seconds or a dictionary of timeout configurations.
        :return: An ``openai.Timeout`` instance configured with the provided timeout.
        """
        if isinstance(timeout, (int, float)):
            return Timeout(timeout)
        elif isinstance(timeout, dict):
            return Timeout(**timeout)
        else:
            return Timeout(30)
