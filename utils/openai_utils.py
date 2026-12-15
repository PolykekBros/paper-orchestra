# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import Any
import re
import json
import time
import os
import random

# import sys
import threading

# import cv2  # type: ignore
import base64

from openai import OpenAI  # type: ignore
from dotenv import load_dotenv  # type: ignore

from utils.common_utils import get_image_mime_type

dot_file = os.path.join(os.path.dirname(__file__), "../.env")
load_dotenv(dot_file)

_openai_client = None
_openai_client_lock = threading.Lock()


def get_openai_client() -> OpenAI:
    """Returns a shared OpenAI client, creating it on first use.

    The client is created lazily so the OpenAI-compatible API key is only
    required when an OpenAI-compatible model is called.
    """
    global _openai_client
    if _openai_client is None:
        with _openai_client_lock:
            if _openai_client is None:
                openai_api_key = os.environ.get("OPENAI_API_KEY")
                if not openai_api_key:
                    raise ValueError("OPENAI_API_KEY must be set to use OpenAI models.")
                base_url = (
                    os.environ.get("OPENAI_BASE_URL") or "https://aidostup.site/v1"
                )
                timeout = float(os.environ.get("OPENAI_TIMEOUT_SECONDS", "600"))
                _openai_client = OpenAI(
                    api_key=openai_api_key,
                    base_url=base_url,
                    timeout=timeout,
                    max_retries=0,
                )
    return _openai_client


def parse_openai_json_results(response: str):
    if not response or not isinstance(response, str):
        return None

    decoder = json.JSONDecoder(strict=False)
    candidates = []

    fenced_matches = re.findall(r"```(?:json)?\s*(.*?)\s*```", response, re.DOTALL)
    candidates.extend(fenced_matches)
    candidates.append(response)

    for candidate in candidates:
        candidate = candidate.strip()
        if not candidate:
            continue

        start_positions = [
            position
            for position in (candidate.find("{"), candidate.find("["))
            if position != -1
        ]
        if not start_positions:
            continue

        for start_idx in sorted(set(start_positions)):
            try:
                parsed_json, end_idx = decoder.raw_decode(candidate, start_idx)
                if isinstance(parsed_json, (dict, list)):
                    return parsed_json
            except json.JSONDecodeError:
                continue

    return None  # No valid JSON found


def call_openai_models_with_content(
    content: list[Any],
    model_name: str,
    max_retries: int = 3,
    base_interval_sec: int = 5,
    result_parsing_func: callable = parse_openai_json_results,
    generation_configs: dict = {},
    check_parsed_response_not_none: bool = True,
    system_prompt: str = None,
):
    raw_response = None
    parsed_response = None
    openai_client = get_openai_client()
    request_configs = dict(generation_configs or {})
    if (
        "max_tokens" not in request_configs
        and "max_completion_tokens" not in request_configs
    ):
        request_configs["max_tokens"] = int(
            os.environ.get("OPENAI_MAX_TOKENS", "32768")
        )

    for attempt in range(max_retries):
        try:
            messages = []
            if system_prompt:
                role = "developer" if model_name.startswith(("o1", "o3")) else "system"
                messages.append({"role": role, "content": system_prompt})

            messages.append({"role": "user", "content": content})

            response = openai_client.chat.completions.create(
                model=model_name,
                messages=messages,
                **request_configs,
            )
            raw_response = response.choices[0].message.content
            parsed_response = result_parsing_func(raw_response)

            if check_parsed_response_not_none:
                assert parsed_response is not None, (
                    f"Parsed response is None, Here is the raw response:\n{raw_response}"
                )

            return {
                "raw_response": raw_response,
                "parsed_response": parsed_response,
            }

        except Exception as e:
            err_str = str(e).lower()
            status_code = getattr(e, "status_code", None)
            is_rate_limit = (
                status_code == 429
                or "429" in err_str
                or "слишком много запросов" in err_str
                or "rate limit" in err_str
            )

            print(
                f"Warning: OpenAI API call (model={model_name}) failed on attempt {attempt + 1} of {max_retries}. Error: {e}",
            )

            if (
                isinstance(status_code, int)
                and 400 <= status_code < 500
                and status_code not in {408, 409, 429}
            ):
                print(
                    f"Error: Not retrying non-retryable API response "
                    f"(HTTP {status_code})."
                )
                raise

            if attempt + 1 == max_retries:
                print(f"Error: All {max_retries} retry attempts failed.")
                raise e

            backoff_base = (
                max(base_interval_sec, 8) if is_rate_limit else base_interval_sec
            )
            delay = backoff_base * (2**attempt) + random.uniform(0.5, 2.5)
            print(f"Retrying in {delay:.1f} seconds...")
            time.sleep(delay)

    print("Error: Exited retry loop unexpectedly.")
    return {
        "raw_response": raw_response,
        "parsed_response": parsed_response,
    }


def call_openai_models_with_text_prompt(
    prompt: str,
    model_name: str,
    result_parsing_func: callable = parse_openai_json_results,
    generation_configs: dict = {},
    check_parsed_response_not_none: bool = True,
    max_retries: int = 3,
    base_interval_sec: int = 5,
    system_prompt: str = None,
):
    return call_openai_models_with_content(
        content=[{"type": "text", "text": prompt}],
        model_name=model_name,
        result_parsing_func=result_parsing_func,
        generation_configs=generation_configs,
        check_parsed_response_not_none=check_parsed_response_not_none,
        max_retries=max_retries,
        base_interval_sec=base_interval_sec,
        system_prompt=system_prompt,
    )


def get_openai_image_part_from_path(image_path: str):
    with open(image_path, "rb") as image_file:
        base64_image = base64.b64encode(image_file.read()).decode("utf-8")

    mime_type = get_image_mime_type(image_path, default="image/jpeg")
    image_content = [
        {
            "type": "image_url",
            "image_url": {
                "url": f"data:{mime_type};base64,{base64_image}",
            },
        }
    ]
    return image_content
