import abc
import base64
import io
import os
import numpy as np
from PIL import Image
from typing import Any, Optional
from openai import OpenAI
from utils import parse_json, log
import requests
import time

# API 키 환경 변수에서 로드
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY")


def array_to_jpeg_bytes(image: np.ndarray) -> bytes:
  """Converts a numpy array into a byte string for a JPEG image."""
  image = Image.fromarray(image)
  return image_to_jpeg_bytes(image)


def image_to_jpeg_bytes(image: Image.Image) -> bytes:
    # Convert RGBA to RGB if needed
    if image.mode == 'RGBA':
        image = image.convert('RGB')

    in_mem_file = io.BytesIO()
    image.save(in_mem_file, format='JPEG')
    # Reset file pointer to start
    in_mem_file.seek(0)
    img_bytes = in_mem_file.read()
    return img_bytes


class Model(abc.ABC):
    def __init__(self, name: str):
        self.name = name

    @abc.abstractmethod
    def query(self, prompt: str, conversation: Optional[list[dict]] = None) -> str:
        pass

    def query_mm(self, prompt: str, conversation: Optional[list[dict]] = None, images: Optional[list[Image.Image]] = None) -> str:
        pass


class GPTWrapper(Model):
    """OpenAI Responses API wrapper.

    Uses the new Responses API instead of Chat Completions.
    - input: text or list of content items
    - instructions: system prompt
    - output: response.output_text
    """

    def __init__(
        self,
        name: str,
        temperature: float = 0.0,
        use_openrouter: bool = False,
        reasoning_effort: Optional[str] = None,
        text_verbosity: Optional[str] = None,
    ):
        super().__init__(name)
        self.model_name = name
        self.temperature = temperature
        # Reasoning models (e.g. gpt-5.1): "none" | "low" | "medium" | "high". None keeps the old behaviour.
        self.reasoning_effort = reasoning_effort or None
        # Responses API text verbosity: "low" | "medium" | "high". None leaves the API default.
        self.text_verbosity = text_verbosity or None
        self.use_openrouter = use_openrouter

        if use_openrouter:
            if not OPENROUTER_API_KEY:
                raise ValueError(
                    "OPENROUTER_API_KEY 환경 변수가 설정되지 않았습니다.\n"
                    "OpenRouter API 키를 OPENROUTER_API_KEY 환경 변수에 설정해주세요."
                )
            self.client = OpenAI(
                base_url="https://openrouter.ai/api/v1",
                api_key=OPENROUTER_API_KEY,
            )
        else:
            if not OPENAI_API_KEY:
                raise ValueError(
                    "OPENAI_API_KEY 환경 변수가 설정되지 않았습니다.\n"
                    "OpenAI API 키를 OPENAI_API_KEY 환경 변수에 설정해주세요."
                )
            self.client = OpenAI(api_key=OPENAI_API_KEY)

    def _uses_reasoning(self) -> bool:
        return self.reasoning_effort is not None and self.reasoning_effort != "none"

    def _responses_kwargs(self) -> dict:
        """Extra arguments for responses.create().

        Reasoning models reject `temperature` when reasoning is on, so it is
        only sent when no reasoning effort (or "none") is requested.
        """
        kwargs = {}
        if not self._uses_reasoning():
            kwargs["temperature"] = self.temperature
        if self.reasoning_effort is not None:
            kwargs["reasoning"] = {"effort": self.reasoning_effort}
        if self.text_verbosity is not None:
            kwargs["text"] = {"verbosity": self.text_verbosity}
        return kwargs

    def _chat_kwargs(self) -> dict:
        """Extra arguments for chat.completions.create() via OpenRouter."""
        kwargs = {}
        if not self._uses_reasoning():
            kwargs["temperature"] = self.temperature
        if self.reasoning_effort is not None:
            kwargs["extra_body"] = {"reasoning": {"effort": self.reasoning_effort}}
        return kwargs

    def query(self, prompt: str, conversation: Optional[list[dict]] = None) -> tuple[str, dict]:
        """Queries the language model with a text prompt using Responses API."""
        log("--------------------------")
        log(prompt, 'yellow')

        # Build input from conversation history + current prompt
        input_items = []
        if conversation:
            for turn in conversation:
                role = turn.get("role", "user")
                text = turn.get("text", "")
                input_items.append({"role": role, "content": text})

        # Add current prompt
        input_items.append({"role": "user", "content": prompt})

        response = None
        retry = 0
        max_retry = 3

        while retry < max_retry:
            try:
                if self.use_openrouter:
                    # OpenRouter: use Chat Completions API
                    response = self.client.chat.completions.create(
                        model=self.model_name,
                        messages=input_items,
                        **self._chat_kwargs(),
                    )
                    result = response.choices[0].message.content.strip()
                    metadata = getattr(response, 'response_headers', {})
                else:
                    # OpenAI: use Responses API
                    response = self.client.responses.create(
                        model=self.model_name,
                        input=input_items,
                        **self._responses_kwargs(),
                    )
                    result = response.output_text.strip()
                    metadata = {"id": response.id, "model": response.model}

                log(result, 'green')
                return result, metadata

            except Exception as e:
                log(f"Request failed (retry {retry+1}): {e}", 'red')
                retry += 1
                time.sleep(2)

        log("All retries failed. Returning empty response.", 'red')
        return "", {}


    def _build_image_content(self, images: Optional[Any]) -> list[dict]:
        """Convert images to content items for API input."""
        content = []

        if images is None:
            return content

        from PIL import Image as _PILImage
        if isinstance(images, _PILImage.Image):
            image_list = [images]
        elif isinstance(images, (list, tuple)):
            image_list = [im for im in images if isinstance(im, _PILImage.Image)]
            if not image_list:
                return content
        else:
            return content

        for im in image_list:
            img_bytes = image_to_jpeg_bytes(im)
            img_base64 = base64.b64encode(img_bytes).decode('utf-8')
            content.append({
                "type": "input_image",
                "image_url": f"data:image/jpeg;base64,{img_base64}"
            })

        return content

    def _build_image_content_chat(self, images: Optional[Any]) -> list[dict]:
        """Convert images to content items for Chat Completions API (OpenRouter)."""
        content = []

        if images is None:
            return content

        from PIL import Image as _PILImage
        if isinstance(images, _PILImage.Image):
            image_list = [images]
        elif isinstance(images, (list, tuple)):
            image_list = [im for im in images if isinstance(im, _PILImage.Image)]
            if not image_list:
                return content
        else:
            return content

        for im in image_list:
            img_bytes = image_to_jpeg_bytes(im)
            img_base64 = base64.b64encode(img_bytes).decode('utf-8')
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{img_base64}"}
            })

        return content


    def query_mm(self, prompt: str, images: Optional[list[Image.Image]] = None, conversation: Optional[list[dict]] = None) -> tuple[str, dict]:
        """Queries the language model with a text prompt and optional images."""
        log(prompt, 'yellow')

        response = None
        retry = 0
        max_retry = 3

        while retry < max_retry:
            try:
                if self.use_openrouter:
                    # OpenRouter: use Chat Completions API
                    messages = []
                    if conversation:
                        for turn in conversation:
                            role = turn.get("role", "user")
                            if role == "user":
                                content = [{"type": "text", "text": turn.get("text", "")}]
                                content.extend(self._build_image_content_chat(turn.get("images")))
                            else:
                                content = turn.get("text", "") or ""
                            messages.append({"role": role, "content": content})

                    # Current prompt + images
                    current_content = [{"type": "text", "text": prompt}]
                    current_content.extend(self._build_image_content_chat(images))
                    messages.append({"role": "user", "content": current_content})

                    response = self.client.chat.completions.create(
                        model=self.model_name,
                        messages=messages,
                        **self._chat_kwargs(),
                        top_p=0,
                        frequency_penalty=0,
                        presence_penalty=0,
                    )

                    if response and response.choices:
                        result = response.choices[0].message.content.strip()
                        # OpenRouter generation data fetch
                        generation_data = self._fetch_openrouter_generation(response.id)
                        log(result, 'green')
                        return result, generation_data
                    else:
                        log(f"No choices in response (retry {retry+1})", 'red')

                else:
                    # OpenAI: use Responses API
                    input_items = []
                    if conversation:
                        for turn in conversation:
                            role = turn.get("role", "user")
                            if role == "user":
                                content = [{"type": "input_text", "text": turn.get("text", "")}]
                                content.extend(self._build_image_content(turn.get("images")))
                                input_items.append({"role": role, "content": content})
                            else:
                                input_items.append({"role": role, "content": turn.get("text", "")})

                    # Current prompt + images
                    current_content = [{"type": "input_text", "text": prompt}]
                    current_content.extend(self._build_image_content(images))
                    input_items.append({"role": "user", "content": current_content})

                    response = self.client.responses.create(
                        model=self.model_name,
                        input=input_items,
                        **self._responses_kwargs(),
                    )

                    result = response.output_text.strip()
                    metadata = {
                        "id": response.id,
                        "model": response.model,
                        "usage": getattr(response, 'usage', None),
                    }
                    log(result, 'green')
                    return result, metadata

            except Exception as e:
                log(f"Request failed (retry {retry+1}): {e}", 'red')

            retry += 1
            time.sleep(2)

        log("All retries failed. Returning empty response.", 'red')
        return "", {}

    def _fetch_openrouter_generation(self, generation_id: str) -> dict:
        """Fetch generation data from OpenRouter API."""
        generation_data = None
        retry = 0
        max_retry = 3
        header = {"Authorization": f"Bearer {OPENROUTER_API_KEY}"}

        time.sleep(2)  # Wait for generation to be available

        while retry < max_retry and generation_data is None:
            try:
                generation_response = requests.get(
                    f"https://openrouter.ai/api/v1/generation?id={generation_id}",
                    headers=header,
                    timeout=10
                )
                if generation_response.status_code == 200:
                    generation_data = generation_response.json().get('data', {})
                    if generation_data:
                        break
                log(f"Empty or invalid generation_data (retry {retry+1})", 'red')

            except requests.exceptions.ConnectionError as e:
                log(f"Connection error (retry {retry+1}): {e}", 'red')
            except Exception as e:
                log(f"Generation data request failed (retry {retry+1}): {e}", 'red')

            retry += 1
            time.sleep(5)

        return generation_data or {}
