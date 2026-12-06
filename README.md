# MobiBench: Mobile UI Agent Benchmark

[![arXiv](https://img.shields.io/badge/arXiv-2512.12634-b31b1b.svg)](https://arxiv.org/abs/2512.12634)

MobiBench is a modular benchmark framework for evaluating mobile UI automation agents.

## Quick Start

### Installation

```bash
# Install uv (if not installed)
brew install uv  # macOS
# or: curl -LsSf https://astral.sh/uv/install.sh | sh

# Setup project
uv sync                      # Core dependencies
uv sync --extra vision       # + YOLO/OCR (optional, for image_annotation parser)
```

### Environment Variables

Create `.env` in project root:
```env
OPENAI_API_KEY=your_key_here
OPENROUTER_API_KEY=your_key_here  # Optional, for OpenRouter
```

### Run Benchmark

```bash
# Using OpenAI Responses API (default)
uv run python run_module.py --model_name gpt-4o --som_mode som

# Using OpenRouter
uv run python run_module.py --model_name openai/gpt-4o --use_openrouter --som_mode som
```

### Reasoning Models (e.g. GPT-5.1)

```bash
# Screenshots are sent together with the prompt, as for any other model
uv run python run_module.py --model_name gpt-5.1 --summary_model_name gpt-5.1 \
    --reasoning_effort high --text_verbosity low --som_mode som
```

- `--reasoning_effort`: `none` | `low` | `medium` | `high`. Leave it empty to send no reasoning setting.
- `temperature` is not sent while reasoning is on (`low`/`medium`/`high`), since reasoning models reject it.
- With `--use_openrouter`, the effort is passed as `reasoning.effort` in the request body.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         Benchmark                               │
│  (benchmark/agentbench/)                                        │
│  - Loads dataset tasks, runs agent.step() loop, calls Evaluator │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│                          Agent                                  │
│  (modules/agent/)                                               │
│                                                                 │
│  ┌───────────────────┐  ┌───────────────────┐  ┌───────────────┐│
│  │      Parser       │  │      Prompt       │  │     Image     ││
│  │                   │  │                   │  │               ││
│  │  • a11y_html      │  │  • react          │  │  • on / off   ││
│  │  • a11y_ui_list   │  │  • pure_action    │  │  • SoM / noSoM││
│  │  • image_annotation│  │  • few_shot       │  │               ││
│  └───────────────────┘  │  • scenario_shot  │  └───────────────┘│
│                         └───────────────────┘                   │
│  ┌───────────────────┐  ┌───────────────────┐                   │
│  │      Model        │  │    Reflection     │                   │
│  │                   │  │                   │                   │
│  │  Any LLM API:     │  │  • on / off       │                   │
│  │  OpenAI, OpenRouter│  │                   │                   │
│  │  Anthropic, etc.  │  │                   │                   │
│  └───────────────────┘  └───────────────────┘                   │
│                                                                 │
│  step() → action                                                │
└─────────────────────────────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│                        Evaluator                                │
│  (modules/evaluation/)                                          │
│  - evaluate_action(predicted, ground_truth, parser)             │
│  - Checks: bounds match, text similarity, scroll direction      │
└─────────────────────────────────────────────────────────────────┘
```

### Data Flow

1. **Benchmark** loads task (instruction, screenshots, ground truth)
2. **Agent.step()** is called:
   - **Parser** annotates screenshot (SoM) + parses XML → stores index→bounds mapping
   - **Prompt** formats instruction + history + UI elements → prompt text
   - **Model** receives prompt + annotated screenshot → returns action JSON
   - **Reflector** (optional) verifies action before/after execution
   - Agent parses response → `{"action_type": "click", "index": 5}`
3. **Evaluator** grades the action:
   - Calls `parser.index_to_coordinate(5)` → gets `(x, y)`
   - Checks if `(x, y)` is inside ground truth bounds
4. Repeat until task completion

### Key Insight: Parser State

The Parser maintains state between `SoM()`/`parse()` and evaluation:

```python
# During Agent.step()
parser.SoM(screenshot, xml)  # Stores: {0: {"bounds": "..."}, 1: {...}, ...}

# During Evaluator.evaluate_action()
parser.index_to_coordinate(5)  # Looks up stored mapping → returns (x, y)
```

This is why custom parsers must implement `get_bounds(index)` for evaluation to work.

---

## Creating Custom Agents

Inherit from `Agent` and implement `step()`:

```python
from modules.agent.base_agent import Agent, AgentInteractionResult, AgentInteractionData
from environment.base_env import Env
from modules.model.base_model import Model

class MyAgent(Agent):
    def __init__(self, model: Model, env: Env, som_mode: str = "som"):
        super().__init__(model, env, "my_agent")
        self.som_mode = som_mode
        self.history = []

    def step(self) -> AgentInteractionResult:
        # 1. Get screen
        if self.som_mode == "som":
            screenshot, xml = self.env.get_screenshot_with_som()
        else:
            screenshot, xml = self.env.get_screenshot_without_som()

        # 2. Build prompt & query model
        prompt = f"Task: {self.instruction}\nScreen:\n{xml}\nAction?"
        response, _ = self.model.query_mm(prompt, [screenshot])

        # 3. Parse action
        action = self._parse_action(response)

        # 4. Execute & return
        result = self.env.execute_action(action)
        return AgentInteractionResult(
            done=result.done,
            success=result.success,
            data=AgentInteractionData(
                instruction=self.instruction,
                screen=xml,
                reason="",
                action=action
            )
        )

    def _parse_action(self, response: str) -> dict:
        import json, re
        match = re.search(r'\{.*\}', response, re.DOTALL)
        return json.loads(match.group()) if match else {"action_type": "error"}

    def reset(self, instruction: str):
        super().reset(instruction)
        self.history.clear()
```

### Action Format

```python
{
    "action_type": "click",     # click, input, scroll, navigate_back, open_app, finish
    "index": 5,                 # UI element index (from parser)
    "coordinate": [500, 300],   # Alternative: direct coordinate
    "bounds": "[x1,y1][x2,y2]", # Alternative: bounding box
    "params": {"text": "hello"} # For input actions
}
```

---

## Creating Custom Parsers

Inherit from `Parser` and implement required methods:

```python
from modules.parser.base_parser import Parser
from PIL import Image, ImageDraw
from typing import Tuple, Optional

class MyParser(Parser):
    def __init__(self):
        super().__init__("my_parser")
        self._elements = {}

    def parse(self, raw_xml: str) -> str:
        import xml.etree.ElementTree as ET
        root = ET.fromstring(raw_xml)
        self._elements.clear()

        idx = 0
        lines = []
        for elem in root.iter():
            if elem.get("clickable") == "true":
                self._elements[idx] = {
                    "bounds": elem.get("bounds", ""),
                    "text": elem.get("text", "")
                }
                lines.append(f"[{idx}] {elem.get('text', '')}")
                idx += 1
        return "\n".join(lines)

    def SoM(self, screenshot: Image.Image, raw_xml: str) -> Tuple[Image.Image, str]:
        parsed = self.parse(raw_xml)
        draw = ImageDraw.Draw(screenshot)
        for idx, elem in self._elements.items():
            if elem["bounds"]:
                x1, y1, x2, y2 = self.parse_bounds_string(elem["bounds"])
                draw.rectangle([x1, y1, x2, y2], outline="green", width=2)
                draw.text((x1, y1-15), str(idx), fill="green")
        return screenshot, parsed

    def find_element_by_index(self, index: int):
        return self._elements.get(index)

    def find_element_by_bounds(self, bounds: str):
        for elem in self._elements.values():
            if elem.get("bounds") == bounds:
                return elem
        return None

    def get_bounds(self, index: int) -> str:
        elem = self._elements.get(index)
        return elem.get("bounds") if elem else None

    def index_to_coordinate(self, index: int) -> Optional[Tuple[int, int]]:
        # IMPORTANT: Implement this for evaluation!
        bounds = self.get_bounds(index)
        if bounds:
            x1, y1, x2, y2 = self.parse_bounds_string(bounds)
            return ((x1+x2)//2, (y1+y2)//2)
        return None
```

---

## Creating Custom Prompts

Inherit from `BasePrompt` and implement required methods:

```python
from modules.prompt.base_prompt import BasePrompt
from modules.prompt import register_prompt

@register_prompt("my_prompt")
class MyPrompt(BasePrompt):
    def __init__(self):
        super().__init__(name="my_prompt")

    def get_system_prompt(self) -> str:
        return "You are an Android automation agent..."

    def get_action_guidelines(self) -> str:
        return '''
        Actions:
        - {"action_type": "click", "index": <int>}
        - {"action_type": "input", "index": <int>, "params": {"text": "<str>"}}
        - {"action_type": "scroll", "direction": "<up|down|left|right>"}
        - {"action_type": "navigate_back"}
        - {"action_type": "open_app", "params": {"app": "<name>"}}
        - {"action_type": "finish", "status": "complete"}
        '''

    def format_action_prompt(
        self,
        goal: str,
        history: list[str],
        ui_elements: str,
        **kwargs
    ) -> str:
        return f'''
        {self.get_system_prompt()}
        {self.get_action_guidelines()}

        Goal: {goal}
        History: {self._format_history(history)}
        Screen: {ui_elements}

        Output action as JSON:
        '''

    def format_summary_prompt(
        self,
        goal: str,
        action: str,
        before_elements: str,
        after_elements: str = None,
        **kwargs
    ) -> str:
        return f'''
        Goal: {goal}
        Action: {action}
        Screen: {before_elements}

        Summarize in one line:
        '''
```

### Using Custom Prompts

```python
from modules.prompt import get_prompt, list_prompts

# List available prompts
print(list_prompts())  # ['react', 'pure_action', 'my_prompt']

# Get and use a prompt
prompt = get_prompt("my_prompt")
action_prompt = prompt.format_action_prompt(
    goal="Open Settings",
    history=["Opened home screen"],
    ui_elements="<screen>...</screen>"
)
```

### Built-in Prompts

| Prompt | Description |
|--------|-------------|
| `react` | Reasoning + Action (default) |
| `pure_action` | Action only, no reasoning |

---

## Modality Configuration

```python
from modules.config import ModalityConfig

# Image + XML with Set of Mark (default)
config = ModalityConfig.hybrid(use_som=True)

# XML only (efficient, no image)
config = ModalityConfig.text_only()

# Image only
config = ModalityConfig.image_raw(use_som=True)
```

---

## Evaluation & Grading

### Grading Rules

| Action Type | What's Checked |
|-------------|----------------|
| click, long_click | Predicted center must be inside ground truth bounds |
| input | Bounds match + text similarity >= 0.7 |
| scroll | Type match + direction match (up/down/left/right) |
| navigate_back | Type match only |
| open_app | Type match only (app_name ignored) |
| finish | Type match only |

**Scroll Direction Note:**
- `"down"` = screen moves UP, revealing content BELOW (swipe up gesture)
- `"up"` = screen moves DOWN, revealing content ABOVE (swipe down gesture)
- Think of direction as "where you want to see more content"

### Using the Evaluator

```python
from modules.evaluation import Evaluator

evaluator = Evaluator(text_similarity_threshold=0.7)

result = evaluator.evaluate_action(
    predicted_action={"action_type": "click", "index": 5},
    ground_truth_actions=[{"type": "Click", "bounds": "[450,250][650,450]"}],
    parser=my_parser  # Needed for index -> coordinate conversion
)

print(result.success)  # True/False
print(result.reason)   # Explanation
```

### Grading Modes

**1. Coordinate-based agent:**
```python
{"action_type": "click", "coordinate": [500, 300]}
# -> Checks if (500, 300) is inside ground truth bounds
```

**2. Index-based agent (our parser):**
```python
{"action_type": "click", "index": 5}
# -> Parser converts index 5 to bounds -> center (500, 300)
# -> Checks if inside ground truth bounds
```

**3. Index-based agent (custom parser):**
```python
# Your parser must implement index_to_coordinate()!
{"action_type": "click", "index": 5}
# -> parser.index_to_coordinate(5) returns (500, 300)
# -> Checks if inside ground truth bounds
```

---

## End-to-End Model Evaluation

For fine-tuned models without agent framework:

### Option 1: Wrap Model Function

```python
from modules.evaluation import EndToEndAdapter

def my_model(screenshot, xml, instruction):
    # Your inference
    return {"action_type": "click", "coordinate": [500, 300]}

adapter = EndToEndAdapter(model_fn=my_model)
results = adapter.evaluate_dataset("./dataset")
print(f"Accuracy: {results['accuracy']:.2%}")
```

### Option 2: Evaluate Predictions File

```json
// predictions.json
[
    {"app": "contacts", "task": "1", "step": 0, "action": {"action_type": "click", "coordinate": [500, 300]}},
    {"app": "contacts", "task": "1", "step": 1, "action": {"action_type": "input", "coordinate": [500, 400], "text": "John"}}
]
```

```python
from modules.evaluation import EndToEndAdapter

adapter = EndToEndAdapter()
results = adapter.evaluate_predictions("predictions.json", "./dataset")
```

---

## Dataset Format

```
dataset/
└── {task_id}/
    ├── instruction.txt     # Task instruction
    ├── 0.png               # Step 0 screenshot
    ├── 0.xml               # Step 0 accessibility tree
    ├── 0_parsed.xml        # Step 0 parsed XML (optional)
    ├── 0_answers.json      # Step 0 ground truth
    ├── 1.png
    ├── 1.xml
    ├── 1_answers.json
    └── ...
```

### Ground Truth Format (`*_answers.json`)

```json
[
    {
        "type": "Click",
        "bounds": "[450,250][550,350]",
        "default": true
    },
    {
        "type": "Click",
        "bounds": "[100,200][200,300]"
    }
]
```

For input:
```json
[
    {
        "type": "Input",
        "bounds": "[450,250][550,350]",
        "params": {"text": "hello world"}
    }
]
```

---

## Available Parsers

| Parser | Description | Dependencies |
|--------|-------------|--------------|
| `a11y_html` | Converts accessibility XML to HTML-like format with semantic tags (default) | Core |
| `a11y_ui_list` | Converts accessibility XML to numbered UI element list | Core |
| `image_annotation` | Uses YOLO + OCR to detect UI elements from screenshots | `uv sync --extra vision` |

**When to use each:**
- `a11y_html`: Best for most cases, preserves hierarchy
- `a11y_ui_list`: Simpler flat list, good for text-only agents
- `image_annotation`: When accessibility XML is unavailable or unreliable

---

## Results Output

Results are saved to `./results/{agent_name}/{run_id}/`:

```
results/
└── hybrid/
    └── 20260130-162000_gpt-5.2_react_a11y_html_som/
        ├── response.txt              # Step-by-step actions and responses
        ├── _action_matching_log.txt  # Evaluation results per task
        └── screenshots/              # Saved screenshots (if --save_screenshots)
```

**Run ID format:** `{timestamp}_{model}_{prompt}_{parser}_{som_mode}`

**Output Files:**
- `response.txt`: JSON entries for each step (action, reason, model response)
- `_action_matching_log.txt`: Task success/failure log with timing info

---

## Command Line Options

```bash
# Using OpenAI Responses API (default)
uv run python run_module.py --model_name gpt-4o --som_mode som

# Using OpenRouter (Chat Completions API)
uv run python run_module.py --model_name openai/gpt-4o --use_openrouter --som_mode som
```

| Option | Values | Default |
|--------|--------|---------|
| `--model_name` | gpt-4o, gpt-5.2, etc. | gpt-5.2 |
| `--use_openrouter` | true/false | false |
| `--parser_name` | a11y_html, a11y_ui_list, image_annotation | a11y_html |
| `--agent_name` | hybrid, text_only | hybrid |
| `--som_mode` | som, nosom | som |
| `--prompt_name` | react, pure_action | react |
| `--summary_name` | pre, post, no_summary | pre |
| `--reflection_name` | pre, no_reflection | no_reflection |

### API Configuration

| API | Environment Variable | Model Name Format |
|-----|---------------------|-------------------|
| OpenAI (default) | `OPENAI_API_KEY` | `gpt-4o` |
| OpenRouter | `OPENROUTER_API_KEY` | `openai/gpt-4o` |

---

## Project Structure

```
mobibench/
├── modules/                     # Reusable core modules
│   ├── __init__.py              # Main exports
│   ├── agent/                   # Agent implementations
│   │   ├── base_agent.py
│   │   ├── hybrid/              # Image + XML agent
│   │   ├── text_only/           # XML only agent
│   │   └── image_raw/           # Image only agent
│   ├── parser/                  # UI parsers
│   │   ├── base_parser.py
│   │   ├── a11y_html/           # Accessibility HTML parser
│   │   ├── a11y_ui_list/        # Accessibility UI list parser
│   │   └── image_annotation/    # Image annotation parser
│   ├── prompt/                  # Prompt templates
│   │   ├── __init__.py          # Registry & exports
│   │   ├── base_prompt.py       # BasePrompt abstract class
│   │   ├── prompt_builder.py    # Prompt building functions
│   │   ├── common.py            # Shared constants (ACTION_GUIDELINES, etc.)
│   │   ├── action.py            # Action selection templates
│   │   ├── examples.py          # Few-shot examples
│   │   ├── summary.py           # Summarization templates
│   │   └── verification.py      # Verification templates
│   ├── model/                   # LLM wrappers
│   │   └── base_model.py
│   ├── evaluation/              # Grading logic
│   │   ├── evaluator.py
│   │   └── end_to_end.py
│   └── config/                  # Configuration
│       └── modality.py
├── environment/                 # Benchmark environment
│   ├── base_env.py
│   └── agentbench/
├── benchmark/                   # Benchmark runner
│   └── agentbench/
├── dataset/                     # Dataset (flat structure: dataset/{task_id}/)
├── results/                     # Benchmark results output
├── run_module.py                # Entry point
└── README.md
```

---

## Quick Import Reference

```python
# Individual imports
from modules.agent.base_agent import Agent, AgentInteractionResult
from modules.parser.base_parser import Parser
from modules.prompt import get_prompt
from modules.model.base_model import GPTWrapper
from modules.evaluation import Evaluator
from modules.config import ModalityConfig
from environment.base_env import Env  # Note: environment is at root level
```

---

## License

MIT License
