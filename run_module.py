# Standard library imports
import importlib
import gc
from collections.abc import Sequence

# Load environment variables FIRST before any other imports
from dotenv import load_dotenv
load_dotenv()

# Third-party imports
from absl import app, flags, logging

# Module imports
from modules.agent.base_agent import Agent
from modules.agent.hybrid.hybrid_agent import HybridAgent
from modules.agent.text_only.text_only_agent import TextOnlyAgent
from benchmark.agentbench.benchmark_agentbench import BenchmarkAgentBench
from environment.base_env import Env
from environment.agentbench.agentbench_env import AgentBenchEnv
from modules.model.base_model import Model, GPTWrapper


# Flag definitions
_PARSER_NAME = flags.DEFINE_string("parser_name", "a11y_html", "The name of the parser to use")
_PROMPT_NAME = flags.DEFINE_string("prompt_name", "react", "The name of the prompt to use")
_AGENT_NAME = flags.DEFINE_string("agent_name", "hybrid", "The name of the agent to use")
_MODEL_NAME = flags.DEFINE_string("model_name", "gpt-5.2", "The name of the model to use")
_ENV_NAME = flags.DEFINE_string("env_name", "agentbench", "The name of the environment to use")
_BENCHMARK_NAME = flags.DEFINE_string("benchmark_name", "agentbench", "The name of the benchmark to use")
_SUMMARY_NAME = flags.DEFINE_string("summary_name", "pre", "The name of the summary to use")
_REFLECTION_NAME = flags.DEFINE_string("reflection_name", "no_reflection", "The name of the reflection to use")
_REFLECTION_MODEL_NAME = flags.DEFINE_string("reflection_model_name", "gpt-5.2", "The name of the reflection model to use")
_SUMMARY_MODEL_NAME = flags.DEFINE_string("summary_model_name", "gpt-5.2", "The name of the summary model to use")
_SOM_MODE = flags.DEFINE_string("som_mode", "som", "Whether to use som or nosom mode")
_SAVE_SCREENSHOTS = flags.DEFINE_bool("save_screenshots", False, "Whether to persist screenshots during execution")
_USE_OPENROUTER = flags.DEFINE_bool("use_openrouter", False, "Use OpenRouter API instead of OpenAI Responses API")
_REASONING_EFFORT = flags.DEFINE_string(
    "reasoning_effort", "",
    "Reasoning effort for reasoning models such as gpt-5.1 (none|low|medium|high). Empty = do not send.",
)
_TEXT_VERBOSITY = flags.DEFINE_string(
    "text_verbosity", "",
    "Responses API text verbosity (low|medium|high). Empty = API default.",
)


def _new_model(name: str) -> "GPTWrapper":
    """Builds a model wrapper with the shared API and reasoning settings."""
    return GPTWrapper(
        name,
        use_openrouter=_USE_OPENROUTER.value,
        reasoning_effort=_REASONING_EFFORT.value or None,
        text_verbosity=_TEXT_VERBOSITY.value or None,
    )


def load_prompt_module(agent_name: str = None):
    """Load prompt module."""
    try:
        module = importlib.import_module("modules.prompt.prompt_builder")
        return module
    except ModuleNotFoundError:
        raise ImportError(f"No prompt module found for agent: {agent_name}")


def _get_parser():
    """Gets parser."""
    print("Initializing parser")
    parser = None
    if _PARSER_NAME.value == "a11y_html":
        from modules.parser.a11y_html.a11y_html_parser_v2 import A11yHtmlParser
        parser = A11yHtmlParser()
    elif _PARSER_NAME.value == "a11y_ui_list":
        from modules.parser.a11y_ui_list.a11y_ui_list_parser import A11yUiListParser
        parser = A11yUiListParser()
    elif _PARSER_NAME.value == "image_annotation":
        from modules.parser.image_annotation.image_annotation_parser import ImageAnnotationParser
        parser = ImageAnnotationParser()
    else:
        raise ValueError(f"Unknown parser: {_PARSER_NAME.value}")
    return parser


def _get_model():
    """Initialize main model."""
    print(f"Initializing main model (OpenRouter={_USE_OPENROUTER.value})")
    return _new_model(_MODEL_NAME.value)


def _get_reflection_model():
    """Initialize reflection model only if needed."""
    if _REFLECTION_NAME.value == "no_reflection":
        return None
    print("Initializing reflection model")
    return _new_model(_REFLECTION_MODEL_NAME.value)


def _get_summary_model():
    """Initialize summary model only if needed."""
    if _SUMMARY_NAME.value in ["none", "no_summary"]:
        return None
    print("Initializing summary model")
    return _new_model(_SUMMARY_MODEL_NAME.value)


def _optimize_model_instances(main_model, reflection_model, summary_model):
    """Optimize model instances to avoid duplicate creation for same model names."""
    if reflection_model and _REFLECTION_MODEL_NAME.value == _MODEL_NAME.value:
        reflection_model = main_model
        print("Reusing main model for reflection")

    if summary_model and _SUMMARY_MODEL_NAME.value == _MODEL_NAME.value:
        summary_model = main_model
        print("Reusing main model for summary")

    if (reflection_model and summary_model and
        _REFLECTION_MODEL_NAME.value == _SUMMARY_MODEL_NAME.value and
        reflection_model != main_model):
        summary_model = reflection_model
        print("Reusing reflection model for summary")

    return main_model, reflection_model, summary_model


def _get_agent(env: Env, model: Model, summary_model: Model, reflection_model: Model, prompt, summary_type: str = "post", prompt_type: str = "react", reflection_type: str = "pre", som_mode: str = "som"):
    """Gets agent."""
    print("Initializing agent")
    agent = None
    if _AGENT_NAME.value == "hybrid":
        agent = HybridAgent(model, reflection_model, summary_model, env, prompt, summary_type, prompt_type, reflection_type, som_mode=som_mode, save_screenshots=_SAVE_SCREENSHOTS.value)
    elif _AGENT_NAME.value == "text_only":
        agent = TextOnlyAgent(model, reflection_model, summary_model, env, prompt, summary_type, prompt_type, reflection_type, som_mode=som_mode, save_screenshots=_SAVE_SCREENSHOTS.value)
    else:
        raise ValueError(f"Unknown agent: {_AGENT_NAME.value}")
    return agent


def _get_env():
    """Gets environment."""
    print("Initializing environment")
    if _ENV_NAME.value == 'agentbench':
        return AgentBenchEnv(_get_parser(), _ENV_NAME.value)
    else:
        raise ValueError(f"Unknown environment: {_ENV_NAME.value}")


def _get_benchmark(env: Env, agent: Agent):
    """Gets benchmark."""
    if _BENCHMARK_NAME.value == "agentbench":
        return BenchmarkAgentBench(_BENCHMARK_NAME.value, env, agent)
    else:
        raise ValueError(f"Unknown benchmark: {_BENCHMARK_NAME.value}")


def main(argv: Sequence[str]) -> None:
    """Main function to run experiments."""
    del argv
    env = _get_env()
    model = _get_model()
    reflection_model = _get_reflection_model()
    summary_model = _get_summary_model()

    model, reflection_model, summary_model = _optimize_model_instances(
        model, reflection_model, summary_model
    )

    prompt = load_prompt_module(_PROMPT_NAME.value)
    agent = _get_agent(
        env,
        model,
        summary_model,
        reflection_model,
        prompt,
        _SUMMARY_NAME.value,
        _PROMPT_NAME.value,
        _REFLECTION_NAME.value,
        _SOM_MODE.value,
    )
    benchmark = _get_benchmark(env, agent)

    benchmark.run()

    print(f"\n{'='*50}")
    print("Cleaning up")
    print(f"{'='*50}\n")

    if hasattr(agent, 'history'):
        for step_data in agent.history:
            step_data['before_screenshot'] = None
            step_data['after_screenshot'] = None
            step_data['before_raw_screenshot'] = None
            step_data['after_raw_screenshot'] = None

    del benchmark
    del agent
    del env
    del model
    if reflection_model is not None:
        del reflection_model
    if summary_model is not None:
        del summary_model

    gc.collect()
    print("Cleanup completed. Memory freed.\n")


if __name__ == "__main__":
    app.run(main)
