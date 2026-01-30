# Prompts module for MobiBench
from modules.prompt.base_prompt import BasePrompt, DEFAULT_ACTION_GUIDELINES

# Registry for custom prompts
_PROMPT_REGISTRY: dict[str, type[BasePrompt]] = {}


def register_prompt(name: str):
    """Decorator to register a custom prompt class.

    Example:
        @register_prompt("my_prompt")
        class MyPrompt(BasePrompt):
            ...
    """
    def decorator(cls):
        _PROMPT_REGISTRY[name] = cls
        return cls
    return decorator


def get_prompt(name: str) -> BasePrompt:
    """Get a registered prompt by name.

    Args:
        name: The prompt name.

    Returns:
        Instantiated prompt object.

    Raises:
        ValueError: If prompt name not found.
    """
    if name not in _PROMPT_REGISTRY:
        raise ValueError(
            f"Unknown prompt: {name}. "
            f"Available prompts: {list(_PROMPT_REGISTRY.keys())}"
        )
    return _PROMPT_REGISTRY[name]()


def list_prompts() -> list[str]:
    """List all registered prompt names."""
    return list(_PROMPT_REGISTRY.keys())


__all__ = [
    'BasePrompt',
    'DEFAULT_ACTION_GUIDELINES',
    'register_prompt',
    'get_prompt',
    'list_prompts',
]
