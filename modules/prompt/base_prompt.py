"""
Base Prompt Abstract Class for MobiBench

This module defines the abstract interface for prompts. Create custom prompts
by inheriting from BasePrompt and implementing the required methods.

Example - Creating a Custom Prompt:
    ```python
    from modules.prompt.base_prompt import BasePrompt

    class MyCustomPrompt(BasePrompt):
        def __init__(self):
            super().__init__(name="my_custom_prompt")

        def get_system_prompt(self) -> str:
            return "You are an Android automation agent..."

        def get_action_guidelines(self) -> str:
            return '''
            Available actions:
            - click: {"action_type": "click", "index": <int>}
            - input: {"action_type": "input", "index": <int>, "params": {"text": "<str>"}}
            - scroll: {"action_type": "scroll", "direction": "<up|down|left|right>"}
            - navigate_back: {"action_type": "navigate_back"}
            - open_app: {"action_type": "open_app", "params": {"app": "<app_name>"}}
            - finish: {"action_type": "finish", "status": "complete"}
            '''

        def format_action_prompt(
            self,
            goal: str,
            history: list[str],
            ui_elements: str,
            **kwargs
        ) -> str:
            return f'''
            Goal: {goal}

            History:
            {self._format_history(history)}

            Current Screen:
            {ui_elements}

            {self.get_action_guidelines()}

            Output your action as JSON.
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
            Action taken: {action}
            Screen before: {before_elements}
            Screen after: {after_elements or 'N/A'}

            Summarize this step in one line.
            '''
    ```

Usage:
    ```python
    # Register and use custom prompt
    from prompts import get_prompt

    prompt = get_prompt("my_custom_prompt")
    action_prompt = prompt.format_action_prompt(
        goal="Open Settings app",
        history=["Opened home screen"],
        ui_elements="<screen>...</screen>"
    )
    ```
"""

import abc
from typing import Optional


class BasePrompt(abc.ABC):
    """Abstract base class for prompt templates.

    Prompts define how to format requests to the language model for:
    - Action selection (what to do next)
    - Step summarization (what happened)
    - Action verification (was the action correct)

    Custom prompts must implement:
    - get_system_prompt(): Base system instructions
    - get_action_guidelines(): Available actions and format
    - format_action_prompt(): Full action selection prompt
    - format_summary_prompt(): Step summarization prompt
    """

    def __init__(self, name: str = ""):
        """Initialize the prompt.

        Args:
            name: Unique identifier for this prompt.
        """
        self.name = name

    @abc.abstractmethod
    def get_system_prompt(self) -> str:
        """Get the base system prompt/instructions.

        Returns:
            System prompt string describing the agent's role.
        """
        pass

    @abc.abstractmethod
    def get_action_guidelines(self) -> str:
        """Get the action format guidelines.

        Returns:
            String describing available actions and their JSON format.
        """
        pass

    @abc.abstractmethod
    def format_action_prompt(
        self,
        goal: str,
        history: list[str],
        ui_elements: str,
        **kwargs
    ) -> str:
        """Format the action selection prompt.

        Args:
            goal: The user's task goal.
            history: List of previous step summaries.
            ui_elements: Parsed UI element descriptions.
            **kwargs: Additional context (few_shot, guidelines, etc.)

        Returns:
            Complete prompt string for action selection.
        """
        pass

    @abc.abstractmethod
    def format_summary_prompt(
        self,
        goal: str,
        action: str,
        before_elements: str,
        after_elements: Optional[str] = None,
        **kwargs
    ) -> str:
        """Format the step summarization prompt.

        Args:
            goal: The user's task goal.
            action: The action that was taken (JSON string).
            before_elements: UI elements before action.
            after_elements: UI elements after action (optional).
            **kwargs: Additional context.

        Returns:
            Complete prompt string for summarization.
        """
        pass

    def format_verification_prompt(
        self,
        goal: str,
        action: str,
        history: list[str],
        before_elements: str,
        after_elements: Optional[str] = None,
        **kwargs
    ) -> Optional[str]:
        """Format the action verification prompt (optional).

        Override this method to add verification capability.

        Args:
            goal: The user's task goal.
            action: The action to verify.
            history: Previous step summaries.
            before_elements: UI elements before action.
            after_elements: UI elements after action.
            **kwargs: Additional context.

        Returns:
            Verification prompt string, or None if not supported.
        """
        return None

    def _format_history(self, history: list[str]) -> str:
        """Helper to format history list as string.

        Args:
            history: List of step summaries.

        Returns:
            Formatted history string.
        """
        if not history:
            return "No previous actions."
        return "\n".join(f"Step {i+1}: {h}" for i, h in enumerate(history))

    def __str__(self) -> str:
        return f"Prompt({self.name})"

    def __repr__(self) -> str:
        return self.__str__()


# Default action guidelines that can be reused
DEFAULT_ACTION_GUIDELINES = '''
Available actions:

1. Click on a UI element:
   {"action_type": "click", "index": <element_index>}

2. Type text into a field:
   {"action_type": "input", "index": <element_index>, "params": {"text": "<text>"}}

3. Scroll the screen:
   {"action_type": "scroll", "direction": "<up|down|left|right>"}

4. Navigate back:
   {"action_type": "navigate_back"}

5. Open an app:
   {"action_type": "open_app", "params": {"app": "<app_name>"}}

6. Finish the task:
   {"action_type": "finish", "status": "complete"}
'''
