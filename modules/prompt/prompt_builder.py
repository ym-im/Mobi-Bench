"""Prompt builder - functions for action selection, summarization, and verification."""

import json

# Import constants from common module
from modules.prompt.common import (
    PROMPT_PREFIX_WITH_XML,
    PROMPT_PREFIX_WITHOUT_XML,
    PROMPT_PREFIX_SUMMARIZE,
)

# Import action selection templates
from modules.prompt.action import (
    REACT_ACTION_SELECTION_PROMPT_TEMPLATE,
    PURE_ACTION_SELECTION_PROMPT_TEMPLATE,
)

# Import examples
from modules.prompt.examples import (
    FEW_SHOT_ACTION_EXAMPLE,
    SCENARIO_SHOT_ACTION_EXAMPLE,
)

# Import summarization templates
from modules.prompt.summary import (
    POST_SUMMARIZATION_PROMPT_TEMPLATE,
    PRE_SUMMARIZATION_PROMPT_TEMPLATE,
    POST_SUMMARIZATION_PROMPT_TEMPLATE_MM,
    PRE_SUMMARIZATION_PROMPT_TEMPLATE_MM,
    POST_SUMMARIZATION_PROMPT_TEMPLATE_MM_CLICK,
    PRE_SUMMARIZATION_PROMPT_TEMPLATE_MM_CLICK,
)

# Import verification templates
from modules.prompt.verification import (
    VERIFICATION_ACTION_PROMPT_TEMPLATE_MM_SINGLE_SCREEN,
    VERIFICATION_ACTION_PROMPT_TEMPLATE_MM_MULTI_SCREEN,
    VERIFICATION_ACTION_PROMPT_TEMPLATE_MM_MULTI_SCREEN_CLICK,
    VERIFICATION_TASK_PROMPT_TEMPLATE_MM,
)


def _action_selection_prompt(
        goal: str,
        history: list[str],
        ui_elements_description: str,
        additional_guidelines: list[str] | None = None,
        mm: bool = False,
        isxml: bool = True,
        prompt_type: str = 'react'
) -> str:
    """Generate the prompt for the action selection.

    Args:
      goal: The current task goal.
      history: Summaries for previous steps.
      ui_elements_description: A list of descriptions for the UI elements.
      additional_guidelines: Task specific guidelines.

    Returns:
      The text prompt for action selection that will be sent to gpt4v.
    """
    # Build history text without any default starter line
    hist_text = ''
    for i, action_text in enumerate(history):
        hist_text += f"{action_text}\n"

    extra_guidelines = ''
    if additional_guidelines:
        extra_guidelines = 'For The Current Task:\n'
        for guideline in additional_guidelines:
            extra_guidelines += f'- {guideline}\n'

    if isxml:
        prefix = PROMPT_PREFIX_WITH_XML
    else:
        prefix = PROMPT_PREFIX_WITHOUT_XML

    if prompt_type == 'react':
        return REACT_ACTION_SELECTION_PROMPT_TEMPLATE.format(
            prefix=prefix,
            history=hist_text,
            goal=goal,
            ui_elements_description=ui_elements_description
            if ui_elements_description
            else 'Not available',
            additional_guidelines=extra_guidelines,
        )
    elif prompt_type == 'pure_action':
        # Ensure history is a newline-joined string, not a Python list repr
        return PURE_ACTION_SELECTION_PROMPT_TEMPLATE.format(
            prefix=prefix,
            few_shot_example='',
            history=hist_text,
            goal=goal,
            ui_elements_description=ui_elements_description
            if ui_elements_description
            else 'Not available',
            additional_guidelines=extra_guidelines,
        )
    elif prompt_type == 'few_shot':
        return PURE_ACTION_SELECTION_PROMPT_TEMPLATE.format(
            prefix=prefix,
            few_shot_example=FEW_SHOT_ACTION_EXAMPLE,
            history=hist_text,
            goal=goal,
            ui_elements_description=ui_elements_description
            if ui_elements_description
            else 'Not available',
            additional_guidelines=extra_guidelines,
        )
    elif prompt_type == 'scenario_shot':
        return PURE_ACTION_SELECTION_PROMPT_TEMPLATE.format(
            prefix=prefix,
            few_shot_example=SCENARIO_SHOT_ACTION_EXAMPLE,
            history=hist_text,
            goal=goal,
            ui_elements_description=ui_elements_description
            if ui_elements_description
            else 'Not available',
            additional_guidelines=extra_guidelines,
        )
    elif prompt_type == 'f-react':
        return REACT_ACTION_SELECTION_PROMPT_TEMPLATE.format(
            prefix=prefix + '\n' + FEW_SHOT_ACTION_EXAMPLE,
            history=hist_text,
            goal=goal,
            ui_elements_description=ui_elements_description
            if ui_elements_description
            else 'Not available',
            additional_guidelines=extra_guidelines,
        )


def _verify_action_prompt(goal: str, action: str, history: list, before_elements: str, mm: bool = True) -> str:
    if history:
        history = '\n'.join(history)
    else:
        history = ''

    if mm:
        return VERIFICATION_ACTION_PROMPT_TEMPLATE_MM_SINGLE_SCREEN.format(
            goal=goal,
            action=action,
            history=history,
            before_elements=before_elements,
        )
    else:
        return None


def _summarize_prompt(
        goal: str,
        action: str,
        reason: str,
        before_elements: str,
        after_elements: str,
        mm: bool = False,
        isxml: bool = True,
        summary_type: str = 'post'
) -> str:
    """Generate the prompt for the summarization step.

    Args:
      goal: The overall goal.
      action: The action picked for the step.
      reason: The reason why pick the action.
      before_elements: Information for UI elements on the before screenshot.
      after_elements: Information for UI elements on the after screenshot.

    Returns:
      The text prompt for summarization that will be sent to gpt4v.
    """

    action = json.loads(action)

    if summary_type == 'post':
        return POST_SUMMARIZATION_PROMPT_TEMPLATE_MM.format(
            prefix=PROMPT_PREFIX_SUMMARIZE,
            goal=goal,
            action=action,
            before_elements=before_elements if before_elements else 'Not available',
            after_elements=after_elements if after_elements else 'Not available'
        )
    elif summary_type == 'pre':
        return PRE_SUMMARIZATION_PROMPT_TEMPLATE_MM.format(
            prefix=PROMPT_PREFIX_SUMMARIZE,
            goal=goal,
            action=action,
            before_elements=before_elements if before_elements else 'Not available',
        )
    else:
        return PRE_SUMMARIZATION_PROMPT_TEMPLATE.format(
            prefix=PROMPT_PREFIX_SUMMARIZE,
            goal=goal,
            action=action,
            reason=reason,
            before_elements=before_elements if before_elements else 'Not available',
            after_elements=after_elements if after_elements else 'Not available',
        )


def _verify_action_prompt_after(goal: str, action: str, history: list, before_elements: str, after_elements: str, mm: bool = True) -> str:
    related_xml_tags = ''

    if history:
        history = '\n'.join(history)
    else:
        history = ''

    action = json.loads(action)

    if mm:
        if action["action_type"] == "click":
            return VERIFICATION_ACTION_PROMPT_TEMPLATE_MM_MULTI_SCREEN_CLICK.format(
                goal=goal,
                action={"action_type": "click", "clicked_coordinates": action["clicked_coordinates"]},
                history=history,
                before_elements=before_elements,
                after_elements=after_elements,
                related_xml_tags=action["clicked_index"],
            )
        else:
            return VERIFICATION_ACTION_PROMPT_TEMPLATE_MM_MULTI_SCREEN.format(
                goal=goal,
                action=action,
                history=history,
                before_elements=before_elements,
                after_elements=after_elements,
            )
    else:
        return None


def _verify_history_prompt(goal: str, history: list, mm: bool = True) -> str:
    if history:
        history = '\n'.join(history)
    else:
        history = ''

    if mm:
        return VERIFICATION_TASK_PROMPT_TEMPLATE_MM.format(
            goal=goal,
            action_history=history,
        )
    else:
        return None
