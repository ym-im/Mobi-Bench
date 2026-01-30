"""Verification prompt templates."""

from modules.prompt.common import PROMPT_PREFIX_VERIFICATION, PROMPT_PREFIX_VERIFICATION_HISTORY

# Single screen verification
VERIFICATION_ACTION_PROMPT_TEMPLATE_MM_SINGLE_SCREEN = (
    PROMPT_PREFIX_VERIFICATION
    + '\nThe (overall) user goal/request is: {goal}\n'
      'Here is a history of what you have done so far:\n{history}\n'
      'Now I want you to verify whether the next chosen action is correct.\n'
      'Here is the description of the screen before the action:'
      '\n{before_elements}\n'
      'On this screen you chose the following action: {action}\n\n'
      'Your task is to determine if the action is correct given the'
      ' screen before the action. The action is correct if it brings the user one step closer to the goal. It does not have to be the best option.\n'
      'Respond with the result in JSON format.\n'
      '- Include "correct" (boolean) indicating if the action is correct.\n'
      '- Include "explanation" (string) explaining the reasoning.\n'
      '- If the action is incorrect, include "feedback" (string) providing feedback on what went wrong and how to fix it if applicable, or "none" if no fixes are needed.\n\n'
      'Response format:\n'
      '{{\n'
      '  "correct": true/false,\n'
      '  "explanation": "Your explanation here.",\n'
      '  "feedback": "Explanation of how to fix the issue or none if no fixes are needed."\n'
      '}}\n\n'
      'Verification result: '
)

# Multi-screen verification (before and after)
VERIFICATION_ACTION_PROMPT_TEMPLATE_MM_MULTI_SCREEN = (
    PROMPT_PREFIX_VERIFICATION
    + '\nThe (overall) user goal/request is: {goal}\n\n'
      'Here is a history of what you have done so far:\n{history}\n\n'
      '***Now I want you to verify whether the chosen action is correct based'
      ' on the screen before and after the action.***\n\n'
      'Here is the UI representation (description) of the screen before the action (related with first image):'
      '\n{before_elements}\n\n'
      'On this screen you chose the following action:\n {action}\n\n'
      'Here is the UI representation (description) of the screen after the action (related with second image):'
      '\n{after_elements}\n\n'
      'To achieve a user\'s goal, you may need to go through multiple actions. You need to understand the history of previous actions and the current action. If the action is a reasonable path to achieving the user\'s goal, it is the correct action. It does not have to be the best option.\n\n'
      'Respond with the result in JSON format.\n'
      '- Include "correct" (boolean) indicating if the action is correct.\n'
      '- Include "explanation" (string) explaining the reasoning.\n'
      '- If the action is incorrect, include "feedback" (string) providing feedback on what went wrong and how to fix it if applicable, or "none" if no fixes are needed.\n\n'
      'Response format:\n'
      '{{\n'
      '  "correct": true/false,\n'
      '  "explanation": "Your explanation here. why you think the action is correct or incorrect.",\n'
      '  "feedback": "Explanation of how to fix the issue or none if no fixes are needed."\n'
      '}}\n\n'
      'Verification result: '
)

# Multi-screen verification for click actions (with red cross marker)
VERIFICATION_ACTION_PROMPT_TEMPLATE_MM_MULTI_SCREEN_CLICK = (
    PROMPT_PREFIX_VERIFICATION
    + '\nThe (overall) user goal/request is: {goal}\n\n'
      'Here is a history of what you have done so far:\n{history}\n\n'
      '***Now I want you to verify whether the chosen action is correct based'
      ' on the screen before and after the action.***\n\n'
      'Here is the UI representation (description) of the screen before the action (related with first image):'
      '\n{before_elements}\n\n'
      'On this screen you chose the following action(For the click action, the interaction is indicated by the RED cross in the first screen image.):\n{action}\n\n'
      'additionally, give you an index of the XML tags that contain the click coordinates for that action within the bound.(from the previous screen) The later the index mentioned, the closer it is to the last child node.(The closer it is to the last child node, the more it will be displayed at the top.) Use this as a guide to determine what UI you are interacting with (if not present, the tag was not extracted in the XML, so you\'ll have to judge by looking at the image):\n{related_xml_tags}\n\n'
      'Here is the UI representation (description) of the screen after the action (related with second image):'
      '\n{after_elements}\n\n'
      'To achieve a user\'s goal, you may need to go through multiple actions. You need to understand the history of previous actions and the current action. If the action is a reasonable path to achieving the user\'s goal, it is the correct action. It does not have to be the best option.\n\n'
      'Respond with the result in JSON format.\n'
      '- Include "correct" (boolean) indicating if the action is correct.\n'
      '- Include "explanation" (string) explaining the reasoning.\n'
      '- If the action is incorrect, include "feedback" (string) providing feedback on what went wrong and how to fix it if applicable, or "none" if no fixes are needed.\n\n'
      'Response format:\n'
      '{{\n'
      '  "correct": true/false,\n'
      '  "explanation": "Your explanation here. why you think the action is correct or incorrect.",\n'
      '  "feedback": "Explanation of how to fix the issue or none if no fixes are needed."\n'
      '}}\n\n'
      'Verification result: '
)

# Task/history verification
VERIFICATION_TASK_PROMPT_TEMPLATE_MM = (
    PROMPT_PREFIX_VERIFICATION_HISTORY
    + '\nThe (overall) user goal/request is: {goal}\n'
      'You will be provided with a list of action summaries that represent the'
      ' steps taken so far toward completing the task.\n\n'
      'Here is the list of action summaries (in chronological order):\n'
      '{action_history}\n\n'
      'Your task is to verify whether the current path is correct and aligned with achieving the goal.\n'
      'If the path is incorrect, provide feedback on what went wrong and how to correct it.\n\n'
      'Respond in JSON format with the following fields:\n'
      '- "correct" (boolean) indicating if the sequence of actions taken so far is correct.\n'
      '- "explanation" (string) summarizing why the path is or is not correct.\n'
      '- "feedback" (string) providing feedback on what went wrong and how to fix it if applicable, or "none" if no fixes are needed.\n\n'
      'Response format:\n'
      '{{\n'
      '  "correct": true/false,\n'
      '  "explanation": "Your explanation here.",\n'
      '  "feedback": "Explanation of how to fix the issue or none if no fixes are needed."\n'
      '}}\n\n'
      'Verification result: '
)
