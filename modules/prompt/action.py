"""Action selection prompt templates."""

# React style: outputs reason + action
REACT_ACTION_SELECTION_PROMPT_TEMPLATE = (
    '{prefix}'
    + '\nThe current user goal/request is: {goal}'
    + '\n\nHere is a history of what you have done so far:\n{history}'
    + '\n\nHere is a representation of UI elements on the current'
      ' screen:\n<screen>{ui_elements_description}</screen>\n\n'
    + '{additional_guidelines}'
    + '\n\nNow output an action from the above list in the correct JSON format.'
    ' Your answer must be only the JSON object representing the action '
    + 'following the reason why you do that. Your answer should look like:\n'
    + 'Do not include any additional text or explanation in your answer.\n'
    + 'Do not use double brakets in your answer, just use single brackets.\n'
    + 'example: {{"Reason": "...","Action": {{"action_type":...}}}}\n\n'
    + 'Your Answer:\n'
)

# Pure action style: outputs action only (no reason)
PURE_ACTION_SELECTION_PROMPT_TEMPLATE = (
    '{prefix}'
    + '\n{few_shot_example}'
    + '\nThe current user goal/request is: {goal}'
    + '\n\nHere is a history of what you have done so far:\n{history}'
    + '\n\nHere is a representation of UI elements on the current'
    ' screen:\n<screen>{ui_elements_description}</screen>\n\n'
    + '{additional_guidelines}'
    + '\n\nNow output an action from the above list directly in the correct JSON format.'
    ' Your answer must be only the JSON object representing the action.\n'
    + 'Do not include any additional text or explanation in your answer.\n'
    + 'Do not use double brakets in your answer, just use single brackets.\n'
    + 'example: {{"action_type":...}}\n\n'
    + '\nYour Answer:\n'
)
