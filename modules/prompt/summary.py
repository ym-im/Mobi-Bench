"""Summarization prompt templates."""

from modules.prompt.common import PROMPT_PREFIX_SUMMARIZE

# Text-only summarization
POST_SUMMARIZATION_PROMPT_TEMPLATE = (
    '{prefix}'
    + '\nThe (overall) user goal/request is:{goal}\n'
      'Now I want you to summerize the latest step based on the action you'
      ' picked and descriptions of the screen before and after the action.\n'
      'Here is the UI representation (description) of the screen before the action:'
      '\n{before_elements}\n'
      'On this screen, you have performed the following action: \n{action}\n'
      'Based on the reason: \n{reason}\n'
      'After the action, the screen is now:\n{after_elements}\n'
      '\nBy comparing the descriptions for the two screenshots and the action'
      ' performed, give a brief summary of this step.'
      ' This summary will be added to action history and used in future action'
      ' selection, so try to include essential information you think that will'
      ' be most useful for future action selection like'
      ' what you intended to do, why, if it worked as expected, if not'
      ' what might be the reason (be critical, the action/reason might not be'
      ' correct), what should/should not be done next and so on. Some more'
      ' rules/tips you should follow:\n'
      '- Keep it short and in one line.\n'
      "- Some actions (like `answer`, `wait`) don't involve screen change,"
      ' you can just assume they work as expected.\n'
      '- Given this summary will be added into action history, it can be used as'
      ' memory to include information that needs to be remembered, or shared'
      ' between different apps.\n\n'
      'Summary of this step: '
)

PRE_SUMMARIZATION_PROMPT_TEMPLATE = (
    '{prefix}'
    + '\nThe (overall) user goal/request is:{goal}\n'
    + 'Now I want you to summerize the latest step based on the action you'
    ' picked and the description of the screen before the action.\n'
    'Here is the HTML representation (description) of the screen before the action:'
    '\n{before_elements}\n'
    'On this screen, you have performed the following action: \n{action}\n'
    'Based on the reason: \n{reason}\n'
    + '\nBased on the screen description, the action performed, and the reason,'
    ' give a brief summary of this step.'
    ' This summary will be added to action history and used in future action'
    ' selection, so try to include essential information you think that will'
    ' be most useful for future action selection like'
    ' what you intended to do, why you chose this action, and what you expect to happen as a result. Some more'
    ' rules/tips you should follow:\n'
    '- Keep it short and in one line.\n'
    "- Some actions (like `answer`, `wait`) don't involve screen change,"
    ' you can just assume they work as expected.\n'
    '- Given this summary will be added into action history, it can be used as'
    ' memory to include information that needs to be remembered, or shared'
    ' between different apps.\n\n'
    'Summary of this step: '
)

# Multimodal summarization (with images)
POST_SUMMARIZATION_PROMPT_TEMPLATE_MM = (
    PROMPT_PREFIX_SUMMARIZE
    + '\nThe (overall) user goal/request is:{goal}\n\n'
      'Now I want you to summerize the latest step based on the action you'
      ' pick with the reason and descriptions for the before and after (the'
      ' action) screenshots.\n\n'
      'Here is the UI representation (description) of the screen before the action (related with first image):'
      '\n{before_elements}\n\n'
      'On this screen you chose the following action:\n {action}\n\n'
      'Here is the UI representation (description) of the screen after the action (related with second image):'
      '\n{after_elements}\n\n'
      'By comparing the descriptions for the two screenshots and the action'
      ' performed, give a brief summary of this step.'
      ' This summary will be added to action history and used in future action'
      ' selection, so try to include essential information you think that will'
      ' be most useful for future action selection like'
      ' what you intended to do, why, if it worked as expected, if not'
      ' what might be the reason (be critical, the action/reason might not be'
      ' correct), what should/should not be done next and so on. Some more'
      ' rules/tips you should follow:\n'
      '- Keep it short and in one line.\n'
      "- Some actions (like answer, wait) don't involve screen change,"
      ' you can just assume they work as expected.\n'
      '- Given this summary will be added into action history, it can be used as'
      ' memory to include information that needs to be remembered, or shared'
      ' between different apps.\n\n'
      'Summary of this step: '
)

PRE_SUMMARIZATION_PROMPT_TEMPLATE_MM = (
    PROMPT_PREFIX_SUMMARIZE
    + '\nThe (overall) user goal/request is:{goal}\n\n'
    + 'Now I want you to summerize the latest step based on the action you'
    ' pick with the reason and the description for the before (the'
    ' action) screenshot.\n\n'
    'Here is the UI representation (description) of the screen before the action (related with the image):'
    '\n{before_elements}\n\n'
    'On this screen you chose the following action:\n {action}\n\n'
    + '\nBased on the screen description, the action performed, and the reason,'
    ' give a brief summary of this step.'
    ' This summary will be added to action history and used in future action'
    ' selection, so try to include essential information you think that will'
    ' be most useful for future action selection like'
    ' what you intended to do, why you chose this action, and what you expect to happen as a result. Some more'
    ' rules/tips you should follow:\n'
    '- Keep it short and in one line.\n'
    "- Some actions (like answer, wait) don't involve screen change,"
    ' you can just assume they work as expected.\n'
    '- Given this summary will be added into action history, it can be used as'
    ' memory to include information that needs to be remembered, or shared'
    ' between different apps.\n\n'
    'Summary of this step: '
)

# Click-specific multimodal summarization (with red cross marker)
POST_SUMMARIZATION_PROMPT_TEMPLATE_MM_CLICK = (
    PROMPT_PREFIX_SUMMARIZE
    + '\nThe (overall) user goal/request is:{goal}\n\n'
      'Now I want you to summerize the latest step based on the action you'
      ' pick with the reason and descriptions for the before and after (the'
      ' action) screenshots.\n\n'
      'Here is the UI representation (description) of the screen before the action (related with first image):'
      '\n{before_elements}\n\n'
      'On this screen you chose the following action(For the click action, the interaction is indicated by the RED cross in the first screen image.):\n{action}\n\n'
      'additionally, give you an index of the XML tags that contain the click coordinates for that action within the bound.(from the previous screen) The later the index mentioned, the closer it is to the last child node.(The closer it is to the last child node, the more it will be displayed at the top.) Use this as a guide to determine what UI you are interacting with (if not present, the tag was not extracted in the XML, so you\'ll have to judge by looking at the image):\n{related_xml_tags}\n\n'
      'Here is the UI representation (description) of the screen after the action (related with second image):'
      '\n{after_elements}\n\n'
      'By comparing the descriptions for the two screenshots and the action'
      ' performed, give a brief summary of this step.'
      ' This summary will be added to action history and used in future action'
      ' selection, so try to include essential information you think that will'
      ' be most useful for future action selection like'
      ' what you intended to do, why, if it worked as expected, if not'
      ' what might be the reason (be critical, the action/reason might not be'
      ' correct), what should/should not be done next and so on. Some more'
      ' rules/tips you should follow:\n'
      '- Keep it short and in one line.\n'
      "- Some actions (like answer, wait) don't involve screen change,"
      ' you can just assume they work as expected.\n'
      '- Given this summary will be added into action history, it can be used as'
      ' memory to include information that needs to be remembered, or shared'
      ' between different apps.\n\n'
      'Summary of this step: '
)

PRE_SUMMARIZATION_PROMPT_TEMPLATE_MM_CLICK = (
    PROMPT_PREFIX_SUMMARIZE
    + '\nThe (overall) user goal/request is:{goal}\n\n'
    + 'Now I want you to summerize the latest step based on the action you'
    ' pick with the reason and the description for the before (the'
    ' action) screenshot.\n\n'
    'Here is the UI representation (description) of the screen before the action (related with the image):'
    '\n{before_elements}\n\n'
    'On this screen you chose the following action(For the click action, the interaction is indicated by the RED cross in the image.):\n{action}\n\n'
    'additionally, give you an index of the XML tags that contain the click coordinates for that action within the bound.(from the previous screen) The later the index mentioned, the closer it is to the last child node.(The closer it is to the last child node, the more it will be displayed at the top.) Use this as a guide to determine what UI you are interacting with (if not present, the tag was not extracted in the XML, so you\'ll have to judge by looking at the image):\n{related_xml_tags}\n\n'
    + 'By comparing the description for the screenshot and the action'
    ' performed, give a brief summary of this step.'
    ' This summary will be added to action history and used in future action'
    ' selection, so try to include essential information you think that will'
    ' be most useful for future action selection like'
    ' what you intended to do, why you chose this action, and what you expect to happen as a result. Some more'
    ' rules/tips you should follow:\n'
    '- Keep it short and in one line.\n'
    "- Some actions (like answer, wait) don't involve screen change,"
    ' you can just assume they work as expected.\n'
    '- Given this summary will be added into action history, it can be used as'
    ' memory to include information that needs to be remembered, or shared'
    ' between different apps.\n\n'
    'Summary of this step: '
)
