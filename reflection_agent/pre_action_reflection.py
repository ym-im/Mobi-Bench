import os
import re

from utils import log, generate_numbered_list

from PIL import Image, ImageDraw, ImageFont
import xml.etree.ElementTree as ET
from modules.parser.a11y_html.a11y_html_parser import A11yHtmlParser
from modules.model.base_model import GPTWrapper
import json
import time


class PreActionReflectionAgent:
    def __init__(self, save_path: str, parser=None, reflection_model=None):
        if reflection_model is not None:
            self.GPT = reflection_model
        else:
            # 기본값으로 gpt-4o-mini 사용 (하위 호환성)
            self.GPT = GPTWrapper("gpt-4o-mini", temperature=0.0)
        self.parser = parser if parser else A11yHtmlParser()
        self.save_path = save_path
        self.step_count = 0
        self.name = "Pre_action_reflection_agent"

    def reset(self, app_name: str, instruction: str):
        self.app_name = app_name
        self.instruction = instruction
        self.history = []
    
    def save_highlighted_element(self, image, action):
        coords = action.get('bounds').replace('][', ',').strip('[]').split(',')
        print(coords)
        try:
            x1, y1, x2, y2 = map(float, coords)
        except ValueError:
            log(f"Invalid bounds format: {action.get('bounds')}", 'red')
            path = os.path.join(self.save_path, f'{self.step_count}_highlighted.png')
            image.save(path)
            self.step_count += 1
            return path

        draw = ImageDraw.Draw(image)

        cx = (int(x1) + int(x2)) // 2
        cy = (int(y1) + int(y2)) // 2

        border_width = 10
        draw.rectangle([x1, y1, x2, y2], outline="red", width=border_width)

        radius = 15
        draw.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], outline="blue", width=20, fill="blue")

        # 파일 저장
        path = os.path.join(self.save_path, f'{self.step_count}_highlighted.png')
        image.save(path)
        self.step_count += 1
        return path

    def pre_action_reflection(self, result_path: str, action: dict, som_screenshot, parsed_xml: str, history, is_input_check: bool = False):
        #som_screenshot, parsed_xml = self.parser.SoM(screenshot, xml)

        listed_history = [
            'Step ' + str(i + 1) + ': ' + step_info['summary']
            for i, step_info in enumerate(history[:-1])
        ]

        if action.get("action_type") != "navigate_back" and action.get("action_type") != "finish" and action.get("action_type") != "scroll" and action.get("bounds") != None:
            #action['index'] = self.parser.find_element_by_bounds(action["bounds"]).get('index')

            path = os.path.join(result_path, f'{self.step_count}_highlighted.png')
            if not os.path.exists(path):
                path = self.save_highlighted_element(som_screenshot, action)

            action.pop("bounds")
        else:
            tmp_saving_som_path = self.save_path + "/tmp_som.png"
            os.makedirs(os.path.dirname(tmp_saving_som_path), exist_ok=True)
            som_screenshot.save(tmp_saving_som_path)
            path = tmp_saving_som_path
        
        if "default" in action.keys():
            action.pop("default")

        if "params" in action.keys():
            if "text" in action["params"].keys():
                action["text"] = action["params"]["text"]
                action.pop("params")
            elif "direction" in action["params"].keys():
                action["direction"] = action["params"]["direction"]
                action.pop("params")
        
        system_prompt = VERIFICATION_ACTION_PROMPT_TEMPLATE_MM_SINGLE_SCREEN.format(
            goal=self.instruction,
            app_name=self.app_name,
            history=listed_history,
            before_elements=parsed_xml,
            action=action
        )

        if is_input_check:
            # Input check mode: return input validation info without GPT call
            input_info = {
                "system_prompt": system_prompt,
                "image_path": path,
                "parsed_xml": parsed_xml,
                "processed_action": action,
                "history": self.history
            }
            print("=== PRE-ACTION REFLECTION INPUT CHECK ===")
            print(f"System Prompt Length: {len(system_prompt)}")
            print(f"Image Path: {path}")
            print(f"Parsed XML Length: {len(parsed_xml)}")
            print(f"Processed Action: {action}")
            print(f"History Length: {len(self.history)}")
            print("=========================================")
            return True, "Input check completed", input_info

        # GPT 호출 및 히스토리 업데이트
        retry = 0
        max_retry = 3
        while retry < max_retry:
            try:
                raw_result, response_generation = self.GPT.query_mm(system_prompt, som_screenshot)
                if raw_result:
                    start_index = raw_result.find('{')
                    end_index = raw_result.rfind('}')
                    if start_index == -1 or end_index == -1:
                        log(f"Invalid JSON format in response (retry {retry+1})", 'red')
                        retry += 1
                        continue
                    break
                else:
                    log(f"No response from GPT (retry {retry+1})", 'red')
                    retry += 1
            except Exception as e:
                log(f"GPT query failed (retry {retry+1}): {e}", 'red')
                retry += 1
                if retry >= max_retry:
                    log("All retries failed. Returning empty response.", 'red')
                    return False, "No response from GPT", {}

        # simplified: no reflection model call timing log

        if start_index != -1 and end_index != -1:
            json_part = raw_result[start_index:end_index+1]
            result = json.loads(json_part)

        with open(os.path.join(result_path, "response.txt"), 'a') as f:
                f.write(json.dumps({
                    "type": "reflection",
                    "app_name": self.app_name,
                    "instruction": self.instruction,
                    "correct": result.get("correct", False),
                    "feedback": result.get("feedback", ""),
                    "explanation": result.get("explanation", ""),
                    "generation": response_generation if 'response_generation' in locals() else None
                }) + ',\n')

        print(result)
        return result["correct"], result["feedback"], result
    
    def action_history_checking(self):    
        system_prompt = HISTORY_VERIFICATION_PROMPT_TEMPLATE.format(
            goal=self.instruction,
            app_name=self.app_name,
            action_history=generate_numbered_list(self.history)
        )
        result = self.GPT.text_query(system_prompt, "")
        return result["answer"]["correct"], result["answer"]["feedback"], result
    
PROMPT_PREFIX_VERIFICATION = (
    'You are an agent capable of operating an Android phone on behalf of a user.\n\n'
    'The current step is to verify the action you performed. Based on the resources provided, determine whether the action you decided to take to achieve your GOAL was correct. The process of how you decided on this action will be explained to you.:\n\n'
    'Tasks described in the request/goal are executed step by step, progressing through actions on the phone. When a user request is given, you attempt to complete the task step by step. At each step, a list of descriptions for most UI elements on the current screen will be provided (each element can be specified by an index). Additionally, the history of actions you previously performed will also be provided. Based on this information and the goal, you must select one of the tasks from the following list (including action descriptions and JSON format) and output the selected task in the correct JSON format.\n\n'
)

ACTION_EXAMPLE_LIST_PREFIX = (
    'action example list:\n'
    '- Click/tap on a UI element (specified by its index) on the screen:\n'
    ' `{{"action_type": "click", "index": "<index of the interaction element>"}}`.\n\n'
    '- Long press on a UI element (specified by its index) on the screen:\n'
    ' `{{"action_type": "long-click", "index": "<index of the interaction element>"}}`\n\n'
    '- Type text into keyboard, this'
    ' action contains clicking the text field, typing in the text and pressing'
    ' the enter, so no need to click on the target field to start:\n'
    ' `{{"action_type": "input", "text": "<text_input>", "index": "<index of the interaction element>"}}`\n\n'
    '- Scroll the screen in one of the four'
    ' directions:\n'
    ' `{{"action_type": "scroll", "direction": "<up, down, left, right>", "index": "<index of the interaction element>"}}`\n\n'
    '- go back to the previous screen, this action is used when you think you have done something wrong and want to go back:\n' 
    '- Navigate back: `{{"action_type": "navigate_Back"}}`\n\n'
    '- finish the task, this action is used when you think you have completed the task:\n'
    ' `{{"action_type": "finish"}}`\n'
)

VERIFICATION_ACTION_PROMPT_TEMPLATE_MM_SINGLE_SCREEN = (
    PROMPT_PREFIX_VERIFICATION + ACTION_EXAMPLE_LIST_PREFIX
    + '\nThe (overall) user goal/request is: {goal} / App name: {app_name}\n'
    'Here is a history of what you have done so far:\n0. open the app\n{history}\n\n'
    'Now I want you to verify whether the next chosen action is correct.\n'
    'Here is the HTML representation (description) of the screen before the action (related with the screenshot image):'
    '\n{before_elements}\n\n'
    'On this screen you choose the following action(For the given action, the real interaction position is indicated by the RED UI BOX and BLUE CIRCLE in the screenshot image. If the index selection looks like wrong, you can refernece the this blue interaction position. Becuase the real interaction is occurred on the blue circle position.): {action}\n\n'
    'Your task is to determine if the action is correct given the'
    ' screen before the action. The action is correct if it brings the user one step closer to the goal. It does not have to be the best option.\n'
    'Respond with the result in JSON format.\n'
    '- Include "correct" (boolean) indicating if the action is correct.\n'
    '- Include "explanation" (string) explaining the reasoning.\n'
    '- If the action is incorrect, include "feedback" (string) providing feedback on what went wrong and how to fix it if applicable, or "none" if no fixes are needed.\n\n'
    '!!You must respond in json format!!:\n'
    '{{\n'
    '  "index_interpretation": "<Your interpretation of the target index UI element.>",\n'
    '  "blue_circle_in_red_box_interpretation": "<Your interpretation of the blue circle(the action interaction position).>",\n'
    '  "predication_action_result": "<Your prediction of the action result.>",\n'
    '  "action_interpretation": "<short description of the action. do not include the specific index and prediction result. Don\'t start \'the user\' start. start with nominalization.>",\n'
    '  "explanation": "<Your explanation about correct or incorrect.>",\n'
    '  "correct": true or false,\n'
    '  "feedback": "<Explanation of how to fix the issue or none if no fixes are needed.>"\n'
    '}}\n\n'
    'Verification result(json format[when action is scroll, more concentrated make json format]): '
)

PROMPT_PREFIX_HISTORY_VERIFICATION = (
    'You are an agent capable of operating an Android phone on behalf of a user.\n\n'
    'The current step is to verify the action history you performed. Based on the resources provided, determine whether the action history you decided to take to achieve your GOAL was correct. The process of how you decided on this action will be explained to you.:\n\n'
    'Tasks described in the request/goal are executed step by step, progressing through actions on the phone. When a user request is given, you attempt to complete the task step by step. At each step, a list of descriptions for most UI elements on the current screen will be provided (each element can be specified by an index). Additionally, the history of actions you previously performed will also be provided. Based on this information and the goal, you must select one of the tasks from the following list (including action descriptions and JSON format) and output the selected task in the correct JSON format.\n\n'
)

HISTORY_VERIFICATION_PROMPT_TEMPLATE = (
    PROMPT_PREFIX_HISTORY_VERIFICATION + ACTION_EXAMPLE_LIST_PREFIX
    + '\nThe (overall) user goal/request is: {goal} / App name: {app_name}\n'
    'You will be provided with a list of action summaries that represent the'
    ' steps taken so far toward completing the task.\n\n'
    'Here is the list of action summaries (in chronological order):\n'
    '0. open the app\n{action_history}\n\n'
    'Your task is to verify whether the current path is correct and aligned with achieving the goal.\n'
    'If the path is incorrect, provide feedback on what went wrong and how to correct it.\n\n'
    'Respond in JSON format with the following fields:\n'
    '- "correct" (boolean) indicating if the sequence of actions taken so far is correct.\n'
    '- "explanation" (string) summarizing why the path is or is not correct.\n'
    '- "feedback" (string) providing feedback on what went wrong and how to fix it if applicable, or "none" if no fixes are needed.\n\n'
    '!!You must respond in json format!!:\n'
    '{{\n'
    '  "explanation": "<Your explanation here.>",\n'
    '  "correct": true or false,\n'
    '  "feedback": "<Explanation of how to fix the issue or none if no fixes are needed.>"\n'
    '}}\n\n'
    'Verification result(json format[when action is scroll, more concentrated make json format]): '
)