import json
from modules.agent import base_agent
from modules.agent.base_agent import Agent, AgentInteractionData

from environment.base_env import Env, EnvInteractionResult
from modules.model.base_model import Model
from utils import parse_json

class ImageRawAgent(Agent):
    def __init__(self, model: Model, env: Env, prompt):
        super().__init__(model, env, 'image_raw')
        self.history = []
        self.additional_guidelines = None
        self.prompts = prompt

    def reset(self, instruction: str):
        super().reset(instruction)
        self.history = []

    def set_task_guidelines(self, task_guidelines: list[str]) -> None:
        self.additional_guidelines = task_guidelines

    def step(self) -> base_agent.AgentInteractionResult:
        conversation = []
        new_step_data = {
            'before_raw_screenshot': None,
            'after_raw_screenshot': None,
            'action_prompt': None,
            'action_output': None,
            'action_reason': None,
            'action_raw_response': None,
            'summary_prompt': None,
            'summary': None,
            'summary_raw_response': None,
        }

        if len(self.history) > 0:
            last_step_data = self.history[-1]
            screenshot = self.env.get_screenshot()
            last_step_data['after_raw_screenshot'] = screenshot

            action_output = json.loads(last_step_data['action_output'])
            if action_output['action_type'] == 'click' and action_output['index'] is None:
                summary_history = [event['summary_raw_response'] for event in self.history[:-1]]
                summary = self.gen_click_history(self.instruction, history=summary_history,
                                                 format="<One sentence summary of the event>",
                                                 bounds=action_output['bounds'],
                                                 screenshot_before=last_step_data['before_raw_screenshot'],
                                                 screenshot_after=last_step_data['after_raw_screenshot'])
                last_step_data['summary_raw_response'] = summary
                action_output['index'] = "unclear"
                # if 'bounds' in action_output:
                #     del action_output['bounds']
                last_step_data['action_output'] = json.dumps(action_output)
                last_step_data['summary'] = (
                    f'Action selected: {last_step_data["action_output"]}. {summary}'
                )

            else:
                summary_prompt = self.prompts._summarize_prompt(
                    self.instruction,
                    last_step_data['action_output'],
                    last_step_data['action_reason'],
                    mm=True,
                )

                summary = self.model.query_mm(summary_prompt,
                                              [last_step_data['before_screenshot'], last_step_data['after_screenshot']]
                                              )

                last_step_data['summary_raw_response'] = summary
                last_step_data['summary_prompt'] = summary_prompt
                last_step_data['summary'] = (
                    f'Action selected: {last_step_data["action_output"]}. {summary}'
                )

        self.history.append(new_step_data)
        step_data = self.history[-1]

        screenshot = self.env.get_screenshot()

        step_data['before_screenshot'] = screenshot

        action_prompt = self.prompts._action_selection_prompt(
            self.instruction,
            ['Step ' + str(i+1) + ': ' + h['summary'] for i, h in enumerate(self.history[:-1])],
            screenshot,
            mm=True,
        )
        step_data['action_prompt'] = action_prompt
        raw_response = self.model.query_mm(action_prompt, [screenshot])
        conversation.append({"text": action_prompt, "images": [screenshot]})
        conversation.append({"text": raw_response})
        response = self._parse_response(raw_response)
        step_data['action_raw_response'] = raw_response

        action = response['Action']
        reason = response['Reason']

        if (not action) or (not reason):
            max_retry = 3
            retry = 0
            while (not action) or (not reason) and retry < max_retry:
                feedback = (
                    'Output for action selection is not in the correct format. Try again.'
                )
                raw_response = self.model.query_mm(feedback, conversation)
                conversation.append({"text": feedback})
                conversation.append({"text": raw_response})

                step_data['action_raw_response'] = raw_response
                response = self._parse_response(raw_response)
                action = response['Action']
                reason = response['Reason']
                retry += 1

        result: EnvInteractionResult = self.env.execute_action(action['action_type'], index=action['index'], params=action['params'])
        if result.feedback:
            max_retry = 3
            retry = 0
            while result.feedback and retry < max_retry:
                # Success can be true if the action is "request_approval".
                if not result.success:
                    retry += 1
                raw_response = self.model.query_mm(result.feedback, conversation)
                conversation.append({"text": result.feedback})
                conversation.append({"text": raw_response})

                step_data['action_raw_response'] = raw_response
                response = self._parse_response(raw_response)
                action = response['Action']
                reason = response['Reason']
                result: EnvInteractionResult = self.env.execute_action(action['action_type'], index=action['index'], params=action['params'])

        if result.default_action:
            # Decouple params dictionary into default_action
            if 'params' in result.default_action:
                params = result.default_action.pop('params')
                result.default_action.update(params)
            step_data['action_output'] = json.dumps(result.default_action)
            step_data['action_reason'] = ""
        else:
            step_data['action_output'] = json.dumps(response['Action'])
            step_data['action_reason'] = response['Reason']

        return base_agent.AgentInteractionResult(done=result.done, success=result.success, data = AgentInteractionData(
            prompt=step_data['action_prompt'],
            reason=reason,
            action=action,
            screenshot=step_data['before_screenshot']
        ))

    def _parse_response(self, raw_response: str) -> dict:
        # result = {"action_output": {"Reason": "", "Action": {"action_type": "", "goal_status": ""}}}
        json_formatted_response = parse_json(raw_response)

        # Extract the action dictionary
        action = json_formatted_response['Action']

        # Create a new params dictionary excluding 'action_type' and 'index'
        params = {k: v for k, v in action.items() if k not in ['action_type', 'index']}

        coordinates = action.get('coordinates')
        _, xml = self.env.parser.SoM(self.env.get_screenshot(), "")
        index = find_index_by_coordinates_from_elements(xml, coordinates[0], coordinates[1])

        # Update the action dictionary to include only 'action_type', 'index', and 'params'
        json_formatted_response['Action'] = {
            'action_type': action.get('action_type'),
            'index': index,
            'params': params
        }

        return json_formatted_response

def find_index_by_coordinates_from_elements(elements: list, x: int, y: int) -> int | None:
    """
    주어진 (x, y) 좌표에 해당하는 UIElement의 index를 반환합니다.
    elements는 미리 파싱된 UIElement 객체들의 리스트입니다.
    """
    for el in elements:
        if not hasattr(el, "bbox_pixels") or el.bbox_pixels is None:
            continue

        x1, y1, x2, y2 = el.bbox_pixels  # (left, top, right, bottom)
        if x1 <= x <= x2 and y1 <= y <= y2:
            return el.index

    return None