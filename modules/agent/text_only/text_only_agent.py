import json
import time
from modules.agent import base_agent
from modules.agent.base_agent import Agent, AgentInteractionData, to_serializable

from environment.base_env import Env, EnvInteractionResult
from modules.model.base_model import Model
from utils import parse_json
import os
from datetime import datetime
from reflection_agent.pre_action_reflection import PreActionReflectionAgent

class TextOnlyAgent(Agent):
    def __init__(self, model: Model, reflection_model: Model, summary_model: Model, env: Env, prompt, summary_type: str = "post", prompt_type: str = "react", reflection_type: str = "no_reflection", som_mode: str = "som", save_screenshots: bool = True):
        super().__init__(model, env, 'text_only')

        self.name = 'text_only'
        self.history = []
        self.additional_guidelines = []
        self.prompts = prompt
        self.summary = None
        self.reflection_type = reflection_type
        self.reflection = None
        self.summary_type = summary_type
        self.prompt_type = prompt_type
        self.summary_model = summary_model
        self.reflection_model = reflection_model
        self.env = env
        self.som_mode = som_mode  # "som" or "nosom"
        self.results_path = None
        os.makedirs(os.path.join("./results", self.name), exist_ok=True)
        run_id = f"{datetime.now().strftime('%Y%m%d-%H%M%S')}_{self.model.name.replace('/', '-')}_{self.prompt_type}_{self.env.parser.name}_{self.som_mode}"
        self.env.results_path = os.path.join("./results", self.name, run_id)
        os.makedirs(self.env.results_path, exist_ok=True)
        self.raw_log_file = os.path.join(self.env.results_path, "raw_model_outputs.log")
        self.save_screenshots = save_screenshots
        self._screenshot_dir = None
        if self.save_screenshots:
            self._screenshot_dir = os.path.join(self.env.results_path, "screenshots")
            os.makedirs(self._screenshot_dir, exist_ok=True)
        self._screenshot_counter = 0

        if self.reflection_type == "pre" and self.reflection_model is not None:
            self.reflection_agent = PreActionReflectionAgent(self.env.results_path, self.env.parser, self.reflection_model)
        else:
            self.reflection_agent = None

    def _get_screen(self):
        if self.som_mode == "som":
            return self.env.get_screenshot_with_som()
        else:
            return self.env.get_screenshot_without_som()

    def reset(self, instruction: str):
        super().reset(instruction)
        # Clear only image data from history, keep text for prompt generation
        for step_data in self.history:
            if 'before_screenshot' in step_data:
                step_data['before_screenshot'] = None
            if 'after_screenshot' in step_data:
                step_data['after_screenshot'] = None
            if 'before_raw_screenshot' in step_data:
                step_data['before_raw_screenshot'] = None
            if 'after_raw_screenshot' in step_data:
                step_data['after_raw_screenshot'] = None
        # Then clear the list for new task
        self.history.clear()
        
    def __del__(self):
        """Cleanup method to free memory when agent is destroyed."""
        if hasattr(self, 'history'):
            # Clear image references before clearing list
            for step_data in self.history:
                if 'before_screenshot' in step_data:
                    step_data['before_screenshot'] = None
                if 'after_screenshot' in step_data:
                    step_data['after_screenshot'] = None
                if 'before_raw_screenshot' in step_data:
                    step_data['before_raw_screenshot'] = None
                if 'after_raw_screenshot' in step_data:
                    step_data['after_raw_screenshot'] = None
            self.history.clear()

    def set_task_guidelines(self, task_guidelines: list[str]) -> None:
        self.additional_guidelines = task_guidelines

    def _log_model_output(self, source: str, prompt: str, response: str) -> None:
        if not self.raw_log_file:
            return
        entry = {
            "timestamp": datetime.now().isoformat(),
            "source": source,
            "prompt": prompt,
            "response": response,
        }
        try:
            with open(self.raw_log_file, 'a', encoding='utf-8') as log_f:
                log_f.write(json.dumps(entry, ensure_ascii=False) + '\n')
        except Exception as exc:
            print(f"Failed to log model output: {exc}")
    
    def _save_screenshot(self, image, label: str):
        if image is None or not self.save_screenshots or self._screenshot_dir is None:
            try:
                if image:
                    image.close()
            except Exception:
                pass
            return None
        filename = f"{datetime.now().strftime('%Y%m%d-%H%M%S')}_{self._screenshot_counter}_{label}.png"
        self._screenshot_counter += 1
        path = os.path.join(self._screenshot_dir, filename)
        try:
            image.save(path)
            return path
        except Exception as exc:
            print(f"Failed to save screenshot {label}: {exc}")
            return None
        finally:
            try:
                image.close()
            except Exception:
                pass

    def step(self) -> base_agent.AgentInteractionResult:
        conversation = []
        new_step_data = {
            'before_raw_screenshot': None,
            'after_raw_screenshot': None,
            'before_xml': None,
            'after_xml': None,
            'action_prompt': None,
            'action_output': None,
            'action_reason': None,
            'action_raw_response': None,
            'summary_prompt': None,
            'summary': None,
            'summary_raw_response': None,
        }
        if len(self.history) > 0 and self.summary_type in ("pre", "post", "pure_action"):
            last_step_data = self.history[-1]
            screenshot, xml = self._get_screen()
            last_step_data['after_xml'] = xml
            last_step_data['after_screenshot'] = self._save_screenshot(
                screenshot,
                f"{self.env.task_name}_step_{len(self.history)-1}_after"
            )
            after_raw = self.env.get_screenshot()
            last_step_data['after_raw_screenshot'] = self._save_screenshot(
                after_raw,
                f"{self.env.task_name}_step_{len(self.history)-1}_after_raw"
            )

            action_output = json.loads(last_step_data['action_output'])

            if self.summary_type == "post" or self.summary_type == "pre":
                summary_prompt = self.prompts._summarize_prompt(
                    self.instruction,
                    last_step_data['action_output'],
                    last_step_data['action_reason'],
                    last_step_data['before_xml'],
                    last_step_data['after_xml'],
                    isxml=True,
                    summary_type=self.summary_type,
                )
                if(self.summary_type == "pre"):
                    if self.summary_model is not None:
                        summary, summary_generation = self.summary_model.query_mm(summary_prompt)
                        self._log_model_output("summary_model", summary_prompt, summary)
                    else:
                        summary = "Summary model not available"
                        summary_generation = None
                elif(self.summary_type == "post"):
                    if self.summary_model is not None:
                        summary, summary_generation = self.summary_model.query_mm(summary_prompt)
                        self._log_model_output("summary_model", summary_prompt, summary)
                    else:
                        summary = "Summary model not available"
                        summary_generation = None                       
                retry = 0
                max_retry = 3
                while (summary is None or summary == "") and retry < max_retry:
                    feedback = (
                        'Output for summary generation is empty. Try again.'
                        + "==== Original Summary Prompt ====\n"
                        + summary_prompt
                    )
                    time.sleep(1)
                    summary, summary_generation = self.model.query_mm(feedback, conversation)
                    self._log_model_output("summary_retry", feedback, summary)
                    conversation.append({"text": feedback})
                    conversation.append({"text": summary})
                    retry += 1

                last_step_data['summary_raw_response'] = summary
                last_step_data['summary_prompt'] = summary_prompt
                last_step_data['summary'] = (
                    f'Action selected: {last_step_data["action_output"]}. {summary}'
                )
                save_data = json.dumps({
                    "type": "summary",
                    "instruction": self.instruction,
                    "step": len(self.history) - 1,
                    "generation": to_serializable(summary_generation),
                })
            elif self.summary_type == "pure_action":
                last_step_data['summary'] = f'Action selected: {last_step_data["action_output"]}. '
                last_step_data['summary_raw_response'] = last_step_data['action_output']
                last_step_data['summary_prompt'] = None

                save_data = json.dumps({
                    "type": "summary",
                    "instruction": self.instruction,
                    "step": len(self.history) - 1,
                    "generation": None,
                })
            # Only write when summary payload exists
            if 'save_data' in locals() and save_data is not None:
                with open(os.path.join(self.env.results_path, "response.txt"), 'a') as f:
                    f.write(save_data + ',\n')
            
        self.history.append(new_step_data)
        step_data = self.history[-1]

        screenshot, xml = self._get_screen()
        step_data['before_xml'] = xml
        current_step_idx = len(self.history) - 1
        step_data['before_screenshot'] = self._save_screenshot(
            screenshot,
            f"{self.env.task_name}_step_{current_step_idx}_before"
        )
        before_raw = self.env.get_screenshot()
        step_data['before_raw_screenshot'] = self._save_screenshot(
            before_raw,
            f"{self.env.task_name}_step_{current_step_idx}_before_raw"
        )

        # Build history lines safely even when summaries are missing (e.g., summary_type="none")
        history_lines = []
        for i, prev in enumerate(self.history[:-1]):
            summary_text = prev.get('summary')
            if not summary_text:
                ao = prev.get('action_output')
                summary_text = f"Action selected: {ao}" if ao else ""
            history_lines.append(f"Step {i + 1}: {summary_text}")

        action_prompt = self.prompts._action_selection_prompt(
            self.instruction,
            history_lines,
            xml,
            self.additional_guidelines,
            mm = False,
            isxml = True,
            prompt_type=self.prompt_type,

        )
        step_data['action_prompt'] = action_prompt
        raw_response, response_generation = self.model.query_mm(action_prompt)
        self._log_model_output("action", action_prompt, raw_response)
        conversation.append({"text": action_prompt})
        if (raw_response is None) or (raw_response == ""):
            max_retry = 3
            retry = 0
            while (raw_response is None or raw_response == "") and retry < max_retry:
                feedback = 'Output for action selection is empty. Try again.'
                time.sleep(1)
                raw_response, response_generation = self.model.query_mm(feedback, conversation)
                self._log_model_output("action_retry_empty", feedback, raw_response)
                conversation.append({"text": feedback})
                conversation.append({"text": raw_response})
                retry += 1

        conversation.append({"text": raw_response})
        response = self._parse_response(raw_response, self.prompt_type)
        step_data['action_raw_response'] = raw_response

        # Check if the action prompt output is in the correct format.
        action = response['Action']
        reason = response['Reason']
        if (not action):
            max_retry = 3
            retry = 0
            while (not action) and retry < max_retry:
                prompt_feedback = ""
                if self.prompt_type == "pure_action":
                    prompt_feedback = "Output should be in the format: {\"action_type\": \"<action_type>\", \"index\": <UI index>, \"params\": <params if you need>}\n"
                elif self.prompt_type == "react":
                    prompt_feedback = "Output should be in the format: {\"Reason\": \"<your reason>\", \"Action\": {\"action_type\": \"<action_type>\", \"index\": <UI index>, \"params\": <params if you need>}}\n"
                feedback = (
                    'Output for action selection is not in the correct format. Try again.'
                    + "==== Original Action Prompt ====\n"
                    + step_data['action_prompt']
                    + "follow the format strictly. Click/input actions must include the correct \"index\" referencing the UI element.\n"
                    + prompt_feedback
                )
                time.sleep(1)
                raw_response, response_generation = self.model.query_mm(feedback)
                self._log_model_output("action_retry_format", feedback, raw_response)
                conversation.append({"text": feedback})
                conversation.append({"text": raw_response})

                step_data['action_raw_response'] = raw_response
                response = self._parse_response(raw_response, self.prompt_type)
                action = response['Action']
                reason = response['Reason']
                retry += 1

        bbox = action.get("bounds", None)
        elem = self.env.parser.find_element_by_index(action['index']) if action['index'] is not None and type(action['index']) != dict else None
        if elem is not None:
            bbox = elem.get('bounds')

        action["bounds"] = str(bbox) if bbox is not None else None

        # -------------- reflection starts
        if(self.reflection_type == "pre" and self.reflection_agent is not None):
            self.reflection_agent.instruction = self.instruction
            self.reflection_agent.app_name = self.env.app_name
            correct = True
            correct, feedback, result = self.reflection_agent.pre_action_reflection(self.env.results_path,
                action, self.env.get_screenshot(), step_data['before_xml'], self.history
            )
            
            if not correct:
                conversation.append({"text": feedback})
                time.sleep(1)
                raw_response, response_generation = self.reflection_model.query_mm(feedback, conversation = conversation)
                self._log_model_output("reflection", feedback, raw_response)
                conversation.append({"text": raw_response})
                response = self._parse_response(raw_response, self.prompt_type)
                action = response['Action']
                reason = response['Reason']
        # -------------- reflection ends

        if action:
            bbox = action.get("bounds", None)
            elem = self.env.parser.find_element_by_index(action['index']) if action['index'] is not None and type(action['index']) != dict else None
            if elem is not None:
                bbox = elem.get('bounds')

            action["bounds"] = str(bbox)

        result: EnvInteractionResult = self.env.execute_action(action)

        if result.default_action:
            if 'params' in result.default_action:
                params = result.default_action.pop('params')
                result.default_action.update(params)
            step_data['action_output'] = json.dumps(result.default_action)
            step_data['action_reason'] = ""
        else:
            step_data['action_output'] = json.dumps(response['Action'])
            step_data['action_reason'] = response['Reason']
        

        save_data = json.dumps({
            "type": "step",
            "instruction": self.instruction,
            "step": len(self.history) - 1,
            "reason": reason,
            "action": action,
            "generation": to_serializable(response_generation),
        })
        with open(os.path.join(self.env.results_path, "response.txt"), 'a') as f:
            f.write(save_data + ',\n')

        return base_agent.AgentInteractionResult(
            done=result.done,
            success=result.success,
            data=AgentInteractionData(
                instruction=self.instruction,
                prompt=step_data['action_prompt'],
                screen=step_data['before_xml'],
                reason=reason,
                action=action,
            )
        )

    @classmethod
    def _parse_response(cls, raw_response: str, prompt_type: str) -> dict:

        default_return = {
            "Action": None,
            "Reason": "Not available"
        }
        
        if(raw_response == None):
            return default_return
        
        import re
        pattern = re.compile(r'\{.*\}', re.DOTALL)
        matches = pattern.findall(raw_response)
        if len(matches) == 0:
            return default_return

        match = matches[0]
        if match.startswith('{{') and match.endswith('}}'):
            match = match[1:-1] 

        extracted_action = {
            "action_type": None,
            "index": None,
            "params": {}
        }

        if(prompt_type in ("pure_action", "few_shot", "scenario_shot")):
            try:
                json_object = json.loads(match)
                extracted_action["action_type"] = json_object.get('action_type', None)
                extracted_action["index"] = json_object.get('index', None)
                extracted_action['params'] = json_object.get('params', "")

            except json.JSONDecodeError:
                return default_return

            return {
                "Action": extracted_action,
                "Reason": "Not available"
            }

        elif(prompt_type == "react"):
            try:
                json_object = json.loads(match)
                extracted_action = json_object.get('Action', {})
                extracted_reason = json_object.get('Reason', "Not available")
            except json.JSONDecodeError:
                return default_return

            complete_action = {
                "Action": {
                    "action_type": extracted_action.get('action_type', None),
                    "index": extracted_action.get('index', None),
                    "params": extracted_action.get('params', "")
                },
                "Reason": extracted_reason
            }

            return complete_action
