from modules.agent.base_agent import Agent, AgentInteractionResult
from benchmark.base_benchmark import Benchmark
from environment.base_env import Env
import os
import json
import time
import gc

from utils import log


def _numeric_sort_key(entry: str) -> tuple[int, object]:
    """Sort digits numerically but keep non-digits in lexicographic order."""
    return (0, int(entry)) if entry.isdigit() else (1, entry)

class BenchmarkAgentBench(Benchmark):
    def __init__(self, name: str, env: Env, agent: Agent):
        super().__init__(name, env, agent)
        self.base_task_dir = f"./dataset"
        os.makedirs(self.results_dir, exist_ok=True)
        self.total_action_len = 0
        self.total_success_len = 0
        self.success_instruction = 0
        self.total_instruction = 0
        self.action_attempts_with_retry = 0
        self.action_success_with_retry = 0
        self.action_attempts_without_retry = 0
        self.action_success_without_retry = 0
        self.task_attempts_with_retry = 0
        self.task_success_with_retry = 0
        self.task_attempts_without_retry = 0
        self.task_success_without_retry = 0

    def run(self):
        self.env.load_env()
        benchmark_start_ts = time.perf_counter()
        benchmark_start_wall = time.strftime("%Y-%m-%d %H:%M:%S")

        def _format_rate(success: int, total: int) -> str:
            if total == 0:
                return f"{success}/{total} (N/A)"
            return f"{success}/{total} = {success / total:.2%}"

        # Only task-level timing is recorded (end-to-end timing removed per request)

        results = []
        self.results["tasks"] = results

        for task_id in sorted(os.listdir(self.base_task_dir), key=_numeric_sort_key):
            if task_id in ['.DS_Store', 'results', 'backup']:
                continue

            task_dir = os.path.join(self.base_task_dir, task_id)
            if not os.path.isdir(task_dir):
                continue

            self.env.task_name = task_id
            print("task dir", task_dir)

            max_step = self.env.load_task(task_dir)

            # Per-task timing start
            task_start_ts = time.perf_counter()
            task_start_wall = time.strftime("%Y-%m-%d %H:%M:%S")

            instruction_file = os.path.join(task_dir, "instruction.txt")
            if os.path.exists(instruction_file):
                with open(instruction_file, 'r', encoding='utf-8') as file:
                    raw_instruction = file.read().strip()
                    if raw_instruction:
                        instruction = raw_instruction.replace('\r', ' ').replace('\n', ' ').strip()
                    else:
                        instruction = task_id.replace("_", " ")
            else:
                instruction = task_id.replace("_", " ")

            step = 0
            self.agent.reset(instruction)
            self.env.success_actions = []
            task_had_retry = False

            print(f"Running task {task_id} with instruction: {instruction}")
            print("="*15, "Raw Actions (Pretty-Printed)", "="*15)

            for action_string in self.env.raw_actions:
                try:
                    parsed_json = json.loads(action_string)
                    pretty_json_string = json.dumps(parsed_json, indent=4)
                    print(pretty_json_string)
                    print("---")
                except json.JSONDecodeError:
                    print("Error: JSON parsing failed.")
                    print(action_string)

            print("="*58)

            while True:
                result: AgentInteractionResult = self.agent.step()
                current_step_idx = step
                step += 1

                step_success = self.env.success_actions[-1] if self.env.success_actions else 0
                step_retry_used = getattr(result.data, 'retry_count', 0) > 0
                if step_retry_used:
                    self.action_attempts_with_retry += 1
                    self.action_success_with_retry += step_success
                    task_had_retry = True
                else:
                    self.action_attempts_without_retry += 1
                    self.action_success_without_retry += step_success

                print("current success actions:", self.env.success_actions)

                if result.done:
                    task = {
                        "instruction": instruction,
                        "success": result.success,
                        "step": current_step_idx,
                        "max_step": max_step
                    }
                    results.append(task)
                    if task_had_retry:
                        self.task_attempts_with_retry += 1
                        if result.success:
                            self.task_success_with_retry += 1
                    else:
                        self.task_attempts_without_retry += 1
                        if result.success:
                            self.task_success_without_retry += 1
                    self.total_action_len += len(self.env.success_actions)
                    self.total_success_len += sum(self.env.success_actions)

                    # Per-task timing end and logging
                    try:
                        task_elapsed = time.perf_counter() - task_start_ts
                        log_file = os.path.join(self.env.results_path, '_action_matching_log.txt')
                        with open(log_file, 'a', encoding='utf-8') as f:
                            f.write("\n--- Task Timing ---\n")
                            f.write(f"task_id: {task_id}\n")
                            f.write(f"instruction: {instruction}\n")
                            f.write(f"start_time: {task_start_wall}\n")
                            f.write(f"duration_seconds: {task_elapsed:.6f}\n")
                            f.write(f"success: {result.success}\n")
                            f.write(f"steps_taken: {current_step_idx} / max_step: {max_step}\n")
                    except Exception:
                        pass

                    self.total_instruction += 1
                    if len(self.env.success_actions) == sum(self.env.success_actions):
                        self.success_instruction += 1
                    if self.total_instruction > 0 and self.total_instruction % 10 == 0:
                        if self.total_action_len > 0:
                            elapsed = time.perf_counter() - benchmark_start_ts
                            print("\n" + "="*25)
                            print(f" ({self.total_instruction} complete) \n")
                            print(f" task action success rate: {self.total_success_len}/{self.total_action_len} = {self.total_success_len / self.total_action_len:.2%}")
                            print(f" task instruction success rate: {self.success_instruction}/{self.total_instruction} = {self.success_instruction / self.total_instruction:.2%}")
                            print(f" action success (with retry): {_format_rate(self.action_success_with_retry, self.action_attempts_with_retry)}")
                            print(f" action success (without retry): {_format_rate(self.action_success_without_retry, self.action_attempts_without_retry)}")
                            print(f" task success (with retry): {_format_rate(self.task_success_with_retry, self.task_attempts_with_retry)}")
                            print(f" task success (without retry): {_format_rate(self.task_success_without_retry, self.task_attempts_without_retry)}")
                            print(f" elapsed time so far: {elapsed:.2f} seconds (started at {benchmark_start_wall})")
                            print("="*25 + "\n")

                            with open(os.path.join(self.env.results_path, "response.txt"), 'a', encoding='utf-8') as f:
                                f.write(f"\n------- ({self.total_instruction} complete ---\n")
                                f.write(f"task action success rate: {self.total_success_len}/{self.total_action_len} = {self.total_success_len / self.total_action_len:.2%}\n")
                                f.write(f"task instruction success rate: {self.success_instruction}/{self.total_instruction} = {self.success_instruction / self.total_instruction:.2%}\n")
                                f.write(f"action success (with retry): {_format_rate(self.action_success_with_retry, self.action_attempts_with_retry)}\n")
                                f.write(f"action success (without retry): {_format_rate(self.action_success_without_retry, self.action_attempts_without_retry)}\n")
                                f.write(f"task success (with retry): {_format_rate(self.task_success_with_retry, self.task_attempts_with_retry)}\n")
                                f.write(f"task success (without retry): {_format_rate(self.task_success_without_retry, self.task_attempts_without_retry)}\n")
                                f.write(f"elapsed time (seconds): {elapsed:.2f}\n")

                    with open(os.path.join(self.env.results_path, f"_action_matching_log.txt"), 'a', encoding='utf-8') as f:
                        f.write(f"Task: {task_id}, Instruction: {instruction}, Success: {result.success}, Steps: {current_step_idx}, Max Step: {max_step}\n")
                        f.write('\n')
                    gc.collect()
                    break

        total_duration = time.perf_counter() - benchmark_start_ts
        print("Benchmark completed.")
        print(f"Total elapsed time: {total_duration:.2f} seconds (started at {benchmark_start_wall})")
        if self.total_action_len > 0:
            print(f"Total action success rate: {self.total_success_len}/{self.total_action_len} = {self.total_success_len / self.total_action_len:.2%}")
        else:
            print(f"Total action success rate: {self.total_success_len}/{self.total_action_len} (N/A)")
        if self.total_instruction > 0:
            print(f"Total success instructions: {self.success_instruction}/{self.total_instruction} = {self.success_instruction / self.total_instruction:.2%}")
        else:
            print(f"Total success instructions: {self.success_instruction}/{self.total_instruction} (N/A)")
        print(f"Action success (with retry): {_format_rate(self.action_success_with_retry, self.action_attempts_with_retry)}")
        print(f"Action success (without retry): {_format_rate(self.action_success_without_retry, self.action_attempts_without_retry)}")
        print(f"Task success (with retry): {_format_rate(self.task_success_with_retry, self.task_attempts_with_retry)}")
        print(f"Task success (without retry): {_format_rate(self.task_success_without_retry, self.task_attempts_without_retry)}")

        with open(os.path.join(self.env.results_path, "response.txt"), 'a', encoding='utf-8') as f:
            f.write("Benchmark completed.\n")
            f.write(f"Benchmark start: {benchmark_start_wall}\n")
            f.write(f"Total elapsed time (seconds): {total_duration:.2f}\n")
            if self.total_action_len > 0:
                f.write(f"Total action success rate: {self.total_success_len}/{self.total_action_len} = {self.total_success_len / self.total_action_len:.2%}\n")
            else:
                f.write(f"Total action success rate: {self.total_success_len}/{self.total_action_len} (N/A)\n")
            if self.total_instruction > 0:
                f.write(f"Total success instructions: {self.success_instruction}/{self.total_instruction} = {self.success_instruction / self.total_instruction:.2%}\n")
            else:
                f.write(f"Total success instructions: {self.success_instruction}/{self.total_instruction} (N/A)\n")
            f.write(f"Action success (with retry): {_format_rate(self.action_success_with_retry, self.action_attempts_with_retry)}\n")
            f.write(f"Action success (without retry): {_format_rate(self.action_success_without_retry, self.action_attempts_without_retry)}\n")
            f.write(f"Task success (with retry): {_format_rate(self.task_success_with_retry, self.task_attempts_with_retry)}\n")
            f.write(f"Task success (without retry): {_format_rate(self.task_success_without_retry, self.task_attempts_without_retry)}\n")
