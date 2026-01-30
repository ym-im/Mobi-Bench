"""
End-to-End Model Adapter for MobiBench

Evaluate fine-tuned models directly without using the agent framework.

Two options:
1. Wrap your model callable and run inference + evaluation
2. Provide pre-computed predictions JSON and just evaluate

Example 1 - Wrap a model:
    ```python
    from modules.evaluation.end_to_end import EndToEndAdapter

    def my_model(screenshot, xml, instruction):
        # Your model inference
        return {"action_type": "click", "coordinate": [500, 300]}

    adapter = EndToEndAdapter(model_fn=my_model)
    results = adapter.evaluate_dataset("./dataset")
    print(f"Accuracy: {results['accuracy']:.2%}")
    ```

Example 2 - Evaluate predictions file:
    ```python
    from modules.evaluation.end_to_end import EndToEndAdapter

    adapter = EndToEndAdapter()
    results = adapter.evaluate_predictions(
        predictions_file="my_predictions.json",
        dataset_path="./dataset"
    )
    ```

Predictions JSON format:
    [
        {
            "task": "1",
            "step": 0,
            "action": {"action_type": "click", "coordinate": [500, 300]}
        },
        ...
    ]
"""

import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from PIL import Image

from modules.evaluation.evaluator import Evaluator, EvaluationResult


class EndToEndAdapter:
    """Adapter for evaluating end-to-end fine-tuned models."""

    def __init__(
        self,
        model_fn: Optional[Callable] = None,
        parser: Any = None,
        evaluator: Optional[Evaluator] = None,
    ):
        """Initialize adapter.

        Args:
            model_fn: Callable that takes (screenshot, xml, instruction)
                     and returns action dict.
            parser: Parser for index-to-coordinate conversion (optional).
            evaluator: Custom evaluator (optional, defaults to standard).
        """
        self.model_fn = model_fn
        self.parser = parser
        self.evaluator = evaluator or Evaluator()

    def evaluate_dataset(
        self,
        dataset_path: str,
        output_file: Optional[str] = None,
        verbose: bool = True,
    ) -> Dict[str, Any]:
        """Run inference and evaluation on dataset.

        Args:
            dataset_path: Path to dataset directory (flat structure: dataset/{task_id}/).
            output_file: Path to save results JSON (optional).
            verbose: Print progress.

        Returns:
            Results dict with accuracy and details.
        """
        if self.model_fn is None:
            raise ValueError("model_fn is required for dataset evaluation")

        results = {
            "total": 0,
            "correct": 0,
            "accuracy": 0.0,
            "by_task": {},
            "details": [],
        }

        dataset_dir = Path(dataset_path)

        for task_dir in sorted(dataset_dir.iterdir()):
            if not task_dir.is_dir() or task_dir.name.startswith('.'):
                continue

            task_id = task_dir.name
            results["by_task"][task_id] = {"total": 0, "correct": 0}

            # Load instruction
            instr_file = task_dir / "instruction.txt"
            instruction = instr_file.read_text().strip() if instr_file.exists() else ""

            # Process each step
            step = 0
            while True:
                png_file = task_dir / f"{step}.png"
                xml_file = task_dir / f"{step}.xml"
                answer_file = task_dir / f"{step}_answers.json"

                if not all(f.exists() for f in [png_file, xml_file, answer_file]):
                    break

                # Load data
                screenshot = Image.open(png_file)
                xml = xml_file.read_text()
                ground_truth = json.loads(answer_file.read_text())

                # Run inference
                try:
                    prediction = self.model_fn(screenshot, xml, instruction)
                except Exception as e:
                    prediction = {"action_type": "error", "error": str(e)}

                # Evaluate
                eval_result = self.evaluator.evaluate_action(
                    prediction, ground_truth, self.parser
                )

                # Record
                results["total"] += 1
                results["by_task"][task_id]["total"] += 1
                if eval_result.success:
                    results["correct"] += 1
                    results["by_task"][task_id]["correct"] += 1

                results["details"].append({
                    "task": task_id,
                    "step": step,
                    "prediction": prediction,
                    "success": eval_result.success,
                    "reason": eval_result.reason,
                })

                if verbose and results["total"] % 100 == 0:
                    print(f"Processed {results['total']} samples...")

                step += 1

        # Calculate accuracy
        if results["total"] > 0:
            results["accuracy"] = results["correct"] / results["total"]

        for task in results["by_task"]:
            task_data = results["by_task"][task]
            if task_data["total"] > 0:
                task_data["accuracy"] = task_data["correct"] / task_data["total"]

        # Save results
        if output_file:
            with open(output_file, 'w') as f:
                json.dump(results, f, indent=2)
            if verbose:
                print(f"Results saved to {output_file}")

        if verbose:
            print(f"\nTotal: {results['correct']}/{results['total']} = {results['accuracy']:.2%}")

        return results

    def evaluate_predictions(
        self,
        predictions_file: str,
        dataset_path: str,
        output_file: Optional[str] = None,
        verbose: bool = True,
    ) -> Dict[str, Any]:
        """Evaluate pre-computed predictions.

        Args:
            predictions_file: Path to predictions JSON.
            dataset_path: Path to dataset for ground truth.
            output_file: Path to save results (optional).
            verbose: Print progress.

        Returns:
            Results dict with accuracy and details.

        Predictions format:
            [{"task": str, "step": int, "action": dict}, ...]
        """
        # Load predictions
        with open(predictions_file) as f:
            predictions = json.load(f)

        # Load ground truth
        ground_truth = self._load_ground_truth(dataset_path)

        results = {
            "total": 0,
            "correct": 0,
            "accuracy": 0.0,
            "by_task": {},
            "details": [],
        }

        for pred in predictions:
            task = str(pred["task"])
            step = pred["step"]
            action = pred.get("action", pred)

            # Get ground truth
            key = (task, step)
            if key not in ground_truth:
                if verbose:
                    print(f"Warning: No ground truth for {key}")
                continue

            gt_actions = ground_truth[key]

            # Evaluate
            eval_result = self.evaluator.evaluate_action(
                action, gt_actions, self.parser
            )

            # Record
            results["total"] += 1
            if task not in results["by_task"]:
                results["by_task"][task] = {"total": 0, "correct": 0}
            results["by_task"][task]["total"] += 1

            if eval_result.success:
                results["correct"] += 1
                results["by_task"][task]["correct"] += 1

            results["details"].append({
                "task": task,
                "step": step,
                "prediction": action,
                "success": eval_result.success,
                "reason": eval_result.reason,
            })

        # Calculate accuracy
        if results["total"] > 0:
            results["accuracy"] = results["correct"] / results["total"]

        for task in results["by_task"]:
            task_data = results["by_task"][task]
            if task_data["total"] > 0:
                task_data["accuracy"] = task_data["correct"] / task_data["total"]

        # Save
        if output_file:
            with open(output_file, 'w') as f:
                json.dump(results, f, indent=2)

        if verbose:
            print(f"\nTotal: {results['correct']}/{results['total']} = {results['accuracy']:.2%}")

        return results

    def _load_ground_truth(self, dataset_path: str) -> Dict[Tuple, List]:
        """Load all ground truth from dataset (flat structure)."""
        ground_truth = {}
        dataset_dir = Path(dataset_path)

        for task_dir in dataset_dir.iterdir():
            if not task_dir.is_dir() or task_dir.name.startswith('.'):
                continue
            task_id = task_dir.name

            for answer_file in task_dir.glob("*_answers.json"):
                try:
                    step = int(answer_file.stem.split("_")[0])
                    actions = json.loads(answer_file.read_text())
                    ground_truth[(task_id, step)] = actions
                except (ValueError, json.JSONDecodeError):
                    continue

        return ground_truth


# Convenience function
def evaluate_model(
    model_fn: Callable,
    dataset_path: str,
    output_file: Optional[str] = None,
) -> Dict[str, Any]:
    """Shortcut to evaluate a model function on dataset.

    Args:
        model_fn: Function (screenshot, xml, instruction) -> action dict.
        dataset_path: Path to dataset.
        output_file: Path to save results (optional).

    Returns:
        Results dict.
    """
    adapter = EndToEndAdapter(model_fn=model_fn)
    return adapter.evaluate_dataset(dataset_path, output_file)
