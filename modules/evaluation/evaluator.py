"""
Evaluator for MobiBench

This module provides the evaluation/scoring logic for comparing predicted
actions against ground truth. It supports multiple grading methods:

1. Coordinate-based: Check if coordinate is within ground truth bounding box
2. Index-based: Convert index to coordinate using parser, then check bounds
3. Type-only: Only check action type (for scroll, navigate_back, finish, open_app)
4. Text similarity: For input actions, check text similarity using embeddings

Grading Rules:
    - click/long_click: Predicted center must be inside ground truth bounds
    - input: Bounds match + text similarity >= 0.7
    - scroll: Type match + direction match (up/down/left/right)
    - navigate_back: Type match only
    - open_app: Type match only (app_name ignored)
    - finish: Type match only

Scroll Direction Note:
    - "swipe up" gesture = scroll down = see content BELOW
    - "swipe down" gesture = scroll up = see content ABOVE
    - Use direction "down" to see more content below current view

Example Usage:
    ```python
    from evaluation import Evaluator, EvaluationResult

    # Create evaluator
    evaluator = Evaluator(text_similarity_threshold=0.7)

    # Single action evaluation
    result = evaluator.evaluate_action(
        predicted_action={"action_type": "click", "bounds": "[500,300][600,400]"},
        ground_truth_actions=[{"type": "Click", "bounds": "[450,250][650,450]"}],
        parser=my_parser  # Optional, for index conversion
    )
    print(result.success)  # True
    print(result.reason)   # "Bounds match"

    # Evaluation with index (requires parser)
    result = evaluator.evaluate_action(
        predicted_action={"action_type": "click", "index": 5},
        ground_truth_actions=[{"type": "Click", "bounds": "[450,250][650,450]"}],
        parser=my_parser  # Required for index -> coordinate conversion
    )
    ```

Custom Evaluator:
    ```python
    class MyEvaluator(Evaluator):
        def _check_bounds_match(self, pred_bounds, gt_bounds):
            # Custom bounds matching logic
            return super()._check_bounds_match(pred_bounds, gt_bounds)
    ```
"""

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


@dataclass
class EvaluationResult:
    """Result of action evaluation.

    Attributes:
        success: Whether prediction matches ground truth.
        action_type_match: Whether action types match.
        bounds_match: Whether bounds/coordinates match.
        text_match: Whether text matches (for input).
        matched_action_index: Index of matched ground truth action.
        reason: Human-readable explanation.
    """
    success: bool
    action_type_match: bool = False
    bounds_match: Optional[bool] = None
    text_match: Optional[bool] = None
    matched_action_index: Optional[int] = None
    reason: str = ""

    def to_dict(self) -> dict:
        return {
            "success": self.success,
            "action_type_match": self.action_type_match,
            "bounds_match": self.bounds_match,
            "text_match": self.text_match,
            "matched_action_index": self.matched_action_index,
            "reason": self.reason,
        }


class Evaluator:
    """Evaluator for comparing predicted actions with ground truth.

    This class provides flexible evaluation supporting:
    - Coordinate-based agents (output [x, y])
    - Index-based agents with our parser (output index)
    - Index-based agents with custom parsers (requires index_to_coordinate)
    """

    # Action types that only need type matching (no direction/params check)
    TYPE_ONLY_ACTIONS = {'navigate_back', 'finish', 'openapp', 'open_app'}

    # Scroll direction normalization
    SCROLL_DIRECTION_MAP = {
        'up': 'up',
        'down': 'down',
        'left': 'left',
        'right': 'right',
        'swipe_up': 'up',
        'swipe_down': 'down',
        'swipe_left': 'left',
        'swipe_right': 'right',
    }

    def __init__(
        self,
        text_similarity_threshold: float = 0.7,
        allow_long_click_as_click: bool = True,
        openai_client: Any = None,
    ):
        """Initialize the evaluator.

        Args:
            text_similarity_threshold: Threshold for text similarity (0-1).
            allow_long_click_as_click: Whether long_click can match click.
            openai_client: OpenAI client for embeddings (optional).
        """
        self.text_similarity_threshold = text_similarity_threshold
        self.allow_long_click_as_click = allow_long_click_as_click
        self.openai_client = openai_client

    def evaluate_action(
        self,
        predicted_action: Dict[str, Any],
        ground_truth_actions: List[Dict[str, Any]],
        parser: Any = None,
    ) -> EvaluationResult:
        """Evaluate predicted action against ground truth actions.

        Args:
            predicted_action: The action predicted by the agent.
                Expected format: {
                    "action_type": str,
                    "index": int (optional),
                    "bounds": str (optional),
                    "coordinate": [x, y] (optional),
                    "params": {"text": str} (for input)
                }
            ground_truth_actions: List of valid ground truth actions.
                Each action: {
                    "type": str,
                    "bounds": str,
                    "params": {"text": str} (for input),
                    "default": bool (optional)
                }
            parser: Parser instance for index -> coordinate conversion.

        Returns:
            EvaluationResult with success status and details.
        """
        if not predicted_action:
            return EvaluationResult(
                success=False,
                reason="Predicted action is None/empty"
            )

        if not ground_truth_actions:
            return EvaluationResult(
                success=False,
                reason="No ground truth actions provided"
            )

        # Normalize predicted action type
        pred_type = self._normalize_action_type(
            predicted_action.get('action_type', '')
        )

        # Try to match against each ground truth action
        for i, gt_action in enumerate(ground_truth_actions):
            gt_type = self._normalize_action_type(gt_action.get('type', ''))

            # Check type match
            if not self._check_type_match(pred_type, gt_type):
                continue

            # Type-only actions
            if gt_type in self.TYPE_ONLY_ACTIONS:
                return EvaluationResult(
                    success=True,
                    action_type_match=True,
                    matched_action_index=i,
                    reason=f"Type match: {gt_type}"
                )

            # Scroll actions - check direction
            if gt_type == 'scroll':
                direction_match = self._check_scroll_direction(predicted_action, gt_action)
                if direction_match:
                    return EvaluationResult(
                        success=True,
                        action_type_match=True,
                        matched_action_index=i,
                        reason=f"Scroll direction match"
                    )
                else:
                    continue  # Try next ground truth action

            # Bounds-based actions (click, long_click, input)
            if gt_type in ('click', 'long_click', 'input'):
                bounds_match = self._check_bounds_match(
                    predicted_action, gt_action, parser
                )

                if not bounds_match:
                    continue

                # For input actions, also check text
                if gt_type == 'input':
                    text_match = self._check_text_match(predicted_action, gt_action)
                    if text_match:
                        return EvaluationResult(
                            success=True,
                            action_type_match=True,
                            bounds_match=True,
                            text_match=True,
                            matched_action_index=i,
                            reason="Input action: bounds and text match"
                        )
                    else:
                        continue  # Try next ground truth action

                return EvaluationResult(
                    success=True,
                    action_type_match=True,
                    bounds_match=True,
                    matched_action_index=i,
                    reason=f"{gt_type} action: bounds match"
                )

        # No match found
        return EvaluationResult(
            success=False,
            action_type_match=False,
            reason=f"No matching ground truth for action type '{pred_type}'"
        )

    def _normalize_action_type(self, action_type: str) -> str:
        """Normalize action type string."""
        if not action_type:
            return ""
        normalized = action_type.lower().strip().replace(' ', '_')
        # Common variations
        mapping = {
            'swipe': 'scroll',
            'swipe_up': 'scroll',
            'swipe_down': 'scroll',
            'open_app': 'openapp',
            'back': 'navigate_back',
            'tap': 'click',
        }
        return mapping.get(normalized, normalized)

    def _check_type_match(self, pred_type: str, gt_type: str) -> bool:
        """Check if action types match."""
        if pred_type == gt_type:
            return True
        if self.allow_long_click_as_click:
            if {pred_type, gt_type} == {'click', 'long_click'}:
                return True
        return False

    def _check_scroll_direction(
        self,
        predicted: Dict[str, Any],
        ground_truth: Dict[str, Any],
    ) -> bool:
        """Check if scroll direction matches.

        Note: "swipe up" gesture scrolls content DOWN (reveals content below).
              "swipe down" gesture scrolls content UP (reveals content above).
        """
        # Extract predicted direction
        pred_direction = self._extract_scroll_direction(predicted)

        # Extract ground truth direction
        gt_direction = self._extract_scroll_direction(ground_truth)

        if not gt_direction:
            # If no direction specified in ground truth, accept any scroll
            return True

        if not pred_direction:
            # If no direction in prediction, fail
            return False

        # Normalize and compare
        pred_norm = self.SCROLL_DIRECTION_MAP.get(pred_direction.lower(), pred_direction.lower())
        gt_norm = self.SCROLL_DIRECTION_MAP.get(gt_direction.lower(), gt_direction.lower())

        return pred_norm == gt_norm

    def _extract_scroll_direction(self, action: Dict[str, Any]) -> Optional[str]:
        """Extract scroll direction from action."""
        # Check direct direction field
        if 'direction' in action:
            return action['direction']

        # Check params
        params = action.get('params', {})
        if isinstance(params, dict):
            if 'direction' in params:
                return params['direction']

        return None

    def _check_bounds_match(
        self,
        predicted: Dict[str, Any],
        ground_truth: Dict[str, Any],
        parser: Any = None,
    ) -> bool:
        """Check if predicted bounds/coordinate is within ground truth bounds.

        Supports three prediction formats:
        1. Direct bounds: {"bounds": "[x1,y1][x2,y2]"}
        2. Coordinate: {"coordinate": [x, y]}
        3. Index: {"index": N} - requires parser for conversion
        """
        gt_bounds = ground_truth.get('bounds')
        if not gt_bounds:
            return False

        # Get predicted center coordinate
        pred_center = self._get_predicted_center(predicted, parser)
        if pred_center is None:
            return False

        # Check if center is inside ground truth bounds
        return self._point_in_bounds(pred_center, gt_bounds)

    def _get_predicted_center(
        self,
        action: Dict[str, Any],
        parser: Any = None,
    ) -> Optional[Tuple[int, int]]:
        """Get center coordinate from predicted action.

        Priority:
        1. Direct coordinate
        2. Bounds (calculate center)
        3. Index (convert via parser)
        """
        # Check for direct coordinate
        if 'coordinate' in action:
            coord = action['coordinate']
            if isinstance(coord, (list, tuple)) and len(coord) >= 2:
                return (int(coord[0]), int(coord[1]))

        # Check for bounds
        bounds = action.get('bounds') or action.get('bbox')
        if bounds and isinstance(bounds, str):
            try:
                x1, y1, x2, y2 = self._parse_bounds(bounds)
                return ((x1 + x2) // 2, (y1 + y2) // 2)
            except (ValueError, TypeError):
                pass

        # Check for index (requires parser)
        if 'index' in action and action['index'] is not None:
            index = action['index']
            if isinstance(index, dict):
                # Sometimes index is incorrectly a dict, skip
                return None

            if parser is not None:
                # Try index_to_coordinate first (new method)
                if hasattr(parser, 'index_to_coordinate'):
                    coord = parser.index_to_coordinate(index)
                    if coord:
                        return coord

                # Fallback to find_element_by_index + bounds
                elem = parser.find_element_by_index(index)
                if elem is not None:
                    elem_bounds = elem.get('bounds') if isinstance(elem, dict) else getattr(elem, 'bounds', None) or (elem.get('bounds') if hasattr(elem, 'get') else None)
                    if elem_bounds:
                        try:
                            x1, y1, x2, y2 = self._parse_bounds(str(elem_bounds))
                            return ((x1 + x2) // 2, (y1 + y2) // 2)
                        except (ValueError, TypeError):
                            pass

        return None

    def _point_in_bounds(self, point: Tuple[int, int], bounds: str) -> bool:
        """Check if point is inside bounds."""
        try:
            x, y = point
            x1, y1, x2, y2 = self._parse_bounds(bounds)
            return x1 <= x <= x2 and y1 <= y <= y2
        except (ValueError, TypeError):
            return False

    def _parse_bounds(self, bounds: str) -> Tuple[int, int, int, int]:
        """Parse bounds string "[x1,y1][x2,y2]" to coordinates."""
        coords = bounds.replace('][', ',').strip('[]').split(',')
        return tuple(map(int, coords[:4]))

    def _check_text_match(
        self,
        predicted: Dict[str, Any],
        ground_truth: Dict[str, Any],
    ) -> bool:
        """Check if text matches for input actions."""
        # Extract predicted text
        pred_text = self._extract_text(predicted)

        # Extract ground truth text
        gt_params = ground_truth.get('params', {})
        if isinstance(gt_params, dict):
            gt_text = gt_params.get('text', '')
        elif isinstance(gt_params, str):
            gt_text = gt_params
        else:
            gt_text = ''

        # If no ground truth text, consider it a match
        if not gt_text:
            return True

        # If no predicted text, fail
        if not pred_text:
            return False

        # Exact match (case-insensitive)
        if pred_text.strip().lower() == gt_text.strip().lower():
            return True

        # Semantic similarity
        similarity = self._compute_text_similarity(pred_text, gt_text)
        return similarity >= self.text_similarity_threshold

    def _extract_text(self, action: Dict[str, Any]) -> str:
        """Extract text from action dictionary."""
        # Check direct text field
        if 'text' in action:
            return action['text']

        # Check params
        params = action.get('params', {})
        if isinstance(params, dict):
            return params.get('text', '')
        elif isinstance(params, str):
            return params

        return ''

    def _compute_text_similarity(self, text1: str, text2: str) -> float:
        """Compute semantic similarity between texts.

        Uses OpenAI embeddings if client is available, otherwise
        falls back to simple character-level similarity.
        """
        if not text1 or not text2:
            return 1.0 if text1 == text2 else 0.0

        # Try OpenAI embeddings
        if self.openai_client is not None:
            try:
                response = self.openai_client.embeddings.create(
                    input=[text1, text2],
                    model="text-embedding-3-large"
                )
                emb1 = np.array(response.data[0].embedding)
                emb2 = np.array(response.data[1].embedding)
                dot_product = np.dot(emb1, emb2)
                norm1 = np.linalg.norm(emb1)
                norm2 = np.linalg.norm(emb2)
                if norm1 > 0 and norm2 > 0:
                    return float(dot_product / (norm1 * norm2))
            except Exception:
                pass

        # Fallback: simple sequence matching
        from difflib import SequenceMatcher
        return SequenceMatcher(None, text1.lower(), text2.lower()).ratio()

    def get_default_action(
        self,
        ground_truth_actions: List[Dict[str, Any]]
    ) -> Optional[Dict[str, Any]]:
        """Get the default action from ground truth list.

        The default action is either marked with default=True or
        is the first action in the list.

        Args:
            ground_truth_actions: List of ground truth actions.

        Returns:
            Default action dict, or None if list is empty.
        """
        if not ground_truth_actions:
            return None

        # Find action with default=True
        for action in ground_truth_actions:
            if action.get('default', False):
                return action

        # Fallback to first action
        return ground_truth_actions[0]
