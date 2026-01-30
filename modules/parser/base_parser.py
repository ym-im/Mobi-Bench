"""
Base Parser Abstract Class for MobiBench

This module defines the abstract interface for UI parsers. Parsers convert
raw XML accessibility trees into structured formats that agents can understand.

Example - Creating a Custom Parser:
    ```python
    from modules.parser.base_parser import Parser
    from PIL import Image, ImageDraw
    from typing import Tuple, Optional

    class MyCustomParser(Parser):
        def __init__(self):
            super().__init__(name="my_custom_parser")
            self._elements = {}  # index -> element dict

        def parse(self, raw_xml: str) -> str:
            # Parse XML and return simplified representation
            import xml.etree.ElementTree as ET
            root = ET.fromstring(raw_xml)
            self._elements.clear()

            index = 0
            output_lines = []
            for elem in root.iter():
                if elem.get("clickable") == "true":
                    bounds = elem.get("bounds", "")
                    text = elem.get("text", "") or elem.get("content-desc", "")
                    self._elements[index] = {"bounds": bounds, "text": text}
                    output_lines.append(f"[{index}] {text}")
                    index += 1

            return "\\n".join(output_lines)

        def SoM(self, screenshot: Image.Image, raw_xml: str) -> Tuple[Image.Image, str]:
            parsed = self.parse(raw_xml)
            # Draw bounding boxes on screenshot
            draw = ImageDraw.Draw(screenshot)
            for idx, elem in self._elements.items():
                bounds = elem["bounds"]
                if bounds:
                    x1, y1, x2, y2 = self.parse_bounds_string(bounds)
                    draw.rectangle([x1, y1, x2, y2], outline="green", width=2)
                    draw.text((x1, y1 - 15), str(idx), fill="green")
            return screenshot, parsed

        def find_element_by_index(self, index: int):
            return self._elements.get(index)

        def find_element_by_bounds(self, bounds: str):
            for elem in self._elements.values():
                if elem.get("bounds") == bounds:
                    return elem
            return None

        def get_bounds(self, index: int) -> str:
            elem = self._elements.get(index)
            return elem.get("bounds") if elem else None

        def index_to_coordinate(self, index: int) -> Optional[Tuple[int, int]]:
            # IMPORTANT: Implement this for evaluation to work with index-based actions
            bounds = self.get_bounds(index)
            if bounds:
                x1, y1, x2, y2 = self.parse_bounds_string(bounds)
                return ((x1 + x2) // 2, (y1 + y2) // 2)
            return None
    ```

Key Methods to Implement:
    - parse(raw_xml): Convert raw XML to simplified string for agent
    - SoM(screenshot, raw_xml): Draw Set-of-Mark annotations on screenshot
    - find_element_by_index(index): Get element by index
    - get_bounds(index): Get bounds string for element
    - index_to_coordinate(index): Convert index to center coordinate (for evaluation)
"""

import abc
from typing import Any, Optional, Tuple
import xml.etree.ElementTree as ET
from PIL import Image


class Parser:
    """Abstract base class for UI parsers.

    Parsers are responsible for:
    1. Converting raw XML accessibility trees to simplified formats
    2. Drawing Set-of-Mark (SoM) annotations on screenshots
    3. Providing index-to-bounds/coordinate mapping for evaluation

    Custom parsers must implement:
    - parse(): Convert XML to agent-readable format
    - SoM(): Draw visual annotations on screenshots
    - find_element_by_index(): Get element by index
    - find_element_by_bounds(): Find element by bounds
    - get_bounds(): Get bounds string for index
    - index_to_coordinate(): Convert index to center coordinate (for grading)
    """

    def __init__(self, name: str = ''):
        """Initialize the parser.

        Args:
            name: Unique identifier for this parser.
        """
        self.name = name

    @abc.abstractmethod
    def parse(self, raw_xml: str) -> str:
        """Parse raw XML and return simplified representation.

        This method should:
        1. Parse the raw Android accessibility XML
        2. Extract relevant UI elements (clickable, text fields, etc.)
        3. Store element mapping for later index lookup
        4. Return a simplified string for the agent

        Args:
            raw_xml: Raw XML string from accessibility service.

        Returns:
            Simplified string representation for the agent.
        """
        pass

    @abc.abstractmethod
    def SoM(self, screenshot: Image.Image, raw_xml: str) -> Tuple[Image.Image, str]:
        """Set of Mark Prompting - draw UI element annotations on screenshot.

        Args:
            screenshot: Original screenshot image.
            raw_xml: Raw XML string to parse.

        Returns:
            Tuple of (annotated_image, parsed_xml_string).
        """
        pass

    @abc.abstractmethod
    def find_element_by_index(self, index: int) -> Any:
        """Find element by its index.

        Args:
            index: The element index to search for.

        Returns:
            Element dict/object if found, None otherwise.
            Should have 'bounds' key for evaluation.
        """
        pass

    @abc.abstractmethod
    def find_element_by_bounds(self, bounds: str) -> Any:
        """Find UI element by bounds attribute.

        Args:
            bounds: Bounds string "[x1,y1][x2,y2]".

        Returns:
            Element if found, None otherwise.
        """
        pass

    @abc.abstractmethod
    def get_bounds(self, index: int) -> str:
        """Get bounds string for an element by index.

        Args:
            index: The element index.

        Returns:
            Bounds string "[x1,y1][x2,y2]" if found, None otherwise.
        """
        pass

    def index_to_coordinate(self, index: int) -> Optional[Tuple[int, int]]:
        """Convert element index to center coordinate.

        IMPORTANT: Implement this method if your parser uses custom indices.
        This is required for evaluation when agents output index instead of
        coordinates.

        Default implementation uses get_bounds() and calculates center.

        Args:
            index: The element index.

        Returns:
            (x, y) center coordinate tuple, or None if not found.
        """
        bounds = self.get_bounds(index)
        if bounds:
            try:
                x1, y1, x2, y2 = self.parse_bounds_string(bounds)
                return ((x1 + x2) // 2, (y1 + y2) // 2)
            except (ValueError, TypeError):
                pass
        return None

    @staticmethod
    def parse_bounds_string(bounds: str) -> Tuple[int, int, int, int]:
        """Parse bounds string "[x1,y1][x2,y2]" to coordinates.

        Args:
            bounds: Bounds string in format "[x1,y1][x2,y2]".

        Returns:
            Tuple of (x1, y1, x2, y2).
        """
        coords = bounds.replace('][', ',').strip('[]').split(',')
        return tuple(map(int, coords))

    @staticmethod
    def bounds_to_string(x1: int, y1: int, x2: int, y2: int) -> str:
        """Convert coordinate tuple to bounds string.

        Args:
            x1, y1, x2, y2: Bounding box coordinates.

        Returns:
            Bounds string "[x1,y1][x2,y2]".
        """
        return f"[{x1},{y1}][{x2},{y2}]"

    def _get_area(self, bounds: str) -> int:
        """Calculate area of element bounds.

        Args:
            bounds: Bounds string.

        Returns:
            Area in pixels, or infinity if bounds invalid.
        """
        if not bounds:
            return float('inf')
        try:
            x1, y1, x2, y2 = self.parse_bounds_string(bounds)
            return (x2 - x1) * (y2 - y1)
        except (ValueError, TypeError):
            return float('inf')