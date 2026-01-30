"""
Modality Configuration for MobiBench

This module provides configuration for specifying which input modalities
an agent should receive. Supports:
- Image (raw screenshot)
- XML (accessibility tree)
- Set of Mark (annotated screenshot with indices)
- OCR (optional, text extraction)
- Object Detection (optional, UI element detection)

Example Usage:
    ```python
    from config import ModalityConfig, Modality

    # Image + XML with Set of Mark (most common)
    config = ModalityConfig.hybrid(use_som=True)

    # Text only (efficient, no image processing)
    config = ModalityConfig.text_only()

    # Image only with Set of Mark
    config = ModalityConfig.image_raw(use_som=True)

    # Custom configuration
    config = ModalityConfig(
        use_image=True,
        use_xml=True,
        use_som=True,
        parser_name="a11y_html"
    )

    # Use in agent creation
    if config.use_som:
        screenshot, xml = env.get_screenshot_with_som()
    elif config.use_image:
        screenshot, xml = env.get_screenshot_without_som()
    else:
        xml = env.get_xml()[1]
    ```
"""

from dataclasses import dataclass
from enum import Enum, auto
from typing import List, Optional, Set


class Modality(Enum):
    """Available input modalities."""
    IMAGE = auto()      # Raw screenshot
    XML = auto()        # Accessibility tree XML
    SOM = auto()        # Set of Mark annotated screenshot
    OCR = auto()        # OCR-extracted text (optional)
    OBJDET = auto()     # Object detection results (optional)


@dataclass
class ModalityConfig:
    """Configuration for agent input modalities.

    Attributes:
        use_image: Whether to use screenshot images.
        use_xml: Whether to use parsed XML.
        use_som: Whether to apply Set of Mark annotations.
                 Only applicable when use_image is True.
        parser_name: Name of parser for XML processing.
        som_style: Style of SoM annotations ("box", "number", "both").
    """
    use_image: bool = True
    use_xml: bool = True
    use_som: bool = True
    parser_name: str = "a11y_html"
    som_style: str = "both"

    def __post_init__(self):
        # SoM requires image
        if self.use_som and not self.use_image:
            raise ValueError("Set of Mark (use_som=True) requires use_image=True")

    @property
    def som_mode(self) -> str:
        """Get SoM mode string for agent compatibility."""
        return "som" if self.use_som else "nosom"

    def get_modalities(self) -> Set[Modality]:
        """Get set of active modalities."""
        modalities = set()
        if self.use_image:
            modalities.add(Modality.IMAGE)
        if self.use_xml:
            modalities.add(Modality.XML)
        if self.use_som:
            modalities.add(Modality.SOM)
        return modalities

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "use_image": self.use_image,
            "use_xml": self.use_xml,
            "use_som": self.use_som,
            "parser_name": self.parser_name,
            "som_style": self.som_style,
        }

    @classmethod
    def from_dict(cls, data: dict) -> 'ModalityConfig':
        """Create from dictionary."""
        return cls(
            use_image=data.get("use_image", True),
            use_xml=data.get("use_xml", True),
            use_som=data.get("use_som", True),
            parser_name=data.get("parser_name", "a11y_html"),
            som_style=data.get("som_style", "both"),
        )

    @classmethod
    def image_raw(cls, use_som: bool = True) -> 'ModalityConfig':
        """Preset: Image only (no XML).

        Args:
            use_som: Whether to use Set of Mark annotations.
        """
        return cls(use_image=True, use_xml=False, use_som=use_som)

    @classmethod
    def text_only(cls, parser_name: str = "a11y_html") -> 'ModalityConfig':
        """Preset: Text/XML only (no image).

        Most efficient for text-based models.
        """
        return cls(use_image=False, use_xml=True, use_som=False, parser_name=parser_name)

    @classmethod
    def hybrid(
        cls,
        use_som: bool = True,
        parser_name: str = "a11y_html"
    ) -> 'ModalityConfig':
        """Preset: Image + XML (default, most common).

        Args:
            use_som: Whether to use Set of Mark annotations.
            parser_name: Parser to use for XML.
        """
        return cls(
            use_image=True,
            use_xml=True,
            use_som=use_som,
            parser_name=parser_name
        )

    def __str__(self) -> str:
        parts = []
        if self.use_image:
            parts.append("image")
        if self.use_xml:
            parts.append("xml")
        if self.use_som:
            parts.append("som")
        return f"ModalityConfig({'+'.join(parts)})"

    def __repr__(self) -> str:
        return self.__str__()
