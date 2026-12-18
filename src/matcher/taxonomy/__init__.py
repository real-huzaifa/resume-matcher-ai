"""Week 2: canonical skill taxonomy and normalizer."""

from matcher.taxonomy.models import ExtractionResult, SkillEntry, Taxonomy
from matcher.taxonomy.normalizer import SkillNormalizer, extract_skills, load_taxonomy

__all__ = [
    "ExtractionResult",
    "SkillEntry",
    "SkillNormalizer",
    "Taxonomy",
    "extract_skills",
    "load_taxonomy",
]