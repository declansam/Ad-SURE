"""
Model modules for privacy-preserving machine learning.
"""

from model.models import (
    PrivacyPreservingEncoder,
    SaltedTransformation,
    AggressivePrivacyProjection,
    TaskClassifier,
    IdentityClassifier,
    InversionAttackNetwork
)
from model.privacy_system import PrivacyPreservingSystem

__all__ = [
    'PrivacyPreservingEncoder', 'SaltedTransformation', 'AggressivePrivacyProjection',
    'TaskClassifier', 'IdentityClassifier', 'InversionAttackNetwork',
    'PrivacyPreservingSystem'
]