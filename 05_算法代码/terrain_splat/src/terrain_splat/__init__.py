"""Small reusable operators. No import-time GPU, files, models, or network access."""
from .consensus import common_gradient, signed_vote, update

__all__=['common_gradient','signed_vote','update']
