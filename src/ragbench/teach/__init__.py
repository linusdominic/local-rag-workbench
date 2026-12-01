"""The teacher harness: Claude Opus 5.5 coaches the local answer model through a versioned playbook.

Nothing in this package changes a model's weights. The teacher writes instructions,
worked examples and vocabulary notes; code decides on held-out practice questions whether
a change is kept.
"""
