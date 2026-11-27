# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
"""LingBot-VA package.

Subpackages are intentionally not imported eagerly: optional legacy CUDA
extensions must not prevent the RepWAM FlexAttention path from importing.
"""

__all__ = ["configs", "distributed", "modules"]
