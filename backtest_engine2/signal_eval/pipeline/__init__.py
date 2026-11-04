"""Alpha pipeline stages in the engine order: universe, clamp, construct, ts_transform, rank, neutralise, shape, decay (D39-D49, D55).

All stages take and return date x asset frames. Every window or strength argument is required (no defaults).
"""
