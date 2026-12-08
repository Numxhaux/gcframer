"""gcframer (GPU compositing framer): turn stills, image sequences and video clips into finished video, composited on the GPU.

    from gcframer import Timeline, Renderer, get_backend
    tl = Timeline.load("timeline.yaml")
    frame = Renderer(tl, get_backend("auto")).frame(0)   # (H, W, 3) uint8 RGB
"""
__version__ = "0.2.0"

from .backends import CPUBackend, get_backend  # noqa: E402
from .render import Renderer  # noqa: E402
from .timeline import Anim, Timeline  # noqa: E402

__all__ = ["Timeline", "Renderer", "Anim", "get_backend", "CPUBackend", "__version__"]
