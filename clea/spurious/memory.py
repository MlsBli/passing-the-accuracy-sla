"""clea/memory.py's buffer with Spurious Shift's size, stratification and --seed as defaults."""

from clea import memory
from clea.spurious import runctx
from clea.spurious.config import MEMORY_SIZE_PER_TASK, MEMORY_STRATIFIED


class EpisodicMemory(memory.EpisodicMemory):
    def __init__(self, size_per_task=MEMORY_SIZE_PER_TASK, stratified=MEMORY_STRATIFIED,
                 device="cpu", seed=None):
        super().__init__(size_per_task, stratified, device,
                         runctx.effective_seed() if seed is None else seed)
