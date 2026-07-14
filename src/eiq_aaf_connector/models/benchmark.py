# Copyright 2025-2026 NXP
#
# NXP Proprietary. This software is owned or controlled by NXP
# and may only be used strictly in accordance with the applicable license terms.
# By expressly accepting such terms or by downloading, installing, activating
# and/or otherwise using the software, you are agreeing that you have read, and
# that you agree to comply with and are bound by, such license terms.
# If you do not agree to be bound by the applicable license terms, then you may
# not retain, install, activate or otherwise use the software.
#

import statistics
import threading
import time
from collections.abc import AsyncGenerator, AsyncIterator
from typing import Self, TypeVar

import psutil
from pydantic import BaseModel

from ..config.LoggerConfig import get_logger

logger = get_logger(__name__)

T = TypeVar("T")

class AggregatedStats(BaseModel):
    mean: float
    peak: float
    median: float

    @classmethod
    def from_series(cls, series: list[float]) -> Self:
        return cls(
            mean=sum(series) / len(series),
            peak=max(series),
            median=statistics.median(series),
        )


class Benchmark(BaseModel):
    time: float
    cpu: AggregatedStats
    memory: AggregatedStats


class LlmBenchmark(Benchmark):
    time_to_first_token: float
    tokens_per_second: float
    chat_template_size: int


class BenchmarkedStream(AsyncIterator[T]):
    def __init__(self, generator: AsyncGenerator[T]):
        self._generator = generator
        self._start_t = time.time()
        self._inference_times: list[float] = []
        self._cpu_samples: list[float] = []
        self._memory_samples: list[float] = []
        self._stop_sampling = threading.Event()
        self._process = psutil.Process()
        self._sampler = threading.Thread(target=self._sample_cpu, daemon=True)
        self._sampler.start()
        self.benchmark: LlmBenchmark | None = None

    def _sample_cpu(self):
        self._process.cpu_percent()  # Prime
        while not self._stop_sampling.wait(timeout=0.05):  # 50ms interval
            self._cpu_samples.append(self._process.cpu_percent())
            self._memory_samples.append(
                self._process.memory_info().rss / (1024 * 1024)
            )  # Convert to MB

    def __aiter__(self):
        return self

    async def __anext__(self) -> T:
        try:
            item = await anext(self._generator)
        except StopAsyncIteration:
            self._stop_sampling.set()
            self._sampler.join()
            self.benchmark = LlmBenchmark(
                time=time.time() - self._start_t,
                time_to_first_token=self._inference_times[0],
                tokens_per_second=len(self._inference_times[1:])
                / sum(self._inference_times[1:]),
                cpu=AggregatedStats.from_series(self._cpu_samples),
                memory=AggregatedStats.from_series(self._memory_samples),
                chat_template_size=0,
            )
            raise
        else:
            self._inference_times.append(time.time() - self._start_t)
            self._start_t = time.time()
            return item


