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
from collections.abc import Generator
from typing import Self

import psutil
from pydantic import BaseModel

from ..config.LoggerConfig import get_logger

logger = get_logger(__name__)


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


def run_benchmark(generator: Generator) -> tuple[list, LlmBenchmark]:
    start_t = time.time()
    inference_times: list[float] = []
    cpu_samples: list[float] = []
    memory_samples: list[float] = []
    items = []

    stop_sampling = threading.Event()
    process = psutil.Process()

    def sample_cpu():
        process.cpu_percent()  # Prime
        while not stop_sampling.wait(timeout=0.05):  # 50ms interval
            cpu_samples.append(process.cpu_percent())
            memory_samples.append(process.memory_info().rss / (1024 * 1024))  # Convert to MB

    sampler = threading.Thread(target=sample_cpu, daemon=True)
    sampler.start()

    while True:
        try:
            item = next(generator)
        except StopIteration:
            break
        else:
            inference_times.append(time.time() - start_t)
            start_t = time.time()
            items.append(item)

    stop_sampling.set()
    sampler.join()

    return items, LlmBenchmark(
        time=time.time() - start_t,
        time_to_first_token=inference_times[0],
        tokens_per_second=len(inference_times[1:]) / sum(inference_times[1:]),
        cpu=AggregatedStats.from_series(cpu_samples),
        memory=AggregatedStats.from_series(memory_samples),
        chat_template_size=0,
    )
