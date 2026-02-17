# Copyright 2025-2026 NXP
#
# NXP Confidential and Proprietary. This software is owned or controlled by NXP
# and may only be used strictly in accordance with the applicable license terms.
# By expressly accepting such terms or by downloading, installing, activating
# and/or otherwise using the software, you are agreeing that you have read, and
# that you agree to comply with and are bound by, such license terms.
# If you do not agree to be bound by the applicable license terms, then you may
# not retain, install, activate or otherwise use the software.
#
import json
import os
import random
import time

from fastapi import HTTPException, status
from outlines_core import Guide, Index, Vocabulary
from outlines_core.json_schema import build_regex_from_schema
from transformers.models.auto.tokenization_auto import AutoTokenizer

from ..config.LoggerConfig import get_logger
from ..models.function_schema_models import FunctionSchemaCollection
from ..models.models import ChatRequest

logger = get_logger(__name__)

def benchmark_guided_generation(req: ChatRequest):
    if not req.tools:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Request must include tools for testing"
        )

    tokenizer_path = f"/usr/share/llm/{req.model}/tokenizer"    
    tokenizer = AutoTokenizer.from_pretrained(os.path.realpath(tokenizer_path))

    NUM_BENCHMARK_RUNS = 10
    NUM_ADVANCES = 100

    all_runs = []

    for run_idx in range(NUM_BENCHMARK_RUNS):
        run_results = {}
        
        # Step 1: Convert OpenAI tools to Outlines schema
        start_time = time.perf_counter()
        tools_json = json.loads(req.tools) if isinstance(req.tools, str) else req.tools
        function_collection = FunctionSchemaCollection.from_openai_format(tools_json)
        tools_schema = function_collection.to_json_schema()
        schema_time = time.perf_counter() - start_time
        run_results["schema_conversion_time"] = schema_time
        
        # Step 2: Create vocabulary
        start_time = time.perf_counter()
        vocab = tokenizer.get_vocab()
        vocab.pop(tokenizer.eos_token, None)
        vocab = {tokenizer.decode(v): [v] for _, v in vocab.items()}
        eos_token_id = tokenizer.eos_token_id
        vocabulary = Vocabulary(eos_token_id, vocab)
        vocab_time = time.perf_counter() - start_time
        run_results["vocabulary_creation_time"] = vocab_time
        run_results["vocabulary_size"] = len(vocab)
        
        # Step 3: Build regex from schema
        start_time = time.perf_counter()
        regex = build_regex_from_schema(tools_schema, whitespace_pattern=r"[\n\t ]*")
        regex_time = time.perf_counter() - start_time
        run_results["regex_build_time"] = regex_time
        run_results["regex_length"] = len(regex)
        
        # Step 4: Create Index
        start_time = time.perf_counter()
        index = Index(regex, vocabulary)
        index_time = time.perf_counter() - start_time
        run_results["index_creation_time"] = index_time
        
        # Step 5: Run 2500 advances with random allowed tokens
        guide = Guide(index)
        advance_times = []
        tokens_generated = []
        
        for i in range(NUM_ADVANCES):
            allowed_tokens = guide.get_tokens()
            
            if guide.is_finished() or len(allowed_tokens) == 0:
                run_results["iterations_completed"] = i
                run_results["guide_finished"] = True
                break
            
            # Select random token from allowed tokens
            allowed_list = list(allowed_tokens) if not isinstance(allowed_tokens, list) else allowed_tokens
            random_token = random.choice(allowed_list)
            tokens_generated.append(random_token)
            
            start_time = time.perf_counter()
            try:
                guide.advance(random_token)
                advance_time = time.perf_counter() - start_time
                advance_times.append(advance_time)
            except ValueError as e:
                run_results["error_at_iteration"] = i
                run_results["error_message"] = str(e)
                break
        else:
            run_results["iterations_completed"] = NUM_ADVANCES
            run_results["guide_finished"] = guide.is_finished()
        
        if advance_times:
            run_results["advances_count"] = len(advance_times)
            run_results["advances_total_time"] = sum(advance_times)
            run_results["advances_average_time"] = sum(advance_times) / len(advance_times)
            run_results["advances_min_time"] = min(advance_times)
            run_results["advances_max_time"] = max(advance_times)
        
        # Decode generated tokens for inspection (first run only)
        if run_idx == 0 and tokens_generated:
            generated_text = tokenizer.decode(tokens_generated[:10])
            run_results["sample_generated_text"] = generated_text
        
        # Total time
        total_time = schema_time + vocab_time + regex_time + index_time + sum(advance_times)
        run_results["total_time"] = total_time
        
        all_runs.append(run_results)

    # Calculate averages across all runs
    averaged_results = {
        "number_of_runs": NUM_BENCHMARK_RUNS,
        "advances_per_run": NUM_ADVANCES,
        "schema_conversion_time_avg": f"{sum(r['schema_conversion_time'] for r in all_runs) / NUM_BENCHMARK_RUNS:.6f} seconds",
        "vocabulary_creation_time_avg": f"{sum(r['vocabulary_creation_time'] for r in all_runs) / NUM_BENCHMARK_RUNS:.6f} seconds",
        "vocabulary_size": all_runs[0]["vocabulary_size"],
        "regex_build_time_avg": f"{sum(r['regex_build_time'] for r in all_runs) / NUM_BENCHMARK_RUNS:.6f} seconds",
        "regex_length": all_runs[0]["regex_length"],
        "index_creation_time_avg": f"{sum(r['index_creation_time'] for r in all_runs) / NUM_BENCHMARK_RUNS:.6f} seconds",
        "iterations_completed_avg": f"{sum(r['iterations_completed'] for r in all_runs) / NUM_BENCHMARK_RUNS:.2f}",
        "guide_finished_count": sum(1 for r in all_runs if r.get('guide_finished', False)),
        "advances": {
            "count_avg": f"{sum(r['advances_count'] for r in all_runs) / NUM_BENCHMARK_RUNS:.2f}",
            "total_time_avg": f"{sum(r['advances_total_time'] for r in all_runs) / NUM_BENCHMARK_RUNS:.6f} seconds",
            "average_time_avg": f"{sum(r['advances_average_time'] for r in all_runs) / NUM_BENCHMARK_RUNS:.6f} seconds",
            "min_time_avg": f"{sum(r['advances_min_time'] for r in all_runs) / NUM_BENCHMARK_RUNS:.6f} seconds",
            "max_time_avg": f"{sum(r['advances_max_time'] for r in all_runs) / NUM_BENCHMARK_RUNS:.6f} seconds",
        },
        "total_time_avg": f"{sum(r['total_time'] for r in all_runs) / NUM_BENCHMARK_RUNS:.6f} seconds",
        "sample_generated_text": all_runs[0].get("sample_generated_text", "N/A")
    }

    # Log averaged results
    logger.info("Outlines Performance Test Results (Averaged over 10 runs):")
    logger.info(f"  Schema conversion time: {averaged_results['schema_conversion_time_avg']}")
    logger.info(f"  Vocabulary creation time: {averaged_results['vocabulary_creation_time_avg']}")
    logger.info(f"  Regex build time: {averaged_results['regex_build_time_avg']}")
    logger.info(f"  Index creation time: {averaged_results['index_creation_time_avg']}")
    logger.info(f"  Guide finished count: {averaged_results['guide_finished_count']}/{NUM_BENCHMARK_RUNS}")
    logger.info(f"  Advances total time: {averaged_results['advances']['total_time_avg']}")
    logger.info(f"  Advances average time: {averaged_results['advances']['average_time_avg']}")
    logger.info(f"  Total time: {averaged_results['total_time_avg']}")

    return {
        "averaged_results": averaged_results,
        "individual_runs": [
            {
                "run": i + 1,
                "schema_conversion_time": f"{r['schema_conversion_time']:.6f} seconds",
                "vocabulary_creation_time": f"{r['vocabulary_creation_time']:.6f} seconds",
                "regex_build_time": f"{r['regex_build_time']:.6f} seconds",
                "index_creation_time": f"{r['index_creation_time']:.6f} seconds",
                "iterations_completed": r["iterations_completed"],
                "guide_finished": r.get("guide_finished", False),
                "advances_total_time": f"{r['advances_total_time']:.6f} seconds",
                "total_time": f"{r['total_time']:.6f} seconds"
            }
            for i, r in enumerate(all_runs)
        ]
    }