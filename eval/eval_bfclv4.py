#!/usr/bin/env -S uv run --script
#
# /// script
# requires-python = "==3.11.9"
# dependencies = [
#     "evalscope>=1.2.0",
#     "bfcl-eval==2025.10.27.1",
#     "click>=8.0.0",
#     "nltk",
# ]
# ///

# uv run eval_bfclv4.py --model qwen2_5-7b --port 8000 --limit 5 --eval-batch-size 1 --subset simple_python

import json
import click
from evalscope import TaskConfig, run_task

# Define subset categories
SUBSET_CATEGORIES = {
    "single_turn": [
        "simple_python",
        "simple_java",
        "simple_javascript",
        "multiple",
        "parallel",
        "parallel_multiple",
        "irrelevance",
        "live_simple",
        "live_multiple",
        "live_parallel",
        "live_parallel_multiple",
        "live_irrelevance",
        "live_relevance",
    ],
    "multi_turn": [
        "multi_turn_base",
        "multi_turn_miss_func",
        "multi_turn_miss_param",
        "multi_turn_long_context",
    ],
    "web_search": [
        "web_search_base",
        "web_search_no_snippet",
    ],
    "memory": [
        "memory_kv",
        "memory_vector",
        "memory_rec_sum",
    ],
    "simple": [
        "simple_python",
        "simple_java",
        "simple_javascript",
    ],
    "live": [
        "live_simple",
        "live_multiple",
        "live_parallel",
        "live_parallel_multiple",
        "live_irrelevance",
        "live_relevance",
    ],
    "all": [
        "simple_python",
        "simple_java",
        "simple_javascript",
        "multiple",
        "parallel",
        "parallel_multiple",
        "irrelevance",
        "live_simple",
        "live_multiple",
        "live_parallel",
        "live_parallel_multiple",
        "live_irrelevance",
        "live_relevance",
        "multi_turn_base",
        "multi_turn_miss_func",
        "multi_turn_miss_param",
        "multi_turn_long_context",
        "web_search_base",
        "web_search_no_snippet",
        "memory_kv",
        "memory_vector",
        "memory_rec_sum",
    ],
}


@click.command()
@click.option(
    "--model", default="qwen2_5-7b", help="Model name to evaluate"
)
@click.option("--port", default=8000, type=int, help="Port for the API server")
@click.option(
    "--subset",
    multiple=True,
    help="BFCL v4 subset to evaluate (can be specified multiple times)",
)
@click.option(
    "--category",
    multiple=True,
    type=click.Choice(list(SUBSET_CATEGORIES.keys())),
    help=f"Predefined subset categories: {', '.join(SUBSET_CATEGORIES.keys())} (can be specified multiple times)",
)
@click.option(
    "--list-categories",
    is_flag=True,
    help="List all available categories and their subsets",
)
@click.option(
    "--underscore-to-dot",
    default=True,
    type=bool,
    help="Convert underscores to dots in function names during evaluation",
)
@click.option(
    "--is-fc-model",
    default=True,
    type=bool,
    help="Whether the model is a Function Calling Model",
)
@click.option("--timeout", default=240, type=int, help="Generation timeout in seconds")
@click.option(
    "--do-sample",
    default=False,
    type=bool,
    help="Whether to use sampling for generation",
)
@click.option(
    "--max-tokens", default=1024, type=int, help="Maximum number of tokens to generate"
)
@click.option(
    "--temperature", default=0.0, type=float, help="Temperature for generation"
)
@click.option("--use-cache", default="outputs/evalscope", help="Cache directory path")
@click.option(
    "--eval-batch-size", default=8, type=int, help="Batch size for evaluation"
)
@click.option(
    "--limit",
    default=5,
    type=int,
    help="Limit the evaluation count (remove for full evaluation)",
)
@click.option("--seed", default=1337, type=int, help="Random seed for reproducibility")
@click.option(
    "--generation-config", type=str, help="Additional generation config as JSON string"
)
@click.option("--extra-params", type=str, help="Additional extra params as JSON string")
def main(
    model: str,
    port: int,
    subset: tuple,
    category: tuple,
    list_categories: bool,
    underscore_to_dot: bool,
    is_fc_model: bool,
    timeout: int,
    do_sample: bool,
    max_tokens: int,
    temperature: float,
    use_cache: str,
    eval_batch_size: int,
    limit: int,
    seed: int,
    generation_config: str,
    extra_params: str,
):
    """Evaluate models using evalscope with BFCL datasets."""

    if list_categories:
        click.echo("Available subset categories:")
        for cat_name, subsets in SUBSET_CATEGORIES.items():
            click.echo(f"\n{cat_name}:")
            for subset_name in subsets:
                click.echo(f"  - {subset_name}")
        return

    # Build subset list from categories and individual subsets
    subset_list = []

    # Add subsets from categories
    for cat in category:
        subset_list.extend(SUBSET_CATEGORIES[cat])

    # Add individual subsets
    subset_list.extend(list(subset))

    # Remove duplicates while preserving order
    seen = set()
    unique_subset_list = []
    for item in subset_list:
        if item not in seen:
            seen.add(item)
            unique_subset_list.append(item)

    # Use default if no subsets specified
    if not unique_subset_list:
        unique_subset_list = ["simple_python"]

    # Build generation config
    gen_config = {
        "timeout": timeout,
        "do_sample": do_sample,
        "max_tokens": max_tokens,
        "seed": seed,
        "temperature": temperature,
    }

    # Merge additional generation config if provided
    if generation_config:
        try:
            additional_gen_config = json.loads(generation_config)
            gen_config.update(additional_gen_config)
        except json.JSONDecodeError as e:
            click.echo(f"Error parsing generation-config JSON: {e}", err=True)
            raise click.Abort()

    # Build extra params
    bfcl_extra_params = {
        "underscore_to_dot": underscore_to_dot,
        "is_fc_model": is_fc_model,
    }

    # Merge additional extra params if provided
    if extra_params:
        try:
            additional_extra_params = json.loads(extra_params)
            bfcl_extra_params.update(additional_extra_params)
        except json.JSONDecodeError as e:
            click.echo(f"Error parsing extra-params JSON: {e}", err=True)
            raise click.Abort()

    # Create task configuration
    task_cfg = TaskConfig(
        model=model,
        api_url=f"http://localhost:{port}/v1",
        api_key="DUMMY",
        eval_type="openai_api",
        datasets=[
            "bfcl_v4",
            # "tool_bench",
            # "ifeval",
            # "hellaswag",
        ],
        dataset_args={
            "bfcl_v4": {
                "subset_list": unique_subset_list,
                "extra_params": bfcl_extra_params,
            },
        },
        generation_config=gen_config,
        use_cache=use_cache,
        eval_batch_size=eval_batch_size,
        limit=limit,
        seed=seed,
        ignore_errors=True,
    )

    # Print configuration for verification
    click.echo(f"Model: {model}")
    click.echo(f"API URL: http://localhost:{port}/v1")
    click.echo(f"Categories: {list(category) if category else 'None'}")
    click.echo(f"Individual subsets: {list(subset) if subset else 'None'}")
    click.echo(f"Final subset list ({len(unique_subset_list)}): {unique_subset_list}")
    click.echo(f"Extra params: {bfcl_extra_params}")
    click.echo(f"Generation config: {gen_config}")
    click.echo(f"Cache: {use_cache}")
    click.echo(f"Batch size: {eval_batch_size}")
    click.echo(f"Limit: {limit}")
    click.echo(f"Seed: {seed}")
    click.echo()

    # Run the evaluation
    run_task(task_cfg=task_cfg)


if __name__ == "__main__":
    main()
 