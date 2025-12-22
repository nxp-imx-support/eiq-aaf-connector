"""Pytest orchestration for BFCLV4 evaluation."""
import subprocess
import time
import httpx
import pytest
from pathlib import Path
import os
from fastapi import status

MODEL_NAME = os.getenv("EVAL_MODEL", "error_model")
MODEL_LOAD_DATA = {
            "name": MODEL_NAME,
            "description": "Model under test",
            "type": "text",
            "tool_calling": "native",
            "max_prompt_size": 2047,
            "enabled": True
        }

@pytest.fixture(scope="module")
def app_server():
    """Start the application server and ensure it's healthy."""
    project_root = Path(__file__).parent.parent
    
    # Start server
    process = subprocess.Popen(
        ["connector"],
        cwd=project_root,
        stdout=subprocess.DEVNULL,  # Changed from PIPE to DEVNULL
        stderr=subprocess.DEVNULL,   # Changed from PIPE to DEVNULL
        env={**os.environ, "PYTHONUNBUFFERED": "1"}  # Add unbuffered mode
    )
    
    # Wait for server to be ready
    print("WAITING FOR SERVER TO START")
    client = httpx.Client(base_url="http://localhost:8000")
    timeout_s = 120
    for attempt in range(timeout_s):
        try:
            response = client.get("/v1/models", timeout=1.0)
            if response.status_code == 200:
                print(f"✓ Server ready after {attempt + 1}s")
                break
        except (httpx.ConnectError, httpx.TimeoutException):
            time.sleep(1)
    else:
        process.terminate()
        pytest.fail(f"Server failed to start within {timeout_s}s.")
    
    client = httpx.Client(
        base_url="http://localhost:8000",
        timeout=httpx.Timeout(300.0, read=300.0),  # 5 min timeout for long operations
        limits=httpx.Limits(max_keepalive_connections=5, max_connections=10)
    )
    
    response = client.post("/v1/models", json=MODEL_LOAD_DATA)
    print(response.json())
    assert response.status_code == status.HTTP_202_ACCEPTED
    assert response.json()["detail"] == "Loading in progress."

    timeout_s = 800
    for attempt in range(timeout_s):
        try:
            response = client.get(f"/v1/models/{MODEL_NAME}", timeout=5.0)
            if response.status_code == 200 and response.json()["data"]["ready"]:
                print(f"✓ Model loaded after {attempt + 1}s")
                break
            if attempt % 30 == 0:  # Progress update every 30 seconds
                print(f"Still waiting for model... ({attempt}s elapsed)")
            time.sleep(1)
        except (httpx.ConnectError, httpx.TimeoutException) as e:
            print(f"Connection error at {attempt}s: {e}")
            time.sleep(1)
    else:
        process.terminate()
        pytest.fail(f"Model failed to load within {timeout_s}s.")
    
    yield client
    
    # Cleanup
    print("\n✓ Shutting down server...")
    client.close()
    process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


@pytest.fixture(scope="module")
def eval_results_dir():
    """Get results directory from environment."""
    results_dir = Path(os.getenv("EVAL_RESULTS_DIR", "results"))
    return results_dir


def test_server_ready(app_server):
    """Verify server is healthy before evaluation."""
    response = app_server.get("/v1/models")
    assert response.status_code == 200, "Server health check failed"
    print("✓ Server health check passed")


@pytest.mark.timeout(7200)  # Match the command-line timeout
def test_bfclv4_evaluation(app_server, eval_results_dir):
    """Run BFCLV4 evaluation with standard parameters."""
    eval_script = Path(__file__).parent / "eval_bfclv4.py"
    
    cmd = [
        "python", str(eval_script),
        "--model", "qwen2_5-7b",
        "--port", "8000",
        "--limit", "0",
        "--eval-batch-size", "1",
        "--subset", "simple_python",
    ]
    
    print(f"\n{'='*70}")
    print(f"Running: {' '.join(cmd)}")
    print(f"{'='*70}\n")
    
    result = subprocess.run(
        cmd,
        # capture_output=True,
        text=True,
        timeout=7200,
    )
    
    # Print output for visibility
    # if result.stdout:
    #     print(result.stdout)
    
    # if result.stderr:
    #     print("\nSTDERR:", result.stderr)
    
    # Assert success
    assert result.returncode == 0, (
        f"Evaluation failed with return code {result.returncode}\n"
        f"Command: {' '.join(cmd)}"
    )
    
    # Verify results were generated
    result_files = list(eval_results_dir.glob("*.json"))
    print(f"\n✓ Evaluation complete - {len(result_files)} result file(s) generated")