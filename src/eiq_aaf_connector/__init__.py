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
import argparse
import sys

import uvicorn


def main():
    # Parse our custom arguments before passing to uvicorn
    parser = argparse.ArgumentParser(
        description="eIQ AAF Connector - REST-based server for LLM inference on ARA devices",
        add_help=False,  # Disable help to let uvicorn handle it
    )

    parser.add_argument(
        "--config",
        dest="config_path",
        help="Path to custom configuration file",
        default=None
    )

    # Parse known args to extract our config argument
    # Unknown args will be passed to uvicorn
    args, remaining_args = parser.parse_known_args()

    # Set the configuration path in main module before starting uvicorn
    if args.config_path:
        from .config.ConfigManager import set_config_path
        set_config_path(args.config_path)

    # Prepare arguments for uvicorn
    # Insert the app module path at the beginning
    uvicorn_args = ["eiq_aaf_connector.main:app"] + remaining_args

    # Replace sys.argv for uvicorn
    sys.argv = [sys.argv[0]] + uvicorn_args
    uvicorn.main()
