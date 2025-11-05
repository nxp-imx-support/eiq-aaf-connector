#!/bin/bash

# Copyright 2025 NXP
#
# NXP Confidential and Proprietary. This software is owned or controlled by NXP
# and may only be used strictly in accordance with the applicable license terms.
# By expressly accepting such terms or by downloading, installing, activating
# and/or otherwise using the software, you are agreeing that you have read, and
# that you agree to comply with and are bound by, such license terms.
# If you do not agree to be bound by the applicable license terms, then you may
# not retain, install, activate or otherwise use the software.
#

if [ ! -e "/app/config/server_config.json" ]; then
   echo 'No config found - copying defaults...'
   cp -r /app/config-templates/* /app/config/
   echo 'Default configs copied'
else
   echo 'Using existing configs'
fi

if [ $# -eq 0 ]; then
   echo 'Will start service now'
   exec uv run uvicorn src.eiq_aaf_connector.main:app --host 0.0.0.0 --port 8621
else
   echo 'Bypassed service - closing container'
fi
