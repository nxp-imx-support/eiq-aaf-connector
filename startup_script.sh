#!/bin/bash

if [ ! -e "/app/config/server_config.json" ]; then
   echo 'No config found - copying defaults...'
   cp -r /app/config-templates/* /app/config/
   echo 'Default configs copied'
else
   echo 'Using existing configs'
fi

if [ $# -eq 0 ]; then
   echo 'Will start service now'
   exec uv run uvicorn src.naf_connector.main:app --host 0.0.0.0 --port 8621
else
   echo 'Bypassed service - closing container'
fi
