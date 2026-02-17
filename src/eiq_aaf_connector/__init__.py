import sys

import uvicorn


def main():
    sys.argv.insert(1,"eiq_aaf_connector.main:app")
    uvicorn.main()