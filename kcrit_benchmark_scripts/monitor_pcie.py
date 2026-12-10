#!/usr/bin/env python3
import csv
import sys
import time
import pynvml as nvml

INTERVAL = 0.02
nvml.nvmlInit()
try:
    handles = [nvml.nvmlDeviceGetHandleByIndex(i) for i in range(nvml.nvmlDeviceGetCount())]
    writer = csv.writer(sys.stdout)
    writer.writerow(['timestamp', 'gpu', 'rxpci', 'txpci'])
    sys.stdout.flush()
    while True:
        start = time.monotonic()
        for i, h in enumerate(handles):
            stamp = time.time()
            rx = nvml.nvmlDeviceGetPcieThroughput(h, nvml.NVML_PCIE_UTIL_RX_BYTES)
            tx = nvml.nvmlDeviceGetPcieThroughput(h, nvml.NVML_PCIE_UTIL_TX_BYTES)
            writer.writerow([stamp, i, rx / 1000, tx / 1000])
        sys.stdout.flush()
        time.sleep(max(0, INTERVAL - (time.monotonic() - start)))
finally:
    nvml.nvmlShutdown()
