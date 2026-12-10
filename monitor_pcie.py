#!/usr/bin/env python3

import pynvml as nvml
import time
import csv
import sys

INTERVAL = 0.02  # 20 ms

nvml.nvmlInit()

gpu_count = nvml.nvmlDeviceGetCount()
handles = [
    nvml.nvmlDeviceGetHandleByIndex(i)
    for i in range(gpu_count)
]

writer = csv.writer(sys.stdout)
writer.writerow([
    "timestamp",
    "gpu",
    "rxpci",
    "txpci"
])
sys.stdout.flush()

try:
    while True:
        start = time.monotonic()

        for i, handle in enumerate(handles):
            timestamp = time.time()

            rx = nvml.nvmlDeviceGetPcieThroughput(
                handle, nvml.NVML_PCIE_UTIL_RX_BYTES
            )

            tx = nvml.nvmlDeviceGetPcieThroughput(
                handle, nvml.NVML_PCIE_UTIL_TX_BYTES
            )

            # Convert KB/s to MB/s
            writer.writerow([
                timestamp,
                i,
                rx / 1000,
                tx / 1000
            ])

        sys.stdout.flush()

        elapsed = time.monotonic() - start
        time.sleep(max(0, INTERVAL - elapsed))

finally:
    nvml.nvmlShutdown()
