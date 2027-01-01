#!/bin/bash
# MoNaiZi 1.1.2 as measured. LD_LIBRARY_PATH holds the CUDA 12 libraries listed in the README pins.
export CUDA_MODULE_LOADING=EAGER CUDA_DEVICE_ORDER=PCI_BUS_ID
ulimit -l unlimited; ulimit -n 1048576
exec "${MONAIZI:?path to target/release/monaizi}" serve --model-dir "${MODEL_DIR:?}" --host 127.0.0.1 --port 8100 \
  --max-chunk 10496 --max-slots 32 --max-comp-len 131072
