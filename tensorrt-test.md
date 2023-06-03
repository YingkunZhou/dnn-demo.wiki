# use to build & use test

TODO: single batch size? the input size? check the official tensorrt batch size==1 inference demo

```bash
conda activate py3.8 # or conda deactivate
nvcc -O3 main.cpp -lnvinfer -o test

/usr/src/tensorrt/bin/trtexec --onnx=$HOME/work/orin-demo/efficientformerv2_s1-1000_sim.onnx --saveEngine=gpu.engine
/usr/src/tensorrt/bin/trtexec --onnx=$HOME/work/orin-demo/efficientformerv2_s1-1000_sim.onnx --useDLACore=0 --allowGPUFallback --saveEngine=dla.engine

$ ./test -1
Load engine from :gpu.engine
FPS:    2.99984
FPS:    393.948
FPS:    425.957
FPS:    421.957
FPS:    424.959
FPS:    424.96
FPS:    425.956
FPS:    425.958
FPS:    426.955
FPS:    425.954
FPS:    424.957
FPS:    427.957
FPS:    423.957

$ ./test 0 
Load engine from :dla.engine
FPS:    83.9956
FPS:    105.986
FPS:    108.986
FPS:    117.986
FPS:    120.986
FPS:    125.984
FPS:    125.984
FPS:    125.984
FPS:    125.984
FPS:    125.985

/usr/src/tensorrt/bin/trtexec --onnx=/home/loongson/work/orin-demo/efficientformerv2_s1-1000_sim.onnx --saveEngine=gpu.engine --fp16
/usr/src/tensorrt/bin/trtexec --onnx=/home/loongson/work/orin-demo/efficientformerv2_s1-1000_sim.onnx --useDLACore=0 --allowGPUFallback --saveEngine=dla.engine --fp16

$ ./test -1  
Load engine from :gpu.engine
FPS:    22.9988
FPS:    481.944
FPS:    497.942
FPS:    506.91
FPS:    505.943
FPS:    507.784
FPS:    508.864
FPS:    505.856
FPS:    505.93

$ ./test 0 
Load engine from :dla.engine
FPS:    95.995
FPS:    109.985
FPS:    117.986
FPS:    119.986
FPS:    120.985
FPS:    119.983
FPS:    123.984
FPS:    126.985

/usr/src/tensorrt/bin/trtexec --onnx=/home/loongson/work/orin-demo/efficientformerv2_s1-1000_sim.onnx --saveEngine=gpu.engine --int8
/usr/src/tensorrt/bin/trtexec --onnx=/home/loongson/work/orin-demo/efficientformerv2_s1-1000_sim.onnx --useDLACore=0 --allowGPUFallback --saveEngine=dla.engine --int8

$ ./test -1
Load engine from :gpu.engine
FPS:    33.9836
FPS:    517.752
FPS:    520.948
FPS:    520.948
FPS:    521.949
FPS:    517.946

$ ./test 0 
Load engine from :dla.engine
FPS:    162.022
FPS:    182.976
FPS:    198.974
FPS:    215.967
FPS:    219.964
FPS:    220.967
FPS:    221.968
FPS:    228.97
FPS:    230.968
FPS:    289.967
FPS:    290.97
FPS:    294.969
FPS:    303.969
FPS:    304.965
FPS:    306.932
FPS:    303.966
```
