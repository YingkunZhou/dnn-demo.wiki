# how to build onnxruntime which supports cuda and tensorrt

```bash
conda install cudnn
# gcc versions later than 11 are not supported!
conda deactivate
# don't use conda 3.8 env, will override the system env
# 另外使用conda 3.8 env就很迷，主要体现为libre2.so的库的GLIGC版本不对，以及他会去找，而且还找不到libiconv.so这个库。。。
pip install flatbuffers
git clone --recursive --depth=1 https://github.com/Microsoft/onnxruntime.git
cd onnxruntime
# CMake 3.26 or higher is required.  You are running version 3.16.3
# ln -s $HOME/miniforge3/bin/cmake $HOME/.local/bin 也不行，会引入py3.8的错误环境
# 重新编译一个最新的cmake！
./build.sh --config Release --build_shared_lib --parallel --skip_tests --use_cuda --cuda_home /usr/local/cuda --cudnn_home /usr/local/cuda --use_tensorrt --tensorrt_home /usr/local/cuda --build_wheel 2>&1 | tee build-cuda.log
```

# hwo to build onnx test

```bash
export OPENCV_LIB=$HOME/miniforge3/envs/py3.8/lib
export OPENCV_INCLUDE=$HOME/miniforge3/envs/py3.8/include/opencv4
export ONNX_LIB=$HOME/work/onnxruntime/build/Linux/Release
export ONNX_INCLUDE=$HOME/work/onnxruntime/include/onnxruntime/core/session
conda activate py3.8 # libc version?
g++ -O3 onnx-test.cpp -o onnx-test \
    -I${ONNX_INCLUDE} -I${OPENCV_INCLUDE} -L${ONNX_LIB} -L${OPENCV_LIB} \
    -lonnxruntime -lopencv_imgproc -lopencv_imgcodecs -lopencv_core -lopencv_dnn
export LD_LIBRARY_PATH=$ONNX_LIB:$OPENCV_LIB
```

# jetson orin

## CPU

```bash
$ ./onnx-test ~/work/orin-demo/efficientformerv2_s1-1000.onnx ~/work/transfer-learning/daisy.jpg ~/work/transfer-learning/labels/imagenet-labels.txt 1 100 
Inference Execution Provider: CPU
Number of Input Nodes: 1
Number of Output Nodes: 1
Input Name: input
Input Type: float
Input Dimensions: [1, 3, 224, 224]
Output Name: 1779
Output Type: float
Output Dimensions: [1, 1000]
Predicted Label ID: 985
Predicted Label: daisy
Uncalibrated Confidence: 0.871408
min =  100.05  max =  103.73  avg =  101.81

$ ./onnx-test ~/work/orin-demo/efficientformerv2_s1-1000.onnx ~/work/transfer-learning/daisy.jpg ~/work/transfer-learning/labels/imagenet-labels.txt 4 100
Inference Execution Provider: CPU
Number of Input Nodes: 1
Number of Output Nodes: 1
Input Name: input
Input Type: float
Input Dimensions: [1, 3, 224, 224]
Output Name: 1779
Output Type: float
Output Dimensions: [1, 1000]
Predicted Label ID: 985
Predicted Label: daisy
Uncalibrated Confidence: 0.871408
min =   41.16  max =   46.36  avg =   43.34

$ taskset -c 4,5,6,7 ./onnx-test ~/work/orin-demo/efficientformerv2_s1-1000.onnx ~/work/transfer-learning/daisy.jpg ~/work/transfer-learning/labels/imagenet-labels.txt 4 100
Inference Execution Provider: CPU
Number of Input Nodes: 1
Number of Output Nodes: 1
Input Name: input
Input Type: float
Input Dimensions: [1, 3, 224, 224]
Output Name: 1779
Output Type: float
Output Dimensions: [1, 1000]
Predicted Label ID: 985
Predicted Label: daisy
Uncalibrated Confidence: 0.871408
min =   39.66  max =   43.15  avg =   40.74

$ ./onnx-test ~/work/orin-demo/efficientformerv2_s1-1000.onnx ~/work/transfer-learning/daisy.jpg ~/work/transfer-learning/labels/imagenet-labels.txt 12 100 
Inference Execution Provider: CPU
Number of Input Nodes: 1
Number of Output Nodes: 1
Input Name: input
Input Type: float
Input Dimensions: [1, 3, 224, 224]
Output Name: 1779
Output Type: float
Output Dimensions: [1, 1000]
Predicted Label ID: 985
Predicted Label: daisy
Uncalibrated Confidence: 0.871408
min =   29.80  max =   53.94  avg =   32.34
``` 

## GPU

```bash
$ ./onnx-test ~/work/orin-demo/efficientformerv2_s1-1000.onnx ~/work/transfer-learning/daisy.jpg ~/work/transfer-learning/labels/imagenet-labels.txt -1 1000
Inference Execution Provider: CUDA
Number of Input Nodes: 1
Number of Output Nodes: 1
Input Name: input
Input Type: float
Input Dimensions: [1, 3, 224, 224]
Output Name: 1779
Output Type: float
Output Dimensions: [1, 1000]
Predicted Label ID: 985
Predicted Label: daisy
Uncalibrated Confidence: 0.870435
min =    8.60  max =   11.73  avg =    8.85

$ ./onnx-test ~/work/orin-demo/efficientformerv2_s1-1000.onnx ~/work/transfer-learning/daisy.jpg ~/work/transfer-learning/labels/imagenet-labels.txt -4 100
Inference Execution Provider: CUDA
Number of Input Nodes: 1
Number of Output Nodes: 1
Input Name: input
Input Type: float
Input Dimensions: [1, 3, 224, 224]
Output Name: 1779
Output Type: float
Output Dimensions: [1, 1000]
Predicted Label ID: 985
Predicted Label: daisy
Uncalibrated Confidence: 0.870251
min =    8.76  max =   10.49  avg =    8.96
```

## TRT

```bash
export ORT_TENSORRT_ENGINE_CACHE_ENABLE=1
export ORT_TENSORRT_CACHE_PATH=$PWD/.cache
$ ./onnx-test ~/work/orin-demo/efficientformerv2_s1-1000.onnx ~/work/transfer-learning/daisy.jpg ~/work/transfer-learning/labels/imagenet-labels.txt 0 4000
Inference Execution Provider: TRT
2023-06-03 22:18:19.248080667 [W:onnxruntime:image-classification-inference, tensorrt_execution_provider.h:75 log] [2023-06-03 14:18:19 WARNING] onnx2trt_utils.cpp:375: Your ONNX model has been generated with INT64 weights, while TensorRT does not natively support INT64. Attempting to cast down to INT32.
Number of Input Nodes: 1
Number of Output Nodes: 1
Input Name: input
Input Type: float
Input Dimensions: [1, 3, 224, 224]
Output Name: 1779
Output Type: float
Output Dimensions: [1, 1000]
Predicted Label ID: 985
Predicted Label: daisy
Uncalibrated Confidence: 0.87123
min =    2.42  max =    7.04  avg =    2.64

export ORT_TENSORRT_FP16_ENABLE=1
$ ./onnx-test ~/work/orin-demo/efficientformerv2_s1-1000.onnx ~/work/transfer-learning/daisy.jpg ~/work/transfer-learning/labels/imagenet-labels.txt 0 4000
Inference Execution Provider: TRT
2023-06-03 22:19:44.567797177 [W:onnxruntime:image-classification-inference, tensorrt_execution_provider.h:75 log] [2023-06-03 14:19:44 WARNING] onnx2trt_utils.cpp:375: Your ONNX model has been generated with INT64 weights, while TensorRT does not natively support INT64. Attempting to cast down to INT32.
2023-06-03 22:22:52.709865124 [W:onnxruntime:image-classification-inference, tensorrt_execution_provider.h:75 log] [2023-06-03 14:22:52 WARNING] TensorRT encountered issues when converting weights between types and that could affect accuracy.
2023-06-03 22:22:52.709915397 [W:onnxruntime:image-classification-inference, tensorrt_execution_provider.h:75 log] [2023-06-03 14:22:52 WARNING] If this is not the desired behavior, please modify the weights or retrain with regularization to adjust the magnitude of the weights.
2023-06-03 22:22:52.709934277 [W:onnxruntime:image-classification-inference, tensorrt_execution_provider.h:75 log] [2023-06-03 14:22:52 WARNING] Check verbose logs for the list of affected weights.
2023-06-03 22:22:52.709950022 [W:onnxruntime:image-classification-inference, tensorrt_execution_provider.h:75 log] [2023-06-03 14:22:52 WARNING] - 78 weights are affected by this issue: Detected subnormal FP16 values.
2023-06-03 22:22:52.710085800 [W:onnxruntime:image-classification-inference, tensorrt_execution_provider.h:75 log] [2023-06-03 14:22:52 WARNING] - 13 weights are affected by this issue: Detected values less than smallest positive FP16 subnormal value and converted them to the FP16 minimum subnormalized value.
Number of Input Nodes: 1
Number of Output Nodes: 1
Input Name: input
Input Type: float
Input Dimensions: [1, 3, 224, 224]
Output Name: 1779
Output Type: float
Output Dimensions: [1, 1000]
Predicted Label ID: 985
Predicted Label: daisy
Uncalibrated Confidence: 0.875791
min =    2.07  max =    5.91  avg =    2.22

# Enable INT8 mode in TensorRT
export ORT_TENSORRT_INT8_ENABLE=1
# Use native TensorRT calibration table
export ORT_TENSORRT_INT8_USE_NATIVE_CALIBRATION_TABLE=1

```

TODO:
> ORT_TENSORRT_EXTRA_PLUGIN_LIB_PATHS: Specify extra TensorRT plugin library paths. ORT TRT by default supports any TRT plugins registered in TRT registry in TRT plugin library (i.e., libnvinfer_plugin.so). Moreover, if users want to use other TRT plugins that are not in TRT plugin library, for example, FasterTransformer has many TRT plugin implementations for different models, user can specify like this ORT_TENSORRT_EXTRA_PLUGIN_LIB_PATHS=libvit_plugin.so;libvit_int8_plugin.so.

sounds interesting!