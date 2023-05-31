## jetson orin

```bash
$ ./onnx-test ~/efficientformerv2_s1-1000.onnx ~/work/transfer-learning/daisy.jpg ~/work/transfer-learning/labels/imagenet-labels.txt -4 1000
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
Uncalibrated Confidence: 0.870306
min =    8.46  max =   11.41  avg =    8.73


$ ./onnx-test ~/efficientformerv2_s1-1000.onnx ~/work/transfer-learning/daisy.jpg ~/work/transfer-learning/labels/imagenet-labels.txt -1 2000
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
Uncalibrated Confidence: 0.870228
min =    8.45  max =   12.12  avg =    8.74

$ ./onnx-test ~/efficientformerv2_s1-1000.onnx ~/work/transfer-learning/daisy.jpg ~/work/transfer-learning/labels/imagenet-labels.txt 4 400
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
min =   40.60  max =   43.80  avg =   42.66

$ taskset -c 4,5,6,7 ./onnx-test ~/efficientformerv2_s1-1000.onnx ~/work/transfer-learning/daisy.jpg ~/work/transfer-learning/labels/imagenet-labels.txt 4 400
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
min =   39.60  max =   48.67  avg =   40.60

$ ./onnx-test ~/efficientformerv2_s1-1000.onnx ~/work/transfer-learning/daisy.jpg ~/work/transfer-learning/labels/imagenet-labels.txt 1 100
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
min =  100.10  max =  110.59  avg =  102.06

# Enable INT8 mode in TensorRT
export ORT_TENSORRT_INT8_ENABLE=1

# Use native TensorRT calibration table
export ORT_TENSORRT_INT8_USE_NATIVE_CALIBRATION_TABLE=1

./onnx-test ~/efficientformerv2_s1-1000_sim.onnx ~/work/transfer-learning/daisy.jpg ~/work/transfer-learning/labels/imagenet-labels.txt -1 1000
Inference Execution Provider: CUDA
2023-05-31 21:41:37.264048669 [W:onnxruntime:image-classification-inference, tensorrt_execution_provider.h:75 log] [2023-05-31 13:41:37 WARNING] onnx2trt_utils.cpp:375: Your ONNX model has been generated with INT64 weights, while TensorRT does not natively support INT64. Attempting to cast down to INT32.
2023-05-31 21:41:40.664197763 [W:onnxruntime:image-classification-inference, tensorrt_execution_provider.h:75 log] [2023-05-31 13:41:40 WARNING] Calibrator is not being used. Users must provide dynamic range for all tensors that are not Int32 or Bool.
2023-05-31 21:41:40.682042170 [E:onnxruntime:image-classification-inference, tensorrt_execution_provider.h:73 log] [2023-05-31 13:41:40   ERROR] 4: [standardEngineBuilder.cpp::initCalibrationParams::1460] Error Code 4: Internal Error (Calibration failure occurred with no scaling factors detected. This could be due to no int8 calibrator or insufficient custom scales for network layers. Please see int8 sample to setup calibration correctly.)
terminate called after throwing an instance of 'Ort::Exception'
  what():  TensorRT EP could not build engine for fused node: TensorrtExecutionProvider_TRTKernel_graph_torch_jit_5027867647951493510_0_0
[1]    768892 abort (core dumped)  ./onnx-test ~/efficientformerv2_s1-1000_sim.onnx   -1 1000

export ORT_TENSORRT_ENGINE_CACHE_ENABLE=1
export ORT_TENSORRT_CACHE_PATH=$PWD/.trt-cache
./onnx-test ~/efficientformerv2_s1-1000_sim.onnx ~/work/transfer-learning/daisy.jpg ~/work/transfer-learning/labels/imagenet-labels.txt -4 4000
Inference Execution Provider: CUDA
2023-05-31 22:00:23.487639871 [W:onnxruntime:image-classification-inference, tensorrt_execution_provider.h:75 log] [2023-05-31 14:00:23 WARNING] onnx2trt_utils.cpp:375: Your ONNX model has been generated with INT64 weights, while TensorRT does not natively support INT64. Attempting to cast down to INT32.
Number of Input Nodes: 1
Number of Output Nodes: 1
Input Name: input
Input Type: float
Input Dimensions: [1, 3, 224, 224]
Output Name: output
Output Type: float
Output Dimensions: [1, 1000]
Predicted Label ID: 985
Predicted Label: daisy
Uncalibrated Confidence: 0.875614
min =    2.09  max =   72.81  avg =    2.56
```