# jetson orin

## pytorch

```bash
# fp32
$ python predict.py --benchmark --weights weights/eformer_s1_450.pth --factor s1 --num_classes 1000 --device cuda --mode raw --test_iter 1000
warmup...
benchmarking...
min =   27.41  max =   29.80  avg =   27.71
class: 985          prob: 9.0827360153
class: 723          prob: 1.0000529289
class: 872          prob: 2.389300108
```

```python
trt_dla_fp16_model = torch_tensorrt.compile(module=script_model, ir="default",
                                            inputs=[torch_tensorrt.Input(img.shape)],
                                            enabled_precisions=set([torch.half]),
                                            device=torch_tensorrt.Device("dla:1", allow_gpu_fallback=True))
```

```bash
$ python predict.py --benchmark --weights weights/eformer_s1_450.pth --factor s1 --num_classes 1000 --device cuda --mode trt --test_iter 1000
warmup...
benchmarking...
min =   25.07  max =   37.97  avg =   26.22
class: 985          prob: 9.3671875
class: 723          prob: 1.00390625
class: 872          prob: 2.35546875
```

## [torch tensorrt](https://pytorch.org/TensorRT/getting_started/installation.html)

[USING TORCH-TENSORRT DIRECTLY FROM PYTORCH](https://pytorch.org/TensorRT/tutorials/use_from_pytorch.html)

### GPU

```python
spec = {
    "forward": torch_tensorrt.ts.TensorRTCompileSpec(
        **{
            "inputs": [torch_tensorrt.Input(img.shape)],
            "enabled_precisions": {torch.float, torch.half},
            "refit": False,
            "debug": False,
            "device": {
                "device_type": torch_tensorrt.DeviceType.GPU,
                "gpu_id": 0,
                "dla_core": 0,
                "allow_gpu_fallback": True,
            },
            "capability": torch_tensorrt.EngineCapability.default,
            "num_avg_timing_iters": 1,
        }
    )
}
# input = img.to(torch.half)
```

```bash
$ python predict.py --benchmark --weights weights/eformer_s1_450.pth --factor s1 --num_classes 1000 --device cuda --mode trt --test_iter 20000
WARNING: [Torch-TensorRT] - Mean converter disregards dtype
WARNING: [Torch-TensorRT TorchScript Conversion Context] - TensorRT encountered issues when converting weights between types and that could affect accuracy.
WARNING: [Torch-TensorRT TorchScript Conversion Context] - If this is not the desired behavior, please modify the weights or retrain with regularization to adjust the magnitude of the weights.
WARNING: [Torch-TensorRT TorchScript Conversion Context] - Check verbose logs for the list of affected weights.
WARNING: [Torch-TensorRT TorchScript Conversion Context] - - 78 weights are affected by this issue: Detected subnormal FP16 values.
WARNING: [Torch-TensorRT TorchScript Conversion Context] - - 13 weights are affected by this issue: Detected values less than smallest positive FP16 subnormal value and converted them to the FP16 minimum subnormalized value.
warmup...
benchmarking...
min =    1.23  max =    3.85  avg =    1.63
class: 985          prob: 9.0440063477
class: 723          prob: 1.0213651657
class: 872          prob: 2.3725559711
```

### DLA

```python
spec = {
    "forward": torch_tensorrt.ts.TensorRTCompileSpec(
        **{
            "inputs": [torch_tensorrt.Input(img.shape)],
            "enabled_precisions": {torch.half},
            "refit": False,
            "debug": False,
            "device": {
                "device_type": torch_tensorrt.DeviceType.DLA,
                "gpu_id": 0,
                "dla_core": 0,
                "allow_gpu_fallback": True,
            },
            "capability": torch_tensorrt.EngineCapability.default,
            "num_avg_timing_iters": 1,
        }
    )
}
# input = img.to(torch.half)
```

```bash
WARNING: [Torch-TensorRT TorchScript Conversion Context] - Layer '[Freeze Tensor 0xaaab854ad5d0 ]' (CONSTANT): Unsupported on DLA. Switching this layer's device type to GPU.
WARNING: [Torch-TensorRT TorchScript Conversion Context] - Layer '(Unnamed Layer* 1310) [Shuffle]' (SHUFFLE): Unsupported on DLA. Switching this layer's device type to GPU.
WARNING: [Torch-TensorRT TorchScript Conversion Context] - Layer '[Freeze Tensor 0xaaab860a3470 ]' (CONSTANT): Unsupported on DLA. Switching this layer's device type to GPU.
WARNING: [Torch-TensorRT TorchScript Conversion Context] - Layer '(Unnamed Layer* 1316) [Shuffle]' (SHUFFLE): Unsupported on DLA. Switching this layer's device type to GPU.
WARNING: [Torch-TensorRT TorchScript Conversion Context] - Layer '[Freeze Tensor 0xaaab85c6ee70 ]' (CONSTANT): Unsupported on DLA. Switching this layer's device type to GPU.
WARNING: [Torch-TensorRT TorchScript Conversion Context] - Layer '(Unnamed Layer* 1319) [Shuffle]' (SHUFFLE): Unsupported on DLA. Switching this layer's device type to GPU.
WARNING: [Torch-TensorRT TorchScript Conversion Context] - Layer '[Freeze Tensor 0xaaab85d08050 ]' (CONSTANT): Unsupported on DLA. Switching this layer's device type to GPU.
WARNING: [Torch-TensorRT TorchScript Conversion Context] - Layer '(Unnamed Layer* 1322) [Shuffle]' (SHUFFLE): Unsupported on DLA. Switching this layer's device type to GPU.
WARNING: [Torch-TensorRT TorchScript Conversion Context] - Layer '[Freeze Tensor 0xaaab85ecb0a0 ]' (CONSTANT): Unsupported on DLA. Switching this layer's device type to GPU.
WARNING: [Torch-TensorRT TorchScript Conversion Context] - Layer '(Unnamed Layer* 1326) [Shuffle]' (SHUFFLE): Unsupported on DLA. Switching this layer's device type to GPU.
WARNING: [Torch-TensorRT TorchScript Conversion Context] - Layer '[Freeze Tensor 0xaaab85c59d10 ]' (CONSTANT): Unsupported on DLA. Switching this layer's device type to GPU.
WARNING: [Torch-TensorRT TorchScript Conversion Context] - Layer '(Unnamed Layer* 1331) [Shuffle]' (SHUFFLE): Unsupported on DLA. Switching this layer's device type to GPU.
WARNING: [Torch-TensorRT TorchScript Conversion Context] - Layer '[Freeze Tensor 0xaaab85c4c420 ]' (CONSTANT): Unsupported on DLA. Switching this layer's device type to GPU.
WARNING: [Torch-TensorRT TorchScript Conversion Context] - Layer '(Unnamed Layer* 1337) [Shuffle]' (SHUFFLE): Unsupported on DLA. Switching this layer's device type to GPU.
WARNING: [Torch-TensorRT TorchScript Conversion Context] - Layer '%7044 : Tensor = aten::flatten(%x.27, %6127, %6128) # /home/loongson/work/transfer-learning/EfficientFormerV2/model.py:701:32' (SHUFFLE): Unsupported on DLA. Switching this layer's device type to GPU.
WARNING: [Torch-TensorRT TorchScript Conversion Context] - Layer '%7045 : Tensor = aten::mean(%7044, %6821, %self.patch_embed.1.training.15, %6156) # /home/loongson/work/transfer-learning/EfficientFormerV2/model.py:701:32' (REDUCE): Unsupported on DLA. Switching this layer's device type to GPU.
WARNING: [Torch-TensorRT TorchScript Conversion Context] - Layer '[Freeze Tensor 0xaaab85c8db70 ]' (CONSTANT): Unsupported on DLA. Switching this layer's device type to GPU.
WARNING: [Torch-TensorRT TorchScript Conversion Context] - Layer '%7788 : Tensor = aten::t(%self.head.weight)' (SHUFFLE): Unsupported on DLA. Switching this layer's device type to GPU.
WARNING: [Torch-TensorRT TorchScript Conversion Context] - %7789 : Tensor = aten::matmul(%7045, %7788): MatMul is unsupported on DLA, relax constraints or use Convolution layer instead.
WARNING: [Torch-TensorRT TorchScript Conversion Context] - Layer '%7789 : Tensor = aten::matmul(%7045, %7788)' (MATRIX_MULTIPLY): Unsupported on DLA. Switching this layer's device type to GPU.
WARNING: [Torch-TensorRT TorchScript Conversion Context] - Layer '[Freeze Tensor %7790 : Tensor = trt::const(%self.head.bias) ]' (CONSTANT): Unsupported on DLA. Switching this layer's device type to GPU.
WARNING: [Torch-TensorRT TorchScript Conversion Context] - Layer '(Unnamed Layer* 1347) [Shuffle]' (SHUFFLE): Unsupported on DLA. Switching this layer's device type to GPU.
WARNING: [Torch-TensorRT TorchScript Conversion Context] - DLA Softmax optimization is enabled because the volume of non-axis dimensions is greater than 1. This may cause a small error in the output.
WARNING: [Torch-TensorRT TorchScript Conversion Context] - DLA Softmax optimization is enabled because the volume of non-axis dimensions is greater than 1. This may cause a small error in the output.
WARNING: [Torch-TensorRT TorchScript Conversion Context] - DLA Softmax optimization is enabled because the volume of non-axis dimensions is greater than 1. This may cause a small error in the output.
WARNING: [Torch-TensorRT TorchScript Conversion Context] - DLA Softmax optimization is enabled because the volume of non-axis dimensions is greater than 1. This may cause a small error in the output.
WARNING: [Torch-TensorRT TorchScript Conversion Context] - DLA Softmax optimization is enabled because the volume of non-axis dimensions is greater than 1. This may cause a small error in the output.
WARNING: [Torch-TensorRT TorchScript Conversion Context] - TensorRT encountered issues when converting weights between types and that could affect accuracy.
WARNING: [Torch-TensorRT TorchScript Conversion Context] - If this is not the desired behavior, please modify the weights or retrain with regularization to adjust the magnitude of the weights.
WARNING: [Torch-TensorRT TorchScript Conversion Context] - Check verbose logs for the list of affected weights.
WARNING: [Torch-TensorRT TorchScript Conversion Context] - - 1 weights are affected by this issue: Detected subnormal FP16 values.
warmup...
benchmarking...
min =   18.02  max =   36.38  avg =   25.73
class: 985          prob: 9.3671875
class: 723          prob: 1.0029296875
class: 872          prob: 2.349609375
```

huge gap between GPU and DLA, wonder why when using DLA, GPU load is pretty low, under 10% (the freq is also very low). BTW, CPU load is also very low (<20% a single core)