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

### how to build

```bash
conda activate py3.8
git clone https://github.com/pytorch/TensorRT.git
git checkout v1.4.0
patch -p1 < ../TensorRT.patch
bazel build //:libtorchtrt --compilation_mode opt --platforms //toolchains:jetpack_5.0
cd py
python setup.py bdist_wheel --release
pip install dist/torch_tensorrt-1.4.0-cp38-cp38-linux_aarch64.whl
```

```diff
diff --git a/WORKSPACE b/WORKSPACE
index 2ceb3bd0..a8bd7508 100644
--- a/WORKSPACE
+++ b/WORKSPACE
@@ -31,61 +31,11 @@ git_repository(
     shallow_since = "1570114335 -0400",
 )
 
-# External dependency for torch_tensorrt if you already have precompiled binaries.
-local_repository(
-    name = "torch_tensorrt",
-    path = "/opt/conda/lib/python3.8/site-packages/torch_tensorrt",
-)
-
 # CUDA should be installed on the system locally
 new_local_repository(
     name = "cuda",
     build_file = "@//third_party/cuda:BUILD",
-    path = "/usr/local/cuda-11.8/",
-)
-
-#############################################################################################################
-# Tarballs and fetched dependencies (default - use in cases when building from precompiled bin and tarballs)
-#############################################################################################################
-
-http_archive(
-    name = "libtorch",
-    build_file = "@//third_party/libtorch:BUILD",
-    sha256 = "843ad19e769a189758fd6a21bfced9024494b52344f4bc4fb75f75d36e6ea0c7",
-    strip_prefix = "libtorch",
-    urls = ["https://download.pytorch.org/libtorch/cu118/libtorch-cxx11-abi-shared-with-deps-2.0.1%2Bcu118.zip"],
-)
-
-http_archive(
-    name = "libtorch_pre_cxx11_abi",
-    build_file = "@//third_party/libtorch:BUILD",
-    sha256 = "668a5816ee588e5d96be4803cbbd34263314197cbbb320f43ad25a8c626c02e1",
-    strip_prefix = "libtorch",
-    urls = ["https://download.pytorch.org/libtorch/cu118/libtorch-shared-with-deps-2.0.1%2Bcu118.zip"],
-)
-
-# Download these tarballs manually from the NVIDIA website
-# Either place them in the distdir directory in third_party and use the --distdir flag
-# or modify the urls to "file:///<PATH TO TARBALL>/<TARBALL NAME>.tar.gz
-
-http_archive(
-    name = "cudnn",
-    build_file = "@//third_party/cudnn/archive:BUILD",
-    sha256 = "36fff137153ef73e6ee10bfb07f4381240a86fb9fb78ce372414b528cbab2293",
-    strip_prefix = "cudnn-linux-x86_64-8.8.0.121_cuda11-archive",
-    urls = [
-        "https://developer.download.nvidia.com/compute/cudnn/secure/8.8.0/local_installers/11.8/cudnn-linux-x86_64-8.8.0.121_cuda11-archive.tar.xz",
-    ],
-)
-
-http_archive(
-    name = "tensorrt",
-    build_file = "@//third_party/tensorrt/archive:BUILD",
-    sha256 = "15bfe6053d45feec45ecc7123a9106076b0b43fa0435f242d89dca0778337759",
-    strip_prefix = "TensorRT-8.6.1.6",
-    urls = [
-        "https://developer.nvidia.com/downloads/compute/machine-learning/tensorrt/secure/8.6.1/tars/TensorRT-8.6.1.6.Linux.x86_64-gnu.cuda-11.8.tar.gz",
-    ],
+    path = "/usr/local/cuda-11.4/",
 )
 
 ####################################################################################
@@ -99,29 +49,29 @@ http_archive(
 # x86_64 python distribution. If using NVIDIA's version just point to the root of the package
 # for both versions here and do not use --config=pre-cxx11-abi
 
-#new_local_repository(
-#    name = "libtorch",
-#    path = "/usr/local/lib/python3.6/dist-packages/torch",
-#    build_file = "third_party/libtorch/BUILD"
-#)
-
-#new_local_repository(
-#    name = "libtorch_pre_cxx11_abi",
-#    path = "/usr/local/lib/python3.6/dist-packages/torch",
-#    build_file = "third_party/libtorch/BUILD"
-#)
-
-#new_local_repository(
-#    name = "cudnn",
-#    path = "/usr/",
-#    build_file = "@//third_party/cudnn/local:BUILD"
-#)
-
-#new_local_repository(
-#   name = "tensorrt",
-#   path = "/usr/",
-#   build_file = "@//third_party/tensorrt/local:BUILD"
-#)
+new_local_repository(
+    name = "libtorch",
+    path = "/home/loongson/miniforge3/envs/py3.8/lib/python3.8/site-packages/torch",
+    build_file = "third_party/libtorch/BUILD"
+)
+
+new_local_repository(
+    name = "libtorch_pre_cxx11_abi",
+    path = "/home/loongson/miniforge3/envs/py3.8/lib/python3.8/site-packages/torch",
+    build_file = "third_party/libtorch/BUILD"
+)
+
+new_local_repository(
+    name = "cudnn",
+    path = "/usr/",
+    build_file = "@//third_party/cudnn/local:BUILD"
+)
+
+new_local_repository(
+   name = "tensorrt",
+   path = "/usr/",
+   build_file = "@//third_party/tensorrt/local:BUILD"
+)
 
 #########################################################################
 # Development Dependencies (optional - comment out on aarch64)
diff --git a/py/setup.py b/py/setup.py
index 7e44695c..0cc46972 100644
--- a/py/setup.py
+++ b/py/setup.py
@@ -25,9 +25,9 @@ from versions import (
 
 dir_path = os.path.dirname(os.path.realpath(__file__))
 
-CXX11_ABI = False
+CXX11_ABI = True
 
-JETPACK_VERSION = None
+JETPACK_VERSION = "5.0"
 
 FX_ONLY = False
 
@@ -123,7 +123,7 @@ if not FX_ONLY:
             sys.exit("Could not find bazel in PATH")
 
 
-def build_libtorchtrt_pre_cxx11_abi(develop=True, use_dist_dir=True, cxx11_abi=False):
+def build_libtorchtrt_pre_cxx11_abi(develop=True, use_dist_dir=False, cxx11_abi=True):
     cmd = [BAZEL_EXE, "build"]
     cmd.append("//:libtorchtrt")
     if develop:
@@ -202,8 +202,8 @@ class DevelopCommand(develop):
             gen_version_file()
             develop.run(self)
         else:
-            global CXX11_ABI
-            build_libtorchtrt_pre_cxx11_abi(develop=True, cxx11_abi=CXX11_ABI)
+            # global CXX11_ABI
+            # build_libtorchtrt_pre_cxx11_abi(develop=True, cxx11_abi=CXX11_ABI)
             gen_version_file()
             copy_libtorchtrt()
             develop.run(self)
@@ -223,8 +223,8 @@ class InstallCommand(install):
             gen_version_file()
             install.run(self)
         else:
-            global CXX11_ABI
-            build_libtorchtrt_pre_cxx11_abi(develop=False, cxx11_abi=CXX11_ABI)
+            # global CXX11_ABI
+            # build_libtorchtrt_pre_cxx11_abi(develop=False, cxx11_abi=CXX11_ABI)
             gen_version_file()
             copy_libtorchtrt()
             install.run(self)
@@ -240,8 +240,8 @@ class BdistCommand(bdist_wheel):
         bdist_wheel.finalize_options(self)
 
     def run(self):
-        global CXX11_ABI
-        build_libtorchtrt_pre_cxx11_abi(develop=False, cxx11_abi=CXX11_ABI)
+        # global CXX11_ABI
+        # build_libtorchtrt_pre_cxx11_abi(develop=False, cxx11_abi=CXX11_ABI)
         gen_version_file()
         copy_libtorchtrt()
         bdist_wheel.run(self)

```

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

为什么{float, half}会比{half}要慢！