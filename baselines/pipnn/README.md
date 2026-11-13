# PiPNN 离线构建器

可选构建使用原论文实现、Parlay、Eigen、Abseil 和 Highway。主项目不下载依赖。以下命令在主仓库根目录执行。已备有源代码时，可直接向 CMake 传入对应目录。构建器和共用查询器是不同的进程。

```bash
mkdir -p .cache/pipnn/deps
git clone https://github.com/ParAlg/PiPNN .cache/pipnn/upstream
git -C .cache/pipnn/upstream checkout 443a328dc71a3b7be753d52ca2b3c9a4ba77f3fd
git -C .cache/pipnn/upstream submodule update --init parlaylib
git clone https://gitlab.com/libeigen/eigen.git .cache/pipnn/deps/eigen
git -C .cache/pipnn/deps/eigen checkout 3147391d946bb4b6c68edd901f2add6ac1f31f8c
git clone https://github.com/abseil/abseil-cpp .cache/pipnn/deps/abseil
git -C .cache/pipnn/deps/abseil checkout bc257a88f7c1939f24e0379f14a3589e926c950c
git clone https://github.com/google/highway .cache/pipnn/deps/highway
git -C .cache/pipnn/deps/highway checkout a3f6f68fcc368e5e3025ca25805eabda9d8a456f
cmake -S baselines/pipnn -B build-pip -DCMAKE_BUILD_TYPE=Release \
  -DPIPNN_UPSTREAM="$PWD/.cache/pipnn/upstream" -DPIPNN_DEPS="$PWD/.cache/pipnn/deps"
cmake --build build-pip --target pipnn_build -j4
python3 benchmarks/run.py --case demo --data runs/demo --sources runs/sources \
  --out runs/pipnn-comparison --methods paper,pipnn --pipnn-builder build-pip/pipnn_build
```

Parlay 的验证版本为 `7cdb4cae8f020525f5eb4ad82e2565d1e38cfbc3`。本目录记录五项依赖指纹和上游 MIT 许可，外部依赖保留各自许可证。构建器直接使用 FP32 fbin 坐标，统一适配器负责打包、转换图和校验。[PiPNN 上游](https://github.com/ParAlg/PiPNN) · [具体版本](versions.json)
