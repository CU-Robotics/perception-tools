# Two images come out of this file:
#   core    calibration tools
#   synth   core, plus Blender and notebooks for synthetic data
#
# Only the stages that a target needs are built, e.g. `docker build --target core .`

# compiles the AprilTag library; its compilers and headers don't end up in the images
FROM debian:forky-slim AS build
WORKDIR /build
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    ninja-build \
    python3-dev \
    pybind11-dev \
    libeigen3-dev \
    libopencv-dev \
    && rm -rf /var/lib/apt/lists/*

COPY CMakeLists.txt ./
COPY libs libs
COPY python python

RUN cmake -S . -B build -G Ninja \
    && cmake --build build -j \
    && DESTDIR=/out cmake --install build


FROM debian:forky-slim AS blender

RUN apt-get update && apt-get install -y --no-install-recommends \
    wget \
    ca-certificates \
    xz-utils \
    && rm -rf /var/lib/apt/lists/*

RUN wget -q \
    https://mirror.blender.org/release/Blender5.1/blender-5.1.2-linux-x64.tar.xz \
    -O /tmp/blender.tar.xz \
    && mkdir -p /opt/blender \
    && tar -xf /tmp/blender.tar.xz \
        -C /opt/blender --strip-components=1 \
    && rm /tmp/blender.tar.xz


FROM debian:forky-slim AS core
WORKDIR /workspace
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-numpy \
    python3-scipy \
    python3-opencv \
    python3-pydantic \
    python3-yaml \
    python3-tqdm \
    mrcal \
    python3-mrcal \
    python3-mrgingham \
    mrgingham \
    && rm -rf /var/lib/apt/lists/*

COPY --from=build /out/ /
RUN ldconfig

# the repository is mounted at /workspace, see compose.yaml
ENV PYTHONPATH=/workspace/src

CMD ["sleep", "infinity"]


FROM core AS synth

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-matplotlib \
    python3-pandas \
    python3-ipykernel \
    python3-ipywidgets \
    && rm -rf /var/lib/apt/lists/*

COPY --from=blender /opt/blender /opt/blender
