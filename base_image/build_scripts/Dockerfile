FROM nvidia/cuda:12.9.0-base-ubuntu24.04

# Install base utilities and also the dependencies for faiss
RUN apt-get update && apt-get upgrade -y \
    && apt-get install -y build-essential gfortran libblas-dev libopenblas-dev zlib1g zlib1g-dev git tmux libssl-dev \
    && apt-get install -y wget \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m appuser

# Install miniconda
# Pin the Miniconda installer version. The "latest" installer periodically ships
# a newer conda that breaks this build (e.g. a PluginError during conda install),
# Pinning keeps the base image build reproducible; bump this deliberately when upgrading conda.
ENV CONDA_DIR /opt/conda
RUN wget --quiet https://repo.anaconda.com/miniconda/Miniconda3-py311_26.1.1-1-Linux-x86_64.sh -O ~/miniconda.sh && \
    /bin/bash ~/miniconda.sh -b -p /opt/conda

RUN chown -R appuser:appuser /opt

RUN mkdir /tmp/faiss
COPY ./base_image/faiss /tmp/faiss
COPY ./base_image/patches /tmp/patches
RUN cd /tmp/faiss && patch -p1 < /tmp/patches/0001-Skip-copying-vectors-to-flat-storage-during-CAGRA-to.patch
RUN cd /tmp/faiss && patch -p1 < /tmp/patches/0002-Do-not-auto-widen-intermediate_graph_degree-when-eq.patch
# cuVS 26.08 changed the CAGRA dataset API. Apply the compatibility patch
# shipped by cuVS for FAISS v1.14.3.
# https://github.com/rapidsai/cuvs/blob/v26.08.01/cpp/cmake/patches/faiss-1.14-cuvs-26.08.diff
# Modified so that CuvsCagra::train() builds from host memory when store_dataset is false,
# instead of first copying the whole dataset to the GPU (which fails for datasets larger than GPU memory).
RUN cd /tmp/faiss && patch -p1 < /tmp/patches/0003-faiss-1.14-cuvs-26.08.patch
# Support half_float and byte vectors for HNSW upper levels build during the CAGRA to HNSW
# conversion (base_level_only=false).
RUN cd /tmp/faiss && patch -p1 < /tmp/patches/0004-Support-FP16-and-Int8-for-multi-layer-HNSW-build-dur.patch
COPY ./base_image/build_scripts/build-faiss.sh /tmp/build-faiss.sh

RUN chown -R appuser:appuser /tmp

USER appuser
# Put conda in path so we can use conda activate
ENV PATH=$CONDA_DIR/bin:$PATH

# Accept Conda Terms of Service
ENV CONDA_PLUGINS_AUTO_ACCEPT_TOS=yes

#install some necessary dependencies
RUN conda install -c conda-forge -y -q python=3.11 cmake=4.0.3 make=4.2 swig=4.0 "numpy>=2,<2.3" scipy=1.14 pytest=7.4 gflags=2.2 \
    && conda clean --all --yes
RUN cmake --version

# set CUDA_ARCHS to use in cmake call in build script
ENV CUDA_ARCHS="80;86-real;120-real"

# install base packages for X86_64
RUN conda install -y -q -c conda-forge gxx_linux-64=14.2 sysroot_linux-64=2.28 \
    && conda clean --all --yes

# install all the dependencies we need for installing faiss
# Ref: https://github.com/facebookresearch/faiss/blob/main/.github/actions/build_cmake/action.yml#L64
RUN conda install -y -q libcuvs=26.08.01 cuda-nvcc=12.9 cuda-version=12.9 -c rapidsai -c conda-forge -c nvidia \
    && conda clean --all --yes

# Execute steps to build faiss
# Ref: https://github.com/facebookresearch/faiss/blob/main/INSTALL.md#step-1-invoking-cmake
RUN /tmp/build-faiss.sh \
    && rm -rf /tmp/faiss /tmp/patches

CMD ["sh", "-c", "nvidia-smi && sleep 36000"]
