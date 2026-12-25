# Source before running anything: `source env.sh`
# NixOS: compiled wheels (numpy, scipy, pyarrow...) need libstdc++ from the Nix store.
_LIBSTDCXX=$(ls -d /nix/store/*-gcc-*-lib/lib 2>/dev/null | head -1)
export LD_LIBRARY_PATH="${_LIBSTDCXX}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONHASHSEED=0
