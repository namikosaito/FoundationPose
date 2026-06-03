docker rm -f foundationpose >/dev/null 2>&1 || true

DIR="$(cd "$(dirname "$0")"/.. && pwd)"
IMAGE="shingarey/foundationpose_custom_cuda121:latest"

DOCKER_ARGS=(
  --gpus all
  --env NVIDIA_DISABLE_REQUIRE=1
  -it
  --network=host
  --name foundationpose
  --cap-add=SYS_PTRACE
  --security-opt seccomp=unconfined
  -v "$DIR:$DIR"
  -v /home:/home
  -v /mnt:/mnt
  -v /tmp:/tmp
  --ipc=host
)

# Enable X11 only when available (optional; not required for most runs).
if command -v xhost >/dev/null 2>&1 && [ -n "${DISPLAY:-}" ]; then
  xhost +local:root >/dev/null 2>&1 || true
  DOCKER_ARGS+=(
    -v /tmp/.X11-unix:/tmp/.X11-unix
    -e "DISPLAY=${DISPLAY}"
  )
fi

docker run "${DOCKER_ARGS[@]}" "$IMAGE" bash -lc "cd \"$DIR\" && bash"
