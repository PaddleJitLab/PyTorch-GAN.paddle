import sys
from pathlib import Path

import paddle

sys.path.append(str(Path(".") / "implementations/cgan"))
from cgan import Generator

if __name__ == "__main__":
    x = paddle.randn(100, 100)
    labels = paddle.arange(100)
    model = Generator()
    try:
        input_spec = list(paddle.static.InputSpec.from_tensor(paddle.to_tensor(t)) for t in (x, labels))
        paddle.jit.save(model, input_spec=input_spec, path="./model")
        print('[JIT] paddle.jit.save successed.')
        exit(0)
    except Exception as e:
        print('[JIT] paddle.jit.save failed.')
        raise e

