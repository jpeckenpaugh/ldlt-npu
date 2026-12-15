# ldlt-npu workload benchmark profile.
# Format: optional `version = 1`, then repeated `[case]` sections.
# Supported dims: 4, 8, 16, 32, 64.
# Supported precisions: int2, ternary, int4, int8, int16.
# Seeds generate deterministic operands; shapes are validated per kind.

version = 1

[case]
name = dim8-int8-gemm-16
dim = 8
precision = int8
kind = gemm
m = 16
n = 16
k = 16
seed = 0x1001

[case]
name = dim8-int16-gemm-16
dim = 8
precision = int16
kind = gemm
m = 16
n = 16
k = 16
seed = 0x1002

[case]
name = dim16-int8-gemm-32
dim = 16
precision = int8
kind = gemm
m = 32
n = 32
k = 32
seed = 0x1003

[case]
name = dim16-int16-gemm-32
dim = 16
precision = int16
kind = gemm
m = 32
n = 32
k = 32
seed = 0x1004

[case]
name = dim8-int8-conv-16
dim = 8
precision = int8
kind = conv
h = 16
w = 16
seed = 0x1005

[case]
name = dim16-int16-conv-24
dim = 16
precision = int16
kind = conv
h = 24
w = 24
seed = 0x1006
